"""NumPy / PyTorch decoder for LayerFit TCQ MLX checkpoints (trellis-coded linears, Sushi STQ "PAIR1" codes).

A TCQ linear is stored as three tensors next to each other:
  ``<module>.trellis``  uint32 ``[out_pad/32, in_pad/16, 2, n/2]``  (n/16 bits per weight; n listed per module
                        in config.json ``"trellis": {"<module>": n}``)
  ``<module>.suh``      float16 ``[in_pad]``  input-side signs/scales
  ``<module>.svh``      float16 ``[out_pad]`` output-side signs/scales
and the layer computes ``y = H(H(x * suh) @ C) * svh`` with ``H`` the orthonormal Hadamard transform in blocks
of 128 and ``C`` the trellis-decoded ``[in_pad, out_pad]`` matrix. The equivalent dense weight is therefore
``W = diag(svh) · H · C^T · H · diag(suh)`` (``[out_pad, in_pad]``, then cropped to the true shape).

Each 16x16 tile is one tail-biting bit stream of ``16 n`` bits (word 0 first, most significant bit first).
Weight pair ``k`` (0..127) reads the 16-bit window that ends at bit ``(k + 1) * n / 8`` (wrapping to the end
of the stream), multiplies it by a 32-bit constant and turns the product into two fp16 values.

This is a reference re-implementation of the decode step of ``glimmer_trellis.py`` (the Metal decoder shipped
in the model repos) for CPU evaluation. Trellis format and PAIR1 code constants: Sushi
(https://github.com/beamivalice/sushi), Copyright (c) 2026 Theinruj Toranavikrai, Copyright (c) 2026 David
Dalcu, MIT License. Trellis-coded quantization after QTIP (Tseng et al., NeurIPS 2024).
"""
from __future__ import annotations

import numpy as np
import torch

_A, _B, _C, _D = (0x8F9A8E6E, 0x8E258FFE), (0x8E6E8F9A, 0x8E258FFE), (0x8ED78C13, 0x8ECE8C03), (0x8F408FA0, 0x8F118FC9)
# n -> (multiplier, rotate-left, mask for value a, mask for value b); n / 16 = bits per weight
PAIR1: dict[int, tuple[int, int, int, int]] = {
    24: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03), 26: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    28: (0x7AA2BE15, 3, *_C), 30: (0x7B229E11, 3, *_C), 32: (0x3B22BE15, 3, *_C),
    34: (0x46C63E17, 19, *_A), 36: (0x46C63E17, 19, *_A), 38: (0x46C63E17, 19, *_B), 40: (0x46C63E17, 19, *_A),
    **{n: (0xF75D60FF, 19, *_B) for n in range(42, 56, 2)},
    56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE), 58: (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),
    60: (0xE2C7FC0D, 19, *_D), 62: (0xE2C7FC0D, 19, *_D), 64: (0xE2C7FC0D, 19, *_D),
}
TILE_SCALE = 4096.0


def _lane_layout() -> tuple[np.ndarray, np.ndarray]:
    """Row / column (inside a 16x16 tile) of the first value of each pair k = 4 * lane + j; the second value
    of the pair sits one row lower."""
    k = np.arange(128); lane, j = k // 4, k % 4
    return (lane % 4) * 2 + 8 * (j % 2), lane // 4 + 8 * (j // 2)


_ROW, _COL = _lane_layout()


def _windows(words: np.ndarray, n: int) -> np.ndarray:
    """16-bit trellis states ``[..., 128]`` of tile bit streams ``words [..., n/2]`` (uint32)."""
    nw = n // 2
    end = (np.arange(128, dtype=np.int64) + 1) * n // 8        # = ((8l + 2j + 2) * n) >> 4
    last = (end - 1) // 32
    prev = np.where(last > 0, last - 1, nw - 1)
    sh = (32 * (last + 1) - end).astype(np.uint64)
    w = words.astype(np.uint64)
    f = (w[..., prev] << np.uint64(32)) | w[..., last]
    return ((f >> sh) & np.uint64(0xFFFF)).astype(np.uint32)


def _half_pair(word: np.ndarray, mask: int) -> np.ndarray:
    """(lo16 as fp16) + (hi16 as fp16), added in fp16 like the Metal ``half2`` code."""
    v = (word & np.uint32(mask)).astype(np.uint32)
    lo = (v & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    hi = (v >> np.uint32(16)).astype(np.uint16).view(np.float16)
    return lo + hi


def decode_codes(states: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    mult, rot, m0, m1 = PAIR1[n]
    p = (states.astype(np.uint64) * np.uint64(mult)) & np.uint64(0xFFFFFFFF)
    p = p.astype(np.uint32)
    r = ((p << np.uint32(rot)) | (p >> np.uint32(32 - rot))).astype(np.uint32)
    return _half_pair(p, m0), _half_pair(r, m1)


def trellis_dense(trellis: np.ndarray, n: int | None = None, *, chunk: int = 64) -> np.ndarray:
    """Coded matrix ``C [in_pad, out_pad]`` (float32, tile scale applied) from ``trellis [OP, IT, 2, n/2]``.

    Equals ``dense()`` in glimmer_trellis.py (which returns it as float16)."""
    t = np.ascontiguousarray(trellis).view(np.uint32)
    op, it, two, nw = t.shape
    if two != 2:
        raise ValueError(f"trellis shape {t.shape}: third axis must be 2")
    n = 2 * nw if n is None else int(n)
    if n != 2 * nw or n not in PAIR1:
        raise ValueError(f"trellis n={n} does not match words per tile {nw} or has no PAIR1 constants")
    out = np.empty((it * 16, op * 32), np.float32)
    for o0 in range(0, op, chunk):
        blk = t[o0:o0 + chunk]                                  # [ob, IT, 2, nw]
        a, b = decode_codes(_windows(blk, n), n)                # [ob, IT, 2, 128] fp16
        a = (a * np.float16(TILE_SCALE)).astype(np.float32)
        b = (b * np.float16(TILE_SCALE)).astype(np.float32)
        ob = blk.shape[0]
        tile = np.zeros((ob, it, 2, 16, 16), np.float32)        # [.., row(in), col(out)]
        tile[..., _ROW, _COL] = a
        tile[..., _ROW + 1, _COL] = b
        # in = i*16 + row ; out = op*32 + p*16 + col
        out[:, o0 * 32:(o0 + ob) * 32] = tile.transpose(1, 3, 0, 2, 4).reshape(it * 16, ob * 32)
    return out


def _hadamard128(dtype=torch.float32) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / np.sqrt(128.0)).to(dtype)


def _had_last(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    s = x.shape
    return (x.reshape(*s[:-1], s[-1] // 128, 128) @ h).reshape(s)


def tcq_weight(trellis, suh, svh, *, n: int | None = None, shape: tuple[int, int] | None = None,
               device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dense ``[out, in]`` weight of one TCQ linear (math in float32). ``shape`` crops the 128-padding."""
    to_np = lambda t: t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    tr = to_np(trellis)
    if tr.dtype != np.uint32:
        tr = tr.view(np.uint32)
    C = torch.from_numpy(trellis_dense(tr, n)).to(device)       # [in_pad, out_pad]
    f = lambda t: (t.detach().float() if isinstance(t, torch.Tensor) else torch.from_numpy(np.asarray(t, np.float32))).to(device)
    su, sv = f(suh).reshape(-1), f(svh).reshape(-1)
    if su.numel() != C.shape[0] or sv.numel() != C.shape[1]:
        raise ValueError(f"suh {su.numel()} / svh {sv.numel()} do not match coded matrix {tuple(C.shape)}")
    h = _hadamard128().to(device)
    # had(C.T).T = H C  ->  * suh (rows)  ->  had over out  ->  * svh  ->  transpose
    WT = _had_last((_had_last(C.T, h).T) * su[:, None], h) * sv
    W = WT.T
    if shape is not None:
        W = W[: shape[0], : shape[1]]
    return W.contiguous().to(dtype)

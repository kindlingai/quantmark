# SPDX-License-Identifier: Apache-2.0
"""Self-contained local STQ (PAIR1 v8) QuantAdapter for QuantMark `dequant_ref_only` scoring.

Reads single-file (v2) and multi-part (v3) STQ container packs with zero external runtime
dependencies beyond NumPy and PyTorch. Supports:
  - All 36 normative PAIR1 v8 trellis types (W16 n=24..64, Sub-24 n=16..22, W18 n=44..64)
    for both MoE routed experts (`experts` + `experts.layout` v6/v7/v8) and dense projections
    (`meta.dense_stq` / `dense_stq` and `stq` sections).
  - Companion container sections: per-row INT8 (`dense_i8`, `head_i8`), per-row FP8 E4M3FN
    (`hc_fp8`), dense index v3 unquantized tensors (`F32`, `BF16`, `F16`), and raw GGML / MXFP
    payloads (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`,
    `MXFP4`, `MXFP8`) with row-sliced lazy shard/Engram decoding so multi-gigabyte PLE and
    Engram tables never blow host RAM.
  - Full `qwen4exp` (Qwen4-35B-A3B) and `deepseek41` (DeepSeek-V4.1-Flash-1214) HuggingFace
    tensor-name mapping, inverse GDN V-head permutation, RMSNorm offset normalization, fused
    indexer Q/K projection, lazy Engram row lookup, and conserved container byte-split autopsy
    (`gpu_vram_gib`, `ram_offload_gib`, `mtp_excluded_gib`, `visual_excluded_gib`,
    `container_overhead_gib`, `routed_bpw`, `effective_bpw`).

Upstream format attributions:
  - PAIR1_ROWS 25-row trellis codebook table: MIT License (sushi / PAIR1).
  - PAIR1 v8 type-ID registry (192..227) & container layout: MIT License.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .base import EVAL_BACKEND_DEQUANT_REF, AdapterSpec, QuantAdapter
from .utq_adapter import _check_safe_rel_path, _is_ple_table_key

# ---------------------------------------------------------------------------
# Normative PAIR1 v8 constants & codebook
# ---------------------------------------------------------------------------

HADAMARD_BLOCK: int = 128
TILE_SIZE: int = 16
PAIR1_SCALE: float = 4096.0

PAIR1_W16_BASE: int = 192       # n = 24..64 (even), window = 16 -> IDs 192..212
PAIR1_SUB24_BASE: int = 213     # n = 16..22 (even), window = 16 -> IDs 213..216
PAIR1_W18_BASE: int = 217       # n = 44..64 (even), window = 18 -> IDs 217..227

PAIR1_MIN_N: int = 16
PAIR1_MAX_N: int = 64

STQ_CONTAINER_MAGIC: bytes = bytes.fromhex("424153414c544d46")
STQ_CONTAINER_EXT: str = bytes.fromhex("2e626173616c74").decode("ascii")
STQ_HEADER_BYTES: int = 64 * 1024
STQ_MAX_EXTRA_PARTS: int = 64
_METADATA_SECTIONS: frozenset[str] = frozenset({"meta", "dense.index", "experts.layout"})
_FILE_HDR_FMT: str = "<8sIIQBB6s32s"
_SECTION_FMT: str = "<64sQQ32sB15s"
_PART_FMT: str = "<Q32s"
_MAX_SECTIONS: int = (STQ_HEADER_BYTES - 64) // 128


@dataclass(frozen=True)
class PairRow:
    """One codebook row of PAIR1_ROWS (global scale is always 4096.0)."""

    mult: int
    rot: int
    mask0: int
    mask1: int


@dataclass(frozen=True)
class PairTypeInfo:
    """Metadata for one normative PAIR1 v8 type ID (192..227)."""

    type_id: int
    rate_n: int
    window: int
    group: str

    @property
    def bpw(self) -> float:
        return self.rate_n / 16.0


PAIR1_ROWS: tuple[PairRow, ...] = (
    PairRow(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),   # n=16
    PairRow(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),   # n=18
    PairRow(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),   # n=20
    PairRow(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),   # n=22
    PairRow(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),   # n=24
    PairRow(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),   # n=26
    PairRow(0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),   # n=28
    PairRow(0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),   # n=30
    PairRow(0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),   # n=32
    PairRow(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=34
    PairRow(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=36
    PairRow(0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=38
    PairRow(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=40
    PairRow(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=42
    PairRow(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=44
    PairRow(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=46
    PairRow(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=48
    PairRow(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=50
    PairRow(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=52
    PairRow(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=54
    PairRow(0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),  # n=56
    PairRow(0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),  # n=58
    PairRow(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=60
    PairRow(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=62
    PairRow(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=64
)


def is_pair1_type(type_id: int) -> bool:
    """Return True iff `type_id` is one of the 36 normative PAIR1 v8 type IDs (192..227)."""
    return 192 <= int(type_id) <= 227


def pair1_type_info(type_id: int) -> PairTypeInfo:
    """Resolve `type_id` (192..227) into `(rate_n, window, group)` metadata."""
    tid = int(type_id)
    if 192 <= tid <= 212:
        return PairTypeInfo(tid, 24 + 2 * (tid - 192), 16, "w16")
    if 213 <= tid <= 216:
        return PairTypeInfo(tid, 16 + 2 * (tid - 213), 16, "sub24")
    if 217 <= tid <= 227:
        return PairTypeInfo(tid, 44 + 2 * (tid - 217), 18, "w18")
    raise ValueError(f"Unsupported PAIR1 type_id={type_id!r}; expected 192..227")


def pair1_type_id(rate_n: int, window: int = 16) -> int:
    """Map an even rate `n` and window width (`16` or `18`) to its PAIR1 type ID."""
    n = int(rate_n)
    w = int(window)
    if n % 2 != 0:
        raise ValueError(f"PAIR1 rate_n must be even, got {rate_n}")
    if w == 16:
        if 24 <= n <= 64:
            return PAIR1_W16_BASE + (n - 24) // 2
        if 16 <= n <= 22:
            return PAIR1_SUB24_BASE + (n - 16) // 2
        raise ValueError(f"W16 rate_n must be in 16..64 (even), got {rate_n}")
    if w == 18:
        if 44 <= n <= 64:
            return PAIR1_W18_BASE + (n - 44) // 2
        raise ValueError(f"W18 rate_n must be in 44..64 (even), got {rate_n}")
    raise ValueError(f"PAIR1 window must be 16 or 18, got {window}")


def pair1_row(rate_n: int) -> PairRow:
    n = int(rate_n)
    if n < PAIR1_MIN_N or n > PAIR1_MAX_N or (n % 2) != 0:
        raise ValueError(f"PAIR1 rate_n must be even in 16..64, got {rate_n}")
    return PAIR1_ROWS[(n - PAIR1_MIN_N) // 2]


def validate_pair1_geometry(n_out: int, n_in: int) -> None:
    if n_out <= 0 or n_in <= 0 or (n_out % HADAMARD_BLOCK) != 0 or (n_in % HADAMARD_BLOCK) != 0:
        raise ValueError(
            f"PAIR1 matrix shape ({n_out}, {n_in}) must have positive dims divisible by {HADAMARD_BLOCK}"
        )


def pair1_trellis_bytes(n_out: int, n_in: int, rate_n: int) -> int:
    validate_pair1_geometry(n_out, n_in)
    pair1_row(rate_n)
    return (int(n_out) * int(n_in) * int(rate_n)) // 128


def pair1_dense_blob_bytes(n_out: int, n_in: int, rate_n: int) -> int:
    return pair1_trellis_bytes(n_out, n_in, rate_n) + 2 * (int(n_in) + int(n_out))


def pair1_expert_blob_bytes(
    n_embd: int, n_ff: int, gu_type: int, d_type: int, up_type: int | None = None
) -> int:
    validate_pair1_geometry(n_ff, n_embd)
    gu_info = pair1_type_info(gu_type)
    up_info = pair1_type_info(gu_type if up_type is None else up_type)
    d_info = pair1_type_info(d_type)
    return (
        pair1_trellis_bytes(n_ff, n_embd, gu_info.rate_n)
        + pair1_trellis_bytes(n_ff, n_embd, up_info.rate_n)
        + pair1_trellis_bytes(n_embd, n_ff, d_info.rate_n)
        + 6 * (int(n_embd) + int(n_ff))
    )


# ---------------------------------------------------------------------------
# Reference decoders (PAIR1 v8, INT8, FP8 E4M3FN, GGML Q8_0 / IQ4_NL / Q5_0 / Q4_0)
# ---------------------------------------------------------------------------

_J = np.arange(128, dtype=np.int32)
_TILE_IN_LOCAL: np.ndarray = 2 * ((_J // 4) % 4) + 8 * (_J % 2)
_TILE_OUT_LOCAL: np.ndarray = (_J // 16) + 8 * ((_J % 4) // 2)
_INV_SQRT_128: float = 1.0 / float(np.sqrt(float(HADAMARD_BLOCK)))


def _make_hadamard_128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < HADAMARD_BLOCK:
        h = np.block([[h, h], [h, -h]])
    return h * _INV_SQRT_128


_H128_F64: np.ndarray = _make_hadamard_128()
_H128_F32: np.ndarray = _H128_F64.astype(np.float32)


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    u8 = np.arange(256, dtype=np.uint8)
    sign = (u8 >> 7).astype(np.float32)
    exp = ((u8 >> 3) & 0xF).astype(np.int32)
    mant = (u8 & 0x7).astype(np.float32)
    val = np.where(exp == 0, np.ldexp(mant, -9), np.ldexp(1.0 + mant / 8.0, exp - 7))
    val = np.where((exp == 15) & (mant == 7), np.nan, val)
    return np.where(sign != 0, -val, val).astype(np.float32)


_FP8_E4M3FN_LUT: np.ndarray = _build_fp8_e4m3fn_lut()
_FP8_E4M3FN_SAFE_LUT: np.ndarray = np.where(np.isnan(_FP8_E4M3FN_LUT), np.float32(0.0), _FP8_E4M3FN_LUT)


def _build_ue8m0_lut() -> np.ndarray:
    u8 = np.arange(256, dtype=np.uint32)
    bits = np.where(u8 == 0, np.uint32(0x00400000), u8 << np.uint32(23))
    out = bits.view(np.float32)
    out[0xFF] = np.float32(0.0)
    return out


def _build_e8m0_half_lut() -> np.ndarray:
    u8 = np.arange(256, dtype=np.uint32)
    bits = np.where(u8 < 2, np.uint32(0x00200000) << u8, (u8 - np.uint32(1)) << np.uint32(23))
    return bits.view(np.float32)


_UE8M0_LUT: np.ndarray = _build_ue8m0_lut()
_E8M0_HALF_LUT: np.ndarray = _build_e8m0_half_lut()
_KVALUES_MXFP4: np.ndarray = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)

_KVALUES_IQ4NL: np.ndarray = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _rotl32(v: np.ndarray, r: int) -> np.ndarray:
    u = v.astype(np.uint32, copy=False)
    return ((u << np.uint32(r)) | (u >> np.uint32(32 - r))).astype(np.uint32)


def _half_sum_scaled_f32(h: np.ndarray) -> np.ndarray:
    u = np.asarray(h, dtype=np.uint32)
    lo = (u & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = ((u >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    sum_f16 = (lo + hi).astype(np.float16)
    scaled_f16 = (sum_f16.astype(np.float32) * np.float32(PAIR1_SCALE)).astype(np.float16)
    return scaled_f16.astype(np.float32)


def _extract_tile_codewords(tile_words: np.ndarray, rate_n: int, window: int) -> np.ndarray:
    nw = rate_n // 2
    words = np.asarray(tile_words, dtype="<u4")
    if words.shape[-1] != nw:
        raise ValueError(f"Expected {nw} uint32 words per tile for rate_n={rate_n}, got {words.shape[-1]}")
    e = ((2 * _J + 2) * rate_n) >> 4
    hi = (e - 1) // 32
    lo = (hi + nw - 1) % nw
    shift = ((hi + 1) * 32 - e).astype(np.uint64)
    mask = np.uint64((1 << window) - 1)
    a = words[..., lo].astype(np.uint64)
    b = words[..., hi].astype(np.uint64)
    v = (a << np.uint64(32)) | b
    return ((v >> shift) & mask).astype(np.uint32)


def _hadamard128(x: np.ndarray, *, axis: int = -1, use_f64: bool = True) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64 if use_f64 else np.float32)
    hmat = _H128_F64 if use_f64 else _H128_F32
    ax = axis % arr.ndim
    dim = arr.shape[ax]
    if dim <= 0 or (dim % HADAMARD_BLOCK) != 0:
        raise ValueError(f"Axis {axis} length {dim} must be a positive multiple of {HADAMARD_BLOCK}")
    moved = np.moveaxis(arr, ax, -1)
    orig_shape = moved.shape
    blocks = moved.reshape(*orig_shape[:-1], dim // HADAMARD_BLOCK, HADAMARD_BLOCK)
    out = blocks @ hmat
    return np.moveaxis(out.reshape(orig_shape), -1, ax)


def dequant_pair1_inner(
    trellis: bytes | bytearray | memoryview | np.ndarray,
    type_id: int,
    n_out: int,
    n_in: int,
) -> np.ndarray:
    """Decode pair-major PAIR1 trellis bytes to inner matrix `[n_out, n_in]` (float32)."""
    info = pair1_type_info(type_id)
    expected = pair1_trellis_bytes(n_out, n_in, info.rate_n)
    if isinstance(trellis, np.ndarray):
        raw = np.ascontiguousarray(trellis).view(np.uint8).ravel()
    else:
        raw = np.frombuffer(trellis, dtype=np.uint8)
    if raw.size != expected:
        raise ValueError(
            f"PAIR1 trellis byte size {raw.size} != expected {expected} for type_id={type_id} shape=({n_out}, {n_in})"
        )
    it = n_in // TILE_SIZE
    ot = n_out // TILE_SIZE
    nw = info.rate_n // 2
    words = raw.view("<u4").reshape(ot // 2, it, 2, nw)
    cw = _extract_tile_codewords(words, info.rate_n, info.window)
    row = pair1_row(info.rate_n)
    prod = (cw * np.uint32(row.mult)).astype(np.uint32)
    rprod = _rotl32(prod, row.rot)
    w0 = _half_sum_scaled_f32(prod & np.uint32(row.mask0))
    w1 = _half_sum_scaled_f32(rprod & np.uint32(row.mask1))
    tiles = np.empty((ot // 2, it, 2, TILE_SIZE, TILE_SIZE), dtype=np.float32)
    tiles[..., _TILE_OUT_LOCAL, _TILE_IN_LOCAL] = w0
    tiles[..., _TILE_OUT_LOCAL, _TILE_IN_LOCAL + 1] = w1
    return tiles.transpose(0, 2, 3, 1, 4).reshape(n_out, n_in).copy()


def dequant_pair1_matrix(
    trellis: bytes | bytearray | memoryview | np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    type_id: int,
    n_out: int,
    n_in: int,
    *,
    use_f64: bool = True,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Reconstruct `W = diag(svh) @ H_128 @ inner @ H_128 @ diag(suh)` of shape `[n_out, n_in]`."""
    validate_pair1_geometry(n_out, n_in)
    dt = np.float64 if use_f64 else np.float32
    suh_a = np.asarray(suh, dtype=dt)
    svh_a = np.asarray(svh, dtype=dt)
    if suh_a.shape != (n_in,):
        raise ValueError(f"Expected suh shape ({n_in},), got {suh_a.shape}")
    if svh_a.shape != (n_out,):
        raise ValueError(f"Expected svh shape ({n_out},), got {svh_a.shape}")
    inner = dequant_pair1_inner(trellis, type_id, n_out, n_in)
    rotated = _hadamard128(_hadamard128(inner, axis=1, use_f64=use_f64), axis=0, use_f64=use_f64)
    w = (svh_a[:, None] * rotated) * suh_a[None, :]
    return w.astype(out_dtype, copy=False)


def dequant_pair1_dense_blob(
    blob: bytes | bytearray | memoryview,
    type_id: int,
    n_out: int,
    n_in: int,
    *,
    use_f64: bool = True,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Dequantize a dense PAIR1 blob `[trellis | suh[n_in] f16 | svh[n_out] f16]` to `[n_out, n_in]`."""
    info = pair1_type_info(type_id)
    expected = pair1_dense_blob_bytes(n_out, n_in, info.rate_n)
    mv = memoryview(blob)
    if len(mv) != expected:
        raise ValueError(f"Dense PAIR1 blob size {len(mv)} != expected {expected}")
    t_bytes = pair1_trellis_bytes(n_out, n_in, info.rate_n)
    suh_end = t_bytes + 2 * n_in
    suh = np.frombuffer(mv[t_bytes:suh_end], dtype="<f2")
    svh = np.frombuffer(mv[suh_end:], dtype="<f2")
    return dequant_pair1_matrix(
        mv[:t_bytes], suh, svh, type_id, n_out, n_in, use_f64=use_f64, out_dtype=out_dtype
    )


def dequant_pair1_expert_blob(
    blob: bytes | bytearray | memoryview,
    gu_type: int,
    d_type: int,
    n_embd: int,
    n_ff: int,
    *,
    up_type: int | None = None,
    projs: tuple[str, ...] = ("gate", "up", "down"),
    use_f64: bool = True,
    out_dtype: np.dtype | type = np.float32,
) -> dict[str, np.ndarray]:
    """Dequantize requested projections (`gate`, `up`, `down`) from a PAIR1 MoE expert blob."""
    u_type = gu_type if up_type is None else up_type
    expected = pair1_expert_blob_bytes(n_embd, n_ff, gu_type, d_type, u_type)
    mv = memoryview(blob)
    if len(mv) != expected:
        raise ValueError(f"Expert PAIR1 blob size {len(mv)} != expected {expected}")
    g_bytes = pair1_trellis_bytes(n_ff, n_embd, pair1_type_info(gu_type).rate_n)
    u_bytes = pair1_trellis_bytes(n_ff, n_embd, pair1_type_info(u_type).rate_n)
    d_bytes = pair1_trellis_bytes(n_embd, n_ff, pair1_type_info(d_type).rate_n)
    p1 = g_bytes
    p2 = p1 + u_bytes
    p3 = p2 + d_bytes

    def _f16(off: int, count: int) -> tuple[np.ndarray, int]:
        end = off + 2 * count
        return np.frombuffer(mv[off:end], dtype="<f2"), end

    suh_g, cur = _f16(p3, n_embd)
    svh_g, cur = _f16(cur, n_ff)
    suh_u, cur = _f16(cur, n_embd)
    svh_u, cur = _f16(cur, n_ff)
    suh_d, cur = _f16(cur, n_ff)
    svh_d, cur = _f16(cur, n_embd)
    if cur != expected:
        raise ValueError(f"Expert scale tail mismatch: {cur} != {expected}")

    out: dict[str, np.ndarray] = {}
    if "gate" in projs:
        out["gate"] = dequant_pair1_matrix(
            mv[0:p1], suh_g, svh_g, gu_type, n_ff, n_embd, use_f64=use_f64, out_dtype=out_dtype
        )
    if "up" in projs:
        out["up"] = dequant_pair1_matrix(
            mv[p1:p2], suh_u, svh_u, u_type, n_ff, n_embd, use_f64=use_f64, out_dtype=out_dtype
        )
    if "down" in projs:
        out["down"] = dequant_pair1_matrix(
            mv[p2:p3], suh_d, svh_d, d_type, n_embd, n_ff, use_f64=use_f64, out_dtype=out_dtype
        )
    return out


def dequant_row_int8(
    codes_raw: bytes | bytearray | memoryview,
    scales_raw: bytes | bytearray | memoryview,
    n_out: int,
    n_in: int,
) -> np.ndarray:
    """Dequantize per-row INT8 `[n_out, n_in]` with FP32 `[n_out]` scales."""
    q = np.frombuffer(codes_raw, dtype=np.int8)
    if q.size != n_out * n_in:
        raise ValueError(f"INT8 codes count {q.size} != {n_out}*{n_in}")
    sc = np.frombuffer(scales_raw, dtype="<f4")
    if sc.size != n_out:
        raise ValueError(f"INT8 scale count {sc.size} != {n_out}")
    return (q.reshape(n_out, n_in).astype(np.float32) * sc[:, None]).astype(np.float32, copy=False)


def dequant_row_fp8_e4m3fn(
    codes_raw: bytes | bytearray | memoryview,
    scales_raw: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Dequantize per-row FP8 E4M3FN `[rows, cols]` with BF16 `[rows]` scales."""
    u8 = np.frombuffer(codes_raw, dtype=np.uint8)
    if u8.size != rows * cols:
        raise ValueError(f"FP8 codes count {u8.size} != {rows}*{cols}")
    sc_u16 = np.frombuffer(scales_raw, dtype="<u2")
    if sc_u16.size != rows:
        raise ValueError(f"FP8 scale count {sc_u16.size} != {rows}")
    sc = (sc_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return (_FP8_E4M3FN_LUT[u8].reshape(rows, cols) * sc[:, None]).astype(np.float32, copy=False)


def _ggml_row_bytes(type_id: int, n_cols: int) -> int:
    tid = int(type_id)
    if tid == 0:    # F32
        return 4 * n_cols
    if tid in (1, 30):  # F16 / BF16
        return 2 * n_cols
    if tid in (12, 13, 14):  # Q4_K / Q5_K / Q6_K (256-value super-blocks)
        if n_cols % 256 != 0:
            raise ValueError(f"GGML K-quant type_id={tid} requires n_cols multiple of 256, got {n_cols}")
        nsb = n_cols // 256
        if tid == 12:
            return nsb * 144
        if tid == 13:
            return nsb * 176
        return nsb * 210
    if tid == 46:   # MXFP8 128-value blocks (4 UE8M0 scales + 128 E4M3 codes)
        if n_cols % 128 != 0:
            raise ValueError(f"MXFP8 type_id=46 requires n_cols multiple of 128, got {n_cols}")
        return (n_cols // 128) * 132
    if n_cols % 32 != 0:
        raise ValueError(f"GGML block type_id={tid} requires n_cols multiple of 32, got {n_cols}")
    nb = n_cols // 32
    if tid == 2:    # Q4_0
        return nb * 18
    if tid == 6:    # Q5_0
        return nb * 22
    if tid == 8:    # Q8_0
        return nb * 34
    if tid == 20:   # IQ4_NL
        return nb * 18
    if tid == 39:   # MXFP4 (1 E8M0 scale + 16 nibble bytes)
        return nb * 17
    if tid == 43:   # F8_ROWS / MXFP8 Engram (1 UE8M0 scale + 32 E4M3 codes)
        return nb * 33
    raise NotImplementedError(f"Unsupported raw GGML type_id={tid} in STQ container")


def _unpack_kquant_scales_mins(sc_bytes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 8 (scale, min) 6-bit pairs from GGML K-quant 12-byte `scales` array `[..., 12]`."""
    s0_3 = sc_bytes[..., :4] & np.uint8(63)
    m0_3 = sc_bytes[..., 4:8] & np.uint8(63)
    s4_7 = (sc_bytes[..., 8:12] & np.uint8(0x0F)) | ((sc_bytes[..., :4] >> np.uint8(6)) << np.uint8(4))
    m4_7 = (sc_bytes[..., 8:12] >> np.uint8(4)) | ((sc_bytes[..., 4:8] >> np.uint8(6)) << np.uint8(4))
    scales = np.concatenate([s0_3, s4_7], axis=-1).astype(np.float32)
    mins = np.concatenate([m0_3, m4_7], axis=-1).astype(np.float32)
    return scales, mins


def dequant_ggml_rows(
    raw: bytes | bytearray | memoryview,
    type_id: int,
    n_rows: int,
    n_cols: int,
) -> np.ndarray:
    """Dequantize `n_rows` contiguous rows of width `n_cols` from a raw GGML / MXFP payload."""
    tid = int(type_id)
    expected = n_rows * _ggml_row_bytes(tid, n_cols)
    mv = memoryview(raw)
    if len(mv) != expected:
        raise ValueError(f"GGML type_id={tid} payload {len(mv)} B != expected {expected} B for ({n_rows}, {n_cols})")
    if tid == 0:  # F32
        return np.frombuffer(mv, dtype="<f4").reshape(n_rows, n_cols).copy()
    if tid == 1:  # F16
        return np.frombuffer(mv, dtype="<f2").reshape(n_rows, n_cols).astype(np.float32)
    if tid == 30:  # BF16
        u16 = np.frombuffer(mv, dtype="<u2")
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(n_rows, n_cols)

    if tid == 46:  # MXFP8 128-value blocks: 4 UE8M0 scales + 128 E4M3FN codes
        nb128 = n_cols // 128
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nb128, 132)
        sc = _UE8M0_LUT[arr[:, :, :4]].reshape(n_rows, nb128, 4, 1)
        vals = _FP8_E4M3FN_SAFE_LUT[arr[:, :, 4:]].reshape(n_rows, nb128, 4, 32)
        return (vals * sc).reshape(n_rows, n_cols)

    if tid == 14:  # Q6_K: 256-value super-blocks (128 ql + 64 qh + 16 int8 scales + 2 f16 d)
        nsb = n_cols // 256
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nsb, 210)
        ql = arr[:, :, :128].reshape(n_rows, nsb, 2, 64)
        qh = arr[:, :, 128:192].reshape(n_rows, nsb, 2, 32)
        sc = arr[:, :, 192:208].view(np.int8).astype(np.float32).reshape(n_rows, nsb, 2, 8)
        d = np.ascontiguousarray(arr[:, :, 208:210]).view("<f2").astype(np.float32).reshape(n_rows, nsb, 1, 1)
        q1 = ((ql[:, :, :, :32] & np.uint8(0x0F)) | (((qh >> np.uint8(0)) & np.uint8(3)) << np.uint8(4))).astype(np.int16) - 32
        q2 = ((ql[:, :, :, 32:] & np.uint8(0x0F)) | (((qh >> np.uint8(2)) & np.uint8(3)) << np.uint8(4))).astype(np.int16) - 32
        q3 = ((ql[:, :, :, :32] >> np.uint8(4)) | (((qh >> np.uint8(4)) & np.uint8(3)) << np.uint8(4))).astype(np.int16) - 32
        q4 = ((ql[:, :, :, 32:] >> np.uint8(4)) | (((qh >> np.uint8(6)) & np.uint8(3)) << np.uint8(4))).astype(np.int16) - 32
        q_all = np.concatenate([q1, q2, q3, q4], axis=-1).reshape(n_rows, nsb, 2, 8, 16).astype(np.float32)
        return (q_all * (d[:, :, :, :, None] * sc[:, :, :, :, None])).reshape(n_rows, n_cols)

    if tid == 12:  # Q4_K: 256-value super-blocks (2 f16 d + 2 f16 dmin + 12 scales + 128 qs)
        nsb = n_cols // 256
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nsb, 144)
        d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").astype(np.float32).reshape(n_rows, nsb, 1, 1)
        dmin = np.ascontiguousarray(arr[:, :, 2:4]).view("<f2").astype(np.float32).reshape(n_rows, nsb, 1, 1)
        sc, mn = _unpack_kquant_scales_mins(arr[:, :, 4:16])
        qs = arr[:, :, 16:144].reshape(n_rows, nsb, 4, 32)
        lo = (qs & np.uint8(0x0F)).astype(np.float32)
        hi = (qs >> np.uint8(4)).astype(np.float32)
        q_all = np.stack([lo, hi], axis=3).reshape(n_rows, nsb, 8, 32)
        return (q_all * (d * sc[:, :, :, None]) - (dmin * mn[:, :, :, None])).reshape(n_rows, n_cols)

    if tid == 13:  # Q5_K: 256-value super-blocks (2 f16 d + 2 f16 dmin + 12 scales + 32 qh + 128 qs)
        nsb = n_cols // 256
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nsb, 176)
        d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").astype(np.float32).reshape(n_rows, nsb, 1, 1)
        dmin = np.ascontiguousarray(arr[:, :, 2:4]).view("<f2").astype(np.float32).reshape(n_rows, nsb, 1, 1)
        sc, mn = _unpack_kquant_scales_mins(arr[:, :, 4:16])
        qh = arr[:, :, 16:48]  # [n_rows, nsb, 32]
        qs = arr[:, :, 48:176].reshape(n_rows, nsb, 4, 32)
        shifts = np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)
        hi_bits = (((qh[:, :, None, :] >> shifts) & np.uint8(1)) << np.uint8(4))  # [n_rows, nsb, 8, 32]
        lo = qs & np.uint8(0x0F)
        hi = qs >> np.uint8(4)
        q_all = (np.stack([lo, hi], axis=3).reshape(n_rows, nsb, 8, 32) | hi_bits).astype(np.float32)
        return (q_all * (d * sc[:, :, :, None]) - (dmin * mn[:, :, :, None])).reshape(n_rows, n_cols)

    nb = n_cols // 32
    if tid == 8:  # Q8_0: 2B f16 d + 32B int8
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nb, 34)
        d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").reshape(n_rows, nb, 1).astype(np.float32)
        qs = arr[:, :, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(n_rows, n_cols)
    if tid == 20:  # IQ4_NL: 2B f16 d + 16B nibbles (lo=0..15, hi=16..31)
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nb, 18)
        d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").reshape(n_rows, nb, 1).astype(np.float32)
        qs = arr[:, :, 2:]
        lo = _KVALUES_IQ4NL[qs & 0x0F]
        hi = _KVALUES_IQ4NL[qs >> 4]
        return (np.concatenate([lo, hi], axis=2) * d).reshape(n_rows, n_cols)
    if tid == 2:  # Q4_0: 2B f16 d + 16B nibbles - 8
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nb, 18)
        d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").reshape(n_rows, nb, 1).astype(np.float32)
        qs = arr[:, :, 2:]
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = (qs >> 4).astype(np.float32) - 8.0
        return (np.concatenate([lo, hi], axis=2) * d).reshape(n_rows, n_cols)
    if tid == 6:  # Q5_0: 2B f16 d + 4B qh + 16B qs
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nb, 22)
        d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").reshape(n_rows, nb, 1).astype(np.float32)
        qh = np.ascontiguousarray(arr[:, :, 2:6]).view("<u4").reshape(n_rows, nb, 1)
        qs = arr[:, :, 6:]
        bit_lo = ((qh >> np.arange(16, dtype=np.uint32)) & np.uint32(1)).astype(np.uint8) << 4
        bit_hi = ((qh >> np.arange(16, 32, dtype=np.uint32)) & np.uint32(1)).astype(np.uint8) << 4
        lo = ((qs & 0x0F) | bit_lo).astype(np.float32) - 16.0
        hi = ((qs >> 4) | bit_hi).astype(np.float32) - 16.0
        return (np.concatenate([lo, hi], axis=2) * d).reshape(n_rows, n_cols)
    if tid == 39:  # MXFP4: 1B E8M0 scale (half) + 16B nibbles (lo=0..15, hi=16..31)
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nb, 17)
        d = _E8M0_HALF_LUT[arr[:, :, 0]][:, :, None]
        qs = arr[:, :, 1:]
        lo = _KVALUES_MXFP4[qs & 0x0F]
        hi = _KVALUES_MXFP4[qs >> 4]
        return (np.concatenate([lo, hi], axis=2) * d).reshape(n_rows, n_cols)
    if tid == 43:  # F8_ROWS / MXFP8 Engram: 1B UE8M0 scale + 32B E4M3FN codes
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(n_rows, nb, 33)
        sc = _UE8M0_LUT[arr[:, :, 0]][:, :, None]
        vals = _FP8_E4M3FN_SAFE_LUT[arr[:, :, 1:]]
        return (vals * sc).reshape(n_rows, n_cols)
    raise NotImplementedError(f"Unsupported raw GGML type_id={tid}")


# ---------------------------------------------------------------------------
# Container reader (v2 single-file & v3 multi-part)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContainerSection:
    name: str
    offset: int
    size: int
    sha256: str
    part: int
    part_path: Path


@dataclass(frozen=True)
class ExpertBlobRef:
    layer: int
    expert: int
    gu_type: int
    d_type: int
    up_type: int
    offset: int
    size: int


@dataclass(frozen=True)
class ExpertLayout:
    version: int
    n_layers: int
    n_experts: int
    experts: dict[tuple[int, int], ExpertBlobRef]
    total_bytes: int


@dataclass(frozen=True)
class DenseIndexEntry:
    name: str
    src_kind: int
    dst_kind: int
    offset: int
    size: int
    dims: tuple[int, ...]


def compute_stq_pack_id(table: list[tuple[str, int, int, int, bytes]]) -> bytes:
    """Compute multi-part pack_id: SHA-256 of `(name, part, offset, bytes, sha256)` entries."""
    h = hashlib.sha256()
    for name, part, off, size, digest in table:
        h.update(name.encode("utf-8") + b"\x00" + struct.pack("<BQQ", part, off, size) + digest)
    return h.digest()


def _as_positive_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def parse_experts_layout_text(text: str, *, n_experts: int | None = None) -> ExpertLayout:
    """Parse `experts.layout` v6/v7/v8 text into verified per-(layer, expert) blob offsets."""
    version = 0
    resolved_ne = _as_positive_int(n_experts) or 0
    layer_rows: dict[int, tuple[int, int, int, int, int]] = {}
    elines: dict[int, dict[int, tuple[int, int, int, int]]] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            m_ver = re.match(r"#\s*experts\s+v(\d+)", line)
            if m_ver:
                version = int(m_ver.group(1))
                if version > 8:
                    raise ValueError(f"Unsupported experts.layout version v{version} (max v8)")
            m_ne = re.search(r"\(n_expert\s+(\d+)\)", line)
            if m_ne:
                resolved_ne = int(m_ne.group(1))
            continue
        parts = line.split()
        if version >= 8 and parts[0] == "e":
            if len(parts) < 7:
                raise ValueError(f"Malformed v8 per-expert line: {raw_line!r}")
            layer, expert = int(parts[1]), int(parts[2])
            gt, dt, ut, blob = int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6])
            if layer < 0 or expert < 0 or blob <= 0:
                raise ValueError(f"Out-of-range v8 expert line: {raw_line!r}")
            lmap = elines.setdefault(layer, {})
            if expert in lmap:
                raise ValueError(f"Duplicate v8 expert {expert} in layer {layer}")
            lmap[expert] = (gt, dt, ut, blob)
            if resolved_ne == 0 or (n_experts is None and expert + 1 > resolved_ne):
                resolved_ne = max(resolved_ne, expert + 1)
            continue
        if len(parts) < (6 if version >= 7 else 5):
            raise ValueError(f"Malformed layer line in experts.layout: {raw_line!r}")
        layer = int(parts[0])
        gt, dt = int(parts[1]), int(parts[2])
        off, blob = int(parts[3]), int(parts[4])
        ut = int(parts[5]) if version >= 7 else gt
        if layer < 0 or off < 0 or blob <= 0:
            raise ValueError(f"Out-of-range layer line in experts.layout: {raw_line!r}")
        if layer in layer_rows:
            raise ValueError(f"Duplicate layer {layer} in experts.layout")
        layer_rows[layer] = (gt, dt, ut, off, blob)

    if not layer_rows:
        raise ValueError("experts.layout contains no layer definitions")
    if resolved_ne <= 0:
        raise ValueError("experts.layout missing n_expert count")
    if set(elines.keys()) - set(layer_rows.keys()):
        raise ValueError("v8 per-expert lines reference unknown layer(s)")

    n_layers = max(layer_rows) + 1
    experts: dict[tuple[int, int], ExpertBlobRef] = {}
    expected_off = 0
    for layer in sorted(layer_rows):
        gt, dt, ut, layer_off, max_blob = layer_rows[layer]
        if layer_off != expected_off:
            raise ValueError(f"experts.layout layer {layer} offset {layer_off} != expected {expected_off}")
        if layer in elines:
            if len(elines[layer]) != resolved_ne:
                raise ValueError(f"experts.layout layer {layer} has {len(elines[layer])} experts != {resolved_ne}")
            running = layer_off
            for ex in range(resolved_ne):
                if ex not in elines[layer]:
                    raise ValueError(f"experts.layout layer {layer} missing expert {ex}")
                e_gt, e_dt, e_ut, e_blob = elines[layer][ex]
                if e_blob > max_blob:
                    raise ValueError(f"experts.layout layer {layer} expert {ex} blob {e_blob} > {max_blob}")
                experts[(layer, ex)] = ExpertBlobRef(layer, ex, e_gt, e_dt, e_ut, running, e_blob)
                running += e_blob
            expected_off = running
        else:
            for ex in range(resolved_ne):
                experts[(layer, ex)] = ExpertBlobRef(layer, ex, gt, dt, ut, layer_off + ex * max_blob, max_blob)
            expected_off = layer_off + resolved_ne * max_blob
    return ExpertLayout(
        version=version, n_layers=n_layers, n_experts=resolved_ne, experts=experts, total_bytes=expected_off
    )


def parse_dense_index_text(text: str) -> dict[str, DenseIndexEntry]:
    """Parse `# dense index v3` text into named tensor entries."""
    out: dict[str, DenseIndexEntry] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split()
        if len(cols) < 11:
            raise ValueError(f"Malformed dense.index line (expected >= 11 columns): {raw_line!r}")
        name = cols[0]
        if name in out:
            raise ValueError(f"Duplicate dense.index entry {name!r}")
        src_kind = int(cols[1])
        dst_kind = int(cols[2])
        src_off = int(cols[3])
        src_bytes = int(cols[4])
        if src_off < 0 or src_bytes < 0:
            raise ValueError(f"Negative offset/size in dense.index for {name!r}: off={src_off} size={src_bytes}")
        d0, d1, d2, d3 = int(cols[7]), int(cols[8]), int(cols[9]), int(cols[10])
        dims = tuple(d for d in (d0, d1, d2, d3) if d > 0)
        out[name] = DenseIndexEntry(
            name=name, src_kind=src_kind, dst_kind=dst_kind, offset=src_off, size=src_bytes, dims=dims
        )
    return out


def _part_path_for(part1: Path, part_idx: int) -> Path:
    if part_idx == 0:
        return part1
    stem = part1.name
    suffix = f"-01{STQ_CONTAINER_EXT}"
    if not stem.endswith(suffix):
        raise ValueError(f"Multi-part STQ pack must start at NAME-01{STQ_CONTAINER_EXT}, got {stem!r}")
    return part1.with_name(stem[: -len(suffix)] + f"-{part_idx + 1:02d}{STQ_CONTAINER_EXT}")


def is_stq_checkpoint(source: Path | str, variant: str | None = None) -> bool:
    """Return True iff `source` points to an STQ container file (or directory containing one)."""
    p = Path(source)
    if p.is_file():
        if p.stat().st_size < len(STQ_CONTAINER_MAGIC):
            return False
        with p.open("rb") as f:
            return f.read(len(STQ_CONTAINER_MAGIC)) == STQ_CONTAINER_MAGIC
    if p.is_dir():
        cands = sorted(fp for fp in p.rglob(f"*{STQ_CONTAINER_EXT}") if fp.is_file() or fp.is_symlink())
        if variant:
            cands = [fp for fp in cands if variant.lower() in str(fp.relative_to(p)).lower()]
        if not cands:
            return False
        part1 = [fp for fp in cands if fp.name.endswith(f"-01{STQ_CONTAINER_EXT}")]
        chosen = part1[0] if part1 else cands[0]
        try:
            _check_safe_rel_path(p, chosen.relative_to(p).as_posix(), f"STQ container {chosen.name!r}")
        except ValueError:
            return False
        if not chosen.is_file() or chosen.stat().st_size < len(STQ_CONTAINER_MAGIC):
            return False
        with chosen.open("rb") as f:
            return f.read(len(STQ_CONTAINER_MAGIC)) == STQ_CONTAINER_MAGIC
    return False


def _resolve_pack_file(source: Path | str, variant: str | None = None) -> Path:
    p = Path(source)
    if p.is_file():
        return p
    if p.is_dir():
        cands = sorted(fp for fp in p.rglob(f"*{STQ_CONTAINER_EXT}") if fp.is_file() or fp.is_symlink())
        if variant:
            cands = [fp for fp in cands if variant.lower() in str(fp.relative_to(p)).lower()]
        if not cands:
            raise FileNotFoundError(f"No STQ container (*{STQ_CONTAINER_EXT}) found in {p}")
        # Prefer part 1 if multi-part files exist in the directory
        part1 = [fp for fp in cands if fp.name.endswith(f"-01{STQ_CONTAINER_EXT}")]
        chosen = part1[0] if part1 else cands[0]
        _check_safe_rel_path(p, chosen.relative_to(p).as_posix(), f"STQ container {chosen.name!r}")
        if not chosen.is_file():
            raise FileNotFoundError(f"STQ container target not found: {chosen}")
        return chosen
    raise FileNotFoundError(f"STQ checkpoint path not found: {p}")


def validate_stq_repo_rel_path(quant_file: str) -> str:
    """Validate that `quant_file` is a safe relative repository path (no traversal/absolute/backslash/NUL)."""
    if not isinstance(quant_file, str) or not quant_file or quant_file != quant_file.strip():
        raise ValueError(f"Invalid STQ quant_file path: {quant_file!r}")
    if "\x00" in quant_file or "\\" in quant_file:
        raise ValueError(f"Unsafe STQ quant_file path (NUL or backslash forbidden): {quant_file!r}")
    if quant_file.startswith("/") or quant_file.endswith("/"):
        raise ValueError(f"Unsafe STQ quant_file path (must be relative, no leading/trailing slash): {quant_file!r}")
    parts = quant_file.split("/")
    if any(p in ("", ".", "..") or ":" in p for p in parts):
        raise ValueError(f"Unsafe STQ quant_file path (traversal or invalid segment): {quant_file!r}")
    return quant_file


def _parse_and_validate_part0_header(
    path: Path,
) -> tuple[int, bytes, list[int], list[tuple[str, int, int, int, bytes]]]:
    """Validate a part-0 STQ container header (full 64 KiB, bounds, part cap, non-overlap, v3 pack_id)."""
    if not path.is_file():
        raise FileNotFoundError(f"STQ container not found: {path}")
    actual_size = path.stat().st_size
    if actual_size < STQ_HEADER_BYTES:
        raise ValueError(f"{path.name}: file smaller than {STQ_HEADER_BYTES}-byte header")

    raw_hdr = STQContainerReader._read_exact(path, 0, STQ_HEADER_BYTES)
    magic, version, n_sections, file_bytes, part, extra_parts, _res, pack_id = struct.unpack_from(
        _FILE_HDR_FMT, raw_hdr, 0
    )
    if magic != STQ_CONTAINER_MAGIC:
        raise ValueError(f"{path.name}: bad magic {magic!r}")
    if version not in (2, 3):
        raise ValueError(f"{path.name}: unsupported container version {version}")
    if part != 0:
        raise ValueError(f"{path.name}: expected part 0, got part {part}")
    if version == 2 and extra_parts != 0:
        raise ValueError(f"{path.name}: v2 pack cannot declare extra_parts={extra_parts}")
    if extra_parts > STQ_MAX_EXTRA_PARTS:
        raise ValueError(
            f"{path.name}: extra_parts={extra_parts} exceeds maximum {STQ_MAX_EXTRA_PARTS}"
        )
    if n_sections > _MAX_SECTIONS:
        raise ValueError(f"{path.name}: n_sections={n_sections} exceeds {_MAX_SECTIONS}")
    if actual_size != file_bytes:
        raise ValueError(f"{path.name}: size {actual_size} != header file_bytes {file_bytes}")

    part_table_off = 64 + n_sections * 128
    if part_table_off + extra_parts * 40 > STQ_HEADER_BYTES:
        raise ValueError(f"{path.name}: part table overflows header")

    part_sizes: list[int] = [file_bytes]
    for i in range(extra_parts):
        p_bytes, p_id = struct.unpack_from(_PART_FMT, raw_hdr, part_table_off + i * 40)
        if p_bytes < STQ_HEADER_BYTES:
            raise ValueError(f"{path.name}: part {i + 2} declared size {p_bytes} < header size {STQ_HEADER_BYTES}")
        if p_id != pack_id:
            raise ValueError(f"{path.name}: part {i + 2} table pack_id mismatch")
        part_sizes.append(p_bytes)

    seen_names: set[str] = set()
    id_table: list[tuple[str, int, int, int, bytes]] = []
    spans_by_part: dict[int, list[tuple[int, int, str]]] = {}
    for idx in range(n_sections):
        raw_name, off, size, digest, sec_part, _pad = struct.unpack_from(_SECTION_FMT, raw_hdr, 64 + idx * 128)
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
        if not name or name in seen_names:
            raise ValueError(f"{path.name}: invalid or duplicate section {name!r}")
        if sec_part >= len(part_sizes):
            raise ValueError(f"{path.name}: section {name!r} references missing part {sec_part}")
        if off < STQ_HEADER_BYTES or off + size > part_sizes[sec_part]:
            raise ValueError(
                f"{path.name}: section {name!r} [{off}, {off + size}) exceeds part size {part_sizes[sec_part]}"
            )
        seen_names.add(name)
        id_table.append((name, sec_part, off, size, digest))
        if size > 0:
            spans_by_part.setdefault(sec_part, []).append((off, off + size, name))

    for sec_part, spans in spans_by_part.items():
        spans.sort()
        for (s0, e0, n0), (s1, _e1, n1) in zip(spans, spans[1:]):
            if e0 > s1:
                raise ValueError(
                    f"{path.name}: overlapping sections in part {sec_part}: "
                    f"{n0!r} [{s0}, {e0}) and {n1!r} starts at {s1}"
                )

    if version == 3 and compute_stq_pack_id(id_table) != pack_id:
        raise ValueError(f"{path.name}: v3 pack_id checksum mismatch")

    return version, pack_id, part_sizes, id_table


def preflight_stq_part0_header(path: Path | str) -> tuple[int, int]:
    """Validate part-0 STQ container header before downloading sibling parts; returns `(version, extra_parts)`."""
    version, _pack_id, part_sizes, _id_table = _parse_and_validate_part0_header(Path(path))
    return version, len(part_sizes) - 1


class STQContainerReader:
    """Lazy read-only v2/v3 STQ container reader with fail-closed bounds checks."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        version, pack_id, expected_part_sizes, id_table = _parse_and_validate_part0_header(self.path)
        extra_parts = len(expected_part_sizes) - 1

        self.version = version
        self.pack_id = pack_id
        self.part_paths: list[Path] = [self.path]
        self.part_sizes: list[int] = [expected_part_sizes[0]]

        for i in range(extra_parts):
            p_bytes = expected_part_sizes[i + 1]
            pp = _part_path_for(self.path, i + 1)
            if pp.is_symlink():
                _check_safe_rel_path(self.path.parent, pp.name, f"Multi-part STQ container {pp.name!r}")
            if not pp.is_file():
                raise FileNotFoundError(f"Missing container part {i + 2}: {pp.name}")
            if pp.stat().st_size != p_bytes:
                raise ValueError(f"{pp.name}: size {pp.stat().st_size} != expected {p_bytes}")
            phdr = self._read_exact(pp, 0, STQ_HEADER_BYTES)
            pm, pv, _pn, pfb, ppart, pextra, _pr, ppack = struct.unpack_from(_FILE_HDR_FMT, phdr, 0)
            if pm != STQ_CONTAINER_MAGIC or pv != version or pfb != p_bytes or ppart != i + 1 or pextra != extra_parts:
                raise ValueError(f"{pp.name}: part header mismatch")
            if ppack != pack_id:
                raise ValueError(f"{pp.name}: pack_id mismatch")
            self.part_paths.append(pp)
            self.part_sizes.append(p_bytes)

        self.sections: dict[str, ContainerSection] = {}
        self.section_order: list[str] = []
        for name, sec_part, off, size, digest in id_table:
            self.sections[name] = ContainerSection(
                name=name,
                offset=off,
                size=size,
                sha256=digest.hex(),
                part=sec_part,
                part_path=self.part_paths[sec_part],
            )
            self.section_order.append(name)

        self._fhs: dict[int, Any] = {}
        try:
            self.meta: dict[str, Any] = (
                json.loads(self.read_section("meta", verify_sha256=True).decode("utf-8"))
                if "meta" in self.sections
                else {}
            )
            self.dense_index: dict[str, DenseIndexEntry] = (
                parse_dense_index_text(self.read_section("dense.index", verify_sha256=True).decode("utf-8"))
                if "dense.index" in self.sections
                else {}
            )
            self.expert_layout: ExpertLayout | None = None
            if "experts.layout" in self.sections:
                gguf_kv = self.meta.get("gguf_kv") or {}
                arch = str(gguf_kv.get("general.architecture") or "")
                ne = _as_positive_int(gguf_kv.get(f"{arch}.expert_count")) if arch else None
                if ne is None:
                    ne = _as_positive_int((self.meta.get("stq") or {}).get("n_expert"))
                self.expert_layout = parse_experts_layout_text(
                    self.read_section("experts.layout", verify_sha256=True).decode("utf-8"), n_experts=ne
                )
                if "experts" in self.sections and self.expert_layout.total_bytes > self.sections["experts"].size:
                    raise ValueError(
                        f"{self.path.name}: experts.layout total_bytes {self.expert_layout.total_bytes} "
                        f"exceeds experts section size {self.sections['experts'].size}"
                    )
        except Exception:
            self.close()
            raise

    @property
    def pack_bytes(self) -> int:
        return sum(self.part_sizes)

    @staticmethod
    def _read_exact(path: Path, offset: int, size: int) -> bytes:
        with path.open("rb") as fp:
            fp.seek(offset)
            data = fp.read(size)
        if len(data) != size:
            raise EOFError(f"{path.name}: short read at {offset} ({len(data)} != {size})")
        return data

    def _fh_for(self, part: int) -> Any:
        fh = self._fhs.get(part)
        if fh is None or fh.closed:
            fh = self.part_paths[part].open("rb")
            self._fhs[part] = fh
        return fh

    def read_slice(self, section_name: str, rel_offset: int, size: int) -> bytes:
        sec = self.sections[section_name]
        if rel_offset < 0 or size < 0 or rel_offset + size > sec.size:
            raise ValueError(
                f"Section {section_name!r} slice [{rel_offset}, {rel_offset + size}) out of bounds ({sec.size})"
            )
        if size == 0:
            return b""
        fh = self._fh_for(sec.part)
        abs_off = sec.offset + rel_offset
        if hasattr(os, "pread"):
            fd = fh.fileno()
            buf = bytearray(size)
            mv = memoryview(buf)
            done = 0
            while done < size:
                chunk = os.pread(fd, size - done, abs_off + done)
                if not chunk:
                    raise EOFError(f"Short pread in section {section_name!r}: {done} != {size}")
                mv[done : done + len(chunk)] = chunk
                done += len(chunk)
            return bytes(buf)
        fh.seek(abs_off)
        data = fh.read(size)
        if len(data) != size:
            raise EOFError(f"Short read in section {section_name!r}: {len(data)} != {size}")
        return data

    def read_section(self, section_name: str, *, verify_sha256: bool = False) -> bytes:
        sec = self.sections[section_name]
        data = self.read_slice(section_name, 0, sec.size)
        if verify_sha256 or section_name in _METADATA_SECTIONS:
            actual = hashlib.sha256(data).hexdigest()
            if actual != sec.sha256:
                raise ValueError(
                    f"{self.path.name}: section {section_name!r} SHA-256 mismatch "
                    f"(expected {sec.sha256[:16]}..., got {actual[:16]}...)"
                )
        return data

    def close(self) -> None:
        for fh in self._fhs.values():
            try:
                fh.close()
            except Exception:
                pass
        self._fhs.clear()

    def __enter__(self) -> "STQContainerReader":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# GDN V-head inverse permutation & Qwen4 architecture mapping helpers
# ---------------------------------------------------------------------------


def _unpermute_gdn_v_heads(
    arr: np.ndarray,
    *,
    axis: int,
    n_k: int,
    v_per_k: int,
    head_dim: int = 1,
) -> np.ndarray:
    """Undo container GDN V-head grouping `[v_per_k, n_k, head_dim]` -> HF `[n_k, v_per_k, head_dim]`."""
    ax = axis % arr.ndim
    expected = v_per_k * n_k * head_dim
    if arr.shape[ax] != expected:
        raise ValueError(f"GDN axis {ax} size {arr.shape[ax]} != {v_per_k}*{n_k}*{head_dim}")
    pre = arr.shape[:ax]
    post = arr.shape[ax + 1 :]
    reshaped = arr.reshape(*pre, v_per_k, n_k, head_dim, *post)
    perm = list(range(reshaped.ndim))
    perm[len(pre)], perm[len(pre) + 1] = perm[len(pre) + 1], perm[len(pre)]
    return np.ascontiguousarray(reshaped.transpose(perm).reshape(*pre, expected, *post))


def _qwen4_ple_shard_count(total_rows: int) -> int:
    """Return canonical HF Qwen4 PLE shard count (`128` when divisible, else `1`)."""
    return 128 if total_rows > 0 and (total_rows % 128) == 0 else 1


# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash (`deepseek41`) GGUF -> HF tensor name mapping
# ---------------------------------------------------------------------------

_DEEPSEEK41_GLOBAL_MAP: dict[str, str] = {
    "token_embd.weight": "embed.weight",
    "output.weight": "head.weight",
    "output_norm.weight": "norm.weight",
}

_DEEPSEEK41_LAYER_MAP: dict[str, str] = {
    "attn_sinks.weight": "attn.attn_sink",
    "attn_q_a.weight": "attn.wq_a.weight",
    "attn_q_b.weight": "attn.wq_b.weight",
    "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_kv.weight": "attn.wkv.weight",
    "attn_kv_a_norm.weight": "attn.kv_norm.weight",
    "attn_output_a.weight": "attn.wo_a.weight",
    "attn_output_b.weight": "attn.wo_b.weight",
    "attn_compressor_kv.weight": "attn.compressor.wkv.weight",
    "attn_compressor_gate.weight": "attn.compressor.wgate.weight",
    "attn_compressor_norm.weight": "attn.compressor.norm.weight",
    "indexer.attn_q_b.weight": "attn.indexer.wq_b.weight",
    "indexer.attn_k.weight": "attn.indexer.wk.weight",
    "indexer.k_norm.weight": "attn.indexer.k_norm.weight",
    "indexer.proj.weight": "attn.indexer.weights_proj.weight",
    "attn_norm.weight": "attn_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn_gate_inp.weight": "ffn.gate.weight",
    "exp_probs_b.bias": "ffn.gate.bias",
    "exp_probs_b_vl.bias": "ffn.gate.bias_vl",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight",
    "ffn_down_shexp.weight": "ffn.shared_experts.w2.weight",
    "engram_kv.weight": "engram.wkv.weight",
    "hc_attn_fn.weight": "hc_attn_fn",
    "hc_attn_base.weight": "hc_attn_base",
    "hc_attn_scale.weight": "hc_attn_scale",
    "hc_ffn_fn.weight": "hc_ffn_fn",
    "hc_ffn_base.weight": "hc_ffn_base",
    "hc_ffn_scale.weight": "hc_ffn_scale",
}


# ---------------------------------------------------------------------------
# QuantMark QuantAdapter implementation
# ---------------------------------------------------------------------------


class STQAdapter(QuantAdapter):
    """Layer-streamed STQ (PAIR1 v8) `QuantAdapter` for QuantMark `dequant_ref_only` scoring."""

    format_name: str = "stq"
    eval_backend: str = EVAL_BACKEND_DEQUANT_REF

    def __init__(
        self,
        source: Path | str,
        *,
        variant: str | None = None,
        kv_cache_dtype: str = "bf16",
        engram_dtype: str = "bf16",
        visibility: str = "public",
        fuse_moe_experts: bool | None = None,
        exact_f64_hadamard: bool = True,
    ):
        self.pack_path = _resolve_pack_file(source, variant=variant)
        self.reader = STQContainerReader(self.pack_path)
        self._exact_f64 = bool(exact_f64_hadamard)

        gguf_kv = self.reader.meta.get("gguf_kv") or {}
        self.architecture: str = str(gguf_kv.get("general.architecture") or self.reader.meta.get("arch") or "")
        if fuse_moe_experts is None:
            self._fuse_moe_experts = self.architecture != "deepseek41"
        else:
            self._fuse_moe_experts = bool(fuse_moe_experts)
        self._logical: dict[str, dict[str, Any]] = {}
        self._engram_tables: dict[int, dict[str, Any]] = {}

        if self.architecture == "qwen4exp":
            self._build_qwen4_index()
        elif self.architecture == "deepseek41":
            self._build_deepseek41_index()
        else:
            self._build_generic_pair1_index()

        super().__init__(
            AdapterSpec(
                source=self.pack_path.name,
                format_name=self.format_name,
                eval_backend=self.eval_backend,
                variant=variant,
                kv_cache_dtype=kv_cache_dtype,
                engram_dtype=engram_dtype,
                visibility=visibility,
                extra={
                    "architecture": self.architecture or "unknown",
                    "container_version": self.reader.version,
                    "n_parts": len(self.reader.part_paths),
                    "n_logical_tensors": len(self._logical),
                    "fuse_moe_experts": self._fuse_moe_experts,
                },
            )
        )
        self._report = self._compute_autopsy()

    # -- Section allowlist & resolution helpers -----------------------------

    _COMPANION_ALLOWED_SECTIONS: dict[str, frozenset[str]] = {
        "head_i8": frozenset({"head_i8"}),
        "dense_i8": frozenset({"dense_i8"}),
        "dense_stq": frozenset({"dense_stq", "stq"}),
        "stq": frozenset({"dense_stq", "stq"}),
        "hc_fp8": frozenset({"hc_fp8"}),
    }

    def _validated_companion_section(
        self,
        block_name: str,
        block: Any,
        *,
        require_present: bool = True,
    ) -> str:
        """Resolve and strictly validate the container section for a companion weight block."""
        if not isinstance(block, dict):
            raise ValueError(f"Companion block {block_name!r}: metadata entry must be an object")
        allowed = self._COMPANION_ALLOWED_SECTIONS[block_name]
        raw = block.get("section")
        if raw is None or raw == "":
            sec = block_name
        elif isinstance(raw, str):
            sec = raw
        else:
            raise ValueError(f"Companion block {block_name!r}: invalid section {raw!r}")
        if sec not in allowed:
            raise ValueError(
                f"Companion block {block_name!r}: disallowed section {sec!r} "
                f"(expected one of {sorted(allowed)})"
            )
        if require_present and sec not in self.reader.sections:
            raise ValueError(
                f"Companion block {block_name!r}: references missing container section {sec!r}"
            )
        return sec

    def _validated_ggml_tensor_section(self, tname: str, td: Any) -> str:
        """Resolve and strictly validate the container section for a `meta['tensors']` entry."""
        if not isinstance(td, dict):
            raise ValueError(f"GGML tensor {tname!r}: metadata entry must be an object")
        raw_sec = td.get("section")
        if tname == "per_layer_token_embd.weight":
            engram_meta = self.reader.meta.get("engram")
            engram_sec = engram_meta.get("section") if isinstance(engram_meta, dict) else None
            if engram_sec is not None and engram_sec != "":
                if not isinstance(engram_sec, str) or engram_sec not in ("gguf", "engram"):
                    raise ValueError(
                        f"GGML tensor {tname!r}: disallowed meta['engram']['section'] {engram_sec!r} "
                        f"(expected 'gguf' or 'engram')"
                    )
            if raw_sec is None or raw_sec == "":
                if engram_sec:
                    raw_sec = engram_sec
                elif self.architecture == "deepseek41" and "engram" in self.reader.sections:
                    raw_sec = "engram"
                else:
                    raw_sec = "gguf"
            if not isinstance(raw_sec, str):
                raise ValueError(f"GGML tensor {tname!r}: invalid section {raw_sec!r}")
            if raw_sec not in ("gguf", "engram"):
                raise ValueError(
                    f"GGML tensor {tname!r}: disallowed section {raw_sec!r} "
                    f"(expected 'gguf' or 'engram')"
                )
            sec = raw_sec
        else:
            if raw_sec is None or raw_sec == "":
                sec = "gguf"
            elif isinstance(raw_sec, str):
                sec = raw_sec
            else:
                raise ValueError(f"GGML tensor {tname!r}: invalid section {raw_sec!r}")
            if sec != "gguf":
                raise ValueError(
                    f"GGML tensor {tname!r}: disallowed section {sec!r} "
                    f"(non-PLE/Engram tensors must live in 'gguf')"
                )
        if sec not in self.reader.sections:
            raise ValueError(
                f"GGML tensor {tname!r}: references missing container section {sec!r}"
            )
        return sec

    # -- Container projection resolver (dense_stq -> dense_i8 -> dense) -----

    def _resolve_proj_entry(self, bname: str) -> dict[str, Any]:
        dstq_block = self.reader.meta.get("dense_stq") or {}
        dstq = dstq_block.get("tensors") or {}
        if bname in dstq:
            e = dstq[bname]
            return {
                "kind": "dense_stq",
                "section": self._validated_companion_section("dense_stq", dstq_block),
                "offset": int(e["offset"]),
                "in": int(e["in"]),
                "out": int(e["out"]),
                "type_id": int(e["type_id"]),
            }
        di8_block = self.reader.meta.get("dense_i8") or {}
        di8 = di8_block.get("tensors") or {}
        if bname in di8:
            e = di8[bname]
            return {
                "kind": "dense_i8",
                "section": self._validated_companion_section("dense_i8", di8_block),
                "offset": int(e["offset"]),
                "scales_offset": int(e["scales_offset"]),
                "in": int(e["in"]),
                "out": int(e["out"]),
            }
        if bname in self.reader.dense_index and self.reader.dense_index[bname].size > 0:
            de = self.reader.dense_index[bname]
            # dense.index stores dims as (in, out) in GGML order; PyTorch weight is (out, in).
            if len(de.dims) == 2:
                shape = (de.dims[1], de.dims[0])
            else:
                shape = de.dims
            return {"kind": "dense_raw", "entry": de, "shape": shape}
        raise KeyError(f"Projection {bname!r} not found in dense_stq, dense_i8, or dense sections")

    def _resolve_dense_raw(
        self,
        bname: str,
        *,
        shape: tuple[int, ...],
        sub_one: bool = False,
        gdn_unperm: dict[str, Any] | None = None,
        neg_exp_to_log: bool = False,
    ) -> dict[str, Any]:
        if bname not in self.reader.dense_index:
            raise KeyError(f"Dense tensor {bname!r} not found in dense.index")
        de = self.reader.dense_index[bname]
        if de.size <= 0:
            raise ValueError(f"Dense tensor {bname!r} has zero bytes in dense.index")
        return {
            "kind": "dense_raw",
            "entry": de,
            "shape": shape,
            "sub_one": sub_one,
            "gdn_unperm": gdn_unperm,
            "neg_exp_to_log": neg_exp_to_log,
        }

    def _resolve_hc_fp8(self, bname: str) -> dict[str, Any]:
        hc_meta = self.reader.meta.get("hc_fp8") or {}
        tensors = hc_meta.get("tensors") or {}
        if bname in tensors:
            e = tensors[bname]
            return {
                "kind": "hc_fp8",
                "section": self._validated_companion_section("hc_fp8", hc_meta),
                "codes": int(e["codes"]),
                "scales": int(e["scales"]),
                "rows": int(e["rows"]),
                "cols": int(e["cols"]),
            }
        # Fallback if a pack kept HC matrices in dense_i8 or dense
        return self._resolve_proj_entry(bname)

    # -- Qwen4 (qwen4exp) logical index builder -----------------------------

    def _build_qwen4_index(self) -> None:
        kv = self.reader.meta.get("gguf_kv") or {}
        n_layers = int(kv["qwen4exp.block_count"])
        n_embd = int(kv["qwen4exp.embedding_length"])
        n_ff = int(kv["qwen4exp.expert_feed_forward_length"])
        n_experts = int(kv["qwen4exp.expert_count"])
        hc_cnt = int(kv.get("qwen4exp.hyper_connection.count", 4))
        hc_dim = hc_cnt * n_embd
        rec_flags = list(kv["qwen4exp.attention.recurrent_layers"])
        if len(rec_flags) != n_layers:
            raise ValueError(f"recurrent_layers length {len(rec_flags)} != block_count {n_layers}")

        n_k_gdn = int(kv["qwen4exp.ssm.group_count"])
        n_v_gdn = int(kv["qwen4exp.ssm.time_step_rank"])
        d_v_gdn = int(kv["qwen4exp.ssm.state_size"])
        v_per_k = n_v_gdn // n_k_gdn
        qkv_qk_dim = 2 * n_k_gdn * d_v_gdn
        conv_k = int(kv.get("qwen4exp.ssm.conv_kernel", 4))
        qkv_dim = qkv_qk_dim + n_v_gdn * d_v_gdn

        attn_k_dim = int(kv["qwen4exp.attention.key_length"])
        idx_k_dim = int(kv["qwen4exp.attention.indexer.key_length"])
        ple_layers = [int(x) for x in (kv.get("qwen4exp.ple.layers") or [])]
        ple_conv_k = int(kv.get("qwen4exp.ple.conv_kernel", 4))

        self._n_embd = n_embd
        self._n_ff = n_ff
        self._n_experts = n_experts
        self._n_layers = n_layers

        pfx = "model.language_model"

        # 1. Token embedding (gguf section)
        gguf_tensors = self.reader.meta.get("tensors") or {}
        if "token_embd.weight" not in gguf_tensors:
            raise KeyError("Missing token_embd.weight in meta['tensors']")
        te = gguf_tensors["token_embd.weight"]
        te_sec = self._validated_ggml_tensor_section("token_embd.weight", te)
        te_cols, te_rows = int(te["shape"][0]), int(te["shape"][1])
        self._logical[f"{pfx}.embed_tokens.weight"] = {
            "kind": "ggml_slice",
            "section": te_sec,
            "offset": int(te["offset"]),
            "type_id": int(te["type_id"]),
            "row_start": 0,
            "row_count": te_rows,
            "n_cols": te_cols,
        }

        # 2. LM head (head_i8 or fallback)
        if "head_i8" in self.reader.meta and self.reader.meta["head_i8"] is not None:
            h8 = self.reader.meta["head_i8"]
            h8_sec = self._validated_companion_section("head_i8", h8)
            self._logical["lm_head.weight"] = {
                "kind": "dense_i8",
                "section": h8_sec,
                "offset": 0,
                "scales_offset": int(h8["scales_offset"]),
                "in": int(h8["in"]),
                "out": int(h8["out"]),
            }
        elif "output.weight" in gguf_tensors:
            ow = gguf_tensors["output.weight"]
            ow_sec = self._validated_ggml_tensor_section("output.weight", ow)
            self._logical["lm_head.weight"] = {
                "kind": "ggml_slice",
                "section": ow_sec,
                "offset": int(ow["offset"]),
                "type_id": int(ow["type_id"]),
                "row_start": 0,
                "row_count": int(ow["shape"][1]),
                "n_cols": int(ow["shape"][0]),
            }
        else:
            self._logical["lm_head.weight"] = self._resolve_proj_entry("output.weight")

        # 3. Output hyper-connection mixer
        self._logical[f"{pfx}.hyper_connection_mixer.hc_norm.weight"] = self._resolve_dense_raw(
            "output_hc_norm.weight", shape=(hc_dim,), sub_one=True
        )
        self._logical[f"{pfx}.hyper_connection_mixer.input_mix_weight_down.weight"] = self._resolve_hc_fp8(
            "output_hc_down.weight"
        )
        self._logical[f"{pfx}.hyper_connection_mixer.input_mix_weight_up.weight"] = self._resolve_hc_fp8(
            "output_hc_up.weight"
        )

        # 4. Decoder layers
        for i in range(n_layers):
            lp = f"{pfx}.layers.{i}"
            bp = f"blk.{i}"

            # Attention & MLP hyper-connections
            for hc_hf, hc_b in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
                self._logical[f"{lp}.{hc_hf}.hc_norm.weight"] = self._resolve_dense_raw(
                    f"{bp}.{hc_b}_norm.weight", shape=(hc_dim,), sub_one=True
                )
                self._logical[f"{lp}.{hc_hf}.block_inject_weight.weight"] = self._resolve_dense_raw(
                    f"{bp}.{hc_b}_inject.weight", shape=(hc_cnt, hc_dim)
                )
                self._logical[f"{lp}.{hc_hf}.input_mix_weight_down.weight"] = self._resolve_hc_fp8(
                    f"{bp}.{hc_b}_down.weight"
                )
                self._logical[f"{lp}.{hc_hf}.input_mix_weight_up.weight"] = self._resolve_hc_fp8(
                    f"{bp}.{hc_b}_up.weight"
                )

            # Attention block: GDN recurrent vs full self-attention
            if bool(rec_flags[i]):
                self._logical[f"{lp}.linear_attn.A_log"] = self._resolve_dense_raw(
                    f"{bp}.ssm_a",
                    shape=(n_v_gdn,),
                    neg_exp_to_log=True,
                    gdn_unperm={"axis": 0, "n_k": n_k_gdn, "v_per_k": v_per_k, "head_dim": 1},
                )
                self._logical[f"{lp}.linear_attn.dt_bias"] = self._resolve_dense_raw(
                    f"{bp}.ssm_dt.bias",
                    shape=(n_v_gdn,),
                    gdn_unperm={"axis": 0, "n_k": n_k_gdn, "v_per_k": v_per_k, "head_dim": 1},
                )
                self._logical[f"{lp}.linear_attn.norm.weight"] = self._resolve_dense_raw(
                    f"{bp}.ssm_norm.weight", shape=(d_v_gdn,), sub_one=False
                )
                self._logical[f"{lp}.linear_attn.conv1d.weight"] = self._resolve_dense_raw(
                    f"{bp}.ssm_conv1d.weight",
                    shape=(qkv_dim, 1, conv_k),
                    gdn_unperm={
                        "axis": 0,
                        "slice_start": qkv_qk_dim,
                        "n_k": n_k_gdn,
                        "v_per_k": v_per_k,
                        "head_dim": d_v_gdn,
                    },
                )
                self._logical[f"{lp}.linear_attn.in_proj_a.weight"] = self._resolve_dense_raw(
                    f"{bp}.ssm_alpha.weight",
                    shape=(n_v_gdn, n_embd),
                    gdn_unperm={"axis": 0, "n_k": n_k_gdn, "v_per_k": v_per_k, "head_dim": 1},
                )
                self._logical[f"{lp}.linear_attn.in_proj_b.weight"] = self._resolve_dense_raw(
                    f"{bp}.ssm_beta.weight",
                    shape=(n_v_gdn, n_embd),
                    gdn_unperm={"axis": 0, "n_k": n_k_gdn, "v_per_k": v_per_k, "head_dim": 1},
                )

                e_qkv = self._resolve_proj_entry(f"{bp}.attn_qkv.weight")
                e_qkv["gdn_unperm"] = {
                    "axis": 0,
                    "slice_start": qkv_qk_dim,
                    "n_k": n_k_gdn,
                    "v_per_k": v_per_k,
                    "head_dim": d_v_gdn,
                }
                self._logical[f"{lp}.linear_attn.in_proj_qkv.weight"] = e_qkv

                e_z = self._resolve_proj_entry(f"{bp}.attn_gate.weight")
                e_z["gdn_unperm"] = {"axis": 0, "n_k": n_k_gdn, "v_per_k": v_per_k, "head_dim": d_v_gdn}
                self._logical[f"{lp}.linear_attn.in_proj_z.weight"] = e_z

                e_out = self._resolve_proj_entry(f"{bp}.ssm_out.weight")
                e_out["gdn_unperm"] = {"axis": 1, "n_k": n_k_gdn, "v_per_k": v_per_k, "head_dim": d_v_gdn}
                self._logical[f"{lp}.linear_attn.out_proj.weight"] = e_out
            else:
                self._logical[f"{lp}.self_attn.q_proj.weight"] = self._resolve_proj_entry(f"{bp}.attn_q.weight")
                self._logical[f"{lp}.self_attn.k_proj.weight"] = self._resolve_proj_entry(f"{bp}.attn_k.weight")
                self._logical[f"{lp}.self_attn.v_proj.weight"] = self._resolve_proj_entry(f"{bp}.attn_v.weight")
                self._logical[f"{lp}.self_attn.o_proj.weight"] = self._resolve_proj_entry(f"{bp}.attn_output.weight")
                self._logical[f"{lp}.self_attn.q_norm.weight"] = self._resolve_dense_raw(
                    f"{bp}.attn_q_norm.weight", shape=(attn_k_dim,), sub_one=True
                )
                self._logical[f"{lp}.self_attn.k_norm.weight"] = self._resolve_dense_raw(
                    f"{bp}.attn_k_norm.weight", shape=(attn_k_dim,), sub_one=True
                )
                self._logical[f"{lp}.self_attn.indexer.q_layernorm.weight"] = self._resolve_dense_raw(
                    f"{bp}.indexer.q_norm.weight", shape=(idx_k_dim,), sub_one=True
                )
                self._logical[f"{lp}.self_attn.indexer.k_layernorm.weight"] = self._resolve_dense_raw(
                    f"{bp}.indexer.k_norm.weight", shape=(idx_k_dim,), sub_one=True
                )
                self._logical[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = {
                    "kind": "concat_axis0",
                    "parts": [
                        self._resolve_proj_entry(f"{bp}.indexer.q_proj.weight"),
                        self._resolve_proj_entry(f"{bp}.indexer.k_proj.weight"),
                    ],
                }

            # MoE router + shared expert
            self._logical[f"{lp}.mlp.gate.weight"] = self._resolve_dense_raw(
                f"{bp}.ffn_gate_inp.weight", shape=(n_experts, n_embd)
            )
            self._logical[f"{lp}.mlp.shared_expert_gate.weight"] = self._resolve_dense_raw(
                f"{bp}.ffn_gate_inp_shexp.weight", shape=(1, n_embd)
            )
            self._logical[f"{lp}.mlp.shared_expert.gate_proj.weight"] = self._resolve_proj_entry(
                f"{bp}.ffn_gate_shexp.weight"
            )
            self._logical[f"{lp}.mlp.shared_expert.up_proj.weight"] = self._resolve_proj_entry(
                f"{bp}.ffn_up_shexp.weight"
            )
            self._logical[f"{lp}.mlp.shared_expert.down_proj.weight"] = self._resolve_proj_entry(
                f"{bp}.ffn_down_shexp.weight"
            )

            # MoE routed experts (PAIR1 v8)
            if self.reader.expert_layout is None:
                raise KeyError("Missing experts.layout section for qwen4exp MoE experts")
            for ex in range(n_experts):
                if (i, ex) not in self.reader.expert_layout.experts:
                    raise KeyError(f"Missing MoE expert ({i}, {ex}) in experts.layout")
            if self._fuse_moe_experts:
                self._logical[f"{lp}.mlp.experts.gate_up_proj"] = {
                    "kind": "moe_fused_gate_up",
                    "layer": i,
                }
                self._logical[f"{lp}.mlp.experts.down_proj"] = {
                    "kind": "moe_fused_down",
                    "layer": i,
                }
            else:
                for ex in range(n_experts):
                    self._logical[f"{lp}.mlp.experts.{ex}.gate_proj.weight"] = {
                        "kind": "moe_single",
                        "layer": i,
                        "expert": ex,
                        "proj": "gate",
                    }
                    self._logical[f"{lp}.mlp.experts.{ex}.up_proj.weight"] = {
                        "kind": "moe_single",
                        "layer": i,
                        "expert": ex,
                        "proj": "up",
                    }
                    self._logical[f"{lp}.mlp.experts.{ex}.down_proj.weight"] = {
                        "kind": "moe_single",
                        "layer": i,
                        "expert": ex,
                        "proj": "down",
                    }

            # Per-Layer Embeddings (PLE) layer
            if i in ple_layers:
                self._logical[f"{lp}.ple.conv1d.weight"] = self._resolve_dense_raw(
                    f"{bp}.ple_conv1d.weight", shape=(hc_dim, 1, ple_conv_k)
                )
                self._logical[f"{lp}.ple.key_proj.weight"] = self._resolve_dense_raw(
                    f"{bp}.ple_key.weight", shape=(hc_dim, n_embd)
                )
                self._logical[f"{lp}.ple.value_proj.weight"] = self._resolve_dense_raw(
                    f"{bp}.ple_value.weight", shape=(n_embd, n_embd)
                )
                self._logical[f"{lp}.ple.norm_conv.weight"] = self._resolve_dense_raw(
                    f"{bp}.ple_norm_conv.weight", shape=(hc_dim,), sub_one=True
                )
                self._logical[f"{lp}.ple.norm_key.weight"] = self._resolve_dense_raw(
                    f"{bp}.ple_norm_key.weight", shape=(hc_dim,), sub_one=True
                )
                self._logical[f"{lp}.ple.norm_query.weight"] = self._resolve_dense_raw(
                    f"{bp}.ple_norm_query.weight", shape=(hc_dim,), sub_one=True
                )
                self._logical[f"{lp}.ple.ple_embedding.layer_multipliers"] = {
                    "kind": "i64_const",
                    "values": [int(x) for x in kv["qwen4exp.ple.layer_multipliers"]],
                }
                self._logical[f"{lp}.ple.ple_embedding.ngram_heads_offsets"] = {
                    "kind": "i64_const",
                    "values": [int(x) for x in kv["qwen4exp.ple.head_offsets"]],
                }
                self._logical[f"{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"] = {
                    "kind": "i64_const",
                    "values": [int(x) for x in kv["qwen4exp.ple.head_vocab_sizes"]],
                }
                if "per_layer_token_embd.weight" not in gguf_tensors:
                    raise KeyError("Missing per_layer_token_embd.weight in meta['tensors']")
                ple_t = gguf_tensors["per_layer_token_embd.weight"]
                ple_sec = self._validated_ggml_tensor_section("per_layer_token_embd.weight", ple_t)
                ple_cols, ple_rows = int(ple_t["shape"][0]), int(ple_t["shape"][1])
                n_shards = _qwen4_ple_shard_count(ple_rows)
                if n_shards > 1:
                    rows_per_shard = ple_rows // n_shards
                    for s_idx in range(n_shards):
                        self._logical[f"{lp}.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"] = {
                            "kind": "ggml_slice",
                            "section": ple_sec,
                            "offset": int(ple_t["offset"]),
                            "type_id": int(ple_t["type_id"]),
                            "row_start": s_idx * rows_per_shard,
                            "row_count": rows_per_shard,
                            "n_cols": ple_cols,
                        }
                else:
                    self._logical[f"{lp}.ple.ple_embedding.ngram_embedding.weight"] = {
                        "kind": "ggml_slice",
                        "section": ple_sec,
                        "offset": int(ple_t["offset"]),
                        "type_id": int(ple_t["type_id"]),
                        "row_start": 0,
                        "row_count": ple_rows,
                        "n_cols": ple_cols,
                    }

    # -- DeepSeek-V4.1-Flash (`deepseek41`) logical index builder -----------

    def _build_deepseek41_index(self) -> None:
        meta = self.reader.meta
        geom = meta.get("geometry") or {}
        kv = meta.get("gguf_kv") or {}

        def _gint(key: str) -> int:
            v = geom.get(key)
            if v is None:
                v = kv.get(f"deepseek41.{key}")
            if v is None:
                raise KeyError(f"deepseek41: missing geometry key {key!r}")
            return int(v)

        n_layers = _gint("block_count")
        n_embd = _gint("embedding_length")
        n_ff = _gint("expert_feed_forward_length")
        n_experts = _gint("expert_count")

        self._n_embd = n_embd
        self._n_ff = n_ff
        self._n_experts = n_experts
        self._n_layers = n_layers

        tensors = meta.get("tensors") or {}
        dstq = (meta.get("dense_stq") or {}).get("tensors") or {}
        di8 = (meta.get("dense_i8") or {}).get("tensors") or {}

        def _ggml_entry(bname: str, td: dict[str, Any]) -> dict[str, Any]:
            sec = self._validated_ggml_tensor_section(bname, td)
            raw_shape = [int(d) for d in td["shape"]]
            n_cols = raw_shape[0]
            n_rows = 1
            for d in raw_shape[1:]:
                n_rows *= d
            py_shape = tuple(reversed(raw_shape))
            return {
                "kind": "ggml_slice",
                "section": sec,
                "offset": int(td["offset"]),
                "type_id": int(td["type_id"]),
                "row_start": 0,
                "row_count": n_rows,
                "n_cols": n_cols,
                "shape": py_shape,
            }

        def _resolve_ds41_tensor(bname: str) -> dict[str, Any]:
            if bname in dstq or bname in di8:
                return self._resolve_proj_entry(bname)
            if bname in tensors:
                return _ggml_entry(bname, tensors[bname])
            raise KeyError(f"deepseek41: missing tensor {bname!r} in pack metadata")

        def _register_layer_tensor(lay: int, suf: str, entry: dict[str, Any]) -> None:
            if suf == "engram_gate.weight":
                # Pack fuses (engram.q_weight * engram.k_weight) into engram_gate.weight.
                # DeepSeek-V4.1 only ever uses the elementwise product `q_weight * k_weight`,
                # so exposing `q_weight = engram_gate` and `k_weight = ones` is bit-exact.
                q_key = f"layers.{lay}.engram.q_weight"
                if q_key in self._logical:
                    return
                gate_shape = (
                    tuple(entry["shape"])
                    if "shape" in entry
                    else (int(entry["out"]), int(entry["in"]))
                )
                self._logical[q_key] = entry
                self._logical[f"layers.{lay}.engram.k_weight"] = {
                    "kind": "ones_const",
                    "shape": gate_shape,
                    "synthetic": True,
                }
            elif suf in _DEEPSEEK41_LAYER_MAP:
                hfname = f"layers.{lay}.{_DEEPSEEK41_LAYER_MAP[suf]}"
                if hfname not in self._logical:
                    self._logical[hfname] = entry

        # 1. Global tensors (embed, head, final norm)
        for bname, hfname in _DEEPSEEK41_GLOBAL_MAP.items():
            if bname == "output.weight" and "head_i8" in meta and meta["head_i8"] is not None:
                h8 = meta["head_i8"]
                h8_sec = self._validated_companion_section("head_i8", h8)
                self._logical[hfname] = {
                    "kind": "dense_i8",
                    "section": h8_sec,
                    "offset": 0,
                    "scales_offset": int(h8["scales_offset"]),
                    "in": int(h8["in"]),
                    "out": int(h8["out"]),
                }
            elif bname in tensors or bname in dstq or bname in di8:
                self._logical[hfname] = _resolve_ds41_tensor(bname)

        # 2. Per-layer non-expert tensors
        for bname in sorted(tensors.keys()):
            if bname in _DEEPSEEK41_GLOBAL_MAP or bname == "per_layer_token_embd.weight":
                continue
            m = re.match(r"^blk\.(\d+)\.(.+)$", bname)
            if m is None:
                continue
            lay = int(m.group(1))
            suf = m.group(2)
            if suf == "engram_gate.weight" or suf in _DEEPSEEK41_LAYER_MAP:
                _register_layer_tensor(lay, suf, _resolve_ds41_tensor(bname))

        # Also map any dense_stq / dense_i8 layer overrides not duplicated in meta["tensors"]
        for extra_map in (dstq, di8):
            for bname in sorted(extra_map.keys()):
                m = re.match(r"^blk\.(\d+)\.(.+)$", bname)
                if m is None:
                    continue
                lay, suf = int(m.group(1)), m.group(2)
                if suf == "engram_gate.weight" or suf in _DEEPSEEK41_LAYER_MAP:
                    _register_layer_tensor(lay, suf, self._resolve_proj_entry(bname))

        # 3. NVMe-streamed Engram tables split per engram layer (e.g. layers 1 and 14)
        engram_meta = meta.get("engram") or {}
        if "per_layer_token_embd.weight" in tensors:
            et = tensors["per_layer_token_embd.weight"]
            eg_shape = et.get("shape")
            if not isinstance(eg_shape, (list, tuple)) or len(eg_shape) != 2:
                raise ValueError(f"deepseek41: invalid Engram table shape {eg_shape!r}")
            eg_sec = self._validated_ggml_tensor_section("per_layer_token_embd.weight", et)
            eg_cols, eg_total_rows = int(eg_shape[0]), int(eg_shape[1])
            eg_tid = int(et["type_id"])
            eg_off = int(et["offset"])
            raw_eg_layers = engram_meta.get("ple.layers") or kv.get("deepseek41.ple.layers") or []
            if not isinstance(raw_eg_layers, (list, tuple)) or len(raw_eg_layers) == 0:
                raise ValueError("deepseek41: per_layer_token_embd.weight present but ple.layers is empty")
            eg_layers: list[int] = []
            for x in raw_eg_layers:
                if not isinstance(x, int) or isinstance(x, bool) or x < 0 or x >= n_layers:
                    raise ValueError(f"deepseek41: invalid Engram layer index {x!r} (n_layers={n_layers})")
                eg_layers.append(x)
            if len(set(eg_layers)) != len(eg_layers):
                raise ValueError(f"deepseek41: duplicate layer index in ple.layers={eg_layers!r}")

            raw_head_sizes = (
                engram_meta.get("ple.head_vocab_sizes") or kv.get("deepseek41.ple.head_vocab_sizes") or []
            )
            if not isinstance(raw_head_sizes, (list, tuple)):
                raise ValueError(f"deepseek41: invalid ple.head_vocab_sizes={raw_head_sizes!r}")
            head_sizes: list[int] = []
            for x in raw_head_sizes:
                if not isinstance(x, int) or isinstance(x, bool) or x <= 0:
                    raise ValueError(f"deepseek41: ple.head_vocab_sizes entries must be positive ints, got {x!r}")
                head_sizes.append(x)

            if head_sizes and len(head_sizes) % len(eg_layers) == 0:
                per_layer = len(head_sizes) // len(eg_layers)
                layer_rows = [
                    sum(head_sizes[i * per_layer : (i + 1) * per_layer]) for i in range(len(eg_layers))
                ]
                if sum(layer_rows) != eg_total_rows:
                    raise ValueError(
                        f"deepseek41: engram head_vocab_sizes sum {sum(layer_rows)} != table rows {eg_total_rows}"
                    )
            elif len(eg_layers) == 1 and not head_sizes:
                layer_rows = [eg_total_rows]
            else:
                raise ValueError(
                    f"deepseek41: cannot partition {eg_total_rows} engram rows across layers {eg_layers} "
                    f"without matching ple.head_vocab_sizes"
                )
            cur_row = 0
            for lay, nrows in zip(eg_layers, layer_rows):
                spec = {
                    "kind": "ggml_slice",
                    "section": eg_sec,
                    "offset": eg_off,
                    "type_id": eg_tid,
                    "row_start": cur_row,
                    "row_count": nrows,
                    "n_cols": eg_cols,
                    "shape": (nrows, eg_cols),
                }
                self._logical[f"layers.{lay}.engram.embed.weight"] = spec
                self._engram_tables[lay] = spec
                cur_row += nrows

        # 4. Routed MoE experts (PAIR1 v8)
        if self.reader.expert_layout is not None:
            for layer in range(n_layers):
                present = [ex for ex in range(n_experts) if (layer, ex) in self.reader.expert_layout.experts]
                if not present:
                    continue
                if len(present) != n_experts:
                    raise ValueError(
                        f"deepseek41: incomplete expert layout on layer {layer}: {len(present)}/{n_experts}"
                    )
                if self._fuse_moe_experts:
                    self._logical[f"layers.{layer}.ffn.experts.gate_up_proj"] = {
                        "kind": "moe_fused_gate_up",
                        "layer": layer,
                    }
                    self._logical[f"layers.{layer}.ffn.experts.down_proj"] = {
                        "kind": "moe_fused_down",
                        "layer": layer,
                    }
                else:
                    for ex in range(n_experts):
                        for hf_w, proj in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
                            self._logical[f"layers.{layer}.ffn.experts.{ex}.{hf_w}.weight"] = {
                                "kind": "moe_single",
                                "layer": layer,
                                "expert": ex,
                                "proj": proj,
                            }

    @property
    def engram_layers(self) -> tuple[int, ...]:
        """Sorted layer indices that have an NVMe-streamed Engram table registered."""
        return tuple(sorted(self._engram_tables.keys()))

    def load_engram_rows(
        self,
        layer_idx: int,
        row_indices: np.ndarray | torch.Tensor | list[int],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Lazily read & dequantize only the requested Engram rows for `layer_idx` (O(len(unique)) RAM)."""
        if layer_idx not in self._engram_tables:
            raise KeyError(f"No Engram table registered for layer {layer_idx}")
        spec = self._engram_tables[layer_idx]
        idx_np = np.asarray(
            row_indices.detach().cpu().numpy() if isinstance(row_indices, torch.Tensor) else row_indices,
            dtype=np.int64,
        )
        orig_shape = idx_np.shape
        flat = idx_np.reshape(-1)
        if flat.size == 0:
            return torch.empty((*orig_shape, spec["n_cols"]), dtype=dtype, device=device)
        if int(flat.min()) < 0 or int(flat.max()) >= spec["row_count"]:
            raise IndexError(
                f"Engram row index out of range [0, {spec['row_count']}) for layer {layer_idx}: "
                f"min={int(flat.min())}, max={int(flat.max())}"
            )
        uniq, inv = np.unique(flat, return_inverse=True)
        row_bytes = _ggml_row_bytes(spec["type_id"], spec["n_cols"])
        base_off = spec["offset"] + spec["row_start"] * row_bytes
        buf = bytearray(uniq.size * row_bytes)
        mv = memoryview(buf)
        sec = spec["section"]
        for i, r in enumerate(uniq.tolist()):
            mv[i * row_bytes : (i + 1) * row_bytes] = self.reader.read_slice(sec, base_off + r * row_bytes, row_bytes)
        deq_uniq = dequant_ggml_rows(buf, spec["type_id"], int(uniq.size), spec["n_cols"])
        gathered = deq_uniq[inv].reshape(*orig_shape, spec["n_cols"])
        return torch.from_numpy(np.ascontiguousarray(gathered)).to(device=device, dtype=dtype)

    # -- Generic PAIR1 fallback index (for non-qwen4exp containers) ---------

    def _build_generic_pair1_index(self) -> None:
        self._n_embd = 0
        self._n_ff = 0
        self._n_experts = 0
        self._n_layers = 0
        # Expose dense_stq and legacy stq PAIR1 tensors directly
        for sec_key in ("dense_stq", "stq"):
            block = self.reader.meta.get(sec_key)
            if not isinstance(block, dict) or not isinstance(block.get("tensors"), dict):
                continue
            if not block["tensors"]:
                continue
            sec_name = self._validated_companion_section(sec_key, block)
            for tname, td in block["tensors"].items():
                if not isinstance(td, dict) or "type_id" not in td or not is_pair1_type(td["type_id"]):
                    continue
                self._logical[tname] = {
                    "kind": "dense_stq",
                    "section": sec_name,
                    "offset": int(td["offset"]),
                    "in": int(td["in"]),
                    "out": int(td["out"]),
                    "type_id": int(td["type_id"]),
                }
        if self.reader.expert_layout is not None:
            kv = self.reader.meta.get("gguf_kv") or {}
            arch = self.architecture
            self._n_embd = _as_positive_int(kv.get(f"{arch}.embedding_length")) or 0
            self._n_ff = _as_positive_int(kv.get(f"{arch}.expert_feed_forward_length")) or 0
            self._n_experts = self.reader.expert_layout.n_experts
            self._n_layers = self.reader.expert_layout.n_layers
            if self._n_embd > 0 and self._n_ff > 0:
                for (layer, ex), ref in sorted(self.reader.expert_layout.experts.items()):
                    if is_pair1_type(ref.gu_type) and is_pair1_type(ref.d_type) and is_pair1_type(ref.up_type):
                        for proj in ("gate", "up", "down"):
                            self._logical[f"blk.{layer}.experts.{ex}.ffn_{proj}.weight"] = {
                                "kind": "moe_single",
                                "layer": layer,
                                "expert": ex,
                                "proj": proj,
                            }

    # -- Tensor decoding helpers --------------------------------------------

    def _decode_entry_numpy(self, e: dict[str, Any]) -> np.ndarray:
        kind = e["kind"]
        if kind == "i64_const":
            return np.asarray(e["values"], dtype=np.int64)
        if kind == "ones_const":
            return np.ones(tuple(e["shape"]), dtype=np.float32)

        if kind == "dense_raw":
            de: DenseIndexEntry = e["entry"]
            raw = self.reader.read_slice("dense", de.offset, de.size)
            if de.dst_kind == 2:
                arr = np.frombuffer(raw, dtype="<f4").copy()
            elif de.dst_kind == 4:
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).copy()
            elif de.dst_kind == 5:
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            else:
                raise NotImplementedError(f"Unsupported dense.index dst_kind={de.dst_kind} for {de.name!r}")
            arr = arr.reshape(e["shape"])
            if e.get("sub_one"):
                arr = arr - np.float32(1.0)
            if e.get("neg_exp_to_log"):
                arr = np.log(-arr.astype(np.float64)).astype(np.float32)
        elif kind == "dense_stq":
            info = pair1_type_info(e["type_id"])
            n_out, n_in = e["out"], e["in"]
            blob_bytes = pair1_dense_blob_bytes(n_out, n_in, info.rate_n)
            blob = self.reader.read_slice(e["section"], e["offset"], blob_bytes)
            arr = dequant_pair1_dense_blob(
                blob, e["type_id"], n_out, n_in, use_f64=self._exact_f64, out_dtype=np.float32
            )
        elif kind == "dense_i8":
            n_out, n_in = e["out"], e["in"]
            codes = self.reader.read_slice(e["section"], e["offset"], n_out * n_in)
            scales = self.reader.read_slice(e["section"], e["scales_offset"], n_out * 4)
            arr = dequant_row_int8(codes, scales, n_out, n_in)
        elif kind == "hc_fp8":
            rows, cols = e["rows"], e["cols"]
            codes = self.reader.read_slice(e["section"], e["codes"], rows * cols)
            scales = self.reader.read_slice(e["section"], e["scales"], rows * 2)
            arr = dequant_row_fp8_e4m3fn(codes, scales, rows, cols)
        elif kind == "ggml_slice":
            row_bytes = _ggml_row_bytes(e["type_id"], e["n_cols"])
            rel_off = e["offset"] + e["row_start"] * row_bytes
            raw = self.reader.read_slice(e["section"], rel_off, e["row_count"] * row_bytes)
            arr = dequant_ggml_rows(raw, e["type_id"], e["row_count"], e["n_cols"])
            if "shape" in e:
                arr = arr.reshape(tuple(e["shape"]))
        elif kind == "concat_axis0":
            arr = np.concatenate([self._decode_entry_numpy(p) for p in e["parts"]], axis=0)
        elif kind == "moe_single":
            assert self.reader.expert_layout is not None
            ref = self.reader.expert_layout.experts[(e["layer"], e["expert"])]
            blob = self.reader.read_slice("experts", ref.offset, ref.size)
            mats = dequant_pair1_expert_blob(
                blob,
                ref.gu_type,
                ref.d_type,
                self._n_embd,
                self._n_ff,
                up_type=ref.up_type,
                projs=(e["proj"],),
                use_f64=self._exact_f64,
                out_dtype=np.float32,
            )
            arr = mats[e["proj"]]
        else:
            raise ValueError(f"Unknown STQ logical entry kind {kind!r}")

        gp = e.get("gdn_unperm")
        if gp is not None:
            sl = gp.get("slice_start")
            if sl is not None:
                arr = arr.copy()
                if gp["axis"] != 0:
                    raise ValueError("slice_start only supported on axis=0")
                arr[sl:] = _unpermute_gdn_v_heads(
                    arr[sl:], axis=0, n_k=gp["n_k"], v_per_k=gp["v_per_k"], head_dim=gp["head_dim"]
                )
            else:
                arr = _unpermute_gdn_v_heads(
                    arr, axis=gp["axis"], n_k=gp["n_k"], v_per_k=gp["v_per_k"], head_dim=gp["head_dim"]
                )
        return arr

    def _load_moe_layer_tensor(
        self,
        layer: int,
        fused_kind: str,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        assert self.reader.expert_layout is not None
        ne = self._n_experts
        nf = self._n_ff
        nh = self._n_embd
        if fused_kind not in ("moe_fused_gate_up", "moe_fused_down"):
            raise ValueError(f"Unknown fused_kind {fused_kind!r}")

        refs = [self.reader.expert_layout.experts[(layer, ex)] for ex in range(ne)]
        # Read the contiguous layer slice in a single I/O call so worker threads never touch shared file handles.
        base_off = min(r.offset for r in refs)
        end_off = max(r.offset + r.size for r in refs)
        layer_mv = memoryview(self.reader.read_slice("experts", base_off, end_off - base_off))
        use_f64 = self._exact_f64
        projs = ("gate", "up") if fused_kind == "moe_fused_gate_up" else ("down",)

        def _decode_one(ex: int) -> tuple[int, dict[str, np.ndarray]]:
            ref = refs[ex]
            rel = ref.offset - base_off
            blob = layer_mv[rel : rel + ref.size]
            mats = dequant_pair1_expert_blob(
                blob,
                ref.gu_type,
                ref.d_type,
                nh,
                nf,
                up_type=ref.up_type,
                projs=projs,
                use_f64=use_f64,
                out_dtype=np.float32,
            )
            return ex, mats

        out_shape = (ne, 2 * nf, nh) if fused_kind == "moe_fused_gate_up" else (ne, nh, nf)
        out = torch.empty(out_shape, device=device, dtype=dtype)
        workers = min(8, max(1, os.cpu_count() or 1), ne)
        if workers <= 1 or ne <= 2:
            results = (_decode_one(ex) for ex in range(ne))
            for ex, mats in results:
                if fused_kind == "moe_fused_gate_up":
                    out[ex, :nf].copy_(torch.from_numpy(mats["gate"]).to(device=device, dtype=dtype))
                    out[ex, nf:].copy_(torch.from_numpy(mats["up"]).to(device=device, dtype=dtype))
                else:
                    out[ex].copy_(torch.from_numpy(mats["down"]).to(device=device, dtype=dtype))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for ex, mats in pool.map(_decode_one, range(ne)):
                    if fused_kind == "moe_fused_gate_up":
                        out[ex, :nf].copy_(torch.from_numpy(mats["gate"]).to(device=device, dtype=dtype))
                        out[ex, nf:].copy_(torch.from_numpy(mats["up"]).to(device=device, dtype=dtype))
                    else:
                        out[ex].copy_(torch.from_numpy(mats["down"]).to(device=device, dtype=dtype))
        return out

    # -- QuantAdapter public interface --------------------------------------

    def list_tensors(self) -> list[str]:
        return sorted(self._logical.keys())

    def load_tensor(
        self,
        name: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if name not in self._logical:
            raise KeyError(f"Tensor {name!r} not found in STQ checkpoint {self.pack_path.name}")
        e = self._logical[name]
        kind = e["kind"]
        if kind in ("moe_fused_gate_up", "moe_fused_down"):
            return self._load_moe_layer_tensor(e["layer"], kind, device=device, dtype=dtype)
        arr = self._decode_entry_numpy(e)
        t = torch.from_numpy(np.ascontiguousarray(arr))
        return t.to(device=device, dtype=dtype) if t.is_floating_point() else t.to(device=device)

    def iter_layer_tensors(
        self,
        layer_idx: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        include_engram: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Load all logical tensors belonging to ``layer_idx`` with batched parallel MoE decoding.

        Multi-hundred-million-row NVMe Engram tables (``layers.{L}.engram.embed.weight``) are
        skipped by default (``include_engram=False``) to avoid OOM; use ``load_engram_rows`` for
        on-demand row lookups or pass ``include_engram=True`` to materialize them explicitly.
        """
        prefix_start = (f"layers.{layer_idx}.", f"blk.{layer_idx}.")
        prefix_mid = f".layers.{layer_idx}."
        out: dict[str, torch.Tensor] = {}
        moe_single_by_expert: dict[int, list[tuple[str, str]]] = {}

        for name in self.list_tensors():
            if not (name.startswith(prefix_start) or prefix_mid in name):
                continue
            if not include_engram and layer_idx in self._engram_tables and name == f"layers.{layer_idx}.engram.embed.weight":
                continue
            e = self._logical[name]
            if e["kind"] == "moe_single":
                moe_single_by_expert.setdefault(int(e["expert"]), []).append((name, str(e["proj"])))
                continue
            out[name] = self.load_tensor(name, device=device, dtype=dtype)

        if moe_single_by_expert:
            assert self.reader.expert_layout is not None
            ex_ids = sorted(moe_single_by_expert.keys())
            refs = {ex: self.reader.expert_layout.experts[(layer_idx, ex)] for ex in ex_ids}
            base_off = min(r.offset for r in refs.values())
            end_off = max(r.offset + r.size for r in refs.values())
            layer_mv = memoryview(self.reader.read_slice("experts", base_off, end_off - base_off))
            use_f64 = self._exact_f64
            nh, nf = self._n_embd, self._n_ff

            def _decode_expert(ex: int) -> tuple[int, dict[str, np.ndarray]]:
                ref = refs[ex]
                rel = ref.offset - base_off
                projs = tuple(p for _, p in moe_single_by_expert[ex])
                mats = dequant_pair1_expert_blob(
                    layer_mv[rel : rel + ref.size],
                    ref.gu_type,
                    ref.d_type,
                    nh,
                    nf,
                    up_type=ref.up_type,
                    projs=projs,
                    use_f64=use_f64,
                    out_dtype=np.float32,
                )
                return ex, mats

            workers = min(8, max(1, os.cpu_count() or 1), len(ex_ids))
            if workers <= 1 or len(ex_ids) <= 2:
                decoded = (_decode_expert(ex) for ex in ex_ids)
                for ex, mats in decoded:
                    for tname, proj in moe_single_by_expert[ex]:
                        out[tname] = torch.from_numpy(np.ascontiguousarray(mats[proj])).to(
                            device=device, dtype=dtype
                        )
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for ex, mats in pool.map(_decode_expert, ex_ids):
                        for tname, proj in moe_single_by_expert[ex]:
                            out[tname] = torch.from_numpy(np.ascontiguousarray(mats[proj])).to(
                                device=device, dtype=dtype
                            )
        return out

    # -- Conserved container footprint autopsy ------------------------------

    @staticmethod
    def _validated_gguf_tensor_span(name: str, entry: Any, gguf_sec_size: int) -> tuple[int, int]:
        """Compute and validate `(offset, bytes)` for a GGML tensor inside the `gguf` section."""
        if not isinstance(entry, dict):
            raise ValueError(f"GGML tensor {name!r}: metadata entry must be an object")
        shape = entry.get("shape")
        if not isinstance(shape, (list, tuple)) or len(shape) == 0:
            raise ValueError(f"GGML tensor {name!r}: missing or empty shape {shape!r}")
        dims: list[int] = []
        for d in shape:
            if not isinstance(d, int) or isinstance(d, bool) or d <= 0:
                raise ValueError(f"GGML tensor {name!r}: shape dims must be positive ints, got {shape!r}")
            dims.append(d)
        type_id = entry.get("type_id")
        if not isinstance(type_id, int) or isinstance(type_id, bool):
            raise ValueError(f"GGML tensor {name!r}: invalid type_id {type_id!r}")
        n_cols = dims[0]
        n_rows = 1
        for d in dims[1:]:
            n_rows *= d
        computed_bytes = n_rows * _ggml_row_bytes(type_id, n_cols)

        offset = entry.get("offset")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError(f"GGML tensor {name!r}: invalid offset {offset!r}")
        if offset + computed_bytes > gguf_sec_size:
            raise ValueError(
                f"GGML tensor {name!r}: span [{offset}, {offset + computed_bytes}) "
                f"exceeds gguf section size {gguf_sec_size}"
            )
        if "bytes" in entry and entry["bytes"] is not None:
            decl = entry["bytes"]
            if not isinstance(decl, int) or isinstance(decl, bool) or decl != computed_bytes:
                raise ValueError(
                    f"GGML tensor {name!r}: declared bytes {decl!r} != computed geometry bytes {computed_bytes}"
                )
        return offset, computed_bytes

    def _compute_autopsy(self) -> dict[str, Any]:
        gib = float(1 << 30)
        disk_bytes = self.reader.pack_bytes
        meta = self.reader.meta
        gguf_tensors = meta.get("tensors") or {}
        if not isinstance(gguf_tensors, dict):
            raise ValueError("meta['tensors'] must be a mapping")

        # Validate companion block section allowlists unconditionally (prevents VRAM accounting escape)
        for comp_name in ("head_i8", "dense_i8", "dense_stq", "stq", "hc_fp8"):
            block = meta.get(comp_name)
            if block is None:
                continue
            has_payload = comp_name == "head_i8" or bool(isinstance(block, dict) and block.get("tensors"))
            self._validated_companion_section(comp_name, block, require_present=has_payload)

        # Validate every declared GGML tensor's allowlisted section, geometry, bounds, optional `bytes`, and non-overlap
        gguf_spans: dict[str, tuple[int, int]] = {}
        gguf_sections: dict[str, str] = {}
        if gguf_tensors:
            intervals_by_sec: dict[str, list[tuple[int, int, str]]] = {}
            for tname, td in gguf_tensors.items():
                sec_name = self._validated_ggml_tensor_section(tname, td)
                sec_size = self.reader.sections[sec_name].size
                off, sz = self._validated_gguf_tensor_span(tname, td, sec_size)
                gguf_spans[tname] = (off, sz)
                gguf_sections[tname] = sec_name
                if sz > 0:
                    intervals_by_sec.setdefault(sec_name, []).append((off, off + sz, tname))
            for sec_name, intervals in intervals_by_sec.items():
                intervals.sort()
                for (s0, e0, n0), (s1, _e1, n1) in zip(intervals, intervals[1:]):
                    if e0 > s1:
                        raise ValueError(
                            f"Overlapping GGML tensors in {sec_name!r} section: "
                            f"{n0!r} [{s0}, {e0}) and {n1!r} starts at {s1}"
                        )

        ram_offload_bytes = 0
        offload_note = ""
        ple_precision = "none"
        ple_in_gguf = False
        if "per_layer_token_embd.weight" in gguf_spans:
            ple_t = gguf_tensors["per_layer_token_embd.weight"]
            ple_sec = gguf_sections["per_layer_token_embd.weight"]
            ple_in_gguf = ple_sec == "gguf"
            ram_offload_bytes = gguf_spans["per_layer_token_embd.weight"][1]
            ple_type = str(ple_t.get("type") or "quant")
            ple_precision = ple_type.lower()
            if ple_sec == "engram" or self.architecture == "deepseek41":
                offload_note = f"{ple_type} Engram table (NVMe-streamed)"
            else:
                offload_note = f"{ple_type} PLE table resident in host RAM"

        mtp_bytes = sum(
            sec.size
            for name, sec in self.reader.sections.items()
            if name in ("dflash2", "mtp", "dspark") or name.startswith(("mtp/", "dspark/"))
        )
        visual_bytes = sum(
            sec.size
            for name, sec in self.reader.sections.items()
            if name == "vision" or name.startswith("vision/")
        )

        # Weight payload sections resident in GPU VRAM during decoder scoring
        decoder_weight_secs = {"dense", "dense_i8", "dense_stq", "stq", "hc_fp8", "head_i8", "experts"}
        gpu_payload_bytes = sum(
            sec.size for name, sec in self.reader.sections.items() if name in decoder_weight_secs
        )
        if self.architecture == "deepseek41" and "gguf" in self.reader.sections:
            gguf_gpu_bytes = self.reader.sections["gguf"].size - (ram_offload_bytes if ple_in_gguf else 0)
            if gguf_gpu_bytes < 0:
                raise ValueError("deepseek41: offloaded Engram bytes exceed gguf section size")
            gpu_payload_bytes += gguf_gpu_bytes
        else:
            if "token_embd.weight" in gguf_spans:
                gpu_payload_bytes += gguf_spans["token_embd.weight"][1]
            if "head_i8" not in self.reader.sections and "output.weight" in gguf_spans:
                gpu_payload_bytes += gguf_spans["output.weight"][1]

        # Exact conserved split: fail closed if accounted payload exceeds container disk_bytes
        accounted_bytes = gpu_payload_bytes + ram_offload_bytes + mtp_bytes + visual_bytes
        if accounted_bytes > disk_bytes:
            raise ValueError(
                f"Inconsistent STQ container footprint: accounted bytes ({accounted_bytes}) "
                f"exceed container disk_bytes ({disk_bytes})"
            )
        container_overhead_bytes = disk_bytes - accounted_bytes
        gpu_vram_bytes = gpu_payload_bytes

        # Decoder parameter count (GPU-resident decoder tensors, excluding offloaded PLE/Engram & synthetic buffers)
        def _entry_numel(entry: dict[str, Any]) -> int:
            if entry.get("synthetic"):
                return 0
            k = entry["kind"]
            if k == "i64_const":
                return 0
            if k in ("dense_stq", "dense_i8"):
                return int(entry["out"]) * int(entry["in"])
            if k == "hc_fp8":
                return int(entry["rows"]) * int(entry["cols"])
            if k == "ggml_slice":
                return int(entry["row_count"]) * int(entry["n_cols"])
            if k == "concat_axis0":
                return sum(_entry_numel(p) for p in entry["parts"])
            if k == "moe_fused_gate_up":
                return int(self._n_experts) * 2 * int(self._n_ff) * int(self._n_embd)
            if k == "moe_fused_down":
                return int(self._n_experts) * int(self._n_embd) * int(self._n_ff)
            if k == "moe_single":
                return int(self._n_ff) * int(self._n_embd)
            sh = entry.get("shape")
            if sh:
                n = 1
                for d in sh:
                    n *= int(d)
                return n
            return 0

        decoder_params = sum(
            _entry_numel(e)
            for name, e in self._logical.items()
            if not _is_ple_table_key(name)
        )

        # Routed MoE BPW and PAIR1 rate histogram
        routed_bytes = 0
        routed_params = 0
        type_hist: dict[str, int] = {}
        if self.reader.expert_layout is not None and self._n_embd > 0 and self._n_ff > 0:
            for ref in self.reader.expert_layout.experts.values():
                if is_pair1_type(ref.gu_type) and is_pair1_type(ref.d_type) and is_pair1_type(ref.up_type):
                    routed_bytes += ref.size
                    routed_params += 3 * self._n_embd * self._n_ff
                    for tid in (ref.gu_type, ref.up_type, ref.d_type):
                        info = pair1_type_info(tid)
                        k = f"{info.group}_n{info.rate_n}"
                        type_hist[k] = type_hist.get(k, 0) + 1

        dense_stq_tensors = (meta.get("dense_stq") or {}).get("tensors") or {}
        for td in dense_stq_tensors.values():
            if isinstance(td, dict) and "type_id" in td and is_pair1_type(td["type_id"]):
                info = pair1_type_info(td["type_id"])
                k = f"dense_{info.group}_n{info.rate_n}"
                type_hist[k] = type_hist.get(k, 0) + 1

        rep: dict[str, Any] = {
            "format": self.format_name,
            "eval_backend": self.eval_backend,
            "architecture": self.architecture or "unknown",
            "disk_bytes": disk_bytes,
            "disk_size_gib": disk_bytes / gib,
            "gpu_vram_bytes": gpu_vram_bytes,
            "gpu_vram_gib": gpu_vram_bytes / gib,
            "ram_offload_bytes": ram_offload_bytes,
            "ram_offload_gib": ram_offload_bytes / gib,
            "total_footprint_gib": (gpu_vram_bytes + ram_offload_bytes) / gib,
            "mtp_excluded_bytes": mtp_bytes,
            "mtp_excluded_gib": mtp_bytes / gib,
            "visual_excluded_bytes": visual_bytes,
            "visual_excluded_gib": visual_bytes / gib,
            "container_overhead_bytes": container_overhead_bytes,
            "container_overhead_gib": container_overhead_bytes / gib,
            "offload_note": offload_note,
            "quant_component_map": {
                "weight_format": "pair1_v8",
                "activation_quant": "none (W*A16 BF16 ref)",
                "kv_cache": self.spec.kv_cache_dtype if hasattr(self, "spec") else "bf16",
                "ple_or_engram": ple_precision,
                "dense_stq_count": len(dense_stq_tensors),
                "dense_i8_count": len((meta.get("dense_i8") or {}).get("tensors") or {}),
                "pair1_rate_histogram": type_hist,
            },
        }
        if decoder_params > 0:
            rep["decoder_params"] = int(decoder_params)
            rep["decoder_effective_bpw"] = 8.0 * gpu_vram_bytes / decoder_params
            rep["effective_bpw"] = rep["decoder_effective_bpw"]
        if routed_params > 0:
            rep["routed_bpw"] = 8.0 * routed_bytes / routed_params
            rep["routed_bpw_payload"] = rep["routed_bpw"]
        return rep

    def autopsy(self) -> dict[str, Any]:
        return self._report

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "STQAdapter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

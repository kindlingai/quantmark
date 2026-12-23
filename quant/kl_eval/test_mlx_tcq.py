"""TCQ (trellis) decoder tests: a literal per-lane transcription of the Metal decoder vs the vectorized one,
the dense-weight algebra vs the layer's forward formula, and MLXAdapter on a tiny TCQ checkpoint."""
import json

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from quant.kl_eval.loaders import MLXAdapter, resolve_adapter
from quant.kl_eval.loaders.mlx_tcq import PAIR1, TILE_SCALE, tcq_weight, trellis_dense

M32 = 0xFFFFFFFF


def _h2(u):  # uint32 -> (lo, hi) fp16, like as_type<half2>
    return np.array([u & 0xFFFF], np.uint16).view(np.float16)[0], np.array([u >> 16], np.uint16).view(np.float16)[0]


def _lane_ref(w, l, n):
    """stq_lane<N>() from the Metal header, transcribed per lane (both code paths)."""
    mult, rot, m0, m1 = PAIR1[n]; nw = n // 2; v = []
    for j in range(4):
        if 6 * n <= 256:
            end = ((8 * l + 8) * n) >> 4; last = (end - 1) // 32; prev = last - 1 if last else nw - 1
            sh = 32 * (last + 1) - end; f = (((int(w[prev]) << 32) | int(w[last])) >> sh) & M32
            st = (f >> (end - (((8 * l + 2 * j + 2) * n) >> 4))) & 0xFFFF
        else:
            end = ((8 * l + 2 * j + 2) * n) >> 4; last = (end - 1) // 32; prev = last - 1 if last else nw - 1
            sh = 32 * (last + 1) - end
            f = ((int(w[last]) >> sh) | (int(w[prev]) << (32 - sh))) & M32 if sh else int(w[last])
            st = f & 0xFFFF
        p = (st * mult) & M32; r = ((p << rot) | (p >> (32 - rot))) & M32
        a0, a1 = _h2(p & m0); b0, b1 = _h2(r & m1)
        v.append((np.float16(a0 + a1), np.float16(b0 + b1)))
    return v


def _dense_ref(t, n):
    """dense() kernel: [OP, IT, 2, n/2] -> [IT*16, OP*32]."""
    op, it = t.shape[:2]; L = op * 32; out = np.zeros((it * 16, L), np.float32)
    for o in range(op):
        for i in range(it):
            for p in range(2):
                for l in range(32):
                    r, c = (l % 4) * 2, l // 4
                    for j, (x, y) in enumerate(_lane_ref(t[o, i, p], l, n)):
                        row, col = i * 16 + r + (j % 2) * 8, o * 32 + p * 16 + c + (j // 2) * 8
                        out[row, col] = np.float16(x * np.float16(TILE_SCALE))
                        out[row + 1, col] = np.float16(y * np.float16(TILE_SCALE))
    return out


@pytest.mark.parametrize("n", [24, 32, 40, 48, 64])
def test_trellis_dense_matches_lane_transcription(n):
    rng = np.random.default_rng(n)
    t = rng.integers(0, 2**32, size=(2, 3, 2, n // 2), dtype=np.uint64).astype(np.uint32)
    assert np.array_equal(trellis_dense(t, n), _dense_ref(t, n))


def _had(n):
    h = np.ones((1, 1))
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return np.kron(np.eye(n // 128), h / np.sqrt(128))


def test_codes_are_finite_and_bounded():
    """The PAIR1 masks clear the high fp16 exponent bits, so every code is a small finite number."""
    rng = np.random.default_rng(0)
    for n in sorted(PAIR1):
        C = trellis_dense(rng.integers(0, 2**32, size=(1, 2, 2, n // 2), dtype=np.uint64).astype(np.uint32), n)
        assert np.isfinite(C).all() and np.abs(C).max() < 64


def test_weight_equals_forward_formula():
    """y = H(H(x*suh) @ C) * svh (the layer) must equal x @ W.T with W from tcq_weight."""
    rng = np.random.default_rng(3)
    t = rng.integers(0, 2**32, size=(8, 16, 2, 20), dtype=np.uint64).astype(np.uint32)   # out 256, in 256
    suh = (rng.choice([-1, 1], 256) * rng.uniform(.5, 1.5, 256)).astype(np.float16)
    svh = (rng.choice([-1, 1], 256) * rng.uniform(.5, 1.5, 256)).astype(np.float16)
    x = rng.normal(size=(5, 256))
    H = _had(256)
    C = trellis_dense(t, 40).astype(np.float64)
    y_layer = (((x * suh.astype(np.float64)) @ H) @ C) @ H * svh.astype(np.float64)
    W = tcq_weight(t, suh, svh, dtype=torch.float32).double().numpy()
    assert np.allclose(x @ W.T, y_layer, rtol=1e-4, atol=1e-5 * np.abs(y_layer).max())
    assert tuple(tcq_weight(t, suh, svh, shape=(200, 250)).shape) == (200, 250)


def test_adapter_reads_tcq_checkpoint(tmp_path):
    rng = np.random.default_rng(7)
    mod = "language_model.model.layers.0.mlp.down_proj"
    t = rng.integers(0, 2**32, size=(4, 8, 2, 16), dtype=np.uint64).astype(np.uint32)   # out 128, in 128, n 32
    suh = rng.choice([-1.0, 1.0], 128).astype(np.float32); svh = (rng.uniform(.5, 1, 128) * 1e-3).astype(np.float32)
    norm = rng.normal(size=(128,)).astype(np.float32)
    save_file({f"{mod}.trellis": t, f"{mod}.suh": suh, f"{mod}.svh": svh,
               "language_model.model.norm.weight": norm}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "x", "trellis": {mod: 32}}))
    ad = resolve_adapter(str(tmp_path))
    assert isinstance(ad, MLXAdapter)
    name = f"{mod}.weight"
    assert ad.tensor_kind(name) == "tcq" and ad.tensor_bits(name) == (2.0, 0)
    assert ad.spec.extra["bits_histogram"] == {"tcq2": 1}
    W = ad.load_tensor(name, dtype=torch.float32)
    assert torch.equal(W, tcq_weight(t, suh, svh, n=32, dtype=torch.float32))
    assert torch.allclose(ad.load_tensor("language_model.model.norm.weight", dtype=torch.float32), torch.from_numpy(norm))
    ad2 = MLXAdapter(tmp_path, tcq_shapes={name: (100, 128)})
    assert tuple(ad2.load_tensor(name).shape) == (100, 128)

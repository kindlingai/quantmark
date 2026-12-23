"""MLXAdapter tests (no MLX needed): pack codes the way MLX does, write a tiny checkpoint, compare."""
import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from quant.kl_eval.loaders import MLXAdapter, is_mlx_checkpoint, resolve_adapter
from quant.kl_eval.loaders.mlx_adapter import dequant_mlx_affine, unpack_mlx_bits


def pack_mlx(codes: np.ndarray, bits: int) -> np.ndarray:
    """Reference packer: one little-endian bit stream per row (matches mx.quantize for 2/3/4/5/6/8 bits)."""
    lead, n = codes.shape[:-1], codes.shape[-1]
    bitsarr = ((codes[..., None].astype(np.uint16) >> np.arange(bits)) & 1).astype(np.uint8)
    stream = np.packbits(bitsarr.reshape(*lead, n * bits), axis=-1, bitorder="little")
    return stream.view("<u4").reshape(*lead, n * bits // 32)


def quantize_np(w: np.ndarray, bits: int, gs: int):
    g = w.reshape(*w.shape[:-1], w.shape[-1] // gs, gs)
    lo, hi = g.min(-1), g.max(-1)
    scale = np.maximum((hi - lo) / (2**bits - 1), 1e-8)
    q = np.clip(np.round((g - lo[..., None]) / scale[..., None]), 0, 2**bits - 1).astype(np.uint8)
    return q.reshape(w.shape), scale.astype(np.float32), lo.astype(np.float32)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("shape", [(16, 128), (3, 8, 256)])
def test_unpack_roundtrip(bits, shape):
    rng = np.random.default_rng(bits)
    codes = rng.integers(0, 2**bits, size=shape, dtype=np.uint8)
    assert np.array_equal(unpack_mlx_bits(pack_mlx(codes, bits), bits, shape[-1]), codes)


def test_dequant_matches_reference():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2, 12, 256)).astype(np.float32)
    q, s, b = quantize_np(w, 3, 64)
    out = dequant_mlx_affine(pack_mlx(q, 3), torch.from_numpy(s).bfloat16(), torch.from_numpy(b).bfloat16(),
                             bits=3, group_size=64, dtype=torch.float32)
    sb, bb = torch.from_numpy(s).bfloat16().float().numpy(), torch.from_numpy(b).bfloat16().float().numpy()
    ref = (q.reshape(2, 12, 4, 64) * sb[..., None] + bb[..., None]).reshape(w.shape)
    assert np.abs(out.numpy() - ref).max() < 1e-6
    assert np.abs(out.numpy() - w).max() < 0.6  # sane 3-bit error on unit-normal weights


def _ckpt(tmp_path):
    rng = np.random.default_rng(1)
    t, layout = {}, {"model.layers.0.self_attn.q_proj": (4, 32), "model.layers.0.mlp.switch_mlp.up_proj": (2, 64),
                     "lm_head": (6, 64)}
    dense = {}
    for mod, (bits, gs) in layout.items():
        shape = (4, 16, 128) if "switch" in mod else (32, 128)
        w = rng.normal(size=shape).astype(np.float32)
        q, s, b = quantize_np(w, bits, gs)
        t[f"{mod}.weight"] = torch.from_numpy(pack_mlx(q, bits).view(np.int32).copy()).view(torch.uint32) \
            if hasattr(torch, "uint32") else torch.from_numpy(pack_mlx(q, bits).view(np.int32).copy())
        t[f"{mod}.scales"] = torch.from_numpy(s).bfloat16()
        t[f"{mod}.biases"] = torch.from_numpy(b).bfloat16()
        dense[mod] = (q, s, b, bits, gs)
    t["model.norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
    save_file(t, str(tmp_path / "model.safetensors"), metadata={"format": "mlx"})
    q = {"group_size": 64, "bits": 6, "model.layers.0.self_attn.q_proj": {"group_size": 32, "bits": 4},
         "model.layers.0.mlp.switch_mlp.up_proj": {"group_size": 64, "bits": 2}}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tiny", "quantization": q}))
    return dense


def test_adapter_mixed_layout(tmp_path):
    dense = _ckpt(tmp_path)
    a = resolve_adapter(tmp_path)
    assert isinstance(a, MLXAdapter) and a.format_name == "mlx"
    names = a.list_tensors()
    assert "model.norm.weight" in names and not any(n.endswith((".scales", ".biases")) for n in names)
    for mod, (q, s, b, bits, gs) in dense.items():
        name = f"{mod}.weight"
        assert a.tensor_bits(name) == (bits, gs)
        got = a.load_tensor(name, dtype=torch.float32).numpy()
        sb = torch.from_numpy(s).bfloat16().float().numpy()
        bb = torch.from_numpy(b).bfloat16().float().numpy()
        ref = (q.reshape(*q.shape[:-1], -1, gs) * sb[..., None] + bb[..., None]).reshape(q.shape)
        assert np.abs(got - ref).max() < 1e-6, mod
    assert a.load_tensor("model.norm.weight").dtype == torch.bfloat16
    assert set(a.iter_layer_tensors(0)) == {"model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.0.mlp.switch_mlp.up_proj.weight"}
    assert a.spec.extra["bits_histogram"] == {"affine2g64": 1, "affine4g32": 1, "affine6g64": 1}


def test_custom_mode_needs_decoder(tmp_path):
    _ckpt(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["quantization"]["lm_head"] = {"group_size": 64, "bits": 6, "mode": "mxfp4"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(RuntimeError):
        MLXAdapter(tmp_path)
    a = MLXAdapter(tmp_path, dequant_fn=lambda parts, qc, dev, dt: torch.zeros(32, 128, dtype=dt))
    assert a.tensor_kind("lm_head.weight") == "custom"
    assert a.load_tensor("lm_head.weight").abs().sum() == 0


def _write_hf_quant(tmp_path, method):
    """Tiny AWQ / GPTQ checkpoints: packed int32 codes + fp16 scales, quant_method in quantization_config."""
    rng = np.random.default_rng(5)
    n_in, n_out, gs = 256, 128, 128
    p = "model.layers.0.self_attn.q_proj"
    t = {f"{p}.scales": rng.normal(size=(n_in // gs, n_out)).astype(np.float16),
         f"{p}.qzeros": rng.integers(0, 2**31, size=(n_in // gs, n_out // 8), dtype=np.int64).astype(np.int32),
         "model.norm.weight": np.ones(n_in, np.float16)}
    if method == "awq":
        t[f"{p}.qweight"] = rng.integers(0, 2**31, size=(n_in, n_out // 8), dtype=np.int64).astype(np.int32)
    else:
        t[f"{p}.qweight"] = rng.integers(0, 2**31, size=(n_in // 8, n_out), dtype=np.int64).astype(np.int32)
        t[f"{p}.g_idx"] = (np.arange(n_in) // gs).astype(np.int32)
    from safetensors.numpy import save_file as save_np
    save_np(t, str(tmp_path / "model.safetensors"))
    qc = {"quant_method": method, "bits": 4, "group_size": gs}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tiny", "quantization_config": qc}))


@pytest.mark.parametrize("method", ["awq", "gptq"])
def test_awq_gptq_folders_are_not_mlx(tmp_path, method):
    """Regression: a quantization_config with bits/group_size must not route AWQ/GPTQ folders to MLXAdapter."""
    from quant.kl_eval.loaders import HFQuantAdapter
    from quant.kl_eval.loaders.mlx_adapter import mlx_quant_config
    _write_hf_quant(tmp_path, method)
    assert mlx_quant_config(tmp_path) == {}
    assert not is_mlx_checkpoint(tmp_path)
    with pytest.raises(ValueError):
        MLXAdapter(tmp_path)
    try:
        a = resolve_adapter(tmp_path)
    except Exception as e:  # HFQuantAdapter may refuse a toy checkpoint; it just must not be MLX
        assert "MLX" not in str(e)
    else:
        assert isinstance(a, HFQuantAdapter) and not isinstance(a, MLXAdapter)


def test_quant_method_block_is_not_mlx_even_with_mlx_tensors(tmp_path):
    _ckpt(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["quantization_config"] = {**cfg.pop("quantization"), "quant_method": "gptq"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert not is_mlx_checkpoint(tmp_path)


def test_mlx_lm_quantization_config_copy_is_accepted(tmp_path):
    """mlx-lm also writes the block as quantization_config (no quant_method)."""
    _ckpt(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["quantization_config"] = cfg.pop("quantization")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert is_mlx_checkpoint(tmp_path) and isinstance(resolve_adapter(tmp_path), MLXAdapter)


def test_mlx_config_without_mlx_tensors_is_not_mlx(tmp_path):
    from safetensors.numpy import save_file as save_np
    save_np({"model.norm.weight": np.ones(8, np.float32)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64}}))
    assert not is_mlx_checkpoint(tmp_path)


def test_trellis_tensors_are_refused(tmp_path):
    _ckpt(tmp_path)
    from safetensors.torch import load_file
    t = load_file(str(tmp_path / "model.safetensors"))
    t["model.layers.1.mlp.down_proj.trellis"] = torch.zeros((4, 8, 2, 16), dtype=torch.int32)
    save_file(t, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="trellis"):
        MLXAdapter(tmp_path)

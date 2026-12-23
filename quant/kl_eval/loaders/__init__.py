"""Unified QuantMark community quant loader adapters (GGUF, EXL3, MLX, NVFP4/FP8/AWQ safetensors)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .wire_format import detect_wire_format, detect_wire_format_bytes
from .base import (
    EVAL_BACKEND_DEQUANT_REF,
    EVAL_BACKEND_ENGINE_LOGITS,
    VALID_EVAL_BACKENDS,
    AdapterSpec,
    QuantAdapter,
)
from .exl3_adapter import EXL3Adapter, exl3_runtime_available
from .gguf_adapter import (
    ENGINE_VS_REF_SANITY_MAX_NATS,
    SUPPORTED_PYTHON_GGML_TYPES,
    GGUFAdapter,
    LlamaCppLogitDumper,
    dequantize_gguf_tensor,
    needs_engine_fallback,
)
from .mlx_adapter import MLXAdapter, dequant_mlx_affine, is_mlx_checkpoint, unpack_mlx_bits
from .hf_quant_adapter import (
    HFQuantAdapter,
    RemoteSafetensorsPool,
    dequant_awq_int4,
    dequant_block_fp8,
    dequant_nvfp4,
)


def resolve_adapter(
    source: Path | str,
    *,
    is_hf_repo: bool = False,
    revision: str = "main",
    variant: str | None = None,
    kv_cache_dtype: str = "bf16",
    engram_dtype: str = "bf16",
    visibility: str = "public",
    dequant_fn: Any = None,
) -> QuantAdapter:
    """Auto-detect checkpoint wire format and instantiate the matching QuantAdapter."""
    probe = detect_wire_format(source, is_hf_repo=is_hf_repo, revision=revision, variant=variant)
    wire = probe["wire_format"]
    if wire == "gguf":
        if is_hf_repo:
            raise ValueError("GGUFAdapter expects local GGUF file(s); inspect remotely via inspect_quant.py first.")
        return GGUFAdapter(
            source,
            variant=variant,
            kv_cache_dtype=kv_cache_dtype,
            engram_dtype=engram_dtype,
            visibility=visibility,
        )
    if wire == "safetensors":
        if not is_hf_repo:
            from ..inspect_quant import local_files, select_safetensors

            if is_mlx_checkpoint(source, variant):
                return MLXAdapter(source, variant=variant, dequant_fn=dequant_fn, kv_cache_dtype=kv_cache_dtype,
                                  engram_dtype=engram_dtype, visibility=visibility)
            raw, _ = select_safetensors(local_files(source), variant)
            suffixed_trellis = [k for k in raw if ".trellis." in k]
            if suffixed_trellis:
                raise ValueError(
                    f"Unsupported suffixed trellis checkpoint variant ({suffixed_trellis[0]!r}); "
                    "no reference safetensors decoder available"
                )
            if any(k.endswith(".trellis") for k in raw):
                return EXL3Adapter(source, variant=variant, dequant_fn=dequant_fn,
                                   kv_cache_dtype=kv_cache_dtype, engram_dtype=engram_dtype,
                                   visibility=visibility)
        return HFQuantAdapter(
            source,
            is_hf_repo=is_hf_repo,
            revision=probe.get("revision") or revision,
            variant=variant,
            kv_cache_dtype=kv_cache_dtype,
            engram_dtype=engram_dtype,
            visibility=visibility,
        )
    raise ValueError(f"Unsupported checkpoint wire format {wire!r} for {source!r}")


__all__ = [
    "AdapterSpec",
    "ENGINE_VS_REF_SANITY_MAX_NATS",
    "EVAL_BACKEND_DEQUANT_REF",
    "EVAL_BACKEND_ENGINE_LOGITS",
    "EXL3Adapter",
    "GGUFAdapter",
    "HFQuantAdapter",
    "LlamaCppLogitDumper",
    "MLXAdapter",
    "QuantAdapter",
    "RemoteSafetensorsPool",
    "SUPPORTED_PYTHON_GGML_TYPES",
    "VALID_EVAL_BACKENDS",
    "dequant_awq_int4",
    "dequant_block_fp8",
    "dequant_mlx_affine",
    "dequant_nvfp4",
    "dequantize_gguf_tensor",
    "detect_wire_format",
    "detect_wire_format_bytes",
    "exl3_runtime_available",
    "is_mlx_checkpoint",
    "needs_engine_fallback",
    "resolve_adapter",
    "unpack_mlx_bits",
]

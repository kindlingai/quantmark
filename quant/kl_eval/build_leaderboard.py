#!/usr/bin/env python3
"""1-command QuantMark v1.0 open leaderboard + Pareto frontier + @2x card builder.

Auto-discovers every completed `<arm>` directory containing `scores/summary.json`,
optional community submission JSONs under `--submissions-dir`, and every paired diff
`compare_*.json` under `--results-dir`. Computes per-model Effective BPW Pareto
frontiers + `delta_bpw_eq`, renders `@2x` Retina summary PNG cards via `render_card.py`,
writes normalized `data/leaderboard.json`, and generates a clean, minimal, open
QuantMark leaderboard UI (simple front end, full 10-domain + compare + technical
appendix details in the back).

Default mode builds a private preview (bannered DO NOT PUBLISH).
Pass `--public` to export a scrubbed public-release bundle that excludes internal
methods and passes public hygiene checks with 0 violations.

CLI:
    python3 quant/kl_eval/build_leaderboard.py --public --out-dir results/public-leaderboard
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# Support both `python3 quant/kl_eval/build_leaderboard.py` and `python3 -m quant.kl_eval.build_leaderboard`
if __package__:
    from . import compare_kl as ckl
    from . import render_card as rc
    from . import seo_and_agents as saa
    from . import validate_submission as vs
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import compare_kl as ckl
    import render_card as rc
    import seo_and_agents as saa
    import validate_submission as vs

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_OUT_DIR = DEFAULT_RESULTS_DIR / "hub-leaderboard"
DEFAULT_ASSETS_SRC = REPO_ROOT / "sites" / "kindling" / "assets"
PUBLISHED_BOARD = REPO_ROOT / "site" / "data" / "leaderboard.json"

FAMILY_BUCKET_MAP = {
    "qwen4": ("qwen4", "Qwen4-35B-A3B", "Qwen4-35B-A3B"),
    "qwen4-35b-a3b": ("qwen4", "Qwen4-35B-A3B", "Qwen4-35B-A3B"),
    "ds41": ("ds41", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1214"),
    "ds4.1": ("ds41", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1214"),
    "deepseek-v4.1-flash-1214": ("ds41", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1214"),
    "glm53": ("glm53", "GLM-5.3-Flash", "GLM-5.3-Flash"),
    "glm-5.3-flash": ("glm53", "GLM-5.3-Flash", "GLM-5.3-Flash"),
    "glm54": ("glm54", "GLM-5.4", "GLM-5.4"),
    "glm-5.4": ("glm54", "GLM-5.4", "GLM-5.4"),
    "glm5.4": ("glm54", "GLM-5.4", "GLM-5.4"),
    "glm_5.4": ("glm54", "GLM-5.4", "GLM-5.4"),
    "glm-5.4-bf16": ("glm54", "GLM-5.4", "GLM-5.4"),
    "glm53-full": ("glm53-full", "GLM-5.3", "GLM-5.3"),
    "glm-5.3": ("glm53-full", "GLM-5.3", "GLM-5.3"),
    "qwen3.8-27b": ("qwen38", "Qwen3.8-27B", "Qwen3.8-27B"),
    "qwen38": ("qwen38", "Qwen3.8-27B", "Qwen3.8-27B"),
    "kimi": ("kimi", "Kimi-K3.1-Pro", "Kimi-K3.1-Pro"),
    "kimi-k3.1-pro": ("kimi", "Kimi-K3.1-Pro", "Kimi-K3.1-Pro"),
    "mistral5-nano": ("mistral5-nano", "Mistral-5-Nano-95B", "Mistral-5-Nano-95B"),
    "mistral5_nano": ("mistral5-nano", "Mistral-5-Nano-95B", "Mistral-5-Nano-95B"),
    "mistral-5-nano": ("mistral5-nano", "Mistral-5-Nano-95B", "Mistral-5-Nano-95B"),
    "mistral-5-nano-95b": ("mistral5-nano", "Mistral-5-Nano-95B", "Mistral-5-Nano-95B"),
    "nemochonk-nano": ("mistral5-nano", "Mistral-5-Nano-95B", "Mistral-5-Nano-95B"),
    "mistral5-flash": ("mistral5-flash", "Mistral-5-Flash-422B", "Mistral-5-Flash-422B"),
    "mistral-5-flash": ("mistral5-flash", "Mistral-5-Flash-422B", "Mistral-5-Flash-422B"),
    "gemma4": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma-4": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma4-26b": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma4_26b": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma-4-26b-a4b": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma-4-26b-a4b-it": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma4-31b": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "gemma4_31b": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "gemma-4-31b": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "gemma-4-31b-it": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "gemma-4-31b-dense": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "muse-glimmer-30b": ("muse-glimmer-30b", "Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B"),
    "muse_glimmer_30b": ("muse-glimmer-30b", "Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B"),
    "muse-glimmer-1.5-30b": ("muse-glimmer-30b", "Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B"),
    "muse-glimmer": ("muse-glimmer-30b", "Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B"),
    "muse_glimmer": ("muse-glimmer-30b", "Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B"),
    "llama4": ("llama4", "Llama-4-Scout", "Llama-4-Scout"),
    "qwen3.5": ("qwen35", "Qwen3.5-72B", "Qwen3.5-72B"),
    "minimax": ("minimax", "MiniMax-M2.5", "MiniMax-M2.5"),
    "inkling2": ("inkling2", "Inkling-2-Mini", "Inkling-2-Mini"),
    "inkling-2-mini": ("inkling2", "Inkling-2-Mini", "Inkling-2-Mini"),
}

MODEL_TEACHER_INFO: dict[str, dict[str, str]] = {
    "qwen4": {
        "display_name": "Qwen4-35B-A3B",
        "short_name": "Qwen4-35B-A3B",
        "teacher_repo": "Qwen/Qwen4-35B-A3B",
        "teacher_precision": "Native BF16",
        "offload_storage": "ram",
        "arch_summary": "35B MoE (3B active, 256 experts + Per-Layer Embedding table)",
        "explainer": (
            "Scored token-for-token against native BF16 Qwen/Qwen4-35B-A3B teacher logits across "
            "the frozen QuantMark v1.0 suite (6 core + 4 held-out canary domains, 32K long-context, "
            "and the fast_core 10-domain prefix of full_standard). Lower Macro KL "
            "(higher Fidelity %) means closer agreement with the full-precision teacher."
        ),
    },
    "ds41": {
        "display_name": "DeepSeek-V4.1-Flash-1214",
        "short_name": "DeepSeek-V4.1-Flash",
        "teacher_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "teacher_precision": "Native FP8/FP4 (BF16 compute)",
        "offload_storage": "nvme",
        "arch_summary": "Sparse MoE + NVMe-streamed Engram table (40 layers)",
        "explainer": (
            "Scored token-for-token against native FP8/FP4 DeepSeek-V4.1-Flash-1214 teacher logits "
            "(BF16 compute) across the frozen QuantMark v1.0 suite (~418K 10-domain full_standard "
            "for Macro KL + ~737K separate long_32k = ~1.15M full_release, plus fast_core prefix). "
            "Lower Macro KL (higher Fidelity %) indicates closer teacher fidelity."
        ),
    },
    "glm53": {
        "display_name": "GLM-5.3-Flash",
        "short_name": "GLM-5.3-Flash",
        "teacher_repo": "zai-org/GLM-5.3-Flash-BF16",
        "teacher_precision": "Native BF16",
        "arch_summary": "Hybrid MoE teacher",
        "explainer": (
            "Scored token-for-token against native BF16 zai-org/GLM-5.3-Flash-BF16 teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard. "
            "Lower Macro KL (higher Fidelity %) means closer teacher agreement."
        ),
    },
    "glm54": {
        "display_name": "GLM-5.4",
        "short_name": "GLM-5.4",
        "teacher_repo": "zai-org/GLM-5.4-BF16",
        "teacher_precision": "Native BF16",
        "arch_summary": "743B looped sparse MoE (78 physical layers, 28 looped x2 = 106 stages, 256 experts)",
        "explainer": (
            "Scored token-for-token against native BF16 zai-org/GLM-5.4-BF16 teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard. "
            "Lower Macro KL (higher Fidelity %) means closer teacher agreement."
        ),
    },
    "qwen38": {
        "display_name": "Qwen3.8-27B",
        "short_name": "Qwen3.8-27B",
        "teacher_repo": "Qwen/Qwen3.8-27B",
        "teacher_precision": "Native BF16",
        "arch_summary": "27B dense transformer",
        "explainer": (
            "Scored token-for-token against native BF16 Qwen/Qwen3.8-27B teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "kimi": {
        "display_name": "Kimi-K3.1-Pro",
        "short_name": "Kimi-K3.1-Pro",
        "teacher_repo": "moonshotai/Kimi-K3.1-Pro",
        "teacher_precision": "Native FP8 / BF16",
        "arch_summary": "Large sparse MoE teacher",
        "explainer": (
            "Scored token-for-token against native moonshotai/Kimi-K3.1-Pro teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "glm53-full": {
        "display_name": "GLM-5.3",
        "short_name": "GLM-5.3",
        "teacher_repo": "zai-org/GLM-5.3",
        "teacher_precision": "Native BF16 / FP8",
        "arch_summary": "Flagship MoE teacher",
        "explainer": (
            "Scored token-for-token against native zai-org/GLM-5.3 teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "mistral5-nano": {
        "display_name": "Mistral-5-Nano-95B",
        "short_name": "Mistral-5-Nano",
        "teacher_repo": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "teacher_precision": "Native FP8 + MXFP4 (BF16 compute)",
        "arch_summary": "95B-A7B hybrid GDP + DSA sparse MoE",
        "explainer": (
            "Scored token-for-token against native FP8+MXFP4 mistralai/NemoChonk-Nano-95B-A7B-Preview (BF16 compute) teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "mistral5-flash": {
        "display_name": "Mistral-5-Flash-422B",
        "short_name": "Mistral-5-Flash",
        "teacher_repo": "mistralai/Mistral-5-Flash-422B",
        "teacher_precision": "Native FP8 / BF16",
        "arch_summary": "422B sparse MoE teacher",
        "explainer": (
            "Scored token-for-token against native Mistral-5-Flash-422B teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "gemma4-26b": {
        "display_name": "Gemma-4-26B-A4B",
        "short_name": "Gemma-4-26B-A4B",
        "teacher_repo": "google/gemma-4-26B-A4B-it",
        "teacher_precision": "Native BF16",
        "arch_summary": "26B-A4B MoE teacher",
        "explainer": (
            "Scored token-for-token against native BF16 google/gemma-4-26B-A4B-it teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "gemma4-31b": {
        "display_name": "Gemma-4-31B",
        "short_name": "Gemma-4-31B",
        "teacher_repo": "google/gemma-4-31B-it",
        "teacher_precision": "Native BF16",
        "arch_summary": "31B dense transformer",
        "explainer": (
            "Scored token-for-token against native BF16 google/gemma-4-31B-it teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "muse-glimmer-30b": {
        "display_name": "Muse-Glimmer-1.5-30B",
        "short_name": "Muse-Glimmer-1.5-30B",
        "teacher_repo": "meta-models/Muse-Glimmer-1.5-30B",
        "teacher_precision": "Native BF16",
        "arch_summary": "27.9B dense transformer (52L, 3:1 SWA-2048 + full attention)",
        "explainer": (
            "Scored token-for-token against native BF16 meta-models/Muse-Glimmer-1.5-30B teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
}

# Verified official base checkpoint reference lines (from HF safetensors headers)
# and per-model default Sweet Spot view bounds.
MODEL_OFFICIAL_REFS: dict[str, dict[str, Any]] = {
    "qwen4": {
        "top_line": {
            "label": "Official BF16",
            "repo": "Qwen/Qwen4-35B-A3B",
            "precision": "BF16",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": {
            "label": "Official FP8",
            "repo": "Qwen/Qwen4-35B-A3B-FP8",
            "revision": "96ea0a8503",
            "precision": "FP8",
            "gpu_vram_gib": 36.912,
            "total_footprint_gib": 56.025,
            "gpu_bpw": 9.049,
            "total_bpw": 8.430,
        },
    },
    "qwen38": {
        "top_line": {
            "label": "Official BF16",
            "repo": "Qwen/Qwen3.8-27B",
            "precision": "BF16",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": {
            "label": "Official FP8",
            "repo": "Qwen/Qwen3.8-27B-FP8",
            "revision": "c3a462cc3d",
            "precision": "FP8",
            "gpu_vram_gib": 28.303,
            "total_footprint_gib": 28.303,
            "gpu_bpw": 8.863,
            "total_bpw": 8.863,
        },
    },
    "glm53": {
        "top_line": {
            "label": "Official BF16",
            "repo": "zai-org/GLM-5.3-Flash-BF16",
            "precision": "BF16",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": {
            "label": "Official FP8",
            "repo": "zai-org/GLM-5.3-Flash",
            "revision": "46a050bec1",
            "precision": "FP8",
            "gpu_vram_gib": 305.79,
            "total_footprint_gib": 305.79,
            "gpu_bpw": 8.189,
            "total_bpw": 8.189,
        },
    },
    "glm54": {
        "top_line": {
            "label": "Official BF16",
            "repo": "zai-org/GLM-5.4-BF16",
            "precision": "BF16",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": {
            "label": "Official FP8",
            "repo": "zai-org/GLM-5.4",
            "revision": "e123c583d8",
            "precision": "FP8",
            "gpu_vram_gib": 715.79,
            "total_footprint_gib": 715.79,
            "gpu_bpw": 8.271,
            "total_bpw": 8.271,
        },
    },
    "gemma4-26b": {
        "top_line": {
            "label": "Official BF16",
            "repo": "google/gemma-4-26B-A4B-it",
            "precision": "BF16",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": None,
    },
    "gemma4-31b": {
        "top_line": {
            "label": "Official BF16",
            "repo": "google/gemma-4-31B-it",
            "precision": "BF16",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": None,
    },
    "muse-glimmer-30b": {
        "top_line": {
            "label": "Official BF16",
            "repo": "meta-models/Muse-Glimmer-1.5-30B",
            "precision": "BF16",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": None,
    },
    "mistral5-nano": {
        "top_line": {
            "label": "Official Native FP8+MXFP4",
            "repo": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "precision": "Native FP8+MXFP4",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": {
            "label": "Official Native FP8+MXFP4",
            "repo": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "revision": "734979ee6f",
            "precision": "Native FP8+MXFP4",
            "gpu_vram_gib": 54.078,
            "total_footprint_gib": 54.078,
            "gpu_bpw": 4.880,
            "total_bpw": 4.880,
        },
    },
    "ds41": {
        "top_line": {
            "label": "Official Native FP8/FP4",
            "repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "precision": "Native FP8/FP4",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": {
            "label": "Official Native FP8/FP4",
            "repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "revision": "1589ebaad3",
            "precision": "Native FP8/FP4",
            "gpu_vram_gib": 277.822,
            "total_footprint_gib": 466.949,
            "gpu_bpw": 4.324,
            "total_bpw": 5.359,
        },
    },
}

DEFAULT_SWEET_SPOT_SPEC: dict[str, Any] = {
    "mode": "bpw",
    "max_gpu_bpw": 6.0,
    "min_fidelity_pct": 80.0,
    "rule_text": "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8/FP8 and broken ultra-low-bit quants)",
}

MODEL_SWEET_SPOT: dict[str, dict[str, Any]] = {
    "qwen4": {
        "mode": "bpw",
        "max_gpu_bpw": 6.0,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8/FP8 and broken ultra-low-bit quants)",
    },
    "qwen38": {
        "mode": "bpw",
        "max_gpu_bpw": 6.0,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8/FP8 and broken ultra-low-bit quants)",
    },
    "glm53": {
        "mode": "bpw",
        "max_gpu_bpw": 6.0,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8/FP8 and broken ultra-low-bit quants)",
    },
    "glm54": {
        "mode": "bpw",
        "max_gpu_bpw": 6.0,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8/FP8 and broken ultra-low-bit quants)",
    },
    "gemma4-26b": {
        "mode": "bpw",
        "max_gpu_bpw": 6.0,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8 and broken ultra-low-bit quants)",
    },
    "gemma4-31b": {
        "mode": "bpw",
        "max_gpu_bpw": 6.0,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8 and broken ultra-low-bit quants)",
    },
    "muse-glimmer-30b": {
        "mode": "bpw",
        "max_gpu_bpw": 6.0,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8 and broken ultra-low-bit quants)",
    },
    "mistral5-nano": {
        "mode": "ratio_of_base",
        "max_base_ratio": 0.90,
        "max_gpu_vram_gib": 48.67,
        "max_gpu_bpw": 4.392,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 90% of Official Native FP8+MXFP4 decoder (<= 48.7 GiB / <= 4.39 bpw) and >= 80% fidelity",
    },
    "ds41": {
        "mode": "ratio_of_base",
        "max_base_ratio": 0.90,
        "max_gpu_vram_gib": 250.04,
        "max_gpu_bpw": 3.892,
        "min_fidelity_pct": 80.0,
        "rule_text": "<= 90% of Official Native FP8/FP4 decoder (<= 250.0 GiB GPU / <= 3.89 bpw) and >= 80% fidelity",
    },
}


def _model_official_refs(family_key: str, teacher_repo: str, teacher_prec: str) -> dict[str, Any]:
    ref = MODEL_OFFICIAL_REFS.get(family_key)
    if ref is not None:
        return {
            "top_line": dict(ref["top_line"]) if ref.get("top_line") else None,
            "vertical_ref": dict(ref["vertical_ref"]) if ref.get("vertical_ref") else None,
        }
    return {
        "top_line": {
            "label": f"Official {teacher_prec}" if teacher_prec else "Official Base Teacher",
            "repo": teacher_repo,
            "precision": teacher_prec or "Native BF16",
            "fidelity_pct": 100.0,
            "kl": 0.0,
        },
        "vertical_ref": None,
    }


# Factual BF16 KV cache geometry per model family (used for real usable VRAM & 128K min context gating).
# "published" = verified from published recipe BF16 KV measurements; "estimated" = derived from pinned HF config.json;
# any family not listed falls back to "unknown" (never assumes 0 bytes/token).
MODEL_KV_SPECS: dict[str, dict[str, Any]] = {
    "qwen4": {
        "bytes_per_token_bf16": 23692.0,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 1048576,
        "source": "published",
        "source_label": "Published BF16 KV (23,692 B/tok)",
    },
    "ds41": {
        "bytes_per_token_bf16": 3200.0,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 1048576,
        "source": "published",
        "source_label": "Published BF16 KV (3,200 B/tok)",
    },
    "glm53": {
        "bytes_per_token_bf16": 11969.0,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 1048576,
        "source": "published",
        "source_label": "Published BF16 KV (11,969 B/tok)",
    },
    "glm54": {
        "bytes_per_token_bf16": 95232.0,
        "fixed_swa_bytes": 4128768,
        "native_max_ctx": 1048576,
        "source": "estimated",
        "source_label": "Estimated from HF config.json BF16 KV (95,232 B/tok MLA + 21 full indexers + 0.004 GiB Cycle-1 SWA-128)",
    },
    "glm53-full": {
        "bytes_per_token_bf16": 95233.0,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 163840,
        "source": "published",
        "source_label": "Published BF16 KV (95,233 B/tok)",
    },
    "mistral5-nano": {
        "bytes_per_token_bf16": 10240.0,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 1048576,
        "source": "published",
        "source_label": "Published BF16 KV (10,240 B/tok)",
    },
    "mistral5-flash": {
        "bytes_per_token_bf16": 15360.0,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 1048576,
        "source": "published",
        "source_label": "Published BF16 KV (15,360 B/tok)",
    },
    "muse-glimmer-30b": {
        "bytes_per_token_bf16": 3980.0625,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 1048576,
        "source": "published",
        "source_label": "Published BF16 KV (3,980 B/tok)",
    },
    "qwen38": {
        "bytes_per_token_bf16": 69632.0,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 262144,
        "source": "published",
        "source_label": "Published BF16 KV (69,632 B/tok)",
    },
    "kimi": {
        "bytes_per_token_bf16": 33793.0,
        "fixed_swa_bytes": 0,
        "native_max_ctx": 262144,
        "source": "published",
        "source_label": "Published BF16 KV (33,793 B/tok)",
    },
    "gemma4-26b": {
        "bytes_per_token_bf16": 10240.0,
        "fixed_swa_bytes": 209715200,
        "native_max_ctx": 262144,
        "source": "estimated",
        "source_label": "Estimated from HF config.json BF16 KV (10,240 B/tok global k=v + 0.20 GiB SWA-1024)",
    },
    "gemma4-31b": {
        "bytes_per_token_bf16": 40960.0,
        "fixed_swa_bytes": 838860800,
        "native_max_ctx": 262144,
        "source": "estimated",
        "source_label": "Estimated from HF config.json BF16 KV (40,960 B/tok global k=v + 0.78 GiB SWA-1024)",
    },
}


def _model_kv_spec(family_key: str) -> dict[str, Any]:
    spec = MODEL_KV_SPECS.get(family_key)
    if spec is not None:
        return dict(spec)
    return {
        "bytes_per_token_bf16": None,
        "fixed_swa_bytes": 0,
        "native_max_ctx": None,
        "source": "unknown",
        "source_label": "KV geometry not published (unknown)",
    }


def _model_sweet_spot_spec(family_key: str) -> dict[str, Any]:
    return dict(MODEL_SWEET_SPOT.get(family_key, DEFAULT_SWEET_SPOT_SPEC))


def _is_arm_in_sweet_spot(arm: dict[str, Any], spec: dict[str, Any]) -> bool:
    sl = arm.get("full") or arm.get("fast")
    min_fid = spec.get("min_fidelity_pct")
    if min_fid is not None:
        fid = sl.get("fidelity_pct") if isinstance(sl, dict) else None
        if fid is not None:
            try:
                if float(fid) < float(min_fid) - 1e-9:
                    return False
            except (TypeError, ValueError):
                pass
    mode = str(spec.get("mode") or "bpw")
    if mode == "ratio_of_base":
        max_vram = spec.get("max_gpu_vram_gib")
        vram = arm.get("gpu_vram_gib")
        if vram is None:
            vram = arm.get("disk_size_gib")
        if max_vram is not None and vram is not None:
            try:
                if float(vram) > float(max_vram) + 1e-9:
                    return False
            except (TypeError, ValueError):
                pass
            return True
    max_bpw = spec.get("max_gpu_bpw")
    if max_bpw is not None:
        bpw = arm.get("gpu_bpw")
        if bpw is None:
            bpw = arm.get("bpw_for_plot")
        if bpw is None:
            bpw = arm.get("effective_bpw")
        if bpw is not None:
            try:
                if float(bpw) > float(max_bpw) + 1e-9:
                    return False
            except (TypeError, ValueError):
                pass
    return True

DEFAULT_MODEL_TABS = ("qwen4", "qwen38", "ds41", "glm53", "glm54", "gemma4-26b", "gemma4-31b", "muse-glimmer-30b", "kimi", "glm53-full", "mistral5-nano", "mistral5-flash")

# Kindling AI brand SVGs (embedded fallbacks keep standalone public exports 100% self-contained)
KINDLING_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#16130F"/>'
    '<g transform="translate(3 3) scale(0.216667)">'
    '<path d="M13 40 V26 L26 13 H40 M80 13 H94 L107 26 V40 M107 80 V94 L94 107 H80 M40 107 H26 L13 94 V80" '
    'fill="none" stroke="#F2EDE4" stroke-width="10.5" stroke-linecap="square" stroke-linejoin="miter"/>'
    '<path d="M61.14 29.08 L75.96 53.02 L82.80 71.26 L60.00 90.64 L37.20 71.26 L40.62 49.60 L53.16 59.86Z" fill="#FF6B1A"/>'
    '<path d="M60.00 56.44 L71.40 71.83 L60.00 87.22 L48.60 71.83Z" fill="#FFC24A"/>'
    "</g></svg>"
)

KINDLING_LOCKUP_ON_DARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="534.3" height="120" viewBox="0 0 534.3 120"><defs>'
    '<linearGradient id="k-tongue" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#FFC24A"/><stop offset="1" stop-color="#FF6B1A"/></linearGradient>'
    '<linearGradient id="k-flame-l" x1="0.2" y1="0" x2="0.8" y2="1">'
    '<stop offset="0" stop-color="#FFF6E3"/><stop offset="0.35" stop-color="#FFC24A"/>'
    '<stop offset="1" stop-color="#FF6B1A"/></linearGradient>'
    '<linearGradient id="k-flame-r" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#FF6B1A"/><stop offset="0.6" stop-color="#E11D48"/>'
    '<stop offset="1" stop-color="#9A1634"/></linearGradient>'
    '<linearGradient id="k-flame-core" x1="0.5" y1="0" x2="0.5" y2="1">'
    '<stop offset="0" stop-color="#FFF6E3"/><stop offset="0.65" stop-color="#FFC24A"/>'
    '<stop offset="1" stop-color="#FF6B1A"/></linearGradient></defs><g>'
    '<path d="M13 40 V26 L26 13 H40 M80 13 H94 L107 26 V40 M107 80 V94 L94 107 H80 M40 107 H26 L13 94 V80" '
    'fill="none" stroke="#F2EDE4" stroke-width="8.5" stroke-linecap="square" stroke-linejoin="miter"/>'
    '<path d="M40.96 49.80 L53.28 59.88 L60.00 90.12 L37.60 71.08Z" fill="url(#k-tongue)"/>'
    '<path d="M61.12 29.64 L53.28 59.88 L60.00 90.12Z" fill="url(#k-flame-l)"/>'
    '<path d="M61.12 29.64 L75.68 53.16 L82.40 71.08 L60.00 90.12Z" fill="url(#k-flame-r)"/>'
    '<path d="M60.00 56.52 L70.64 71.64 L60.00 86.76 L49.36 71.64Z" fill="url(#k-flame-core)"/></g><g>'
    '<path transform="translate(144.00 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 14.55L6.20 14.55L19.25 0.00L26.30 0.00L10.50 17.25L26.85 35.00L19.60 35.00L6.20 20.15L5.40 20.15L5.40 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(186.90 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(211.60 42.50)" d="M0.00 35.00L0.00 0.00L10.40 0.00L19.90 31.40L20.70 31.40L20.70 0.00L26.05 0.00L26.05 35.00L15.65 35.00L6.15 3.55L5.35 3.55L5.35 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(255.65 42.50)" d="M0.00 35.00L0.00 30.20L4.75 30.20L4.75 4.80L0.00 4.80L0.00 0.00L14.00 0.00Q20.95 0.00 24.70 3.55Q28.45 7.10 28.45 14.25L28.45 20.80Q28.45 27.95 24.70 31.48Q20.95 35.00 14.00 35.00ZM10.15 30.10L14.05 30.10Q23.05 30.10 23.05 20.95L23.05 14.05Q23.05 4.95 14.05 4.95L10.15 4.95Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(302.20 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 30.10L22.25 30.10L22.25 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(340.20 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(364.90 42.50)" d="M0.00 35.00L0.00 0.00L10.40 0.00L19.90 31.40L20.70 31.40L20.70 0.00L26.05 0.00L26.05 35.00L15.65 35.00L6.15 3.55L5.35 3.55L5.35 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(409.35 42.50)" d="M13.05 35.70Q9.30 35.70 6.35 34.08Q3.40 32.45 1.70 29.30Q0.00 26.15 0.00 21.60L0.00 13.40Q0.00 6.55 3.75 2.93Q7.50 -0.70 13.90 -0.70Q20.20 -0.70 23.60 2.73Q27.00 6.15 27.00 11.90L27.00 12.15L21.65 12.15L21.65 11.75Q21.65 8.50 19.75 6.33Q17.85 4.15 13.90 4.15Q9.90 4.15 7.65 6.58Q5.40 9.00 5.40 13.30L5.40 21.70Q5.40 26.00 7.65 28.45Q9.90 30.90 13.95 30.90Q17.95 30.90 19.80 28.73Q21.65 26.55 21.65 23.00L21.65 22.35L12.25 22.35L12.25 17.70L27.00 17.70L27.00 35.00L22.00 35.00L22.00 31.45L21.20 31.45Q20.75 32.40 19.88 33.40Q19.00 34.40 17.38 35.05Q15.75 35.70 13.05 35.70Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(470.75 42.50)" d="M0.00 35.00L9.95 0.00L19.45 0.00L29.40 35.00L23.85 35.00L21.55 26.75L7.85 26.75L5.55 35.00ZM9.20 21.75L20.20 21.75L15.10 3.35L14.30 3.35Z" fill="#FF6B1A" fill-rule="evenodd"/>'
    '<path transform="translate(516.90 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 35.00Z" fill="#FF6B1A" fill-rule="evenodd"/>'
    "</g></svg>"
)
FALLBACK_FAVICON_SVG = KINDLING_FAVICON_SVG


_QAT_ARM_RE = re.compile(r"(?:^|[^a-z0-9])qat(?:[^a-z0-9]|$)", re.IGNORECASE)


def _activation_quant_label(fmt: str, hf_repo: str = "") -> str:
    f = str(fmt or "").strip().lower()
    if f == "bf16":
        return "Native BF16"
    if f in ("fp8-fp4", "fp8_fp4"):
        return "Native FP8/FP4 (BF16 compute)"
    if f in ("fp8-mxfp4", "fp8_mxfp4"):
        return "Native FP8+MXFP4 (BF16 compute)"
    if f == "nvfp4":
        return "W4A4 (FP4 acts)"
    if f == "mxfp4":
        # MXFP4 ships with FP8 acts (MXFP4xFP8) or FP4 acts; only label W4A8 when the repo name says so.
        return "W4A8 (FP8 acts)" if "mxfp4xfp8" in str(hf_repo or "").lower() else "W4 (acts: see model card)"
    if f == "int8":
        return "W8 (acts: see model card)"  # INT8 checkpoints ship as W8A16 or W8A8
    return "W*A16 (BF16 acts)"


def _is_qat_arm(slug: str, arm_name: str = "", display_label: str = "") -> bool:
    return bool(_QAT_ARM_RE.search(f"{slug} {arm_name} {display_label}"))


def _normalize_provider(prov: str, fmt: str = "") -> str:
    """Merge fragmented provider aliases into canonical leaderboard provider names (P2-2)."""
    p = (prov or "").strip()
    if not p:
        return ""
    low = p.lower()
    fmt_low = (fmt or "").strip().lower()
    if low in ("kindling", "kindling ai") and "exlr8" in fmt_low:
        return "EXLR8"
    if low in ("peasantsmith (maya)", "maya"):
        return "peasantsmith"
    if low == "atomicchat (gsq-rco)":
        return "AtomicChat"
    if low == "sage rexl3":
        return "vcruz305"
    if low == "inferencerlabs":
        return "InferencerLabs"
    if low == "nvidia":
        return "NVIDIA"
    return p


def infer_provider(arm_name: str, fmt: str = "", explicit: str = "", hf_repo: str = "") -> str:
    """Return a clean neutral provider/method label."""
    if explicit and explicit.strip():
        return _normalize_provider(explicit.strip(), fmt)
    low = f"{arm_name} {hf_repo} {fmt}".lower()
    if "unsloth" in low:
        return "Unsloth"
    if "turboderp" in low:
        return "turboderp"
    if "atomicchat" in low or "atomic" in low:
        return "AtomicChat"
    if "ista" in low or "gsq-rco" in low:
        return "ISTA-DASLab"
    if "bartowski" in low:
        return "Bartowski"
    if "ggml-org" in low or "ggml" in low:
        return "ggml-org"
    if "lmstudio" in low or "lm-studio" in low:
        return "LM Studio"
    if "agentionai" in low:
        return "AgentionAI"
    if "byteshape" in low:
        return "ByteShape"
    if "mudler" in low:
        return "mudler"
    if "google-qat" in low or "google_qat" in low or low.startswith("google/") or " google/" in low:
        return "Google"
    if "redhat" in low:
        return "RedHatAI"
    repo_low = (hf_repo or "").strip().lower()
    if repo_low.startswith(("meta-models/", "meta-llama/")) or (
        not repo_low and re.search(r"(?:^|[-_\s])meta(?:[-_\s]|$)", (arm_name or "").lower())
    ):
        return "Meta"
    if "nvidia" in low or "nvfp4" in low:
        return "NVIDIA"
    if "official-fp8" in low or "official_fp8" in low:
        return "Official FP8"
    if "antirez" in low or "dwarfstar" in low:
        return "DwarfStar"
    if "maya" in low or "peasantsmith" in low:
        return "peasantsmith"
    if "morrowmake" in low:
        return "Morrowmake"
    if "radbrad86" in low or "alphacentauri" in low:
        return "AlphaCentauri"
    if "aktor-lab" in low or "aktor_lab" in low:
        return "aktor-lab"
    if "launch80" in low:
        return "Launch80"
    if "adrienbrault" in low:
        return "AdrienBrault"
    if "mountains11" in low:
        return "mountains11"
    if "wrldsuksgo2mars" in low:
        return "wrldsuksgo2mars"
    if "mlx-community" in low or "mlx_community" in low:
        return "MLX Community"
    if "vcruz305" in low or "rexl3" in low or "sage" in low:
        return "vcruz305"
    if "exlr8" in low:
        return "EXLR8"
    # Before falling back to generic format labels (e.g. MLX/EXL3/GGUF),
    # preserve the HuggingFace repo owner when an owner/repo is provided.
    repo_candidate = (hf_repo or "").strip()
    if "/" not in repo_candidate:
        first_tok = (arm_name or "").strip().split()[0] if (arm_name or "").strip() else ""
        if "/" in first_tok and not first_tok.startswith("/"):
            repo_candidate = first_tok
    if "/" in repo_candidate:
        owner = repo_candidate.split("/", 1)[0].strip()
        if owner and owner.lower() not in ("mlx-community", "mlx_community"):
            return _normalize_provider(owner, fmt)
    if "mlx" in low:
        return "MLX Community"
    if "exl3" in low:
        return "EXL3"
    if "gguf" in low:
        return "GGUF"
    if "awq" in low:
        return "AWQ"
    if "fp8" in low:
        return "FP8"
    return _normalize_provider((fmt or "Other").upper(), fmt)


def clean_format_label(raw_fmt: str) -> str:
    s = (raw_fmt or "quant").strip().lower()
    if s == "bf16":
        return "BF16"
    if s in ("fp8-fp4", "fp8_fp4", "fp8/fp4"):
        return "FP8/FP4"
    if s in ("fp8-mxfp4", "fp8_mxfp4", "fp8+mxfp4"):
        return "FP8+MXFP4"
    if s.startswith("exlr8"):
        return "EXLR8"
    if "gguf" in s:
        return "GGUF"
    if "exl3" in s:
        return "EXL3"
    if "nvfp4" in s:
        return "NVFP4"
    if "fp8" in s:
        return "FP8"
    if "awq" in s:
        return "AWQ"
    if "mlx" in s:
        return "MLX"
    if "fitq2" in s:
        return "FITQ2"
    if "fitqp" in s:
        return "FITQp"
    if "fitq" in s:
        return "FITQ"
    if s == "ftq" or "ftq" in s:
        return "FTQ"
    if s == "utq" or "utq" in s:
        return "UTQ"
    if s == "stq":
        return "STQ"
    if s in ("int4", "fractional_q4"):
        return "INT4"
    if s == "int8":
        return "INT8"
    return raw_fmt.upper() if raw_fmt else "QUANT"


def _scoring_mode_from_kl_mode(kl_mode: str) -> str:
    return "exact_full_vocab" if str(kl_mode or "").strip().lower() == "exact_full_vocab" else "topk_lower_bound"


def _slugify_cmd_part(s: str, fallback: str = "item") -> str:
    out = re.sub(r"[^a-z0-9._-]+", "-", str(s or "").strip().lower()).strip("-")
    return out or fallback


def _extract_binding_tokens_sha256(binding: dict[str, Any] | None) -> str:
    """Compute a stable content-only SHA-256 over evaluated token/mask bindings.

    Excludes manifest-level `pack_sha256` and `verified_files` (which change when
    `pack_manifest.json` adds auxiliary slices like `calib_trap`), hashing only the
    evaluated corpus identity: slices, rows, scored_tokens, score/valid masks,
    position buckets, and public_binding token/domain/mask hashes.
    """
    if not isinstance(binding, dict):
        return ""
    pub = binding.get("public_binding")
    sm = str(binding.get("score_mask_sha256") or "").strip().lower()
    vm = str(binding.get("valid_mask_sha256") or "").strip().lower()
    pb = str(binding.get("pos_buckets_sha256") or "").strip().lower()
    if not (sm and vm and pb and isinstance(pub, dict) and pub):
        return ""
    canonical = {
        "slices": sorted(str(s) for s in (binding.get("slices") or [])),
        "rows": int(binding.get("rows") or 0),
        "scored_tokens": int(binding.get("scored_tokens") or 0),
        "score_mask_sha256": sm,
        "valid_mask_sha256": vm,
        "pos_buckets_sha256": pb,
        "public_binding": {str(k): str(v).strip().lower() for k, v in sorted(pub.items())},
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_corpus_tokens_sha256(summary: dict[str, Any]) -> tuple[str, str]:
    """Return `(corpus_tokens_sha256, fast_corpus_tokens_sha256)` from summary bindings."""
    pdb = summary.get("packed_dir_binding") if isinstance(summary.get("packed_dir_binding"), dict) else None
    fcb = summary.get("fast_core_binding") if isinstance(summary.get("fast_core_binding"), dict) else None
    full_tok_sha = _extract_binding_tokens_sha256(pdb)
    fast_tok_sha = _extract_binding_tokens_sha256(fcb)
    return (full_tok_sha or fast_tok_sha), fast_tok_sha


_MULTI_QUANT_REPO_FORMATS = frozenset({"gguf", "exlr8", "exlr8-v2", "rad", "stq"})


def _norm_manifest_id(raw: str, repo: str = "") -> str:
    """Quant label of a file: `Org_Model-Q6_K.gguf` in `x/Model-GGUF` and a bare `Q6_K` both give `q6_k`."""
    s = Path(str(raw or "").strip().lower()).name
    s = re.sub(r"\.(gguf|rad)$", "", s)
    s = re.sub(r"-\d{5}-of-\d{5}$", "", s)
    base = re.sub(r"[-_.](gguf|rad|stq)$", "", repo.strip().lower().split("/")[-1])
    if base and f"{base}-" in s:
        s = s.split(f"{base}-", 1)[1]
    return s


def _verified_supersedes_community(
    comm_rec: dict[str, Any],
    verified_recs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the Verified arm that supersedes `comm_rec`, if any.

    For single-checkpoint repos (EXL3, FP8, NVFP4, FITQ, MLX, AWQ, etc.), a Verified
    arm with identical `(family_key, hf_repo)` supersedes a Community submission
    (matching exact commit SHA when both are pinned, or repo-level supersede).
    For multi-variant container repos (GGUF, EXLR8, RAD), also require matching normalized
    manifest/quant filename so distinct quants in the same repo are never collapsed.
    An exact full-vocab arm of any tier supersedes a top-K row for the same quant.
    """
    c_repo = str(comm_rec.get("hf_repo") or "").strip().lower()
    if not c_repo:
        return None
    c_fam = str(comm_rec.get("family_key") or "").strip().lower()
    c_rev = str(comm_rec.get("revision") or "").strip().lower()
    c_fmt = str(comm_rec.get("format") or "").strip().lower()
    c_man = _norm_manifest_id(str(comm_rec.get("manifest") or ""), c_repo)

    for v in verified_recs:
        if v is comm_rec:
            continue
        is_exact_over_topk = (
            v.get("scoring_mode") == "exact_full_vocab"
            and comm_rec.get("scoring_mode") == "topk_lower_bound"
        )
        is_complete_over_partial = (
            v.get("scoring_mode") == "exact_full_vocab"
            and bool(v.get("suite_complete"))
            and not bool(comm_rec.get("suite_complete"))
        )
        if v.get("trust_tier") != "verified" and not is_exact_over_topk and not is_complete_over_partial:
            continue
        if str(v.get("family_key") or "").strip().lower() != c_fam:
            continue
        v_repo = str(v.get("hf_repo") or "").strip().lower()
        if v_repo != c_repo:
            continue
        v_rev = str(v.get("revision") or "").strip().lower()
        v_fmt = str(v.get("format") or "").strip().lower()
        v_man = _norm_manifest_id(str(v.get("manifest") or ""), v_repo)
        if c_fmt in _MULTI_QUANT_REPO_FORMATS or v_fmt in _MULTI_QUANT_REPO_FORMATS:
            if c_man != v_man:
                continue
            if c_rev and v_rev and c_rev != v_rev:
                continue
            return v
        # Single-checkpoint repo: Verified arm at identical (hf_repo, commit_sha) or identical slug supersedes Community
        c_slug = str(comm_rec.get("slug") or "").strip().lower()
        v_slug = str(v.get("slug") or "").strip().lower()
        if c_rev and v_rev and c_rev != v_rev and (not c_slug or c_slug != v_slug):
            continue
        return v
    return None


def _normalize_repo_and_revision(
    raw_repo: str,
    raw_rev: str = "",
    *extra_revs: str,
    where: str = "arm",
) -> tuple[str, str]:
    """Normalize HuggingFace repo ID and commit revision once, rejecting conflicting non-prefix pins (C12)."""
    repo = _scrub_local_path(raw_repo)
    candidates: list[str] = []
    if "@" in repo:
        base, embedded = repo.split("@", 1)
        repo = base.strip()
        emb = embedded.strip()
        if emb:
            candidates.append(emb)
    for r in (raw_rev, *extra_revs):
        s = _scrub_local_path(str(r or ""))
        if "@" in s:
            s = s.split("@")[-1].strip()
        if s:
            candidates.append(s)
    if not candidates:
        return repo, ""
    uniq_by_low: dict[str, str] = {}
    for c in candidates:
        uniq_by_low.setdefault(c.lower(), c)
    ordered = sorted(uniq_by_low.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    longest_low, longest_orig = ordered[0]
    for clow, corig in ordered[1:]:
        if not longest_low.startswith(clow):
            raise ValueError(
                f"Conflicting revision pins in {where}: {longest_orig!r} vs {corig!r}"
            )
    return repo, longest_orig


def _rank_group_for_arm(rec: dict[str, Any]) -> int:
    """Strict ranking tier: exact 10-domain full (0) > exact 10-domain fast (1) > exact partial (2) > top-K lower bound (3)."""
    if str(rec.get("scoring_mode") or "exact_full_vocab").strip().lower() != "exact_full_vocab":
        return 3
    if rec.get("is_full_10_domain") is False or rec.get("is_primary_ranked") is False:
        return 2
    if rec.get("has_full") is True or isinstance(rec.get("full"), dict):
        return 0
    return 1


def _dominant_token_count(vals: list[int]) -> int | None:
    pos = [int(v) for v in vals if isinstance(v, (int, float)) and int(v) > 0]
    if not pos:
        return None
    counts: dict[int, int] = {}
    for v in pos:
        counts[v] = counts.get(v, 0) + 1
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def build_models_index(
    arm_records: list[dict[str, Any]],
    family_anchors: dict[str, dict[str, str]] | None = None,
    quarantined_arms: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build per-model metadata for the Model Selector and Teacher strip."""
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for a in arm_records:
        by_fam.setdefault(a["family_key"], []).append(a)

    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    canonical_order = list(DEFAULT_MODEL_TABS) + ["gemma4", "llama4", "qwen35", "minimax", "inkling2"]
    ordered_keys = sorted(
        by_fam.keys(),
        key=lambda k: (-len(by_fam[k]), canonical_order.index(k) if k in canonical_order else 99, k),
    )
    for fk in ordered_keys:
        seen.add(fk)
        arms = by_fam[fk]
        reg = MODEL_TEACHER_INFO.get(fk, {})
        sample = arms[0]
        scored_arms = [a for a in arms if (a.get("full") or a.get("fast")) is not None]
        primary_arms = [a for a in scored_arms if a.get("is_primary_ranked")]
        pool = primary_arms if primary_arms else scored_arms
        best = (
            min(
                pool,
                key=lambda a: (
                    _rank_group_for_arm(a),
                    float((a.get("full") or a.get("fast"))["macro_all_kl"]),
                    a["arm"],
                ),
            )
            if pool
            else None
        )
        best_blk = (best.get("full") or best.get("fast")) if best else None
        teacher_repo = sample.get("teacher_repo") or reg.get("teacher_repo") or sample.get("teacher_short") or sample["family_display"]
        src_dt = str(sample.get("teacher_source_checkpoint_dtype") or "").strip()
        comp_dt = str(sample.get("teacher_compute_dtype") or sample.get("teacher_dtype") or "").strip()
        if not src_dt and fk == "ds41":
            src_dt = "fp8/fp4"
        elif not src_dt and fk == "mistral5-nano":
            src_dt = "fp8/mxfp4"
        if fk == "ds41" and src_dt.lower() in ("", "fp8/fp4", "fp8_fp4_official"):
            teacher_prec = reg.get("teacher_precision") or "Native FP8/FP4 (BF16 compute)"
        elif fk == "mistral5-nano" and src_dt.lower() in ("", "fp8/mxfp4", "fp8_mxfp4_official"):
            teacher_prec = reg.get("teacher_precision") or "Native FP8 + MXFP4 (BF16 compute)"
        elif src_dt and comp_dt and src_dt.lower() != comp_dt.lower():
            teacher_prec = f"Native {src_dt.upper()} ({comp_dt.upper()} compute)"
        elif src_dt:
            teacher_prec = f"Native {src_dt.upper()}"
        elif comp_dt:
            low_dt = comp_dt.lower()
            if low_dt == "bf16":
                teacher_prec = "Native BF16"
            elif low_dt == "fp8":
                teacher_prec = "Native FP8"
            elif low_dt == "fp8_fp4_official":
                teacher_prec = "Native FP8/FP4 (BF16 compute)"
            elif low_dt == "fp8_mxfp4_official":
                teacher_prec = "Native FP8 + MXFP4 (BF16 compute)"
            else:
                teacher_prec = comp_dt
        else:
            teacher_prec = reg.get("teacher_precision") or "Native BF16"

        coverage_notes = [str(a.get("coverage_note") or "").strip() for a in arms if str(a.get("coverage_note") or "").strip()]
        model_cov_note = coverage_notes[0] if coverage_notes else ""
        fc_rows_vals = [a.get("fast_core_rows") for a in arms if a.get("fast_core_rows") is not None]
        fc_exp_vals = [a.get("fast_core_expected_rows") for a in arms if a.get("fast_core_expected_rows") is not None]
        model_fc_rows = int(fc_rows_vals[0]) if fc_rows_vals else None
        model_fc_exp = int(fc_exp_vals[0]) if fc_exp_vals else None
        model_suite_complete = all(a.get("suite_complete", True) is not False for a in arms)

        full_tok = _dominant_token_count([a["full"]["scored_tokens"] for a in arms if a.get("full")])
        fast_tok = _dominant_token_count([a["fast"]["scored_tokens"] for a in arms if a.get("fast")])
        proc_tok = _dominant_token_count([a["proc"]["scored_tokens"] for a in arms if a.get("proc")])

        suite_parts: list[str] = []
        if full_tok is not None:
            suite_parts.append(
                f"full_release ({full_tok:,} scored tokens: ~418K 10-domain full_standard Macro KL + ~737K separate long_32k)"
            )
        if fast_tok is not None:
            suite_parts.append(f"fast_core ({fast_tok:,} scored tokens, 10-domain prefix of full_standard)")
        suite_desc = " and ".join(suite_parts) if suite_parts else "the frozen QuantMark v1.0 10-domain corpus (~418K full_standard Macro KL + ~737K separate long_32k; fast_core is a prefix of full_standard)"
        explainer = (
            f"Scored token-for-token against {teacher_prec} {teacher_repo} teacher logits across "
            f"{suite_desc}. Lower Macro KL (higher Fidelity %) means closer teacher agreement."
        )
        verified_arms = [a for a in arms if a.get("trust_tier") == "verified"]
        tok_shas = sorted({str(a.get("corpus_tokens_sha256") or "") for a in verified_arms if a.get("corpus_tokens_sha256")})
        pack_shas = sorted({str(a.get("pack_sha256") or "") for a in verified_arms if a.get("pack_sha256")})
        model_tok_sha = tok_shas[0] if len(tok_shas) == 1 else ""
        corpus_prov_note = ""
        if model_tok_sha and len(pack_shas) > 1:
            short_packs = ", ".join(s[:8] for s in pack_shas)
            corpus_prov_note = (
                f"All {len(verified_arms)} verified arms share identical content-only corpus_tokens_sha256 "
                f"({model_tok_sha[:16]}); pack_sha256 variants ({short_packs}) differ only in pack_manifest.json "
                f"auxiliary file inventory while public+private token IDs, score masks, valid masks, and position buckets are bit-identical."
            )
            for a in verified_arms:
                if not a.get("pack_sha_note"):
                    a["pack_sha_note"] = corpus_prov_note
        sweet_spec = _model_sweet_spot_spec(fk)
        sweet_count = sum(1 for a in arms if _is_arm_in_sweet_spot(a, sweet_spec))
        official_refs = _model_official_refs(fk, teacher_repo, teacher_prec)
        models.append(
            {
                "key": fk,
                "display_name": reg.get("display_name") or sample["family_display"],
                "short_name": reg.get("short_name") or sample["family_short"],
                "teacher_repo": teacher_repo,
                "teacher_precision": teacher_prec,
                "teacher_source_checkpoint_dtype": src_dt,
                "teacher_compute_dtype": comp_dt,
                "coverage_note": model_cov_note,
                "fast_core_rows": model_fc_rows,
                "fast_core_expected_rows": model_fc_exp,
                "suite_complete": model_suite_complete,
                "arch_summary": reg.get("arch_summary") or "",
                "explainer": explainer,
                "status": "active",
                "arms_count": len(arms),
                "sweet_spot_arms_count": sweet_count,
                "sweet_spot": sweet_spec,
                "kv_spec": _model_kv_spec(fk),
                "offload_storage": reg.get("offload_storage"),
                "official_refs": official_refs,
                "providers": sorted({a["provider"] for a in arms}),
                "formats": sorted({a["format_label"] for a in arms}),
                "full_scored_tokens": full_tok,
                "fast_scored_tokens": fast_tok,
                "proc_scored_tokens": proc_tok,
                "corpus_tokens_sha256": model_tok_sha,
                "pack_sha256_variants": pack_shas,
                "corpus_provenance_note": corpus_prov_note,
                "best_macro_kl": best_blk["macro_all_kl"] if best_blk else None,
                "best_fidelity_pct": best_blk["fidelity_pct"] if best_blk else None,
                "best_arm": best["arm"] if best else None,
                "best_scoring_mode": best.get("scoring_mode") if best else None,
                "benchmax_anchor": (family_anchors or {}).get(fk, {}).get("slug"),
                "benchmax_anchor_label": (family_anchors or {}).get(fk, {}).get("display_label"),
                "quarantined_arms": [
                    q for q in (quarantined_arms or []) if str(q.get("family_key") or "") == fk
                ],
            }
        )

    for fk in DEFAULT_MODEL_TABS:
        if fk in seen:
            continue
        reg = MODEL_TEACHER_INFO[fk]
        models.append(
            {
                "key": fk,
                "display_name": reg["display_name"],
                "short_name": reg["short_name"],
                "teacher_repo": reg["teacher_repo"],
                "teacher_precision": reg["teacher_precision"],
                "arch_summary": reg["arch_summary"],
                "explainer": reg["explainer"],
                "status": "queued",
                "arms_count": 0,
                "sweet_spot_arms_count": 0,
                "sweet_spot": _model_sweet_spot_spec(fk),
                "kv_spec": _model_kv_spec(fk),
                "official_refs": _model_official_refs(fk, reg["teacher_repo"], reg["teacher_precision"]),
                "providers": [],
                "formats": [],
                "full_scored_tokens": None,
                "fast_scored_tokens": None,
                "proc_scored_tokens": None,
                "best_macro_kl": None,
                "best_fidelity_pct": None,
                "best_arm": None,
                "best_scoring_mode": None,
                "quarantined_arms": [],
            }
        )
    return models


def normalize_family(raw_family: str, arm_name: str = "", teacher_id: str = "") -> tuple[str, str, str]:
    """Return (bucket_key, short_chip_label, full_display_name), prioritizing pinned family & teacher_id (C11)."""
    def _match_str(k: str, *, allow_generic_gemma: bool = True) -> tuple[str, str, str] | None:
        if not k:
            return None
        if k in FAMILY_BUCKET_MAP:
            if k == "gemma4" and not allow_generic_gemma:
                return None
            return FAMILY_BUCKET_MAP[k]
        if "qwen4" in k:
            return FAMILY_BUCKET_MAP["qwen4"]
        if "ds41" in k or "ds4.1" in k or "deepseek" in k:
            return FAMILY_BUCKET_MAP["ds41"]
        if "kimi" in k:
            return FAMILY_BUCKET_MAP["kimi"]
        if "glm-5.4" in k or "glm5.4" in k or "glm54" in k or "glm_5.4" in k:
            return FAMILY_BUCKET_MAP["glm54"]
        if "glm-5.3-flash" in k or "glm53-flash" in k or ("glm53" in k and "full" not in k):
            return FAMILY_BUCKET_MAP["glm53"]
        if "glm-5.3" in k or "glm53-full" in k:
            return FAMILY_BUCKET_MAP["glm53-full"]
        if "qwen3.8" in k or "qwen38" in k:
            return FAMILY_BUCKET_MAP["qwen38"]
        if "mistral-5-nano" in k or "mistral5-nano" in k:
            return FAMILY_BUCKET_MAP["mistral5-nano"]
        if "mistral-5-flash" in k or "mistral5-flash" in k:
            return FAMILY_BUCKET_MAP["mistral5-flash"]
        if "gemma-4" in k or "gemma4" in k:
            if "31b" in k:
                return FAMILY_BUCKET_MAP["gemma4-31b"]
            if "26b" in k or allow_generic_gemma:
                return FAMILY_BUCKET_MAP["gemma4-26b"]
            return None
        if "muse-glimmer" in k or "muse_glimmer" in k:
            m_sz = re.search(r"(\d+)b\b", k)
            if m_sz is None or m_sz.group(1) == "30":
                return FAMILY_BUCKET_MAP["muse-glimmer-30b"]
            return None
        if "inkling" in k:
            return FAMILY_BUCKET_MAP["inkling2"]
        return None

    # 1. Check pinned teacher_id & raw_family first (preferring explicit 31b/26b disambiguation on gemma4)
    pinned_blob = f"{raw_family or ''} {teacher_id or ''}".lower()
    if ("gemma-4" in pinned_blob or "gemma4" in pinned_blob) and "31b" in pinned_blob:
        return FAMILY_BUCKET_MAP["gemma4-31b"]
    if ("gemma-4" in pinned_blob or "gemma4" in pinned_blob) and "26b" in pinned_blob:
        return FAMILY_BUCKET_MAP["gemma4-26b"]
    for cand in (raw_family, teacher_id):
        hit = _match_str((cand or "").strip().lower(), allow_generic_gemma=True)
        if hit is not None:
            return hit
    # 2. Only fall back to arm_name / display_label if pinned family & teacher_id gave no known family
    for cand in (arm_name, arm_name.split("-")[0] if arm_name else ""):
        hit = _match_str((cand or "").strip().lower(), allow_generic_gemma=True)
        if hit is not None:
            return hit
    disp = rc.clean_family_display(raw_family, teacher_id)
    key = re.sub(r"[^a-z0-9]+", "-", (raw_family or disp).lower()).strip("-") or "other"
    return key, disp, disp


def _r(v: float | None, ndigits: int = 6) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    fv = float(v)
    if not math.isfinite(fv):
        return None
    return round(fv, ndigits)


def _normalize_offload_note(fam_key: str, note: str | None) -> str | None:
    """Normalize display offload_note at build time without mutating sealed receipts."""
    if not note:
        return note
    if fam_key == "ds41":
        norm = re.sub(r"\bin\s+(?:system|host)\s+ram\b", "streamed from NVMe", note, flags=re.IGNORECASE)
        return norm[:80]
    return note


def _memory_split(meta: dict[str, Any], disk_size_gib: float | None, where: str) -> dict[str, Any]:
    """GPU VRAM / System RAM offload / total footprint (GiB) for the run.

    Reads gpu_vram_gib, ram_offload_gib (0.0 = no host offload), total_footprint_gib and offload_note
    (e.g. 'PLE in System RAM'). Fallback when the split is absent: VRAM = disk_size_gib, RAM = 0.0,
    total = disk_size_gib; `vram_split_recorded` tells the UI which case it is.
    """
    vram = rc._opt_positive_strict(meta.get("gpu_vram_gib"), "gpu_vram_gib", where)
    ram_raw = meta.get("ram_offload_gib")
    ram = rc._req_finite_nonneg(ram_raw, "ram_offload_gib", where) if ram_raw is not None else None
    total = rc._opt_positive_strict(meta.get("total_footprint_gib"), "total_footprint_gib", where)
    recorded = vram is not None
    if vram is None:
        vram = disk_size_gib
    if ram is None:
        ram = 0.0
    if total is None:
        total = (vram + ram) if vram is not None else None
    note_raw = meta.get("offload_note")
    note = note_raw.strip()[:80] if (isinstance(note_raw, str) and note_raw.strip() and ram > 0) else None
    return {
        "gpu_vram_gib": _r(vram, 3),
        "ram_offload_gib": _r(ram, 3),
        "total_footprint_gib": _r(total, 3),
        "offload_note": note,
        "vram_split_recorded": recorded,
    }


def _scrub_local_path(val: str) -> str:
    s = (val or "").strip()
    if s.startswith("/") or ":\\" in s:
        return ""
    return rc.safe_text(s)


def _extract_slice_summary(blk: dict[str, Any] | None, *, where: str = "summary") -> dict[str, Any] | None:
    if blk is None:
        return None
    if not isinstance(blk, dict) or not blk.get("by_domain"):
        return None
    bm = dict(blk.get("benchmax_alarm") or {})
    by_slice = dict(blk.get("by_slice") or {})
    by_dom_clean: dict[str, dict[str, Any]] = {}
    bm_by_dom = dict(bm.get("by_domain_gap") or {})
    dom_rows_for_floor: list[dict[str, Any]] = []
    core_kls: list[float] = []
    canary_kls: list[float] = []
    for d in rc.DOMAIN_ORDER + [k for k in sorted(blk["by_domain"]) if k not in rc.DOMAIN_ORDER]:
        if d not in blk["by_domain"]:
            continue
        di = blk["by_domain"][d]
        if not isinstance(di, dict):
            raise ValueError(f"Invalid by_domain[{d!r}] entry in {where}: expected object")
        gi = bm_by_dom.get(d) or {}
        mkl = rc._req_finite_nonneg(di.get("mean_kl"), f"by_domain[{d}].mean_kl", where)
        is_can = bool(di.get("is_canary", d.startswith("canary_")))
        (canary_kls if is_can else core_kls).append(mkl)
        lbl = rc.DOMAIN_LABELS.get(d, d.replace("canary_", "").replace("_", " ").title())
        by_dom_clean[d] = {
            "label": lbl,
            "is_canary": is_can,
            "mean_kl": mkl,
            "fidelity_pct": _r(rc.fidelity_from_kl(mkl), 2),
            "public_mean": _r(rc._opt_float(gi.get("public_mean")), 6),
            "private_mean": _r(rc._opt_float(gi.get("private_mean")), 6),
            "gap_rel_pct": _r(rc._opt_float(gi.get("gap_rel_pct")), 3),
            "flagged": bool(gi.get("flagged", False)),
            "rows": int(di.get("rows", 0)),
            "scored_tokens": int(di.get("scored_tokens", 0)),
        }
        dom_rows_for_floor.append({"domain": d, "label": lbl, "mean_kl": mkl})

    if not dom_rows_for_floor:
        raise ValueError(f"Empty by_domain in {where}")

    by_pos_clean: dict[str, dict[str, Any]] = {}
    for pk in ("0_512", "512_2048", "2048_8192", "8192_plus"):
        pi = (blk.get("by_pos_bucket") or {}).get(pk)
        if pi and pi.get("mean_kl") is not None:
            pmkl = rc._req_finite_nonneg(pi.get("mean_kl"), f"by_pos_bucket[{pk}].mean_kl", where)
            by_pos_clean[pk] = {
                "mean_kl": pmkl,
                "rows": int(pi.get("rows", 0)),
                "scored_tokens": int(pi.get("scored_tokens", 0)),
            }

    # Fail-closed on missing, negative, non-finite, or contradictory macro_all_kl (C01)
    macro_all = rc._req_finite_nonneg(blk.get("macro_all_kl"), "macro_all_kl", where)
    expected_macro = sum(r["mean_kl"] for r in dom_rows_for_floor) / len(dom_rows_for_floor)
    macro_tol = max(1e-5, 1e-4 * expected_macro)
    if (macro_all == 0.0 and expected_macro > 0.0) or abs(macro_all - expected_macro) > macro_tol:
        raise ValueError(
            f"Contradictory macro_all_kl={macro_all:.6f} vs by_domain mean={expected_macro:.6f} in {where}"
        )

    if blk.get("macro_core_kl") is not None:
        macro_core = rc._req_finite_nonneg(blk.get("macro_core_kl"), "macro_core_kl", where)
    else:
        macro_core = (sum(core_kls) / len(core_kls)) if core_kls else macro_all

    if blk.get("macro_canary_kl") is not None:
        macro_canary = rc._req_finite_nonneg(blk.get("macro_canary_kl"), "macro_canary_kl", where)
    else:
        macro_canary = (sum(canary_kls) / len(canary_kls)) if canary_kls else None

    if blk.get("weighted_mean_kl") is not None:
        weighted_mean = rc._req_finite_nonneg(blk.get("weighted_mean_kl"), "weighted_mean_kl", where)
    else:
        weighted_mean = macro_all

    expected_fid = rc.fidelity_from_kl(macro_all)
    assert expected_fid is not None
    raw_fid = blk.get("fidelity_pct")
    if raw_fid is not None:
        if isinstance(raw_fid, bool):
            raise ValueError(f"Invalid fidelity_pct in {where}: {raw_fid!r}")
        try:
            fid_val = float(raw_fid)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric fidelity_pct in {where}: {raw_fid!r}") from exc
        if not math.isfinite(fid_val) or not (0.0 <= fid_val <= 100.0):
            raise ValueError(f"Out-of-range fidelity_pct in {where}: {raw_fid!r}")
        if abs(fid_val - expected_fid) > 0.02 or (fid_val >= 100.0 and macro_all > 0.0):
            raise ValueError(
                f"Contradictory fidelity_pct={fid_val:.4f} vs 100*exp(-macro_all_kl)={expected_fid:.4f} in {where}"
            )
        fid_pct = fid_val
    else:
        fid_pct = expected_fid

    worst_floor = rc.compute_worst_domain_floor(
        dom_rows_for_floor, macro_all, blk.get("worst_domain_floor")
    )
    if worst_floor:
        worst_floor = {
            "domain": worst_floor["domain"],
            "label": worst_floor["label"],
            "mean_kl": worst_floor["mean_kl"],
            "fidelity_pct": _r(worst_floor["fidelity_pct"], 2),
            "floor_ratio": _r(worst_floor.get("floor_ratio"), 3),
            "spread_vs_macro": _r(worst_floor.get("spread_vs_macro"), 6),
        }

    pills = rc.compute_use_case_pills(
        blk.get("by_domain") or {},
        by_slice,
        blk.get("by_pos_bucket") or {},
        blk.get("use_case_pills"),
    )
    pills_clean = [
        {
            "key": p["key"],
            "mean_kl": _r(p.get("mean_kl"), 6),
            "fidelity_pct": _r(p.get("fidelity_pct"), 2),
            "tier": p["tier"],
        }
        for p in pills
    ]

    cliff_1 = rc._opt_unit_rate_strict(blk.get("cliff_rate_1"), "cliff_rate_1", where)
    cliff_2 = rc._opt_unit_rate_strict(blk.get("cliff_rate_2"), "cliff_rate_2", where)
    clean_run_1 = rc._opt_float(blk.get("expected_clean_run"))
    if clean_run_1 is None and cliff_1 is not None and cliff_1 > 0:
        clean_run_1 = 1.0 / cliff_1
    clean_run_2 = rc._opt_float(blk.get("expected_clean_run_2"))
    if clean_run_2 is None and cliff_2 is not None and cliff_2 > 0:
        clean_run_2 = 1.0 / cliff_2

    teacher_ent = rc._opt_float(blk.get("teacher_entropy"))
    nkl = rc._opt_float(blk.get("nkl"))
    if nkl is None and teacher_ent is not None and teacher_ent > 1e-9:
        nkl = macro_all / teacher_ent

    top1_rate = rc._opt_unit_rate_strict(blk.get("top1_match_rate"), "top1_match_rate", where)
    hard_flip = rc._opt_unit_rate_strict(blk.get("hard_flip_05"), "hard_flip_05", where)

    bctx_val, bctx_st = rc._extract_beta_ctx_scalar(blk.get("beta_ctx"))
    bm_gap = rc._opt_float(bm.get("gap_rel_pct"))
    if bm_gap is None:
        bm_gap = rc._opt_float(bm.get("did_rel_pp"))

    def _slice_kl(sk: str) -> float | None:
        if sk not in by_slice or by_slice[sk].get("mean_kl") is None:
            return None
        return rc._req_finite_nonneg(by_slice[sk].get("mean_kl"), f"by_slice[{sk}].mean_kl", where)

    excl_rm_kls = [v["mean_kl"] for dk, v in by_dom_clean.items() if dk != "realmark_sessions"]
    macro_excl_rm = (sum(excl_rm_kls) / len(excl_rm_kls)) if excl_rm_kls else None
    fid_excl_rm = rc.fidelity_from_kl(macro_excl_rm) if macro_excl_rm is not None else None
    rm_share_pct: float | None = None
    if "realmark_sessions" in by_dom_clean and macro_all > 0.0 and len(by_dom_clean) > 0:
        rm_share_pct = (by_dom_clean["realmark_sessions"]["mean_kl"] / (macro_all * len(by_dom_clean))) * 100.0

    return {
        "macro_all_kl": macro_all,
        "macro_core_kl": macro_core,
        "macro_canary_kl": macro_canary,
        "macro_excl_realmark_kl": _r(macro_excl_rm, 6),
        "fidelity_excl_realmark_pct": _r(fid_excl_rm, 2),
        "realmark_share_pct": _r(rm_share_pct, 2),
        "weighted_mean_kl": weighted_mean,
        "fidelity_pct": _r(fid_pct, 2),
        "worst_domain_floor": worst_floor,
        "use_case_pills": pills_clean,
        "cliff_rate_1": _r(cliff_1, 6),
        "cliff_rate_2": _r(cliff_2, 6),
        "tail_kl_1": _r(rc._opt_float(blk.get("tail_kl_1")), 6),
        "cvar5_kl": _r(rc._opt_float(blk.get("cvar5_kl")), 6),
        "cvar5_method": str(blk.get("cvar5_method") or ""),
        "expected_clean_run": _r(clean_run_1, 1),
        "expected_clean_run_2": _r(clean_run_2, 1),
        "control_kl": _r(rc._opt_float(blk.get("control_kl")), 6),
        "beta_ctx": _r(bctx_val, 6),
        "beta_ctx_status": bctx_st,
        "nkl": _r(nkl, 6),
        "teacher_entropy": _r(teacher_ent, 5),
        "top1_match_rate": top1_rate,
        "flip_regret": _r(rc._opt_float(blk.get("flip_regret")), 6),
        "hard_flip_05": _r(hard_flip, 6),
        "kl_irrev": _r(rc._opt_float(blk.get("kl_irrev")), 6),
        "beta_star": _r(rc._opt_float(blk.get("beta_star")), 4),
        "calib_trap_kl": _r(rc._opt_float(blk.get("calib_trap_kl")), 6),
        "calib_trap_ratio": _r(rc._opt_float(blk.get("calib_trap_ratio")), 4),
        "fast_core_kl": _slice_kl("fast_core"),
        "full_extension_kl": _slice_kl("full_extension"),
        "long_32k_kl": _slice_kl("long_32k"),
        "rows": int(blk.get("rows", 0)),
        "scored_tokens": int(blk.get("scored_tokens", 0)),
        "benchmax_status": str(bm.get("status") or "N/A").upper(),
        "benchmax_mode": "summary_cached",
        "benchmax_anchor": None,
        "benchmax_anchor_label": None,
        "benchmax_is_anchor": False,
        "benchmax_did_pct": None,
        "benchmax_did_ci95_pct": None,
        "benchmax_did_p": None,
        "benchmax_ratio": _r(rc._opt_float(bm.get("private_to_public_ratio")), 4),
        "benchmax_gap_pct": _r(bm_gap, 3),
        "benchmax_flagged": list(bm.get("flagged_domains") or []),
        "benchmax_reason": rc.safe_text(str(bm.get("reason") or "")),
        "by_domain": by_dom_clean,
        "by_pos_bucket": by_pos_clean,
        "is_pareto_optimal": False,
        "is_pareto_vram": False,
        "is_pareto_total": False,
        "delta_bpw_eq": None,
        "delta_bpw_eq_vram": None,
        "delta_bpw_eq_total": None,
        "ref_bpw_at_kl": None,
        "ref_bpw_at_kl_vram": None,
        "ref_bpw_at_kl_total": None,
    }


_MODIFIED_OR_QAT_TOKENS = ("qat", "finetune", "fine-tune", "fine_tune", "sft", "dpo", "lora")
_NEUTRAL_HIGH_PREC_RE = re.compile(
    r"(?:^|[-_.\s/])(?:ud[-_])?(?:q8[-_]?0|q8[-_]?k(?:[-_]?xl)?|fp8)(?:[-_.\s/]|$)",
    re.I,
)
_VENDOR_LOW_BIT_FORMATS = {"exlr8", "exl3", "fitq", "fitq2", "utq"}
_VENDOR_ANCHOR_PROVIDERS = {"exlr8", "kindling", "kindling ai"}


def _is_ptq_anchor_candidate(rec: dict[str, Any]) -> bool:
    """Return True if an arm looks like a standard PTQ / non-QAT quant eligible as a family Benchmax anchor."""
    if rec.get("is_qat") is True or rec.get("is_official_base") is True:
        return False
    blob = " ".join(
        str(rec.get(k) or "") for k in ("slug", "arm", "display_label", "format", "eval_backend")
    ).lower()
    return not any(tok in blob for tok in _MODIFIED_OR_QAT_TOKENS)


def _anchor_neutrality_tier(rec: dict[str, Any]) -> int:
    """Return anchor neutrality rank for P0-5 (0 = neutral high-precision Q8_0/FP8, 1 = neutral standard, 2 = vendor/other)."""
    if not _is_ptq_anchor_candidate(rec):
        return 2
    fmt = str(rec.get("format") or "").strip().lower()
    fmt_lbl = str(rec.get("format_label") or "").strip().lower()
    prov = str(rec.get("provider") or "").strip().lower()
    if (
        fmt in _VENDOR_LOW_BIT_FORMATS
        or fmt_lbl in _VENDOR_LOW_BIT_FORMATS
        or fmt.startswith(("exlr8", "exl3", "fitq"))
        or prov in _VENDOR_ANCHOR_PROVIDERS
    ):
        return 2
    bpw = rec.get("effective_bpw")
    bpw_ok = bpw is None or float(bpw) >= 7.0
    if fmt == "fp8" and bpw_ok:
        return 0
    blob = " ".join(str(rec.get(k) or "") for k in ("slug", "arm", "display_label"))
    if bpw_ok and _NEUTRAL_HIGH_PREC_RE.search(blob):
        return 0
    return 1


def _is_neutral_high_precision_anchor(rec: dict[str, Any]) -> bool:
    """Return True for neutral high-precision references (Q8_0 / official FP8) preferred by P0-5."""
    return _anchor_neutrality_tier(rec) == 0


def _load_slice_row_payload(arm_dir: Path, slice_key: str) -> dict[str, Any] | None:
    """Load row-level KL/domain/tier/token/slice arrays for paired Benchmax DiD when present on disk."""
    fname = "full_release.json" if slice_key == "full" else ("fast_core.json" if slice_key == "fast" else "")
    if not fname:
        return None
    p = arm_dir / "scores" / fname
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    rkl = d.get("row_kl")
    rdom = d.get("row_domains")
    rtier = d.get("row_tiers")
    rtok = d.get("row_tokens")
    if not (isinstance(rkl, list) and isinstance(rdom, list) and isinstance(rtier, list) and isinstance(rtok, list)):
        return None
    n = len(rkl)
    if n == 0 or len(rdom) != n or len(rtier) != n or len(rtok) != n:
        return None
    tier_set = set(rtier)
    if "public" not in tier_set or "private_vault" not in tier_set:
        return None
    rids = d.get("row_ids")
    rslices = d.get("row_slices")
    return {
        "row_ids": list(rids) if (isinstance(rids, list) and len(rids) == n) else None,
        "row_kl": np.asarray(rkl, dtype=np.float64),
        "row_domains": [str(x) for x in rdom],
        "row_tiers": [str(x) for x in rtier],
        "row_tokens": np.asarray(rtok, dtype=np.float64),
        "row_slices": [str(x) for x in rslices] if (isinstance(rslices, list) and len(rslices) == n) else None,
    }


def _rows_compatible_for_did(base: dict[str, Any], cand: dict[str, Any]) -> bool:
    if len(base["row_kl"]) != len(cand["row_kl"]):
        return False
    if base["row_ids"] is not None and cand["row_ids"] is not None:
        return base["row_ids"] == cand["row_ids"]
    return (
        base["row_domains"] == cand["row_domains"]
        and base["row_tiers"] == cand["row_tiers"]
        and base["row_slices"] == cand["row_slices"]
    )


def annotate_family_benchmax_did(
    included_dirs: list[tuple[Path, dict[str, Any]]],
    arm_records: list[dict[str, Any]],
) -> dict[str, dict[str, str]]:
    """Compute family-normalized Benchmax DiD across every model family.

    Anchor selection rule (deterministic per model family):
      1. Consider verified arms in the family that have row-level public + private_vault score JSONs.
      2. Prefer primary-ranked exact full-vocab 10-domain arms (fallback: all row-backed arms).
      3. Prefer standard PTQ / non-QAT quants (excluding QAT / fine-tuned arms; fallback: step 2).
      4. Prefer arms whose hardened single-arm Welch+Holm check (min_rows_per_tier=5) is OK
         (fallback: non-ALARM, then step 3) so a benchmaxed arm cannot become the reference anchor.
      5. Select the highest-fidelity (lowest macro_all_kl, preferring full_release over fast_core,
         deterministic slug tie-break) arm as the family reference anchor.

    For every non-anchor arm with matching row_ids, Benchmax status is computed via
    `compare_kl.analyze_paired_benchmax(baseline=anchor, candidate=arm, min_rows_per_tier=5)` so
    intrinsic private-vs-public document difficulty cancels out and only genuine calibration
    overfitting triggers WATCH/ALARM. The anchor arm itself is cross-checked via paired DiD against
    the next-best PTQ / non-QAT runner-up arm in its family (or hardened single-arm Welch+Holm fallback
    when a family has only one arm). Raw `benchmax_ratio` and `benchmax_gap_pct` remain preserved.
    """
    dir_by_slug = {rec["slug"]: adir for adir, rec in included_dirs}
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for rec in arm_records:
        if rec["slug"] in dir_by_slug:
            by_fam.setdefault(str(rec["family_key"]), []).append(rec)

    single_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _get_single(slug: str, sk: str, payload: dict[str, Any]) -> dict[str, Any]:
        ck = (slug, sk)
        if ck not in single_cache:
            single_cache[ck] = ckl.analyze_single_quant_benchmax(
                row_kl=payload["row_kl"],
                row_domains=payload["row_domains"],
                row_tiers=payload["row_tiers"],
                row_tokens=payload["row_tokens"],
                row_slices=payload["row_slices"],
                n_boot=2000,
                min_rows_per_tier=5,
            )
        return single_cache[ck]

    def _pick_ordered_anchors(
        candidates: list[dict[str, Any]],
        sk: str,
        rows_map: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        primary = [r for r in candidates if r.get("is_primary_ranked", True)]
        pool = primary if primary else list(candidates)
        ptq_pool = [r for r in pool if _is_ptq_anchor_candidate(r)]
        pool = ptq_pool if ptq_pool else pool

        def _tier_rank(r: dict[str, Any]) -> tuple[int, int, float, str]:
            sres = _get_single(r["slug"], sk, rows_map[r["slug"]])
            st = str(sres.get("status") or "N/A").upper()
            safety = 0 if st == "OK" else (1 if st != "ALARM" else 2)
            neutral_tier = _anchor_neutrality_tier(r)
            return (safety, neutral_tier, float(r[sk]["macro_all_kl"]), str(r["slug"]))

        return sorted(pool, key=_tier_rank)

    family_anchors: dict[str, dict[str, str]] = {}

    for fk, fam_recs in sorted(by_fam.items()):
        rows_by_slice: dict[str, dict[str, dict[str, Any]]] = {"full": {}, "fast": {}}
        for sk in ("full", "fast"):
            for r in fam_recs:
                if r.get(sk) is None:
                    continue
                pl = _load_slice_row_payload(dir_by_slug[r["slug"]], sk)
                if pl is not None:
                    rows_by_slice[sk][r["slug"]] = pl

        # Pick canonical family anchor (prefer full_release ordering so full & fast share the same anchor)
        canonical_anchor_slug: str | None = None
        for pref_sk in ("full", "fast"):
            cands = [r for r in fam_recs if r["slug"] in rows_by_slice[pref_sk]]
            ordered = _pick_ordered_anchors(cands, pref_sk, rows_by_slice[pref_sk])
            if ordered:
                canonical_anchor_slug = ordered[0]["slug"]
                family_anchors[fk] = {
                    "slug": ordered[0]["slug"],
                    "display_label": str(ordered[0].get("display_label") or ordered[0]["arm"]),
                }
                break

        for sk in ("full", "fast"):
            rows_map = rows_by_slice[sk]
            if not rows_map:
                continue
            cands = [r for r in fam_recs if r["slug"] in rows_map]
            ordered = _pick_ordered_anchors(cands, sk, rows_map)
            if not ordered:
                continue
            anchor_rec = next((r for r in ordered if r["slug"] == canonical_anchor_slug), ordered[0])
            anchor_slug = anchor_rec["slug"]
            anchor_rows = rows_map[anchor_slug]
            # Runner-up for cross-checking the anchor itself (prefer another PTQ / non-QAT arm with compatible row_ids)
            runner_up_rec = next(
                (r for r in ordered if r["slug"] != anchor_slug and _rows_compatible_for_did(rows_map[r["slug"]], anchor_rows)),
                None,
            )
            if runner_up_rec is None:
                runner_up_rec = next(
                    (r for r in cands if r["slug"] != anchor_slug and _rows_compatible_for_did(rows_map[r["slug"]], anchor_rows)),
                    None,
                )

            for r in cands:
                slug = r["slug"]
                blk = r[sk]
                if r.get("is_official_base") is True:
                    blk["benchmax_status"] = "BASE"
                    blk["benchmax_mode"] = "teacher_identity"
                    blk["benchmax_anchor"] = None
                    blk["benchmax_anchor_label"] = None
                    blk["benchmax_is_anchor"] = False
                    blk["benchmax_did_pct"] = None
                    blk["benchmax_did_ci95_pct"] = None
                    blk["benchmax_did_p"] = None
                    blk["benchmax_ratio"] = None
                    blk["benchmax_gap_pct"] = None
                    blk["benchmax_flagged"] = []
                    blk["benchmax_reason"] = "Reference teacher base checkpoint (KL = 0.0 by identity; unmodified upstream weights)."
                    for dinfo in (blk.get("by_domain") or {}).values():
                        dinfo["flagged"] = False
                    continue
                cand_rows = rows_map[slug]
                is_anchor = slug == anchor_slug

                ref_rec: dict[str, Any] | None = runner_up_rec if is_anchor else anchor_rec
                ref_rows = rows_map[ref_rec["slug"]] if ref_rec is not None else None
                if ref_rec is not None and ref_rows is not None and _rows_compatible_for_did(ref_rows, cand_rows):
                    did = ckl.analyze_paired_benchmax(
                        baseline_row_kl=ref_rows["row_kl"],
                        candidate_row_kl=cand_rows["row_kl"],
                        row_domains=cand_rows["row_domains"],
                        row_tiers=cand_rows["row_tiers"],
                        row_tokens=cand_rows["row_tokens"],
                        row_slices=cand_rows["row_slices"],
                        min_rows_per_tier=5,
                    )
                    did_st = str(did.get("status") or "N/A").upper()
                    if did_st in ("OK", "WATCH", "ALARM"):
                        flagged = list(did.get("flagged_domains") or [])
                        ci_raw = did.get("ci95_did_rel_pct")
                        ci_clean = (
                            [_r(ci_raw[0], 2), _r(ci_raw[1], 2)]
                            if isinstance(ci_raw, list) and len(ci_raw) == 2
                            else None
                        )
                        blk["benchmax_status"] = did_st
                        blk["benchmax_mode"] = "paired_did_anchor_xcheck" if is_anchor else "paired_did"
                        blk["benchmax_anchor"] = ref_rec["slug"]
                        blk["benchmax_anchor_label"] = str(ref_rec.get("display_label") or ref_rec["arm"])
                        blk["benchmax_is_anchor"] = is_anchor
                        blk["benchmax_did_pct"] = _r(did.get("did_rel_pct"), 2)
                        blk["benchmax_did_ci95_pct"] = ci_clean
                        blk["benchmax_did_p"] = _r(did.get("p_ivw"), 6)
                        blk["benchmax_flagged"] = flagged
                        blk["benchmax_reason"] = rc.safe_text(str(did.get("reason") or ""))
                        flagged_set = set(flagged)
                        for dk, dinfo in (blk.get("by_domain") or {}).items():
                            dinfo["flagged"] = dk in flagged_set
                        continue

                # Single-arm hardened Welch+Holm fallback (single-arm family or incompatible row_ids)
                sbm = _get_single(slug, sk, cand_rows)
                flagged = list(sbm.get("flagged_domains") or [])
                blk["benchmax_status"] = str(sbm.get("status") or "N/A").upper()
                blk["benchmax_mode"] = "single_arm_welch_holm"
                blk["benchmax_anchor"] = None
                blk["benchmax_anchor_label"] = None
                blk["benchmax_is_anchor"] = is_anchor
                blk["benchmax_did_pct"] = None
                blk["benchmax_did_ci95_pct"] = None
                blk["benchmax_did_p"] = _r(sbm.get("p_ivw"), 6)
                if sbm.get("private_to_public_ratio") is not None:
                    blk["benchmax_ratio"] = _r(sbm.get("private_to_public_ratio"), 4)
                if sbm.get("gap_rel_pct") is not None:
                    blk["benchmax_gap_pct"] = _r(sbm.get("gap_rel_pct"), 3)
                blk["benchmax_flagged"] = flagged
                blk["benchmax_reason"] = rc.safe_text(str(sbm.get("reason") or ""))
                flagged_set = set(flagged)
                for dk, dinfo in (blk.get("by_domain") or {}).items():
                    dinfo["flagged"] = dk in flagged_set

    return family_anchors


TEACHER_ENTROPY_TOL = 1e-3


def _load_slice_teacher_entropy(
    arm_dir: Path, slice_key: str
) -> tuple[list[str] | None, np.ndarray | None, str | None]:
    """Load validated `(row_ids, row_teacher_entropy, error_reason)` for a claimed slice.

    Fails closed (returns an explicit `error_reason`) when the authoritative score JSON is missing,
    malformed, has non-finite or empty `row_teacher_entropy`, or lacks unique matching-length `row_ids`.
    """
    fname = "full_release.json" if slice_key == "full" else ("fast_core.json" if slice_key == "fast" else "")
    if not fname:
        return None, None, f"unsupported slice key {slice_key!r}"
    p = arm_dir / "scores" / fname
    if not p.is_file():
        return None, None, f"missing {fname}"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, None, f"malformed JSON in {fname}: {exc}"
    if not isinstance(doc, dict):
        return None, None, f"malformed {fname} (expected JSON object)"
    ent = doc.get("row_teacher_entropy")
    if not isinstance(ent, list) or not ent:
        return None, None, f"missing or empty row_teacher_entropy in {fname}"
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in ent):
        return None, None, f"non-numeric row_teacher_entropy entry in {fname}"
    try:
        arr = np.asarray(ent, dtype=np.float64)
    except Exception as exc:
        return None, None, f"invalid row_teacher_entropy array in {fname}: {exc}"
    if arr.ndim != 1 or not bool(np.all(np.isfinite(arr))):
        return None, None, f"non-1D or non-finite row_teacher_entropy in {fname}"
    rids = doc.get("row_ids")
    if not isinstance(rids, list) or len(rids) != len(arr):
        return None, None, f"missing or length-mismatched row_ids in {fname}"
    ids = [str(x).strip() for x in rids]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        return None, None, f"empty or duplicate row_ids in {fname}"
    return ids, arr, None


def check_family_teacher_consistency(
    included_dirs: list[tuple[Path, dict[str, Any]]],
    arm_records: list[dict[str, Any]],
    *,
    max_tol: float = TEACHER_ENTROPY_TOL,
    quarantine_divergent: bool = False,
    quarantine_slugs: set[str] | list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fail-closed per-family teacher-consistency gate (P0-3) with explicit quarantine support.

    Requires every local results-dir arm (present in `included_dirs`, regardless of `trust_tier`,
    skipping only external `submissions/` PR JSONs) claiming `full` or `fast` to provide a valid,
    finite 1D `row_teacher_entropy` array paired with unique `row_ids` of matching length. Across
    family peers claiming the same slice (`>= 2` local arms), aligns every arm strictly by `row_id`
    onto the canonical family `row_ids` set and checks `max(|row_teacher_entropy - canonical|) < max_tol`.
    Missing/malformed/non-finite arrays, shortened/extra/mismatched `row_ids` sets (including
    singleton lengths), and permuted `row_ids` paired with unpermuted values all fail closed (or
    are isolated into `quarantined` when `quarantine_divergent=True`).
    """
    explicit_q = {str(s).strip() for s in (quarantine_slugs or []) if str(s).strip()}
    dir_by_slug = {rec["slug"]: adir for adir, rec in included_dirs}

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for rec in arm_records:
        if rec["slug"] in dir_by_slug:
            by_fam.setdefault(str(rec["family_key"]), []).append(rec)

    arm_worst: dict[str, dict[str, Any]] = {}

    def _record_uncheckable(slug: str, sk: str, reason: str) -> None:
        entry = arm_worst.setdefault(
            slug,
            {
                "max_diff": None,
                "affected_rows": 0,
                "worst_row_id": "",
                "worst_slice": sk,
                "uncheckable_reason": None,
                "uncheckable_slice": "",
            },
        )
        if not entry.get("uncheckable_reason"):
            entry["uncheckable_reason"] = reason
            entry["uncheckable_slice"] = sk

    def _record_diff(slug: str, sk: str, max_d: float, n_bad: int, w_rid: str) -> None:
        entry = arm_worst.setdefault(
            slug,
            {
                "max_diff": None,
                "affected_rows": 0,
                "worst_row_id": "",
                "worst_slice": sk,
                "uncheckable_reason": None,
                "uncheckable_slice": "",
            },
        )
        if entry["max_diff"] is None or max_d > float(entry["max_diff"]):
            entry["max_diff"] = max_d
            entry["affected_rows"] = n_bad
            entry["worst_row_id"] = w_rid
            entry["worst_slice"] = sk

    for fk, fam_recs in sorted(by_fam.items()):
        for sk in ("full", "fast"):
            claimants = [r for r in fam_recs if r.get(sk) is not None]
            if not claimants:
                continue

            valid: list[tuple[dict[str, Any], list[str], np.ndarray]] = []
            for r in claimants:
                rids, arr, err = _load_slice_teacher_entropy(dir_by_slug[r["slug"]], sk)
                if err is not None or rids is None or arr is None:
                    _record_uncheckable(r["slug"], sk, err or "unreadable teacher entropy")
                else:
                    valid.append((r, rids, arr))

            if len(valid) < 2:
                continue

            # Identify canonical row_id set across valid peers (no silent skipping of singleton lengths!)
            by_rset: dict[frozenset[str], list[tuple[dict[str, Any], list[str], np.ndarray]]] = {}
            for item in valid:
                by_rset.setdefault(frozenset(item[1]), []).append(item)

            sorted_rsets = sorted(
                by_rset.items(),
                key=lambda kv: (-len(kv[1]), -len(kv[0]), sorted(kv[0])),
            )
            if len(sorted_rsets) == 1:
                canon_rset, canon_grp = sorted_rsets[0]
            elif len(sorted_rsets[0][1]) >= 2 and len(sorted_rsets[0][1]) > len(sorted_rsets[1][1]):
                canon_rset, canon_grp = sorted_rsets[0]
                for other_rset, other_grp in sorted_rsets[1:]:
                    missing_n = len(canon_rset - other_rset)
                    extra_n = len(other_rset - canon_rset)
                    for rec, rids, _arr in other_grp:
                        _record_uncheckable(
                            rec["slug"],
                            sk,
                            f"row_ids set mismatch vs canonical family set ({len(rids)} rows vs {len(canon_rset)}; "
                            f"missing={missing_n}, extra={extra_n})",
                        )
            else:
                lens_desc = ", ".join(f"{len(rs)} rows ({len(g)} arm(s))" for rs, g in sorted_rsets)
                for _other_rset, grp in sorted_rsets:
                    for rec, _rids, _arr in grp:
                        _record_uncheckable(
                            rec["slug"],
                            sk,
                            f"ambiguous row_ids set split across family peers: {lens_desc}",
                        )
                continue

            # Canonical row_id ordering (majority tuple, tie-broken deterministically)
            order_counts: dict[tuple[str, ...], int] = {}
            for _rec, rids, _arr in canon_grp:
                t = tuple(rids)
                order_counts[t] = order_counts.get(t, 0) + 1
            canon_rids = list(max(order_counts.items(), key=lambda kv: (kv[1], kv[0]))[0])

            # Align every peer strictly by row_id onto canon_rids before computing diffs
            aligned_vecs: list[np.ndarray] = []
            for _rec, rids, arr in canon_grp:
                val_by_rid = dict(zip(rids, arr.tolist()))
                aligned_vecs.append(np.asarray([val_by_rid[rid] for rid in canon_rids], dtype=np.float64))

            stack = np.stack(aligned_vecs, axis=0)
            if len(canon_grp) >= 3:
                canonical = np.median(stack, axis=0)
                diffs_mat = np.abs(stack - canonical[None, :])
            else:
                # With 2 arms, midpoint median halves the discrepancy; measure direct pairwise diff
                pair_diff = np.abs(stack[0] - stack[1])
                diffs_mat = np.stack([pair_diff, pair_diff], axis=0)

            for idx, (rec, _rids, _arr) in enumerate(canon_grp):
                dvec = diffs_mat[idx]
                w_idx = int(np.argmax(dvec))
                max_d = float(dvec[w_idx])
                n_bad = int(np.sum(dvec >= max_tol))
                w_rid = canon_rids[w_idx]
                _record_diff(rec["slug"], sk, max_d, n_bad, w_rid)

    quarantined: list[dict[str, Any]] = []
    quarantine_set: set[str] = set()
    errs: list[str] = []

    for rec in list(arm_records):
        slug = rec["slug"]
        info = arm_worst.get(slug)
        uncheckable_reason = str(info.get("uncheckable_reason") or "") if info is not None else ""
        has_diff = info is not None and info.get("max_diff") is not None
        if has_diff and not uncheckable_reason:
            rec["teacher_entropy_max_diff"] = _r(float(info["max_diff"]), 6)
        is_div_diff = has_diff and float(info["max_diff"]) >= max_tol
        is_uncheckable = bool(uncheckable_reason)
        is_bad = is_div_diff or is_uncheckable
        if (quarantine_divergent and is_bad) or (slug in explicit_q):
            quarantine_set.add(slug)
            md = float(info["max_diff"]) if has_diff else None
            na = int(info["affected_rows"]) if info is not None else 0
            wr = str(info["worst_row_id"]) if info is not None else ""
            ws = str(info.get("uncheckable_slice") or info.get("worst_slice") or "") if info is not None else ""
            if is_div_diff and md is not None:
                reason_code = "teacher_entropy_divergence"
                note = (
                    f"Quarantined pending re-score on canonical family teacher: "
                    f"max |row_teacher_entropy - canonical| = {md:.6f} nats "
                    f"(>= {max_tol:g} tolerance across {na} row(s), worst {wr} in {info['worst_slice']})."
                )
            elif is_uncheckable:
                reason_code = "uncheckable_teacher_entropy"
                note = (
                    f"Quarantined pending valid teacher-entropy scorecard in {ws}: {uncheckable_reason}."
                )
            else:
                reason_code = "explicit_quarantine"
                note = "Explicitly quarantined pending teacher verification."
            quarantined.append(
                {
                    "slug": slug,
                    "arm": rec["arm"],
                    "display_label": rec.get("display_label") or rec["arm"],
                    "provider": rec.get("provider") or "",
                    "family_key": rec["family_key"],
                    "family_display": rec.get("family_display") or rec["family_key"],
                    "reason": reason_code,
                    "max_teacher_entropy_diff": _r(md, 6) if md is not None else None,
                    "tolerance": max_tol,
                    "affected_rows": na,
                    "worst_row_id": wr,
                    "worst_slice": ws,
                    "note": rc.safe_text(note),
                }
            )
        elif is_bad and info is not None:
            if is_uncheckable:
                errs.append(
                    f"[{rec['family_key']}:{slug}] Uncheckable teacher entropy in {info.get('uncheckable_slice') or info['worst_slice']}: "
                    f"{uncheckable_reason}"
                )
            if is_div_diff:
                errs.append(
                    f"[{rec['family_key']}:{slug}] Teacher entropy divergence in {info['worst_slice']}: "
                    f"max |row_teacher_entropy - canonical| = {float(info['max_diff']):.6f} >= {max_tol:g} "
                    f"({info['affected_rows']} row(s), worst {info['worst_row_id']})"
                )

    if quarantine_set:
        arm_records[:] = [r for r in arm_records if r["slug"] not in quarantine_set]
        included_dirs[:] = [(d, r) for d, r in included_dirs if r["slug"] not in quarantine_set]

    return quarantined, errs


def _extract_pareto_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return strictly non-dominated (bpw, kl) hull on unrounded floats, sorted ascending by bpw, descending by kl."""
    if not points:
        return []
    ordered = sorted(((float(b), float(k)) for b, k in points), key=lambda pt: (pt[0], pt[1]))
    hull: list[tuple[float, float]] = []
    best_kl = float("inf")
    for b, k in ordered:
        if hull and abs(b - hull[-1][0]) <= 1e-12:
            if k < hull[-1][1] - 1e-12:
                hull[-1] = (b, k)
                best_kl = k
            continue
        if k < best_kl - 1e-12:
            hull.append((b, k))
            best_kl = k
    return hull


def _interp_bpw_at_kl(hull: list[tuple[float, float]], kl_val: float) -> float | None:
    """Log-linearly interpolate b_ref(KL) along a monotone Pareto hull (never extrapolate)."""
    if len(hull) < 2 or kl_val <= 0:
        return None
    if kl_val > hull[0][1] + 1e-12 or kl_val < hull[-1][1] - 1e-12:
        return None
    log_k = math.log(max(kl_val, 1e-12))
    for i in range(len(hull) - 1):
        b0, k0 = hull[i]
        b1, k1 = hull[i + 1]
        if k1 - 1e-12 <= kl_val <= k0 + 1e-12:
            if k1 <= 1e-9:
                return None
            if abs(k0 - k1) < 1e-12:
                return b0
            lk0 = math.log(max(k0, 1e-12))
            lk1 = math.log(max(k1, 1e-12))
            t = (log_k - lk0) / (lk1 - lk0)
            return b0 + t * (b1 - b0)
    return None


def annotate_pareto_frontier(arm_records: list[dict[str, Any]], slice_key: str = "full") -> None:
    """Annotate dual Pareto frontiers (GPU VRAM / `gpu_bpw` AND Total footprint / `total_bpw`).

    Computes both:
      - `is_pareto_vram`, `delta_bpw_eq_vram`, `ref_bpw_at_kl_vram` (on GPU VRAM / `gpu_bpw`)
      - `is_pareto_total`, `delta_bpw_eq_total`, `ref_bpw_at_kl_total` (on Total footprint / `total_bpw`)
    Keeps legacy aliases `is_pareto_optimal = is_pareto_vram`, `delta_bpw_eq = delta_bpw_eq_vram`,
    and `ref_bpw_at_kl = ref_bpw_at_kl_vram` for backwards compatibility while the UI switches
    dynamically between VRAM and Total frontier badges/metrics.
    """
    by_group_vram: dict[tuple[str, str, bool], list[dict[str, Any]]] = {}
    by_group_total: dict[tuple[str, str, bool], list[dict[str, Any]]] = {}
    for rec in arm_records:
        blk = rec.get(slice_key)
        if blk is None:
            continue
        blk["is_pareto_optimal"] = False
        blk["is_pareto_vram"] = False
        blk["is_pareto_total"] = False
        blk["delta_bpw_eq"] = None
        blk["delta_bpw_eq_vram"] = None
        blk["delta_bpw_eq_total"] = None
        blk["ref_bpw_at_kl"] = None
        blk["ref_bpw_at_kl_vram"] = None
        blk["ref_bpw_at_kl_total"] = None
        if not rec.get("is_primary_ranked", True):
            continue
        grp_key = (
            str(rec["family_key"]),
            str(rec.get("scoring_mode") or "exact_full_vocab"),
            bool(rec.get("is_full_10_domain", True)),
        )
        vram_x = rec.get("gpu_bpw") if rec.get("gpu_bpw") is not None else rec.get("bpw_for_plot")
        if vram_x is not None:
            by_group_vram.setdefault(grp_key, []).append(rec)
        # Total frontier requires total_bpw (or total_footprint_gib when bpw is also present)
        tot_x = rec.get("total_bpw")
        if tot_x is not None or (vram_x is not None and rec.get("total_footprint_gib") is not None):
            by_group_total.setdefault(grp_key, []).append(rec)

    # 1. GPU VRAM / GPU BPW frontier
    for grp_recs in by_group_vram.values():
        pts = [
            (
                float(r["gpu_bpw"] if r.get("gpu_bpw") is not None else r["bpw_for_plot"]),
                float(r[slice_key]["macro_all_kl"]),
            )
            for r in grp_recs
        ]
        full_hull = _extract_pareto_hull(pts)
        # Keep official base teacher-identity checkpoints (KL=0) out of the bpw-equivalence reference hull so
        # compressed quants retain exact log-linear delta_bpw_eq against peer quantized points.
        non_base_idx = [j for j, r in enumerate(grp_recs) if r.get("is_official_base") is not True]
        non_base_hull = _extract_pareto_hull([pts[j] for j in non_base_idx])
        for idx, rec in enumerate(grp_recs):
            b, k = pts[idx]
            is_par = any(abs(b - hb) <= 1e-12 and abs(k - hk) <= 1e-12 for hb, hk in full_hull)
            rec[slice_key]["is_pareto_vram"] = is_par
            rec[slice_key]["is_pareto_optimal"] = is_par
            if rec.get("is_official_base") is True:
                continue
            is_nb_par = any(abs(b - hb) <= 1e-12 and abs(k - hk) <= 1e-12 for hb, hk in non_base_hull)
            ref_hull = _extract_pareto_hull([pts[j] for j in non_base_idx if j != idx]) if is_nb_par else non_base_hull
            b_ref = _interp_bpw_at_kl(ref_hull, k)
            if b_ref is not None:
                rec[slice_key]["ref_bpw_at_kl_vram"] = round(b_ref, 3)
                rec[slice_key]["delta_bpw_eq_vram"] = round(b_ref - b, 3)
                rec[slice_key]["ref_bpw_at_kl"] = round(b_ref, 3)
                rec[slice_key]["delta_bpw_eq"] = round(b_ref - b, 3)

    # 2. Total Footprint / Total BPW frontier
    for grp_recs in by_group_total.values():
        all_have_total_bpw = all(r.get("total_bpw") is not None for r in grp_recs)
        all_have_total_gib = all(r.get("total_footprint_gib") is not None for r in grp_recs)
        if not (all_have_total_bpw or all_have_total_gib):
            continue
        use_bpw = all_have_total_bpw
        pts = [
            (
                float(r["total_bpw"]) if use_bpw else float(r["total_footprint_gib"]),
                float(r[slice_key]["macro_all_kl"]),
            )
            for r in grp_recs
        ]
        full_hull = _extract_pareto_hull(pts)
        non_base_idx = [j for j, r in enumerate(grp_recs) if r.get("is_official_base") is not True]
        non_base_hull = _extract_pareto_hull([pts[j] for j in non_base_idx])
        for idx, rec in enumerate(grp_recs):
            x, k = pts[idx]
            is_par = any(abs(x - hx) <= 1e-12 and abs(k - hk) <= 1e-12 for hx, hk in full_hull)
            rec[slice_key]["is_pareto_total"] = is_par
            if use_bpw and rec.get("is_official_base") is not True:
                is_nb_par = any(abs(x - hx) <= 1e-12 and abs(k - hk) <= 1e-12 for hx, hk in non_base_hull)
                ref_hull = _extract_pareto_hull([pts[j] for j in non_base_idx if j != idx]) if is_nb_par else non_base_hull
                b_ref = _interp_bpw_at_kl(ref_hull, k)
                if b_ref is not None:
                    rec[slice_key]["ref_bpw_at_kl_total"] = round(b_ref, 3)
                    rec[slice_key]["delta_bpw_eq_total"] = round(b_ref - x, 3)


def _build_repro_cmd(
    teacher_repo: str,
    model_id: str,
    fmt: str,
    manifest: str = "",
    *,
    revision: str = "",
    slug: str = "",
    family_key: str = "",
    provider: str = "",
    kl_mode: str = "exact_full_vocab",
    disk_size_gib: float | None = None,
    effective_bpw: float | None = None,
    slice_name: str = "full_release",
    gpu_vram_gib: float | None = None,
    ram_offload_gib: float | None = None,
    offload_note: str | None = None,
) -> str:
    """Build an executable `quantmark eval` CLI command matching the T2 contract with `--out` and zero doubled revisions."""
    clean_repo, clean_rev = _normalize_repo_and_revision(model_id, revision, where=slug or model_id or "repro_cmd")
    t = teacher_repo or "<base-model-repo>"
    q = clean_repo or "<quant-hf-repo>"
    f = (fmt or "gguf").strip().lower()
    qfmt = "gguf" if f in ("", "openai-api", "quant") else f
    sl = slice_name if slice_name in ("fast_core", "full_release") else "fast_core"
    fam_part = _slugify_cmd_part(family_key, "model")
    prov_part = _slugify_cmd_part(provider, "community")
    slug_part = _slugify_cmd_part(slug or q.split("/")[-1], "quant")
    out_path = f"submissions/{fam_part}/{prov_part}/{slug_part}.json"

    if slice_name == "full_standard":
        loader = qfmt if qfmt in ("gguf", "exl3") else "hf"  # the runner loads GGUF, EXL3 or any transformers repo
        parts = [
            "quantmark eval --suite full_standard",
            f"--model {shlex.quote(t)}",
            f"--quant {shlex.quote(q)}",
            f"--format {loader}",
        ]
        if loader == "hf":
            parts.append(f"--quant-format {shlex.quote(qfmt)}")
        if manifest:
            parts.append(f"--file {shlex.quote(manifest)}")
        if clean_rev:
            parts.append(f"--commit-sha {shlex.quote(clean_rev)}")
        parts.append(f"--disk-size-gib {disk_size_gib:.2f}" if disk_size_gib is not None else "--disk-size-gib <disk-size-gib>")
        if gpu_vram_gib is not None and ram_offload_gib is not None:
            parts.append(f"--gpu-vram-gib {gpu_vram_gib:.2f} --ram-offload-gib {ram_offload_gib:.2f}")
        parts.append(f"--out {shlex.quote(out_path)}")
        return " ".join(parts)

    if _scoring_mode_from_kl_mode(kl_mode) == "topk_lower_bound":
        gib_val = f"{disk_size_gib:.2f}" if disk_size_gib is not None else "<disk-size-gib>"
        parts = [
            "quantmark eval",
            f"--model {shlex.quote(t)}",
            f"--quant {shlex.quote(q)}",
            f"--quant-format {shlex.quote(qfmt)}",
            "--format openai-api",
            "--api-base http://127.0.0.1:8080/v1",
            f"--teacher-pack ./public_teacher_packs/{fam_part}",
            f"--disk-size-gib {gib_val}",
        ]
        if manifest:
            parts.append(f"--file {shlex.quote(manifest)}")
        if clean_rev:
            parts.append(f"--commit-sha {shlex.quote(clean_rev)}")
        if gpu_vram_gib is not None and ram_offload_gib is not None:
            parts.append(f"--gpu-vram-gib {gpu_vram_gib:.2f}")
            parts.append(f"--ram-offload-gib {ram_offload_gib:.2f}")
            if offload_note:
                parts.append(f"--offload-note {shlex.quote(offload_note)}")
        if effective_bpw is not None:
            parts.append(f"--effective-bpw {effective_bpw:.3f}")
        parts.append(f"--out {shlex.quote(out_path)}")
        return " ".join(parts)

    parts = [
        "quantmark eval",
        f"--model {shlex.quote(t)}",
        f"--quant {shlex.quote(q)}",
        f"--format {shlex.quote(qfmt)}",
    ]
    if manifest:
        parts.append(f"--file {shlex.quote(manifest)}")
    if clean_rev:
        parts.append(f"--commit-sha {shlex.quote(clean_rev)}")
    parts.append(f"--from-summary {shlex.quote(f'public_receipts/{slug_part}/scores/summary.json')}")
    parts.append(f"--slice {shlex.quote(sl)}")
    parts.append(f"--out {shlex.quote(out_path)}")
    return " ".join(parts)


_RE_COMMIT_HEX = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _build_hf_links(hf_repo: str, revision: str = "", manifest: str = "") -> dict[str, str]:
    """Build verified HuggingFace repo root and direct subfolder/file URLs for an arm."""
    repo = (hf_repo or "").strip().strip("/")
    if not repo or "/" not in repo:
        return {"hf_repo_url": "", "hf_direct_url": "", "hf_direct_label": ""}
    rev = (revision or "").strip()
    ref = rev if _RE_COMMIT_HEX.match(rev) else "main"
    repo_url = f"https://huggingface.co/{repo}"
    man = (manifest or "").strip().strip("/")
    if not man:
        return {"hf_repo_url": repo_url, "hf_direct_url": repo_url, "hf_direct_label": repo}
    if man.startswith("manifest.json"):
        return {
            "hf_repo_url": repo_url,
            "hf_direct_url": f"{repo_url}/blob/{ref}/manifest.json",
            "hf_direct_label": "manifest.json",
        }
    if re.match(r"^exlr8-manifest-.*\.(?:safetensors|json)$", man):
        mpath = f"manifests/{man}"
        return {
            "hf_repo_url": repo_url,
            "hf_direct_url": f"{repo_url}/blob/{ref}/{mpath}",
            "hf_direct_label": mpath,
        }
    if "/" in man:
        low = man.lower()
        if low.endswith(".gguf"):
            subdir = man.rsplit("/", 1)[0]
            return {
                "hf_repo_url": repo_url,
                "hf_direct_url": f"{repo_url}/tree/{ref}/{subdir}",
                "hf_direct_label": f"{subdir}/",
            }
        if low.endswith((".json", ".safetensors", ".toml")):
            return {
                "hf_repo_url": repo_url,
                "hf_direct_url": f"{repo_url}/blob/{ref}/{man}",
                "hf_direct_label": man,
            }
    if man.lower().endswith((".gguf", ".json", ".safetensors", ".toml")):
        return {
            "hf_repo_url": repo_url,
            "hf_direct_url": f"{repo_url}/blob/{ref}/{man}",
            "hf_direct_label": man,
        }
    return {"hf_repo_url": repo_url, "hf_direct_url": repo_url, "hf_direct_label": repo}


def _extract_gguf_quant_tag(manifest: str, arm_name: str = "") -> str:
    """Extract a clean GGUF quant selector tag for `llama-server -hf repo:tag`."""
    man = (manifest or "").strip().strip("/")
    if "/" in man and man.lower().endswith(".gguf"):
        subdir = man.rsplit("/", 1)[0]
        if subdir:
            return subdir
    base = man.rsplit("/", 1)[-1]
    if base.lower().endswith(".gguf"):
        stem = base[:-5]
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
        m = re.search(
            r"(?:^|[-_])((?:UD-|AD-|HC-|QAT-)?(?:IQ[1-4]_[A-Z0-9]+|Q[2-8]_[A-Z0-9_]+|MXFP4(?:_MOE)?|BF16|F16|Maya-[A-Z]+|APEX-[A-Za-z0-9_-]+|GSQ-RCO-[A-Za-z0-9_-]+))$",
            stem,
            re.I,
        )
        if m:
            return m.group(1)
    m2 = re.search(
        r"((?:UD-|AD-|HC-)?(?:IQ[1-4][_-][A-Z0-9]+|Q[2-8][_-][A-Z0-9_]+|MXFP4(?:_MOE)?))",
        (arm_name or "").replace("-", "_"),
        re.I,
    )
    if m2:
        return m2.group(1).upper()
    return "Q4_K_M"


_UNSLOTH_MODEL_GUIDES: dict[str, tuple[str, str]] = {
    "qwen4": ("Unsloth Qwen4-35B-A3B Official Guide", "https://unsloth.ai/docs/models/qwen4"),
    "qwen38": ("Unsloth Qwen3.8-27B Official Guide", "https://unsloth.ai/docs/models/qwen3.8"),
    "gemma4-26b": ("Unsloth Gemma 4 Official Guide", "https://unsloth.ai/docs/models/gemma-4"),
    "gemma4-31b": ("Unsloth Gemma 4 Official Guide", "https://unsloth.ai/docs/models/gemma-4"),
    "glm53": ("Unsloth GLM-5.3-Flash Official Guide", "https://unsloth.ai/docs/models/glm-5.3-flash"),
    "ds41": ("Unsloth DeepSeek-V4.1-Flash Official Guide", "https://unsloth.ai/docs/models/deepseek-v4.1-flash"),
    "mistral5-nano": ("Unsloth Mistral-5-Nano Official Guide", "https://unsloth.ai/docs/models/mistral-5-nemochonk"),
}


def _recipe(
    *,
    rid: str,
    title: str,
    engine: str,
    hardware: str,
    summary: str,
    url: str,
    cmd: str,
    is_tessera: bool = False,
    is_alternative: bool = False,
) -> dict[str, Any]:
    return {
        "id": rid,
        "title": title,
        "engine": engine,
        "hardware": hardware,
        "summary": summary,
        "url": url,
        "cmd": cmd,
        "is_tessera": is_tessera,
        "is_alternative": is_alternative,
    }


_KINDLING_RECIPE_MODELS_V2: dict[str, str] = {
    "qwen4": "qwen4-35b-a3b",
    "mistral5-nano": "mistral-5-nano",
    "glm53": "glm-5.3-flash",
    "qwen38": "qwen3.8-27b",
    "ds41": "deepseek-v4.1-flash-1214",
    "muse-glimmer-30b": "muse-glimmer-1.5-30b",
}

_KINDLING_RECIPE_URL_PREFIX = "https://github.com/kindlingai/recipes/tree/main/"
_LEGACY_V1_RECIPE_CMD_RE = re.compile(
    r"npx\s+@kindlingai/recipe\s+\S*(?:-tessera-|-gr8\b|-1x-|-2x-|-4x-)",
    re.I,
)


def _kindling_recipe_url(model_id: str) -> str:
    return f"{_KINDLING_RECIPE_URL_PREFIX}{model_id}"


def _build_serving_recipes(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Build top 3-5 verified serving recipes for an arm (Tessera first wherever supported)."""
    fam = str(rec.get("family_key") or "").strip().lower()
    fmt = str(rec.get("format") or "").strip().lower()
    repo = str(rec.get("hf_repo") or "").strip().strip("/")
    repo_url = str(rec.get("hf_repo_url") or (f"https://huggingface.co/{repo}" if repo and "/" in repo else ""))
    manifest = str(rec.get("manifest") or "").strip()
    arm_name = str(rec.get("arm") or rec.get("slug") or "")
    vram = float(rec.get("gpu_vram_gib") or rec.get("disk_size_gib") or 0.0)
    ram = float(rec.get("ram_offload_gib") or 0.0)
    prov_low = str(rec.get("provider") or "").lower()

    # 1. Qwen4-35B-A3B EXLR8 v2 -> Tessera recipes FIRST, matched by GPU VRAM and PLE tier
    if fam == "qwen4" and "exlr8" in fmt:
        small_ple = 0.1 < ram < 25.0
        qwen4_url = _kindling_recipe_url("qwen4-35b-a3b")
        rtx5090_id = (
            "qwen4-35b-a3b-exlr8-small-tessera-1x-rtx5090"
            if small_ple
            else "qwen4-35b-a3b-exlr8-tessera-1x-rtx5090"
        )
        pool = {
            "rtx4080": _recipe(
                rid="qwen4-35b-a3b-exlr8-tessera-1x-rtx4080",
                title="Tessera on 1x RTX 4080 (16 GB)",
                engine="Tessera",
                hardware="1x RTX 4080 (16 GB)",
                summary="Pinned Kindling Tessera EXLR8 v2 recipe sized for 16 GB consumer GPUs with host-RAM PLE offload and FP8 KV.",
                url=qwen4_url,
                cmd="tesserax --recipe kindling:qwen4-35b-a3b serve",
                is_tessera=True,
            ),
            "mac16": _recipe(
                rid="qwen4-35b-a3b-exlr8-tessera-1x-mac-16gb",
                title="Tessera on Apple Silicon Mac (16 GB)",
                engine="Tessera",
                hardware="Apple Silicon Mac (16 GB)",
                summary="Native Metal recipe with compact 10.56 GB nf4_row host PLE table for 16 GB unified-memory Macs.",
                url=qwen4_url,
                cmd="tesserax --recipe kindling:qwen4-35b-a3b:metal serve",
                is_tessera=True,
            ),
            "rtx3090": _recipe(
                rid="qwen4-35b-a3b-exlr8-tessera-1x-rtx3090",
                title="Tessera on 1x RTX 3090 (24 GB)",
                engine="Tessera",
                hardware="1x RTX 3090 (24 GB)",
                summary="24 GB VRAM recipe with automatic host-RAM PLE tier selection and 256K FP8 KV cache.",
                url=qwen4_url,
                cmd="tesserax --recipe kindling:qwen4-35b-a3b serve",
                is_tessera=True,
            ),
            "rtx5090": _recipe(
                rid=rtx5090_id,
                title="Tessera on 1x RTX 5090 (32 GB)" + (" (Compact PLE)" if small_ple else ""),
                engine="Tessera",
                hardware="1x RTX 5090 (32 GB)",
                summary="Official Blackwell Tessera recipe (205 tok/s code C=1, built-in MTP-3, 256K FP8 KV, prefix reuse).",
                url=qwen4_url,
                cmd="tesserax --recipe kindling:qwen4-35b-a3b serve",
                is_tessera=True,
            ),
            "spark": _recipe(
                rid="qwen4-35b-a3b-exlr8-tessera-1x-spark",
                title="Tessera on 1x DGX Spark (128 GB)",
                engine="Tessera",
                hardware="1x DGX Spark (GB10)",
                summary="Unified-memory GB10 Tessera recipe (69.9 tok/s code C=1, Vision, long-context FP8 KV).",
                url=qwen4_url,
                cmd="tesserax --recipe kindling:qwen4-35b-a3b serve",
                is_tessera=True,
            ),
            "macstudio": _recipe(
                rid="qwen4-35b-a3b-exlr8-tessera-1x-mac-studio",
                title="Tessera on Mac Studio (Apple Silicon)",
                engine="Tessera",
                hardware="Mac Studio (Apple Silicon)",
                summary="Native Apple Silicon Metal Tessera recipe with FP8 Vision and native 1M context support.",
                url=qwen4_url,
                cmd="tesserax --recipe kindling:qwen4-35b-a3b:metal serve",
                is_tessera=True,
            ),
            "pro6000": _recipe(
                rid="qwen4-35b-a3b-exlr8-tessera-1x-rtx-pro-6000",
                title="Tessera on 1x RTX PRO 6000 (96 GB)",
                engine="Tessera",
                hardware="1x RTX PRO 6000 Blackwell",
                summary="Workstation Blackwell 96 GB recipe with MXFP8 dense/head kernels, Vision, and pooled FP8 KV.",
                url=qwen4_url,
                cmd="tesserax --recipe kindling:qwen4-35b-a3b serve",
                is_tessera=True,
            ),
            "strix": _recipe(
                rid="qwen4-35b-a3b-exlr8-tessera-1x-strix-halo",
                title="Tessera on AMD Strix Halo",
                engine="Tessera",
                hardware="AMD Strix Halo (gfx1151)",
                summary="Native ROCm/Vulkan Strix Halo recipe with built-in MTP-3 and 256K FP8 KV.",
                url=qwen4_url,
                cmd="tesserax --recipe kindling:qwen4-35b-a3b:rocm serve",
                is_tessera=True,
            ),
        }
        if vram > 0 and vram <= 16.5:
            order = ("rtx4080", "mac16", "rtx3090", "rtx5090", "spark")
        elif vram > 0 and vram <= 22.5:
            order = ("rtx5090", "rtx3090", "spark", "macstudio", "strix")
        else:
            order = ("rtx5090", "spark", "pro6000", "macstudio", "strix")
        return [pool[k] for k in order]

    # 2. Mistral-5-Nano EXLR8 -> Tessera recipes FIRST
    if fam == "mistral5-nano" and "exlr8" in fmt:
        m5_url = _kindling_recipe_url("mistral-5-nano")
        return [
            _recipe(
                rid="mistral-5-nano-exlr8-tessera-1x-spark",
                title="Tessera on 1x DGX Spark (128 GB)",
                engine="Tessera",
                hardware="1x DGX Spark (GB10)",
                summary="Official Tessera EXLR8 dense-overlay recipe with INT4_G32 head, built-in MTP-3, and 4M pooled FP8 KV.",
                url=m5_url,
                cmd="tesserax --recipe kindling:mistral-5-nano serve",
                is_tessera=True,
            ),
            _recipe(
                rid="mistral-5-nano-exlr8-tessera-2x-spark",
                title="Tessera on 2x DGX Spark (TP=2)",
                engine="Tessera",
                hardware="2x DGX Spark (GB10, TP=2)",
                summary="Two-node TP=2 Tessera recipe over 200G RoCEv2 with ARX FP8 collectives and MTP-3.",
                url=m5_url,
                cmd="tesserax --recipe kindling:mistral-5-nano:cuda:2x serve",
                is_tessera=True,
            ),
            _recipe(
                rid="mistral-5-nano-exlr8-tessera-1x-mac-studio",
                title="Tessera on Mac Studio (Apple Silicon)",
                engine="Tessera",
                hardware="Mac Studio (Apple Silicon)",
                summary="Native Metal 4 Tessera EXLR8 recipe for high-memory Apple Silicon workstations.",
                url=m5_url,
                cmd="tesserax --recipe kindling:mistral-5-nano:metal serve",
                is_tessera=True,
            ),
            _recipe(
                rid="mistral-5-nano-tessera-1x-spark",
                title="Tessera MXFP8 on 1x DGX Spark",
                engine="Tessera",
                hardware="1x DGX Spark (GB10)",
                summary="Higher-precision MXFP8 dense/head Tessera recipe over official Mistral-5-Nano weights.",
                url=m5_url,
                cmd="tesserax --recipe kindling:mistral-5-nano --profile mxfp8 serve",
                is_tessera=True,
            ),
        ]

    # 2b. GLM-5.3-Flash EXLR8 -> Tessera recipes FIRST
    if fam == "glm53" and "exlr8" in fmt:
        glm_url = _kindling_recipe_url("glm-5.3-flash")
        return [
            _recipe(
                rid="glm-5.3-flash-exlr8-tessera-1x-spark",
                title="Tessera on 1x DGX Spark (128 GB)",
                engine="Tessera",
                hardware="1x DGX Spark (GB10)",
                summary="Official Kindling Tessera EXLR8 recipe for GLM-5.3-Flash with automatic variant sizing and pooled FP8 KV.",
                url=glm_url,
                cmd="tesserax --recipe kindling:glm-5.3-flash serve",
                is_tessera=True,
            ),
            _recipe(
                rid="glm-5.3-flash-exlr8-tessera-2x-spark",
                title="Tessera on 2x DGX Spark (TP=2)",
                engine="Tessera",
                hardware="2x DGX Spark (GB10, TP=2)",
                summary="Two-node TP=2 Tessera EXLR8 recipe for higher-precision GLM-5.3-Flash tiers and long context.",
                url=glm_url,
                cmd="tesserax --recipe kindling:glm-5.3-flash:cuda:2x serve",
                is_tessera=True,
            ),
            _recipe(
                rid="glm-5.3-flash-exlr8-tessera-metal",
                title="Tessera on Apple Silicon (Mac Studio)",
                engine="Tessera",
                hardware="Apple Silicon Unified Memory",
                summary="Native Metal Tessera EXLR8 recipe with automatic hardware overlay resolution.",
                url=glm_url,
                cmd="tesserax --recipe kindling:glm-5.3-flash:metal serve",
                is_tessera=True,
            ),
            _recipe(
                rid="kindling-tessera-glm53",
                title="Kindling Tessera Engine",
                engine="Tessera",
                hardware="CUDA / Metal / ROCm / Intel",
                summary="Unified Kindling runtime with native EXLR8 codec support and automatic hardware tuning.",
                url="https://github.com/kindlingai/tessera",
                cmd="tesserax --recipe kindling:glm-5.3-flash serve",
                is_tessera=True,
            ),
        ]

    # 2c. Qwen3.8-27B EXLR8 -> Tessera recipes FIRST
    if fam == "qwen38" and "exlr8" in fmt:
        q38_url = _kindling_recipe_url("qwen3.8-27b")
        return [
            _recipe(
                rid="qwen3.8-27b-exlr8-tessera-cuda",
                title="Tessera on NVIDIA CUDA (RTX 5090 / Spark)",
                engine="Tessera",
                hardware="NVIDIA CUDA (16-128 GB)",
                summary="Official Kindling Tessera EXLR8 recipe for Qwen3.8-27B with automatic hardware overlay resolution.",
                url=q38_url,
                cmd="tesserax --recipe kindling:qwen3.8-27b serve",
                is_tessera=True,
            ),
            _recipe(
                rid="qwen3.8-27b-exlr8-tessera-metal",
                title="Tessera on Apple Silicon Mac (24 GB+)",
                engine="Tessera",
                hardware="Apple Silicon Mac (24 GB+)",
                summary="Native Metal Tessera EXLR8 recipe for Qwen3.8-27B with MTP-7 speculative decoding.",
                url=q38_url,
                cmd="tesserax --recipe kindling:qwen3.8-27b:metal serve",
                is_tessera=True,
            ),
            _recipe(
                rid="qwen3.8-27b-exlr8-tessera-rocm",
                title="Tessera on AMD ROCm",
                engine="Tessera",
                hardware="AMD ROCm / Strix Halo",
                summary="Native ROCm Tessera EXLR8 recipe for Qwen3.8-27B with 256K context support.",
                url=q38_url,
                cmd="tesserax --recipe kindling:qwen3.8-27b:rocm serve",
                is_tessera=True,
            ),
            _recipe(
                rid="kindling-tessera-qwen38",
                title="Kindling Tessera Engine",
                engine="Tessera",
                hardware="CUDA / Metal / ROCm / Intel",
                summary="Unified Kindling runtime with native EXLR8 codec support and automatic hardware tuning.",
                url="https://github.com/kindlingai/tessera",
                cmd="tesserax --recipe kindling:qwen3.8-27b serve",
                is_tessera=True,
            ),
        ]

    # 2d. Muse-Glimmer-1.5-30B EXLR8 -> Tessera recipes FIRST
    if fam == "muse-glimmer-30b" and "exlr8" in fmt:
        exlr8_repo = repo or "kindlingai/muse-glimmer-1.5-30b-exlr8"
        exlr8_url = repo_url or "https://huggingface.co/kindlingai/muse-glimmer-1.5-30b-exlr8"
        return [
            _recipe(
                rid="muse-glimmer-30b-exlr8-tessera-cuda",
                title="Tessera on NVIDIA CUDA (RTX 5090 / Spark)",
                engine="Tessera",
                hardware="NVIDIA CUDA (16-128 GB)",
                summary="Serve Muse-Glimmer-1.5-30B EXLR8 directly with Kindling Tessera and automatic Blackwell/CUDA kernel selection.",
                url=exlr8_url,
                cmd=f"tesserax --model hf:{exlr8_repo} serve",
                is_tessera=True,
            ),
            _recipe(
                rid="muse-glimmer-30b-exlr8-tessera-metal",
                title="Tessera on Apple Silicon Mac (24 GB+)",
                engine="Tessera",
                hardware="Apple Silicon Unified Memory",
                summary="Native Metal Tessera EXLR8 serving for Muse-Glimmer-1.5-30B.",
                url="https://github.com/kindlingai/tessera",
                cmd=f"tesserax --backend metal --model hf:{exlr8_repo} serve",
                is_tessera=True,
            ),
            _recipe(
                rid="kindling-tessera-muse-glimmer-30b",
                title="Kindling Tessera Engine",
                engine="Tessera",
                hardware="CUDA / Metal / ROCm / Intel",
                summary="Unified Kindling runtime with native EXLR8 codec support and automatic hardware tuning.",
                url="https://github.com/kindlingai/tessera",
                cmd=f"tesserax --model hf:{exlr8_repo} serve",
                is_tessera=True,
            ),
        ]

    # 3. DeepSeek-V4.1-Flash EXLR8 -> Kindling gr8 + Tessera FIRST
    if fam == "ds41" and "exlr8" in fmt:
        ds41_url = _kindling_recipe_url("deepseek-v4.1-flash-1214")
        return [
            _recipe(
                rid="deepseek-v4.1-flash-exlr8-4x-spark",
                title="Kindling gr8 / Tessera on 4x DGX Spark (TP=4)",
                engine="Kindling gr8",
                hardware="4x DGX Spark (GB10, TP=4)",
                summary="Verified 4x Spark TP=4 recipe (137.5 tok/s C=1 decode, FP8 KV, NVMe Engram streaming).",
                url=ds41_url,
                cmd="tesserax --recipe kindling:deepseek-v4.1-flash-1214:cuda:4x serve",
                is_tessera=True,
            ),
            _recipe(
                rid="kindling-gr8-engine",
                title="Kindling gr8 Multi-GPU CUDA Engine",
                engine="Kindling gr8",
                hardware="Multi-GPU CUDA / Blackwell",
                summary="Open CUDA TP/EP serving engine for DeepSeek-V4.1-Flash EXLR8 K3/K4 with NVMe Engram streaming.",
                url="https://github.com/kindlingai/gr8",
                cmd="git clone https://github.com/kindlingai/gr8",
                is_tessera=True,
            ),
            _recipe(
                rid="kindling-tessera-ds41",
                title="Kindling Tessera Engine",
                engine="Tessera",
                hardware="CUDA / Metal / Unified Memory",
                summary="Unified Kindling runtime with native DeepSeek-V4.1 codec support and automatic hardware tuning.",
                url="https://github.com/kindlingai/tessera",
                cmd="tesserax --recipe kindling:deepseek-v4.1-flash-1214 serve",
                is_tessera=True,
            ),
            _recipe(
                rid="deepseek-official-recipe",
                title="DeepSeek Official Deployment Notes",
                engine="DeepSeek Docs",
                hardware="Multi-GPU",
                summary="Official architecture, chat template, and recommended sampling parameters for DeepSeek-V4.1.",
                url="https://github.com/deepseek-ai/deepseek-recipe",
                cmd=f"hf download {repo or 'kindlingai/deepseek-v4.1-flash-1214-exlr8'}",
            ),
        ]

    # 4. FP8 checkpoints (Qwen4 FP8, Qwen3.8 FP8) -> Tessera FIRST, then vLLM, SGLang, TensorRT-LLM
    if fmt == "fp8":
        recipes: list[dict[str, Any]] = []
        if fam == "qwen4":
            qwen4_url = _kindling_recipe_url("qwen4-35b-a3b")
            recipes.extend([
                _recipe(
                    rid="qwen4-35b-a3b-fp8-tessera-1x-spark",
                    title="Tessera FP8 on 1x DGX Spark (128 GB)",
                    engine="Tessera",
                    hardware="1x DGX Spark (GB10)",
                    summary="Official Tessera FP8 recipe with Blackwell MXFP8 MoE kernels, DFlash2 speculative decoding, and 4M FP8 KV.",
                    url=qwen4_url,
                    cmd="tesserax --recipe kindling:qwen4-35b-a3b --profile fp8 serve",
                    is_tessera=True,
                ),
                _recipe(
                    rid="qwen4-35b-a3b-fp8-tessera-1x-rtx-pro-6000",
                    title="Tessera FP8 on 1x RTX PRO 6000 (96 GB)",
                    engine="Tessera",
                    hardware="1x RTX PRO 6000 Blackwell",
                    summary="96 GB Blackwell workstation FP8 recipe with native 20 GB FP8 PLE, Vision, and 1M context.",
                    url=qwen4_url,
                    cmd="tesserax --recipe kindling:qwen4-35b-a3b --profile fp8 serve",
                    is_tessera=True,
                ),
            ])
        else:
            recipes.append(
                _recipe(
                    rid=f"{fam}-fp8-tessera",
                    title="Kindling Tessera Engine (FP8)",
                    engine="Tessera",
                    hardware="CUDA / Blackwell / Apple Silicon",
                    summary="Run official FP8 weights directly with Tessera OpenAI-compatible serving and automatic kernel selection.",
                    url="https://github.com/kindlingai/tessera",
                    cmd=f"tesserax --model hf:{repo} serve",
                    is_tessera=True,
                )
            )
        recipes.extend([
            _recipe(
                rid=f"{fam}-fp8-vllm",
                title="vLLM OpenAI Server (FP8)",
                engine="vLLM",
                hardware="NVIDIA Ada / Hopper / Blackwell",
                summary="High-throughput FP8 continuous batching OpenAI-compatible server via vLLM.",
                url="https://docs.vllm.ai/en/latest/features/quantization/fp8/",
                cmd=f"vllm serve {repo} --port 8000",
            ),
            _recipe(
                rid=f"{fam}-fp8-sglang",
                title="SGLang Server (FP8)",
                engine="SGLang",
                hardware="NVIDIA Ada / Hopper / Blackwell",
                summary="RadixAttention prefix-caching FP8 serving with SGLang.",
                url="https://docs.sglang.io/advanced_features/quantization.html",
                cmd=f"python3 -m sglang.launch_server --model-path {repo} --port 8000",
            ),
        ])
        if len(recipes) < 4:
            recipes.append(
                _recipe(
                    rid=f"{fam}-fp8-trtllm",
                    title="NVIDIA TensorRT-LLM (FP8)",
                    engine="TensorRT-LLM",
                    hardware="NVIDIA Hopper / Blackwell",
                    summary="Compiled TensorRT-LLM FP8 engine with low-latency Blackwell GEMM kernels.",
                    url="https://github.com/NVIDIA/TensorRT-LLM",
                    cmd=f"trtllm-serve {repo} --port 8000",
                )
            )
        return recipes[:5]

    # 5. NVFP4 (Qwen4 NVFP4, Muse-Glimmer-1.5-30B NVFP4) -> Tessera FIRST, then vLLM, SGLang, TensorRT-LLM
    if fmt == "nvfp4":
        repo_arg = repo or "<owner>/<repo>"
        is_official_muse_nvfp4 = (
            fam == "muse-glimmer-30b"
            and (repo.lower() == "meta-models/muse-glimmer-1.5-30b-nvfp4" or prov_low == "meta")
        )
        if is_official_muse_nvfp4:
            first_recipe = _recipe(
                rid="muse-glimmer-30b-nvfp4-tessera",
                title="Tessera Official NVFP4 + DFlash-2 (1x DGX Spark)",
                engine="Tessera",
                hardware="NVIDIA Blackwell (DGX Spark / sm_121)",
                summary="Pinned Kindling Tessera recipe for official Meta Muse-Glimmer-1.5-30B NVFP4 with DFlash-2 speculative decoding.",
                url=_kindling_recipe_url("muse-glimmer-1.5-30b"),
                cmd="tesserax --recipe kindling:muse-glimmer-1.5-30b serve",
                is_tessera=True,
            )
        else:
            first_recipe = _recipe(
                rid=f"{fam}-nvfp4-tessera",
                title="Kindling Tessera (Native NVFP4)",
                engine="Tessera",
                hardware="NVIDIA Blackwell (RTX 50 / PRO 6000 / Spark)",
                summary="Native Blackwell NVFP4 loader and OpenAI-compatible server in Kindling Tessera.",
                url="https://github.com/kindlingai/tessera",
                cmd=f"tesserax --model hf:{repo_arg} serve",
                is_tessera=True,
            )
        return [
            first_recipe,
            _recipe(
                rid=f"{fam}-nvfp4-vllm",
                title="vLLM Server (ModelOpt NVFP4)",
                engine="vLLM",
                hardware="NVIDIA Blackwell (sm_100 / sm_120)",
                summary="Serve ModelOpt NVFP4 checkpoints with Blackwell hardware FP4 tensor cores in vLLM.",
                url="https://docs.vllm.ai/en/latest/features/quantization/",
                cmd=f"vllm serve {repo_arg} --port 8000",
            ),
            _recipe(
                rid=f"{fam}-nvfp4-sglang",
                title="SGLang Server (NVFP4)",
                engine="SGLang",
                hardware="NVIDIA Blackwell",
                summary="Launch NVFP4 checkpoints with RadixAttention prefix reuse via SGLang.",
                url="https://docs.sglang.io/advanced_features/quantization.html",
                cmd=f"python3 -m sglang.launch_server --model-path {repo_arg} --port 8000",
            ),
            _recipe(
                rid=f"{fam}-nvfp4-trtllm",
                title="NVIDIA TensorRT-LLM (ModelOpt NVFP4)",
                engine="TensorRT-LLM",
                hardware="NVIDIA Blackwell",
                summary="Official NVIDIA Model Optimizer / TensorRT-LLM FP4 runtime for maximum Blackwell throughput.",
                url="https://github.com/NVIDIA/TensorRT-LLM",
                cmd=f"trtllm-serve {repo_arg} --port 8000",
            ),
        ]

    # 5b. INT4 safetensors (Meta Muse-Glimmer packed fractional_q4 or generic W4A16 INT4)
    if fmt in ("int4", "fractional_q4"):
        repo_arg = repo or "<owner>/<repo>"
        if fam == "muse-glimmer-30b" and (repo.lower().startswith("meta-models/") or prov_low == "meta"):
            recipes = [
                _recipe(
                    rid="muse-glimmer-30b-int4-muse-inference",
                    title="Meta muse-inference (Packed QAT INT4)",
                    engine="muse-inference",
                    hardware="NVIDIA CUDA / Consumer GPUs",
                    summary="Official Meta reference runtime for Muse-Glimmer-1.5-30B packed fractional_q4 (group_size=256) QAT INT4 weights.",
                    url="https://github.com/meta-models/muse-inference",
                    cmd=f"git clone https://github.com/meta-models/muse-inference && hf download {repo_arg}",
                ),
            ]
            if repo_url and repo:
                recipes.append(
                    _recipe(
                        rid="muse-glimmer-30b-int4-hf-card",
                        title="Official Model Card & Getting Started Guide",
                        engine="HuggingFace Card",
                        hardware="NVIDIA CUDA",
                        summary="Packed INT4 quantization layout (packed_quant_config.json), chat template, and Meta setup instructions.",
                        url=repo_url,
                        cmd=f"hf download {repo_arg}",
                    )
                )
            return recipes[:4]
        recipes = [
            _recipe(
                rid=f"{fam}-int4-vllm",
                title="vLLM OpenAI Server (W4A16 INT4)",
                engine="vLLM",
                hardware="NVIDIA CUDA (Ampere / Ada / Hopper / Blackwell)",
                summary="Serve W4A16 INT4 safetensors checkpoints with Marlin/Cutlass kernels in vLLM.",
                url="https://docs.vllm.ai/en/latest/features/quantization/",
                cmd=f"vllm serve {repo_arg} --port 8000",
            ),
            _recipe(
                rid=f"{fam}-int4-sglang",
                title="SGLang Server (W4A16 INT4)",
                engine="SGLang",
                hardware="NVIDIA CUDA",
                summary="Launch W4A16 INT4 safetensors checkpoints with RadixAttention prefix caching in SGLang.",
                url="https://docs.sglang.io/advanced_features/quantization.html",
                cmd=f"python3 -m sglang.launch_server --model-path {repo_arg} --port 8000",
            ),
        ]
        if repo_url and repo:
            recipes.append(
                _recipe(
                    rid=f"{fam}-int4-hf-card",
                    title="Quant Model Card & Deployment Notes",
                    engine="HuggingFace Card",
                    hardware="NVIDIA CUDA",
                    summary="Checkpoint quantization config, chat template, and recommended inference flags on Hugging Face.",
                    url=repo_url,
                    cmd=f"hf download {repo_arg}",
                )
            )
        return recipes[:4]

    # 6. EXL3 / REXL3 (Qwen4 EXL3, DS4.1 EXL3) -> ExLlamaV3, TabbyAPI, Author Guide, Kindling Alternative
    if fmt == "exl3":
        recipes = [
            _recipe(
                rid=f"{fam}-exl3-exllamav3",
                title="ExLlamaV3 (Native EXL3 / REXL3)",
                engine="ExLlamaV3",
                hardware="NVIDIA CUDA (Multi-GPU / Spark)",
                summary="Official ExLlamaV3 engine supporting trellis EXL3 and mixed-precision SAGE-REXL3 checkpoints.",
                url="https://github.com/turboderp-org/exllamav3",
                cmd=f"hf download {repo} --local-dir ./{repo.split('/')[-1]}",
            ),
            _recipe(
                rid=f"{fam}-exl3-tabbyapi",
                title="TabbyAPI (OpenAI Server for ExLlamaV3)",
                engine="TabbyAPI",
                hardware="NVIDIA CUDA",
                summary="Drop-in OpenAI-compatible HTTP server backed by ExLlamaV3 with tensor parallelism and FP8/Q4 KV.",
                url="https://github.com/theroyallab/tabbyAPI",
                cmd=f"git clone https://github.com/theroyallab/tabbyAPI && hf download {repo}",
            ),
        ]
        if repo_url:
            recipes.append(
                _recipe(
                    rid=f"{fam}-exl3-repo-guide",
                    title="Quant Author Hardware & Offload Guide",
                    engine="HuggingFace Card",
                    hardware="Matched to Quant Tier",
                    summary=(
                        "Exact VRAM split, NVMe Engram streaming, and KV cache flags documented on the quant model card."
                        if fam == "ds41"
                        else "Exact VRAM split, host-RAM table offload, and KV cache flags documented on the quant model card."
                    ),
                    url=repo_url,
                    cmd=f"hf download {repo}",
                )
            )
        return recipes[:5]

    # BEGIN_FITQ_RECIPES
    if "fitq" in fmt:
        if fmt == "fitq2" or "fitq2" in repo.lower():
            recipes = []
            is_muse = fam == "muse-glimmer-30b"
            if repo_url:
                recipes.append(
                    _recipe(
                        rid="muse-glimmer-30b-cuteafd-fitq2-card" if is_muse else "qwen4-cuteafd-fitq2-card",
                        title="FITQ 2.0 Checkpoint & Format Manifest",
                        engine="CuteAFD",
                        hardware="NVIDIA RTX / DGX Spark",
                        summary=(
                            "FITQ 2.0 safetensors package (fitq_manifest.json) with fq6 core weights and BF16 embeddings/lm_head (no host PLE offload)."
                            if is_muse
                            else "FITQ 2.0 safetensors package (fitq_manifest.json + cuteafd.json) with fq6 core and host FP8 PLE offload."
                        ),
                        url=repo_url,
                        cmd=f"hf download {repo}",
                    )
                )
            recipes.append(
                _recipe(
                    rid="muse-glimmer-30b-cuteafd-engine-fitq2" if is_muse else "qwen4-cuteafd-engine-fitq2",
                    title="CuteAFD Runtime (FITQ 2.0 Loader)",
                    engine="CuteAFD",
                    hardware="NVIDIA RTX / DGX Spark",
                    summary=(
                        "Reference CuteAFD serving engine with native FITQ 2.0 loader."
                        if is_muse
                        else "Reference CuteAFD serving engine with native FITQ 2.0 loader and host PLE offload."
                    ),
                    url="https://github.com/tpurtell/cuteafd",
                    cmd="git clone -b dev https://github.com/tpurtell/cuteafd",
                )
            )
            return recipes[:4]
        if fam == "mistral5-nano":
            recipes = []
            if repo_url:
                recipes.append(
                    _recipe(
                        rid="mistral5-nano-oxil-fitq-card",
                        title="OXIL Engine FITQ Checkpoint & Guide",
                        engine="OXIL Engine",
                        hardware="Apple Silicon / Metal / CUDA",
                        summary="Model card, oQh v2 FITQ format metadata, and runtime launch notes for this checkpoint.",
                        url=repo_url,
                        cmd=f"hf download {repo}",
                    )
                )
            if not recipes:
                recipes.append(
                    _recipe(
                        rid="mistral5-nano-fitq-ref",
                        title="FITQ Reference Runtime & Format Docs",
                        engine="FITQ Reference",
                        hardware="Apple Silicon / Metal / CUDA",
                        summary="Reference FITQ format tooling and checkpoint loader documentation.",
                        url="https://github.com/Morrowmake/fitq",
                        cmd="git clone https://github.com/Morrowmake/fitq",
                    )
                )
            return recipes[:4]
        is_launch80 = "launch80" in prov_low or "launch80" in repo.lower()
        recipes = [
            _recipe(
                rid="qwen4-tensorfold-fitq-recipes",
                title="TensorFold FITQ Recipes & Benchmarks",
                engine="TensorFold",
                hardware="NVIDIA Blackwell (sm_120 / sm_121)",
                summary="Verified TensorFold launch recipes and Blackwell prefill/decode configs for Qwen4 FITQ quants.",
                url="https://github.com/aktor-lab/Qwen4-TensorFold-FITQ",
                cmd=f"git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ && hf download {repo}",
            ),
            _recipe(
                rid="qwen4-tensorfold-engine",
                title="TensorFold Engine (qwen4-fitq Branch)",
                engine="TensorFold",
                hardware="NVIDIA Blackwell",
                summary="High-speed trellis inference runtime for Qwen4 FITQ checkpoints with host PLE offload.",
                url="https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq",
                cmd="git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold",
            ),
            _recipe(
                rid="qwen4-saber-engine" if is_launch80 else "qwen4-morrowmake-fitq",
                title="Saber Engine (Launch80 FITQ Runtime)" if is_launch80 else "Morrowmake FITQ Reference Runtime",
                engine="Saber Engine" if is_launch80 else "FITQ Reference",
                hardware="NVIDIA CUDA",
                summary=(
                    "Dedicated Saber runtime linked by Launch80 for serving packed-row PLE FITQ checkpoints."
                    if is_launch80
                    else "Reference FITQ quantizer and inference tooling from Morrowmake."
                ),
                url="https://github.com/GGZ14/saber-engine" if is_launch80 else "https://github.com/Morrowmake/fitq",
                cmd=f"git clone {'https://github.com/GGZ14/saber-engine' if is_launch80 else 'https://github.com/Morrowmake/fitq'}",
            ),
        ]
        return recipes[:4]
    # END_FITQ_RECIPES

    # 7. LAMQ (Mistral-5-Nano LookAtMyQuant)
    if fmt == "lamq":
        return [
            _recipe(
                rid="mistral5-nano-lamq-apple",
                title="LookAtMyQuant (lamq) on Apple Silicon",
                engine="LookAtMyQuant",
                hardware="Apple Silicon Mac (16-64 GB)",
                summary="Install via PyPI and serve with automatic disk/unified-memory expert streaming.",
                url="https://pypi.org/project/lookatmyquant/",
                cmd=f"pip install lookatmyquant && lamq serve {repo} --port 8080",
            ),
            _recipe(
                rid="mistral5-nano-lamq-cuda",
                title="LookAtMyQuant (lamq) on NVIDIA CUDA",
                engine="LookAtMyQuant",
                hardware="NVIDIA CUDA (12-48 GB VRAM)",
                summary="CUDA backend with host-RAM expert streaming presets for consumer and workstation GPUs.",
                url="https://pypi.org/project/lookatmyquant/",
                cmd=f"pip install 'lookatmyquant[cuda]' && lamq serve {repo} --device cuda --port 8080",
            ),
            _recipe(
                rid="mistral5-nano-lamq-card",
                title="LAMQ Memory Preset & Cache Guide",
                engine="HuggingFace Card",
                hardware="Mac / CUDA",
                summary="Exact --preset and --cache-gb tuning flags documented on the checkpoint repository.",
                url=repo_url or "https://pypi.org/project/lookatmyquant/",
                cmd=f"lamq generate {repo} -p \"Explain sparse MoE routing.\"",
            ),
        ]

    # 7b. UTQ (Unified Trellis Quantization, utq.v1 — CUDA vLLM + Apple Silicon MLX/oMLX)
    if fmt == "utq":
        return [
            _recipe(
                rid=f"{fam}-utq-vllm",
                title="vLLM Server (UTQ CUDA)",
                engine="vLLM + utq",
                hardware="NVIDIA CUDA (8-32 GB VRAM)",
                summary="Install utq==0.2.0 and serve the unmodified utq.v1 safetensors checkpoint in vLLM.",
                url=repo_url or "https://pypi.org/project/utq/",
                cmd=f"pip install utq==0.2.0 && vllm serve {repo} --trust-remote-code --language-model-only --gpu-memory-utilization 0.95",
            ),
            _recipe(
                rid=f"{fam}-utq-mlx",
                title="UTQ on Apple Silicon (MLX / oMLX)",
                engine="utq.mlx",
                hardware="Apple Silicon Mac (16-64 GB)",
                summary="Run the exact same utq.v1 safetensors checkpoint natively on Apple Silicon Metal with zero re-encoding.",
                url=repo_url or "https://pypi.org/project/utq/",
                cmd=f'pip install "utq[mlx,vlm]==0.2.0" tiktoken xgrammar && utq mlx generate {repo} --trust-remote-code -p "Write a Python LRU cache." -n 128',
            ),
            _recipe(
                rid=f"{fam}-utq-verify",
                title="Verify UTQ Checksums Locally (stdlib-only)",
                engine="utq CLI",
                hardware="Any CPU / GPU",
                summary="Verify utq.v1 shard alignment, header metadata, and SHA-256 digests directly from disk.",
                url=repo_url or "https://pypi.org/project/utq/",
                cmd=f"pip install --no-deps utq==0.2.0 && utq verify ./{repo.split('/')[-1]} --strict-align --check-sha256",
            ),
        ]

    # 7c. Formats with no recipes of their own (RAD, HTR, MLX, AWQ, MXFP4, official base, ...) -> model card, never GGUF commands
    if fmt != "gguf":
        if not repo_url:
            return []
        if rec.get("is_official_base") is True:
            return [
                _recipe(
                    rid=f"{fam}-{_slugify_cmd_part(fmt, 'base')}-model-card",
                    title="Official Base Weights & Serving Guide",
                    engine="HuggingFace Card",
                    hardware="",
                    summary=f"See the model author's Hugging Face page for serving engines and commands for these official {clean_format_label(fmt)} base weights.",
                    url=repo_url,
                    cmd="",
                )
            ]
        return [
            _recipe(
                rid=f"{fam}-{_slugify_cmd_part(fmt, 'quant')}-model-card",
                title="Setup Guide from the Quant Author",
                engine="HuggingFace Card",
                hardware="",
                summary=f"See the author's Hugging Face page for the engine and commands that run this {clean_format_label(fmt)} quant.",
                url=repo_url,
                cmd="",
            )
        ]

    # 8. GGUF (all 7 families) -> llama.cpp (+ ik_llama.cpp for big MoE), Unsloth model guide, LM Studio, Ollama/Gemma docs
    qtag = _extract_gguf_quant_tag(manifest, arm_name)
    hf_sel = f"{repo}:{qtag}" if repo else "<owner>/<repo>:Q4_K_M"
    recipes = [
        _recipe(
            rid=f"{fam}-gguf-llamacpp",
            title="llama.cpp OpenAI Server (llama-server)",
            engine="llama.cpp",
            hardware="CUDA / Metal / Vulkan / CPU",
            summary=f"Pull and serve {qtag} directly from Hugging Face with OpenAI-compatible API and Flash Attention.",
            url="https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md",
            cmd=f"llama-server -hf {hf_sel} -ngl 99 -fa on -c 32768 --port 8080",
        ),
    ]
    if fam in ("ds41", "glm53", "glm54"):
        recipes.append(
            _recipe(
                rid=f"{fam}-gguf-ik-llamacpp",
                title="ik_llama.cpp (Hybrid MoE CPU+GPU Offload)",
                engine="ik_llama.cpp",
                hardware="Multi-GPU / High-RAM Hybrid",
                summary="High-throughput llama.cpp fork tuned for large sparse MoE models with selective CPU expert offload.",
                url="https://github.com/ikawrakow/ik_llama.cpp",
                cmd=f"llama-server -hf {hf_sel} -ngl 99 -ot exps=CPU -fa on -c 32768 --port 8080",
            )
        )
    if fam in _UNSLOTH_MODEL_GUIDES:
        g_title, g_url = _UNSLOTH_MODEL_GUIDES[fam]
        recipes.append(
            _recipe(
                rid=f"{fam}-gguf-unsloth-guide",
                title=g_title,
                engine="Unsloth Docs",
                hardware="CUDA / Metal / CPU",
                summary="Recommended sampling defaults, chat template settings, and hardware flags for this model family.",
                url=g_url,
                cmd=f"llama-cli -hf {hf_sel} -ngl 99 -fa on",
            )
        )
    recipes.append(
        _recipe(
            rid=f"{fam}-gguf-lmstudio",
            title="LM Studio (Desktop & lms CLI)",
            engine="LM Studio",
            hardware="macOS / Windows / Linux",
            summary="One-command download and local OpenAI server with GUI hardware offloading controls.",
            url="https://lmstudio.ai/docs/app/basics/download-model",
            cmd=f"lms get {repo or '<owner>/<repo>'}",
        )
    )
    if fam not in ("ds41", "glm53", "glm54"):
        recipes.append(
            _recipe(
                rid=f"{fam}-gguf-ollama",
                title="Ollama Direct Hugging Face Run",
                engine="Ollama",
                hardware="macOS / Windows / Linux",
                summary="Pull and chat with this GGUF directly from Hugging Face using Ollama's hf.co runner.",
                url="https://docs.ollama.com/modelfile",
                cmd=f"ollama run hf.co/{hf_sel}",
            )
        )
    if fam in ("gemma4-26b", "gemma4-31b"):
        recipes.append(
            _recipe(
                rid=f"{fam}-google-gemma4-docs",
                title="Google Gemma 4 Official Documentation",
                engine="Google Docs",
                hardware="CUDA / Metal / CPU",
                summary="Official Gemma 4 architecture, chat formatting, and deployment reference from Google.",
                url="https://ai.google.dev/gemma/docs/core/gemma_4",
                cmd=f"hf download {repo or '<owner>/<repo>'}",
            )
        )
    return recipes[:5]


def stamp_added_dates(arms: list[dict[str, Any]], seen: dict[str, dict[str, Any]], now: str) -> None:
    """Set `added_at_utc`: when each arm first appeared on the published board.

    `seen` maps slug -> previously published arm. Known slugs keep their date. A new slug that
    replaces a removed one for the same single-quant repo@revision is a rename and inherits its
    date (GGUF repos hold many quants per revision, so they never match this way).
    """

    def by_repo(items: Iterable[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
        out: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for a in items:
            k = (str(a.get("hf_repo") or ""), str(a.get("revision") or ""))
            if all(k) and a.get("format") != "gguf":
                out.setdefault(k, []).append(a)
        return out

    slugs = {a["slug"] for a in arms}
    removed = by_repo(old for slug, old in seen.items() if slug not in slugs)
    renamed = {
        new[0]["slug"]: removed[k][0]
        for k, new in by_repo(arms).items()
        if len(new) == 1 and len(removed.get(k, [])) == 1
    }
    for a in arms:
        old = seen.get(a["slug"]) or renamed.get(a["slug"])
        a["added_at_utc"] = old.get("added_at_utc") if old else now


def annotate_repo_links_and_recipes(arm_records: list[dict[str, Any]]) -> None:
    """Attach verified HuggingFace links and top 3-5 serving recipes to every arm record."""
    for rec in arm_records:
        links = _build_hf_links(
            str(rec.get("hf_repo") or ""),
            str(rec.get("revision") or ""),
            str(rec.get("manifest") or ""),
        )
        rec["hf_repo_url"] = links["hf_repo_url"]
        rec["hf_direct_url"] = links["hf_direct_url"]
        rec["hf_direct_label"] = links["hf_direct_label"]
        rec["recipes"] = _build_serving_recipes(rec)


def load_arm_record(
    arm_dir: Path,
    public: bool = False,
    *,
    allow_bpw_mismatch: bool = False,
) -> dict[str, Any]:
    """Load one arm directory into a clean v1.0 leaderboard record."""
    summary_path = arm_dir / "scores" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError(f"Expected JSON object in {summary_path}")
    run_meta = rc._load_json_opt(arm_dir / "run_meta.json") or {}
    if not isinstance(run_meta, dict):
        raise ValueError(f"Expected JSON object in {arm_dir / 'run_meta.json'}")
    meta = dict(summary.get("metadata") or {})
    meta.update({k: v for k, v in run_meta.items() if v is not None})

    arm_name = str(meta.get("arm") or arm_dir.name)
    display_label = str(meta.get("display_label") or arm_name)
    slug = arm_dir.name
    teacher_hint = str(meta.get("teacher_repo") or meta.get("teacher_id") or "")
    fam_key, fam_short, fam_disp = normalize_family(
        str(meta.get("family") or ""),
        arm_name=arm_name,
        teacher_id=teacher_hint,
    )
    fmt = str(meta.get("format") or "quant")
    fmt_label = clean_format_label(fmt)
    ple_mode = str(meta.get("ple_mode") or "")
    hw_disp = rc.clean_hardware_display(str(meta.get("hardware") or ""))
    vis_sources = [
        run_meta.get("visibility"),
        summary.get("visibility"),
        (summary.get("metadata") or {}).get("visibility") if isinstance(summary.get("metadata"), dict) else None,
    ]
    vis_norm = [str(v).strip().lower() for v in vis_sources if v is not None and str(v).strip()]
    if any(v in ("private", "internal", "hidden") for v in vis_norm):
        raw_visibility = "private"
        visibility = "private"
    else:
        raw_visibility = next((v for v in vis_sources if v is not None and str(v).strip()), None)
        visibility = str(raw_visibility or "public").strip().lower()

    model_id, revision = _normalize_repo_and_revision(
        str(meta.get("model_id_or_path") or meta.get("hf_repo") or ""),
        str(meta.get("revision") or ""),
        str(meta.get("commit_sha") or ""),
        str(meta.get("quant_revision") or ""),
        where=f"arm({slug})",
    )
    is_priv = rc.is_private_arm(arm_name, fmt, visibility=raw_visibility, hf_repo=model_id)
    if public and is_priv:
        raise ValueError(f"Refusing to load private/internal arm {slug!r} (visibility={visibility!r}) in --public mode")

    # Footprint / BPW (fail-closed on negative/zero/non-finite or >0.01 bpw mismatch unless opted out)
    eff_bpw = rc._opt_positive_strict(meta.get("effective_bpw"), "effective_bpw", slug)
    eff_bpw_wo = rc._opt_positive_strict(meta.get("effective_bpw_weights_only"), "effective_bpw_weights_only", slug)
    routed_bpw = rc._opt_positive_strict(meta.get("routed_bpw"), "routed_bpw", slug)
    disk_size_gib = rc._opt_positive_strict(meta.get("disk_size_gib"), "disk_size_gib", slug)
    awb = rc._opt_positive_strict(meta.get("active_weight_bytes"), "active_weight_bytes", slug)
    tp = rc._opt_positive_strict(meta.get("total_params"), "total_params", slug)

    if disk_size_gib is None and awb is not None:
        disk_size_gib = awb / float(2**30)
    bpw_status, bpw_computed, bpw_abs_diff = rc.validate_bpw_consistency(
        eff_bpw,
        awb,
        tp,
        where=f"arm({slug})",
        strict=not allow_bpw_mismatch,
    )
    if eff_bpw is None and bpw_computed is not None:
        eff_bpw = bpw_computed

    footprint_scope, raw_scopes = rc.extract_footprint_scopes(meta, where=f"arm({slug})")
    # P2-3: Normalize qwen38 footprint_scope consistently across GGUF, EXLR8, and FP8
    # (all Qwen3.8 GGUFs and EXLR8 exclude separate optional mmproj/vision and MTP weights;
    # Qwen/Qwen3.8-27B-FP8 includes the 0.858 GiB vision encoder and excludes 0.444 GiB mtp.safetensors).
    if fam_key == "qwen38":
        fmt_low = fmt.strip().lower()
        if fmt_low == "gguf" or footprint_scope.startswith("text_decoder_only"):
            footprint_scope = "text_decoder_only"
        elif fmt_low in ("fp8", "bf16") and footprint_scope in ("", "full"):
            footprint_scope = "text_plus_vision_excl_mtp"
    footprint_scopes = {
        sk: {
            "disk_size_gib": _r(sv.get("disk_size_gib"), 2),
            "effective_bpw": _r(sv.get("effective_bpw"), 3),
        }
        for sk, sv in raw_scopes.items()
    }

    mem_split = _memory_split(meta, disk_size_gib, f"arm({slug})")
    mem_split["offload_note"] = _normalize_offload_note(fam_key, mem_split["offload_note"])

    # P0-2: Unify host-offload disk_size_gib accounting (e.g., DS41 EXLR8 decoder_only -> full_with_engram)
    # so disk_size_gib includes the mandatory host table across all providers while gpu_vram_gib stays decoder-only.
    if (
        footprint_scope == "decoder_only"
        and mem_split["ram_offload_gib"] is not None
        and float(mem_split["ram_offload_gib"]) > 0.01
    ):
        full_eng = raw_scopes.get("full_with_engram")
        if full_eng and full_eng.get("disk_size_gib") is not None:
            disk_size_gib = float(full_eng["disk_size_gib"])
        elif mem_split["total_footprint_gib"] is not None:
            disk_size_gib = float(mem_split["total_footprint_gib"])
        footprint_scope = "full_with_engram"

    bpw_for_plot = eff_bpw if eff_bpw is not None else routed_bpw
    bpw_kind = "effective" if eff_bpw is not None else ("routed" if routed_bpw is not None else None)

    # P0-1: Explicit GPU BPW (excl. host table) vs Total BPW (total_footprint_bytes * 8 / total_params_incl_table)
    gpu_bpw: float | None = _r(bpw_for_plot, 4) if bpw_for_plot is not None else None
    total_bpw: float | None = None
    gib8 = 8.0 * float(1024**3)
    if bpw_for_plot is not None and fam_key in FAMILY_FOOTPRINT_SPECS and mem_split["total_footprint_gib"] is not None:
        total_bpw = round(
            float(mem_split["total_footprint_gib"]) * gib8 / float(FAMILY_FOOTPRINT_SPECS[fam_key]["total_params"]),
            4,
        )
    elif "full_with_engram" in raw_scopes and raw_scopes["full_with_engram"].get("effective_bpw") is not None:
        total_bpw = round(float(raw_scopes["full_with_engram"]["effective_bpw"]), 4)
    elif bpw_for_plot is not None and float(mem_split["ram_offload_gib"] or 0.0) <= 0.01:
        total_bpw = round(float(bpw_for_plot), 4)

    full_s = _extract_slice_summary(summary.get("full_release"), where=f"{slug}:full_release")
    fast_s = _extract_slice_summary(summary.get("fast_core"), where=f"{slug}:fast_core")
    proc_s = _extract_slice_summary(summary.get("procedural"), where=f"{slug}:procedural")

    # Fill missing logit_summary metrics (clean_run, cliff_1, flip_regret, nkl) from run_meta when present
    lsm = meta.get("logit_summary_metrics") or {}
    fs_lsm = lsm.get("full_standard") if isinstance(lsm, dict) else None
    if full_s is not None and isinstance(fs_lsm, dict):
        if full_s.get("expected_clean_run") is None and fs_lsm.get("clean_run_1nat") is not None:
            full_s["expected_clean_run"] = _r(rc._opt_float(fs_lsm.get("clean_run_1nat")), 1)
        if full_s.get("cliff_rate_1") is None and fs_lsm.get("cliff_1nat") is not None:
            c1 = rc._opt_unit_rate_strict(fs_lsm.get("cliff_1nat"), "logit_summary_metrics.cliff_1nat", slug)
            full_s["cliff_rate_1"] = _r(c1, 6)
        if full_s.get("flip_regret") is None and fs_lsm.get("flip_regret") is not None:
            full_s["flip_regret"] = _r(rc._opt_float(fs_lsm.get("flip_regret")), 6)
        if full_s.get("nkl") is None and fs_lsm.get("nkl") is not None:
            full_s["nkl"] = _r(rc._opt_float(fs_lsm.get("nkl")), 6)

    # Single-round Top-1 percentages directly from unrounded floats in [0, 1]
    top1_raw = dict(meta.get("top1_match_rate") or {})
    top1: dict[str, float] = {}
    for k, v in top1_raw.items():
        if v is None:
            continue
        rv = rc._opt_unit_rate_strict(v, f"top1_match_rate[{k}]", slug)
        if rv is not None:
            top1[k] = round(rv * 100.0, 2)
    if full_s and full_s.get("top1_match_rate") is not None:
        top1["full_release"] = round(float(full_s["top1_match_rate"]) * 100.0, 2)
    if fast_s and fast_s.get("top1_match_rate") is not None:
        top1["fast_core"] = round(float(fast_s["top1_match_rate"]) * 100.0, 2)
    if proc_s and proc_s.get("top1_match_rate") is not None:
        top1["procedural"] = round(float(proc_s["top1_match_rate"]) * 100.0, 2)

    teacher_repo = str(meta.get("teacher_repo") or "")
    teacher_dtype = str(meta.get("teacher_dtype") or "")
    teacher_src_dtype = str(meta.get("teacher_source_checkpoint_dtype") or "")
    if not teacher_src_dtype:
        if fam_key == "ds41":
            teacher_src_dtype = "fp8/fp4"
        elif fam_key == "mistral5-nano":
            teacher_src_dtype = "fp8/mxfp4"
    teacher_comp_dtype = str(meta.get("teacher_compute_dtype") or teacher_dtype)
    ple_container = str(meta.get("ple_container") or "")
    ple_precision = str(meta.get("ple_precision") or "")
    coverage_note = str(
        meta.get("coverage_note")
        or (summary.get("fast_core") or {}).get("coverage_note")
        or (summary.get("full_release") or {}).get("coverage_note")
        or ""
    )
    raw_fc_rows = meta.get("fast_core_rows") if meta.get("fast_core_rows") is not None else (summary.get("fast_core") or {}).get("fast_core_rows")
    raw_fc_exp = meta.get("fast_core_expected_rows") if meta.get("fast_core_expected_rows") is not None else (summary.get("fast_core") or {}).get("fast_core_expected_rows")
    fast_core_rows = int(raw_fc_rows) if isinstance(raw_fc_rows, (int, float)) and not isinstance(raw_fc_rows, bool) else None
    fast_core_expected_rows = int(raw_fc_exp) if isinstance(raw_fc_exp, (int, float)) and not isinstance(raw_fc_exp, bool) else None
    suite_complete = bool(meta.get("suite_complete", True))
    if fast_core_rows is not None and fast_core_expected_rows is not None and fast_core_rows < fast_core_expected_rows:
        suite_complete = False

    full_score_doc = rc._load_json_opt(arm_dir / "scores" / "full_release.json") or {}
    fast_score_doc = rc._load_json_opt(arm_dir / "scores" / "fast_core.json") or {}
    full_scorecard_sha256 = str(full_score_doc.get("scorecard_sha256") or "") if isinstance(full_score_doc, dict) else ""
    fast_scorecard_sha256 = str(fast_score_doc.get("scorecard_sha256") or "") if isinstance(fast_score_doc, dict) else ""

    # P0-4 / M3: Bind both cvar5_kl value and cvar5_method against the authoritative score JSON so
    # summary.json cannot drift from full_release.json/fast_core.json or emit unverified legacy CVaR.
    for s_name, s_blk, s_doc in (("full_release", full_s, full_score_doc), ("fast_core", fast_s, fast_score_doc)):
        if s_blk is None:
            continue
        doc_cvar = rc._opt_float(s_doc.get("cvar5_kl")) if isinstance(s_doc, dict) else None
        doc_meth = str(s_doc.get("cvar5_method") or "").strip() if isinstance(s_doc, dict) else ""
        cur_meth = str(s_blk.get("cvar5_method") or doc_meth or "").strip()
        sum_cvar = rc._opt_float(s_blk.get("cvar5_kl"))
        if doc_cvar is not None:
            if sum_cvar is not None and abs(sum_cvar - doc_cvar) > 1e-5:
                raise ValueError(
                    f"CVaR-5% parity violation for {slug} ({s_name}): "
                    f"summary.json cvar5_kl={sum_cvar:.6f} != authoritative scorecard cvar5_kl={doc_cvar:.6f} "
                    f"(diff={abs(sum_cvar - doc_cvar):.6f} > 1e-5)"
                )
            s_blk["cvar5_kl"] = _r(doc_cvar, 6)
            s_blk["cvar5_method"] = cur_meth or "global_token_tail_fp64"
        else:
            s_blk["cvar5_kl"] = None
            if not cur_meth or cur_meth == "global_token_tail_fp64":
                s_blk["cvar5_method"] = "row_avg_legacy"
            else:
                s_blk["cvar5_method"] = cur_meth

    provider = infer_provider(f"{arm_name} {slug}", fmt, str(meta.get("provider") or ""), hf_repo=model_id)
    manifest = _scrub_local_path(str(meta.get("manifest") or meta.get("quant_file") or ""))
    file_sha256 = _scrub_local_path(str(meta.get("file_sha256") or ""))
    pack_sha256, fast_pack_sha256, proc_pack_sha256 = rc.extract_pack_hashes(summary, meta)
    # Any field may hold the hash; extract_pack_hashes returns only the first one it finds.
    if retired := vs.retired_pack_error(*re.findall(r"\b[0-9a-f]{64}\b", json.dumps([summary, meta]).lower())):
        raise ValueError(f"{arm_dir}: {retired}")
    corpus_tokens_sha256, fast_corpus_tokens_sha256 = compute_corpus_tokens_sha256(summary)

    kl_mode = str(meta.get("kl_mode") or "exact_full_vocab")
    scoring_mode = _scoring_mode_from_kl_mode(kl_mode)
    primary_blk = full_s or fast_s
    domains_count = len((primary_blk or {}).get("by_domain") or {})
    is_full_10_domain = all(d in ((primary_blk or {}).get("by_domain") or {}) for d in rc.DOMAIN_ORDER)
    is_primary_ranked = bool(scoring_mode == "exact_full_vocab" and is_full_10_domain)

    is_official_base = bool(meta.get("is_official_base"))
    # Trust tier: "verified" (independently evaluated + private canary/Benchmax checked) vs "community"
    raw_tier = str(meta.get("trust_tier") or "").strip().lower()
    if raw_tier in ("verified", "community"):
        trust_tier = raw_tier
    elif is_official_base:
        trust_tier = "verified"
    else:
        bm_st = (full_s or fast_s or {}).get("benchmax_status", "N/A")
        trust_tier = "verified" if bm_st in ("OK", "WATCH", "ALARM", "FLAG", "BASE") else "community"

    raw_repro = _scrub_local_path(str(meta.get("seal_receipt_cmd") or meta.get("repro_cmd") or ""))
    if raw_repro and ("--out " in raw_repro or "--out=" in raw_repro) and (
        "--from-summary public_receipts/" in raw_repro
        or ("--format openai-api" in raw_repro and "--teacher-pack" in raw_repro and "--api-base" in raw_repro)
    ):
        built_cmd = raw_repro
    else:
        built_cmd = _build_repro_cmd(
            teacher_repo or MODEL_TEACHER_INFO.get(fam_key, {}).get("teacher_repo", ""),
            model_id,
            fmt,
            manifest,
            revision=revision,
            slug=slug,
            family_key=fam_key,
            provider=provider,
            kl_mode=kl_mode,
            disk_size_gib=disk_size_gib,
            effective_bpw=eff_bpw,
            slice_name="fast_core",
        )
    cmd_fields = (
        {"seal_receipt_cmd": built_cmd}
        if "--from-summary" in built_cmd
        else {"repro_cmd": built_cmd}
    )

    rec = {
        "slug": slug,
        "arm": arm_name,
        "display_label": display_label,
        "provider": provider,
        "family_key": fam_key,
        "family_short": fam_short,
        "family_display": fam_disp,
        "format": fmt,
        "format_label": fmt_label,
        "is_official_base": is_official_base,
        "activation_quant": str(meta.get("activation_quant") or "").strip() or _activation_quant_label(fmt, model_id),
        "is_qat": bool(meta.get("is_qat")) or _is_qat_arm(slug, arm_name, display_label),
        "ple_mode": ple_mode,
        "ple_container": ple_container,
        "ple_precision": ple_precision,
        "hardware": hw_disp,
        "eval_backend": str(meta.get("eval_backend") or meta.get("engine") or ""),
        "kl_mode": kl_mode,
        "scoring_mode": scoring_mode,
        "domains_count": domains_count,
        "is_full_10_domain": is_full_10_domain,
        "is_primary_ranked": is_primary_ranked,
        "suite_complete": suite_complete,
        "coverage_note": coverage_note,
        "fast_core_rows": fast_core_rows,
        "fast_core_expected_rows": fast_core_expected_rows,
        "trust_tier": trust_tier,
        "submitter": _scrub_local_path(str(meta.get("submitter") or "")),
        "hf_repo": model_id,
        "revision": revision,
        "is_pinned": bool(re.fullmatch(r"[0-9a-f]{40}", revision)),
        "manifest": manifest,
        "file_sha256": file_sha256,
        "file_sha256_scope": (
            (
                f"manifest + selected-shard metadata; footprint: {footprint_scope}"
                if footprint_scope
                else "manifest + selected-shard metadata"
            )
            if "exlr8_manifest" in str(meta.get("footprint_source_method") or "").lower()
            else (
                "shard-index metadata"
                if "safetensors" in str(meta.get("footprint_source_method") or "").lower()
                else (
                    "multi-shard metadata"
                    if re.search(r"-\d{5}-of-\d{5}\.gguf$", manifest, re.IGNORECASE)
                    else (
                        "single GGUF file"
                        if manifest.lower().endswith(".gguf")
                        else (
                            f"manifest / metadata; footprint: {footprint_scope}"
                            if footprint_scope
                            else "artifact / metadata"
                        )
                    )
                )
            )
        ),
        "pack_sha256": pack_sha256,
        "fast_pack_sha256": fast_pack_sha256,
        "corpus_tokens_sha256": corpus_tokens_sha256,
        "fast_corpus_tokens_sha256": fast_corpus_tokens_sha256,
        "pack_sha_note": "",
        "procedural_pack_sha256": proc_pack_sha256,
        "full_scorecard_sha256": full_scorecard_sha256,
        "fast_scorecard_sha256": fast_scorecard_sha256,
        **cmd_fields,
        "visibility": visibility,
        "is_private": is_priv,
        "effective_bpw": eff_bpw,
        "gpu_bpw": gpu_bpw,
        "total_bpw": total_bpw,
        "effective_bpw_weights_only": eff_bpw_wo,
        "routed_bpw": routed_bpw,
        "bpw_for_plot": bpw_for_plot,
        "bpw_kind": bpw_kind,
        "bpw_consistency": bpw_status,
        "bpw_computed": _r(bpw_computed, 4),
        "bpw_abs_diff": _r(bpw_abs_diff, 4),
        "footprint_scope": footprint_scope,
        "footprint_scopes": footprint_scopes,
        "disk_size_gib": disk_size_gib,
        **mem_split,
        **(
            {"mtp_excluded_gib": _r(rc._opt_float(meta.get("mtp_excluded_gib")), 3)}
            if rc._opt_float(meta.get("mtp_excluded_gib")) is not None
            else {}
        ),
        **(
            {"visual_excluded_gib": _r(rc._opt_float(meta.get("visual_excluded_gib")), 3)}
            if rc._opt_float(meta.get("visual_excluded_gib")) is not None
            else {}
        ),
        **(
            {"container_overhead_gib": _r(rc._opt_float(meta.get("container_overhead_gib")), 3)}
            if rc._opt_float(meta.get("container_overhead_gib")) is not None
            else {}
        ),
        **(
            {"bpw_sanity_override_reason": rc.safe_text(str(meta.get("bpw_sanity_override_reason")))}
            if str(meta.get("bpw_sanity_override_reason") or "").strip()
            else {}
        ),
        "teacher_short": rc._parse_teacher_short(meta),
        "teacher_repo": teacher_repo,
        "teacher_dtype": teacher_dtype,
        "teacher_source_checkpoint_dtype": teacher_src_dtype,
        "teacher_compute_dtype": teacher_comp_dtype,
        "top1_pct": top1,
        "has_full": full_s is not None,
        "has_fast": fast_s is not None,
        "has_proc": proc_s is not None,
        "full": full_s,
        "fast": fast_s,
        "proc": proc_s,
        "card_path": "",
    }
    allow_fitq = rc.is_allowed_public_fitq_repo(model_id)
    rc.assert_clean(
        json.dumps(rec, ensure_ascii=False, allow_nan=False),
        public=public,
        where=f"arm_record({slug})",
        allow_public_fitq=allow_fitq,
    )
    return rec


def load_community_submission(
    sub_path: Path,
    public: bool = False,
    *,
    allow_bpw_mismatch: bool = False,
    verifications: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Load and strictly validate a community PR submission JSON (`submissions/<model>/<provider>/<quant>.json`).

    `verifications` comes from `load_fast_verifications`. A passing entry promotes the submission to Verified.
    """
    try:
        d = json.loads(sub_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt community submission JSON {sub_path}: {exc}") from exc
    if not isinstance(d, dict):
        raise ValueError(f"Community submission {sub_path} must be a JSON object")

    # Reject self-assigned verified tier on community submissions
    raw_tier = str(d.get("trust_tier") or "community").strip().lower()
    if raw_tier != "community":
        raise ValueError(
            f"Community submission {sub_path} cannot self-assign trust_tier={raw_tier!r} (only 'community' is allowed)"
        )

    # Reject out-of-range Top-1 match rate before building record
    top1_rate = rc._opt_unit_rate_strict(d.get("top1_match_rate"), "top1_match_rate", str(sub_path))

    # Run canonical validator (schema, digest, domain bounds, macro/fidelity parity, clean-base, FITQ allowlist, scrub)
    val_errs = vs.validate_submission_dict(d, where=str(sub_path), check_hf=False)
    if val_errs:
        raise ValueError(f"Invalid community submission {sub_path}: {'; '.join(val_errs)}")

    slug = re.sub(r"[^a-z0-9._-]+", "-", str(d.get("slug") or sub_path.stem).lower()).strip("-")
    arm_name = str(d.get("display_label") or d.get("quant_name") or slug)
    fmt = str(d.get("format") or "gguf")
    hf_repo, revision = _normalize_repo_and_revision(
        str(d.get("hf_repo") or ""),
        str(d.get("commit_sha") or ""),
        str(d.get("revision") or ""),
        where=f"submission({slug})",
    )
    if public and rc.is_private_arm(arm_name, fmt, visibility=d.get("visibility"), hf_repo=hf_repo):
        return None

    fam_key, fam_short, fam_disp = normalize_family(
        str(d.get("model_family") or d.get("family") or ""),
        arm_name=arm_name,
        teacher_id=str(d.get("teacher_repo") or ""),
    )
    by_dom_in = d["by_domain"]
    by_dom_clean: dict[str, dict[str, Any]] = {}
    core_kls: list[float] = []
    can_kls: list[float] = []
    total_tok = 0
    for dk, dv in by_dom_in.items():
        if not isinstance(dv, dict) or dv.get("mean_kl") is None:
            raise ValueError(f"Invalid domain entry {dk!r} in {sub_path}")
        mkl = rc._req_finite_nonneg(dv["mean_kl"], f"by_domain[{dk}].mean_kl", str(sub_path))
        is_can = bool(dv.get("is_canary", dk.startswith("canary_")))
        tok = int(dv.get("scored_tokens", 0))
        total_tok += tok
        (can_kls if is_can else core_kls).append(mkl)
        by_dom_clean[dk] = {
            "label": rc.DOMAIN_LABELS.get(dk, dk.replace("canary_", "").replace("_", " ").title()),
            "is_canary": is_can,
            "mean_kl": mkl,
            "fidelity_pct": _r(rc.fidelity_from_kl(mkl), 2),
            "public_mean": mkl,
            "private_mean": None,
            "gap_rel_pct": None,
            "flagged": False,
            "rows": int(dv.get("rows", 0)),
            "scored_tokens": tok,
        }
    all_kls = core_kls + can_kls
    if not all_kls:
        raise ValueError(f"Empty by_domain in {sub_path}")
    macro_all = sum(all_kls) / len(all_kls)
    macro_core = sum(core_kls) / len(core_kls) if core_kls else macro_all
    macro_can = (sum(can_kls) / len(can_kls)) if can_kls else None
    weighted_mean = rc._req_finite_nonneg(d.get("weighted_mean_kl", macro_all), "weighted_mean_kl", str(sub_path))

    excl_rm_kls_sub = [v["mean_kl"] for dk, v in by_dom_clean.items() if dk != "realmark_sessions"]
    macro_excl_rm_sub = (sum(excl_rm_kls_sub) / len(excl_rm_kls_sub)) if excl_rm_kls_sub else None
    fid_excl_rm_sub = rc.fidelity_from_kl(macro_excl_rm_sub) if macro_excl_rm_sub is not None else None
    rm_share_sub: float | None = None
    if "realmark_sessions" in by_dom_clean and macro_all > 0.0 and len(by_dom_clean) > 0:
        rm_share_sub = (by_dom_clean["realmark_sessions"]["mean_kl"] / (macro_all * len(by_dom_clean))) * 100.0

    slice_blk = {
        "macro_all_kl": macro_all,
        "macro_core_kl": macro_core,
        "macro_canary_kl": macro_can,
        "macro_excl_realmark_kl": _r(macro_excl_rm_sub, 6),
        "fidelity_excl_realmark_pct": _r(fid_excl_rm_sub, 2),
        "realmark_share_pct": _r(rm_share_sub, 2),
        "weighted_mean_kl": weighted_mean,
        "fidelity_pct": _r(rc.fidelity_from_kl(macro_all), 2),
        "worst_domain_floor": None,
        "use_case_pills": [],
        "cliff_rate_1": _r(rc._opt_unit_rate_strict(d.get("cliff_rate_1"), "cliff_rate_1", str(sub_path)), 6),
        "cliff_rate_2": None,
        "tail_kl_1": None,
        "cvar5_kl": None,
        "cvar5_method": "",
        "expected_clean_run": _r(rc._opt_float(d.get("expected_clean_run")), 1),
        "expected_clean_run_2": None,
        "control_kl": None,
        "beta_ctx": None,
        "beta_ctx_status": None,
        "nkl": None,
        "teacher_entropy": None,
        "top1_match_rate": top1_rate,
        "flip_regret": _r(rc._opt_float(d.get("flip_regret")), 6),
        "hard_flip_05": None,
        "kl_irrev": None,
        "beta_star": None,
        "calib_trap_kl": None,
        "calib_trap_ratio": None,
        "fast_core_kl": weighted_mean,
        "full_extension_kl": None,
        "long_32k_kl": _r(rc._opt_float(d.get("long_32k_kl")), 6),
        "rows": sum(v["rows"] for v in by_dom_clean.values()),
        "scored_tokens": total_tok,
        "benchmax_status": "COMMUNITY",
        "benchmax_mode": "community",
        "benchmax_anchor": None,
        "benchmax_anchor_label": None,
        "benchmax_is_anchor": False,
        "benchmax_did_pct": None,
        "benchmax_did_ci95_pct": None,
        "benchmax_did_p": None,
        "benchmax_ratio": None,
        "benchmax_gap_pct": None,
        "benchmax_flagged": [],
        "benchmax_reason": "",
        "by_domain": by_dom_clean,
        "by_pos_bucket": {},
        "is_pareto_optimal": False,
        "is_pareto_vram": False,
        "is_pareto_total": False,
        "delta_bpw_eq": None,
        "delta_bpw_eq_vram": None,
        "delta_bpw_eq_total": None,
        "ref_bpw_at_kl": None,
        "ref_bpw_at_kl_vram": None,
        "ref_bpw_at_kl_total": None,
    }
    eff_bpw = rc._opt_positive_strict(d.get("effective_bpw"), "effective_bpw", str(sub_path))
    routed_bpw = rc._opt_positive_strict(d.get("routed_bpw"), "routed_bpw", str(sub_path))
    disk_size_gib = rc._opt_positive_strict(d.get("disk_size_gib"), "disk_size_gib", str(sub_path))
    mem_split = _memory_split(d, disk_size_gib, str(sub_path))
    mem_split["offload_note"] = _normalize_offload_note(fam_key, mem_split["offload_note"])
    awb = rc._opt_positive_strict(d.get("active_weight_bytes"), "active_weight_bytes", str(sub_path))
    tp = rc._opt_positive_strict(d.get("total_params"), "total_params", str(sub_path))
    bpw_status, bpw_computed, bpw_abs_diff = rc.validate_bpw_consistency(
        eff_bpw,
        awb,
        tp,
        where=f"submission({slug})",
        strict=not allow_bpw_mismatch,
    )
    if eff_bpw is None and bpw_computed is not None:
        eff_bpw = bpw_computed
    if eff_bpw is None and fam_key in FAMILY_FOOTPRINT_SPECS:
        fspec = FAMILY_FOOTPRINT_SPECS[fam_key]
        gib8 = 8.0 * float(1024**3)
        if fspec["bpw_mode"] == "decoder_only" and mem_split["gpu_vram_gib"] is not None:
            eff_bpw = round(float(mem_split["gpu_vram_gib"]) * gib8 / float(fspec["decoder_params"]), 4)
        elif mem_split["total_footprint_gib"] is not None:
            eff_bpw = round(float(mem_split["total_footprint_gib"]) * gib8 / float(fspec["total_params"]), 4)

    bpw_plot = eff_bpw if eff_bpw is not None else routed_bpw
    sub_gpu_bpw = _r(bpw_plot, 4) if bpw_plot is not None else None
    sub_total_bpw: float | None = None
    if bpw_plot is not None and fam_key in FAMILY_FOOTPRINT_SPECS and mem_split["total_footprint_gib"] is not None:
        sub_total_bpw = round(
            float(mem_split["total_footprint_gib"]) * 8.0 * float(1024**3) / float(FAMILY_FOOTPRINT_SPECS[fam_key]["total_params"]),
            4,
        )
    elif bpw_plot is not None and float(mem_split["ram_offload_gib"] or 0.0) <= 0.01:
        sub_total_bpw = round(float(bpw_plot), 4)
    teacher_repo = str(d.get("teacher_repo") or MODEL_TEACHER_INFO.get(fam_key, {}).get("teacher_repo", ""))
    manifest = _scrub_local_path(str(d.get("quant_file") or d.get("manifest") or ""))
    provider = infer_provider(f"{arm_name} {slug}", fmt, str(d.get("provider") or ""), hf_repo=hf_repo)
    kl_mode = str(d.get("kl_mode") or "exact_full_vocab")
    derived_scoring_mode = _scoring_mode_from_kl_mode(kl_mode)
    raw_scoring_mode = str(d.get("scoring_mode") or "").strip().lower()
    if raw_scoring_mode:
        if raw_scoring_mode not in ("exact_full_vocab", "topk_lower_bound"):
            raise ValueError(f"Invalid scoring_mode {raw_scoring_mode!r} in {sub_path}")
        if raw_scoring_mode != derived_scoring_mode:
            raise ValueError(
                f"Contradictory scoring_mode {raw_scoring_mode!r} vs kl_mode {kl_mode!r} in {sub_path}"
            )
        scoring_mode = raw_scoring_mode
    else:
        scoring_mode = derived_scoring_mode

    sub_slice = str(d.get("slice") or "fast_core").strip().lower()
    if sub_slice not in vs.MIN_ROWS:
        raise ValueError(f"Invalid submission slice {sub_slice!r} in {sub_path}")

    domains_count = len(by_dom_clean)
    all_10_present = all(dom in by_dom_clean for dom in rc.DOMAIN_ORDER)
    raw_suite_complete = d.get("suite_complete")
    if raw_suite_complete is not None and not isinstance(raw_suite_complete, bool):
        raise ValueError(f"suite_complete must be boolean in {sub_path}, got {raw_suite_complete!r}")
    suite_complete = bool(raw_suite_complete) if raw_suite_complete is not None else all_10_present
    # full_standard is the split behind the primary Macro KL, so all ten domains are complete without long_32k.
    is_full_10_domain = bool(all_10_present and (suite_complete or sub_slice == "full_standard"))
    # A community run counts for the frontier only after our own spot check promotes it to Verified.
    verification = (verifications or {}).get(str(d["run_digest_sha256"]))
    if verification is not None and verification["commit_sha_verified"] != revision:
        raise ValueError(f"Verification of {sub_path} was run on a different commit")
    promoted = bool(
        verification is not None and scoring_mode == "exact_full_vocab" and is_full_10_domain and "row_receipts" in d
    )
    if verification is not None and not promoted:
        raise ValueError(f"Verification of {sub_path} needs an exact 10-domain run with row receipts")
    is_primary_ranked = promoted
    teacher_revision = _scrub_local_path(str(d.get("teacher_revision") or ""))
    tokenizer_hash = _scrub_local_path(str(d.get("tokenizer_hash") or ""))
    raw_topk_k = d.get("topk_k")
    topk_k = int(raw_topk_k) if isinstance(raw_topk_k, int) and not isinstance(raw_topk_k, bool) and raw_topk_k > 0 else None
    has_full_sub = sub_slice in ("full_standard", "full_release")
    if sub_slice == "full_standard":
        slice_blk["fast_core_kl"] = None
    if promoted:
        slice_blk.update(benchmax_status="N/A", benchmax_mode="fast_verify")

    rec = {
        "slug": slug,
        "arm": arm_name,
        "display_label": arm_name,
        "provider": provider,
        "family_key": fam_key,
        "family_short": fam_short,
        "family_display": fam_disp,
        "format": fmt,
        "format_label": clean_format_label(fmt),
        "activation_quant": _activation_quant_label(fmt, hf_repo),
        "is_qat": _is_qat_arm(slug, arm_name, arm_name),
        "ple_mode": str(d.get("ple_mode") or ""),
        "hardware": rc.clean_hardware_display(str(d.get("hardware") or "")),
        "eval_backend": str(d.get("runner") or d.get("eval_backend") or "community_cli"),
        "kl_mode": kl_mode,
        "scoring_mode": scoring_mode,
        "slice": sub_slice,
        "suite_complete": suite_complete,
        "topk_k": topk_k,
        **(
            {"tail_bound_method": rc.safe_text(str(d["tail_bound_method"])).strip()}
            if isinstance(d.get("tail_bound_method"), str) and str(d["tail_bound_method"]).strip()
            else {}
        ),
        **(
            {"topk_coverage_rate": _r(rc._opt_float(d.get("topk_coverage_rate")), 6)}
            if rc._opt_float(d.get("topk_coverage_rate")) is not None
            else {}
        ),
        **(
            {"topk_mass_coverage": _r(rc._opt_float(d.get("topk_mass_coverage")), 6)}
            if rc._opt_float(d.get("topk_mass_coverage")) is not None
            else {}
        ),
        "domains_count": domains_count,
        "is_full_10_domain": is_full_10_domain,
        "is_primary_ranked": is_primary_ranked,
        "trust_tier": "verified" if promoted else "community",
        **(
            {"fast_verification": {out_k: verification[k] for k, out_k in FAST_VERIFICATION_PUBLIC_KEYS.items()}}
            if promoted
            else {}
        ),
        "submitter": _scrub_local_path(str(d.get("submitter") or "")),
        "hf_repo": hf_repo,
        "revision": revision,
        "is_pinned": bool(re.fullmatch(r"[0-9a-f]{40}", revision)),
        "manifest": manifest,
        "file_sha256": _scrub_local_path(str(d.get("file_sha256") or "")),
        "pack_sha256": str(d.get("corpus_sha256") or d.get("pack_sha256") or ""),
        "fast_pack_sha256": str(d.get("corpus_sha256") or d.get("pack_sha256") or ""),
        "corpus_tokens_sha256": "",
        "fast_corpus_tokens_sha256": "",
        "pack_sha_note": "",
        "procedural_pack_sha256": "",
        "teacher_revision": teacher_revision,
        "tokenizer_fingerprint_sha256": tokenizer_hash,
        **(
            lambda _c: {"seal_receipt_cmd": _c} if "--from-summary" in _c else {"repro_cmd": _c}
        )(_build_repro_cmd(
            teacher_repo,
            hf_repo,
            fmt,
            manifest,
            revision=revision,
            slug=slug,
            family_key=fam_key,
            provider=provider,
            kl_mode=kl_mode,
            disk_size_gib=disk_size_gib,
            effective_bpw=eff_bpw,
            slice_name=sub_slice,
            gpu_vram_gib=mem_split["gpu_vram_gib"] if mem_split["vram_split_recorded"] else None,
            ram_offload_gib=mem_split["ram_offload_gib"] if mem_split["vram_split_recorded"] else None,
            offload_note=mem_split["offload_note"] if mem_split["vram_split_recorded"] else None,
        )),
        "visibility": "public",
        "is_private": False,
        "effective_bpw": eff_bpw,
        "gpu_bpw": sub_gpu_bpw,
        "total_bpw": sub_total_bpw,
        "effective_bpw_weights_only": None,
        "routed_bpw": routed_bpw,
        "bpw_for_plot": bpw_plot,
        "bpw_kind": "effective" if eff_bpw is not None else ("routed" if routed_bpw is not None else None),
        "bpw_consistency": bpw_status,
        "bpw_computed": _r(bpw_computed, 4),
        "bpw_abs_diff": _r(bpw_abs_diff, 4),
        "footprint_scope": "full",
        "footprint_scopes": {},
        "disk_size_gib": disk_size_gib,
        **mem_split,
        **(
            {"mtp_excluded_gib": _r(rc._opt_float(d.get("mtp_excluded_gib")), 3)}
            if rc._opt_float(d.get("mtp_excluded_gib")) is not None
            else {}
        ),
        **(
            {"visual_excluded_gib": _r(rc._opt_float(d.get("visual_excluded_gib")), 3)}
            if rc._opt_float(d.get("visual_excluded_gib")) is not None
            else {}
        ),
        **(
            {"container_overhead_gib": _r(rc._opt_float(d.get("container_overhead_gib")), 3)}
            if rc._opt_float(d.get("container_overhead_gib")) is not None
            else {}
        ),
        "teacher_short": teacher_repo.split("/")[-1] if teacher_repo else fam_disp,
        "teacher_repo": teacher_repo,
        "teacher_dtype": str(d.get("teacher_dtype") or "bf16"),
        "teacher_source_checkpoint_dtype": (
            "fp8/fp4" if fam_key == "ds41" else ("fp8/mxfp4" if fam_key == "mistral5-nano" else "")
        ),
        "teacher_compute_dtype": "bf16" if str(d.get("teacher_dtype") or "").lower() in ("fp8_fp4_official", "fp8_mxfp4_official") else str(d.get("teacher_dtype") or "bf16"),
        "top1_pct": {sub_slice: round(top1_rate * 100.0, 2)} if top1_rate is not None else {},
        "has_full": has_full_sub,
        "has_fast": not has_full_sub,
        "has_proc": False,
        "full": slice_blk if has_full_sub else None,
        "fast": None if has_full_sub else slice_blk,
        "proc": None,
        "card_path": "",
    }
    allow_fitq = rc.is_allowed_public_fitq_repo(hf_repo)
    rc.assert_clean(
        json.dumps(rec, ensure_ascii=False, allow_nan=False),
        public=public,
        where=f"submission({slug})",
        allow_public_fitq=allow_fitq,
    )
    return rec


# Published subset (source key -> public key). The private canary numbers stay out.
FAST_VERIFICATION_PUBLIC_KEYS = {
    "verifier_version": "verifier_version", "verified_at_utc": "verified_at_utc",
    "sampled_public_rows": "sampled_rows", "max_abs_row_kl_diff": "max_kl_diff", "canary_did_status": "canary_status",
}


def load_fast_verifications(root: Path) -> dict[str, dict[str, Any]]:
    """Load `quantmark verify-fast` results, keyed by the `run_digest_sha256` of the submission they checked.

    These files live in our results directory, never in `submissions/`: a pull request must not be able to
    promote itself. Any edit to a submission changes its digest, so an old verification no longer applies.
    """
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(root.glob("*.json")) if root.is_dir() else []:
        v = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(v, dict) or v.get("verification_digest_sha256") != vs.canonical_sha256(
            {k: x for k, x in v.items() if k != "verification_digest_sha256"}
        ):
            raise ValueError(f"Verification digest mismatch in {path}")
        digest = str(v.get("run_digest_sha256") or "")
        if not vs.SHA.fullmatch(digest) or digest in out:
            raise ValueError(f"Missing or duplicate run_digest_sha256 in {path}")
        if v.get("status") != "verified":
            raise ValueError(f"{path} has status {v.get('status')!r}: remove the rejected submission and this file")
        ver_version = v.get("verifier_version")
        sampled_pub = v.get("sampled_public_rows")
        priv_rows = v.get("private_canary_rows")
        max_abs = v.get("max_abs_row_kl_diff")
        top1_diff = v.get("max_abs_row_top1_pct_diff")
        has_rel_bias = ("max_rel_row_kl_diff" in v) or ("mean_signed_row_kl_diff" in v)
        is_new_policy = (ver_version == "quantmark-verify-fast-v1.1") or has_rel_bias or (
            vs._number(max_abs, 0.0, 10.0) and float(max_abs) >= 1e-4
        )
        version_ok = ver_version in ("quantmark-verify-fast-v1.0", "quantmark-verify-fast-v1.1")
        kl_ok = False
        top1_ok = False
        if version_ok and type(sampled_pub) is int and sampled_pub >= 5 and vs._number(max_abs, 0.0, 10.0):
            if is_new_policy:
                max_rel = v.get("max_rel_row_kl_diff")
                mean_signed = v.get("mean_signed_row_kl_diff")
                pub_macro = v.get("public_sampled_macro_kl")
                checks = v.get("sampled_row_checks")
                top1_ok = vs._number(top1_diff, 0.0, 2.0) and float(top1_diff) < 2.0
                if (
                    top1_ok
                    and vs._number(max_rel, 0.0, 0.015) and float(max_rel) < 0.015
                    and vs._number(mean_signed, -10.0, 10.0)
                    and vs._number(pub_macro, 0.0, 100.0)
                    and isinstance(checks, list)
                    and len(checks) == sampled_pub
                ):
                    bias_tol = max(1.5e-4, 0.0075 * max(0.0, float(pub_macro)))
                    if abs(float(mean_signed)) < bias_tol:
                        rel_pivot = 2.5e-4 / 0.015
                        seen_rids: set[str] = set()
                        signed_vals: list[float] = []
                        rep_vals: list[float] = []
                        abs_vals: list[float] = []
                        rel_vals: list[float] = []
                        t1_vals: list[float] = []
                        rows_ok = True
                        for row_c in checks:
                            if not isinstance(row_c, dict):
                                rows_ok = False
                                break
                            rid = row_c.get("row_id")
                            sub_k = row_c.get("submitted_kl")
                            rep_k = row_c.get("replayed_kl")
                            row_t1 = row_c.get("abs_top1_pct_diff")
                            if (
                                not isinstance(rid, str) or not rid.strip() or rid in seen_rids
                                or not vs._number(sub_k, 0.0, 100.0)
                                or not vs._number(rep_k, 0.0, 100.0)
                                or not (vs._number(row_t1, 0.0, 2.0) and float(row_t1) < 2.0)
                            ):
                                rows_ok = False
                                break
                            seen_rids.add(rid)
                            s_diff = float(sub_k) - float(rep_k)
                            a_diff = abs(s_diff)
                            row_tol = max(2.5e-4, 0.015 * max(0.0, float(rep_k)))
                            if a_diff >= row_tol:
                                rows_ok = False
                                break
                            signed_vals.append(s_diff)
                            rep_vals.append(float(rep_k))
                            abs_vals.append(a_diff)
                            rel_vals.append(a_diff / max(max(0.0, float(rep_k)), rel_pivot))
                            t1_vals.append(float(row_t1))
                        if rows_ok and signed_vals:
                            recomp_max_abs = max(abs_vals)
                            recomp_max_rel = max(rel_vals)
                            recomp_mean_signed = sum(signed_vals) / len(signed_vals)
                            recomp_pub_macro = sum(rep_vals) / len(rep_vals)
                            recomp_max_t1 = max(t1_vals)
                            recomp_bias_tol = max(1.5e-4, 0.0075 * recomp_pub_macro)
                            kl_ok = (
                                abs(recomp_mean_signed) < recomp_bias_tol
                                and abs(recomp_max_abs - float(max_abs)) <= 1e-5
                                and abs(recomp_max_rel - float(max_rel)) <= 1e-5
                                and abs(recomp_mean_signed - float(mean_signed)) <= 1e-5
                                and abs(recomp_pub_macro - float(pub_macro)) <= 1e-4
                                and abs(recomp_max_t1 - float(top1_diff)) <= 1e-3
                            )
            else:
                # Explicit legacy v1.0 same-GPU receipt without relative/bias fields stays strictly < 1e-4
                kl_ok = ver_version == "quantmark-verify-fast-v1.0" and float(max_abs) < 1e-4
                top1_ok = (
                    top1_diff is None
                    or (vs._number(top1_diff, 0.0, 2.0) and float(top1_diff) < 2.0)
                )

        if not (
            version_ok
            and type(sampled_pub) is int and sampled_pub >= 5
            and type(priv_rows) is int and priv_rows >= 1
            and kl_ok
            and top1_ok
            and v.get("canary_did_status") == "PASS"
            and all(isinstance(v.get(k), str) and v[k] for k in ("verifier_version", "verified_at_utc", "commit_sha_verified"))
        ):
            raise ValueError(
                f"{path} says verified but does not meet the pass rule "
                "(v1.1 5+ unique rows with reconciled KL rel < 1.5% / floor 2.5e-4, |signed bias| < max(1.5e-4, 0.75%), top1 diff < 2.0%, canary PASS; or legacy v1.0 < 1e-4)"
            )
        out[digest] = v
    return out


def _match_arm_for_compare(
    meta_blk: dict[str, Any] | None,
    kl_val: float | None,
    arm_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match compare_kl baseline/candidate to an arm record.

    If an explicit arm name is present in `meta_blk`, require an exact arm/slug match
    and NEVER fall through to fuzzy KL matching on a miss.
    """
    if isinstance(meta_blk, dict) and str(meta_blk.get("arm") or "").strip():
        target = str(meta_blk["arm"]).strip()
        for r in arm_records:
            if r["arm"] == target or r["slug"] == target:
                return r
        return None
    if kl_val is None:
        return None
    matches: list[dict[str, Any]] = []
    for r in arm_records:
        for blk_k in ("full", "fast"):
            blk = r.get(blk_k)
            if blk and abs(float(blk["macro_all_kl"]) - float(kl_val)) < 1e-6:
                matches.append(r)
                break
    return matches[0] if len(matches) == 1 else None


def load_paired_diffs(
    results_dir: Path,
    arm_records: list[dict[str, Any]],
    public: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[Path, dict[str, Any]]]]:
    """Auto-discover every compare_*.json under results_dir (fail-fast on corrupt JSON)."""
    diffs: list[dict[str, Any]] = []
    included_paths: list[tuple[Path, dict[str, Any]]] = []
    if not results_dir.is_dir():
        return diffs, included_paths

    for cp in sorted(results_dir.glob("compare_*.json")):
        try:
            d = json.loads(cp.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt paired compare JSON {cp}: {exc}") from exc
        if not isinstance(d, dict):
            raise ValueError(f"Expected JSON object in paired compare file {cp}")
        ma = dict(d.get("macro_all") or {})
        mc = dict(d.get("macro_core") or {})
        mk = dict(d.get("macro_canary") or {})
        ov = dict(d.get("overall_paired_rows") or {})
        bm = dict(d.get("benchmax_alarm") or {})
        by_dom_raw = dict(d.get("by_domain") or {})
        bmeta = d.get("baseline_meta") if isinstance(d.get("baseline_meta"), dict) else None
        cmeta = d.get("candidate_meta") if isinstance(d.get("candidate_meta"), dict) else None
        pdiag = dict(d.get("paired_diagnostics") or {})

        base_rec = _match_arm_for_compare(bmeta, ma.get("base_macro_kl"), arm_records)
        cand_rec = _match_arm_for_compare(cmeta, ma.get("cand_macro_kl"), arm_records)

        rcpt_vis = str(d.get("visibility") or "").strip().lower()
        if public and rcpt_vis in ("private", "internal", "hidden"):
            continue
        if public and ((base_rec and base_rec["is_private"]) or (cand_rec and cand_rec["is_private"])):
            continue
        # Fail-closed (C04): in public mode, BOTH endpoints must be present eligible public arms
        if public and (base_rec is None or cand_rec is None or base_rec["slug"] == cand_rec["slug"]):
            continue

        # Strict receipt binding (C03 / R3-C04): normalize slice inference consistently & reject contradictions
        diff_slice_key = rc.infer_compare_slice(d)
        if diff_slice_key is None:
            continue
        base_sha_cmp = str(
            d.get("baseline_score_sha256")
            or (bmeta or {}).get("score_sha256")
            or (bmeta or {}).get("scorecard_sha256")
            or ""
        ).strip()
        cand_sha_cmp = str(
            d.get("candidate_score_sha256")
            or (cmeta or {}).get("score_sha256")
            or (cmeta or {}).get("scorecard_sha256")
            or ""
        ).strip()
        if base_rec is not None:
            b_live_sha = str(base_rec.get(f"{diff_slice_key}_scorecard_sha256") or "").strip()
            if base_sha_cmp and (not b_live_sha or base_sha_cmp != b_live_sha):
                continue
            b_blk = base_rec.get(diff_slice_key)
            if not b_blk:
                continue
            b_kl_cmp = rc._opt_float(ma.get("base_macro_kl"))
            if b_kl_cmp is not None:
                b_live_kl = float(b_blk["macro_all_kl"])
                if abs(b_kl_cmp - b_live_kl) > max(1e-5, 1e-4 * max(b_live_kl, 1.0)):
                    continue
        if cand_rec is not None:
            c_live_sha = str(cand_rec.get(f"{diff_slice_key}_scorecard_sha256") or "").strip()
            if cand_sha_cmp and (not c_live_sha or cand_sha_cmp != c_live_sha):
                continue
            c_blk = cand_rec.get(diff_slice_key)
            if not c_blk:
                continue
            c_kl_cmp = rc._opt_float(ma.get("cand_macro_kl"))
            if c_kl_cmp is not None:
                c_live_kl = float(c_blk["macro_all_kl"])
                if abs(c_kl_cmp - c_live_kl) > max(1e-5, 1e-4 * max(c_live_kl, 1.0)):
                    continue

        stem_body = re.sub(r"^compare_", "", cp.stem)
        if "_vs_" in stem_body:
            left_s, right_s = stem_body.split("_vs_", 1)
        else:
            left_s, right_s = stem_body, "candidate"

        base_name = (
            str(bmeta["arm"])
            if (bmeta and bmeta.get("arm"))
            else (base_rec["arm"] if base_rec else left_s.replace("_", "-"))
        )
        cand_name = (
            str(cmeta["arm"])
            if (cmeta and cmeta.get("arm"))
            else (cand_rec["arm"] if cand_rec else right_s.replace("_", "-"))
        )
        base_hf = str((bmeta or {}).get("model_id_or_path") or (bmeta or {}).get("hf_repo") or (base_rec or {}).get("hf_repo") or "")
        cand_hf = str((cmeta or {}).get("model_id_or_path") or (cmeta or {}).get("hf_repo") or (cand_rec or {}).get("hf_repo") or "")
        diff_allow_fitq = rc.is_allowed_public_fitq_repo(base_hf) or rc.is_allowed_public_fitq_repo(cand_hf)
        base_vis = (bmeta or {}).get("visibility") or d.get("visibility") or (base_rec or {}).get("visibility")
        cand_vis = (cmeta or {}).get("visibility") or d.get("visibility") or (cand_rec or {}).get("visibility")
        if public and (
            rc.is_private_arm(base_name, visibility=base_vis, hf_repo=base_hf)
            or rc.is_private_arm(cand_name, visibility=cand_vis, hf_repo=cand_hf)
            or (rc.is_private_arm(cp.stem) and not diff_allow_fitq)
            or rc._INTERNAL_PRIVATE_ARM_RE.search(cp.stem)
        ):
            continue

        if cand_rec:
            fam_key, fam_short, fam_disp = cand_rec["family_key"], cand_rec["family_short"], cand_rec["family_display"]
        elif base_rec:
            fam_key, fam_short, fam_disp = base_rec["family_key"], base_rec["family_short"], base_rec["family_display"]
        else:
            fam_key, fam_short, fam_disp = normalize_family(stem_body.split("_")[0], arm_name=cand_name)

        dom_deltas: list[dict[str, Any]] = []
        domains_won = 0
        domains_sig_won = 0
        domains_sig_lost = 0
        for dom in rc.DOMAIN_ORDER + [k for k in sorted(by_dom_raw) if k not in rc.DOMAIN_ORDER]:
            if dom not in by_dom_raw:
                continue
            di = by_dom_raw[dom]
            drel_opt = rc._opt_float(di.get("delta_rel_pct"))
            drel = drel_opt if drel_opt is not None else 0.0
            dm_ci = di.get("ci95_rel_pct")
            if drel_opt is not None and drel_opt < 0.0:
                domains_won += 1
            sig = "tie"
            ci_clean = None
            ci_raw = None
            if isinstance(dm_ci, list) and len(dm_ci) == 2:
                lo_raw = rc._opt_float(dm_ci[0])
                hi_raw = rc._opt_float(dm_ci[1])
                if lo_raw is not None and hi_raw is not None:
                    ci_raw = [lo_raw, hi_raw]
                    ci_clean = [round(lo_raw, 2), round(hi_raw, 2)]
                    # Evaluate significance strictly on UNROUNDED CI bounds; missing CI stays 'tie'
                    if hi_raw < 0.0:
                        sig = "win"
                        domains_sig_won += 1
                    elif lo_raw > 0.0:
                        sig = "loss"
                        domains_sig_lost += 1

            dom_deltas.append(
                {
                    "domain": dom,
                    "label": rc.DOMAIN_LABELS.get(dom, dom),
                    "is_canary": bool(di.get("is_canary", dom.startswith("canary_"))),
                    "base_mean": rc._req_finite_nonneg(di.get("base_mean", 0.0), f"{dom}.base_mean", cp.name),
                    "cand_mean": rc._req_finite_nonneg(di.get("cand_mean", 0.0), f"{dom}.cand_mean", cp.name),
                    "delta_rel_pct": round(drel, 2) if drel_opt is not None else None,
                    "ci95_rel_pct": ci_clean,
                    "ci95_rel_pct_raw": ci_raw,
                    "sig": sig,
                    "win_rate": round(float(di.get("win_rate", 0.0)) * 100.0, 1),
                }
            )

        by_slice_clean = {}
        for sk, si in (d.get("by_slice") or {}).items():
            by_slice_clean[sk] = {
                "delta_rel_pct": _r(rc._opt_float(si.get("delta_rel_pct")), 2),
                "cand_mean": rc._opt_float(si.get("cand_mean")),
                "base_mean": rc._opt_float(si.get("base_mean")),
                "win_rate": round(float(si.get("win_rate", 0.0)) * 100.0, 1),
            }

        by_tier_clean = {}
        for tk, ti in (d.get("by_tier") or {}).items():
            by_tier_clean[tk] = {
                "delta_rel_pct": _r(rc._opt_float(ti.get("delta_rel_pct")), 2),
                "cand_mean": rc._opt_float(ti.get("cand_mean")),
                "base_mean": rc._opt_float(ti.get("base_mean")),
            }

        pdiag_clean: dict[str, Any] = {}
        for pk in ("cliff_rate_1", "tail_kl_1", "control_kl", "kl_irrev", "cvar5_kl", "flip_regret"):
            pv = pdiag.get(pk)
            if isinstance(pv, dict) and pv.get("delta_rel_pct") is not None:
                pdiag_clean[pk] = _r(rc._opt_float(pv["delta_rel_pct"]), 2)
        bctx_v, bctx_st = rc._extract_beta_ctx_scalar(pdiag.get("beta_ctx"))
        if bctx_v is not None:
            pdiag_clean["beta_ctx"] = round(bctx_v, 6)
            pdiag_clean["beta_ctx_status"] = bctx_st

        raw_macro_ci = ma.get("ci95_rel_pct")
        macro_ci_raw: list[float] | None = None
        macro_ci_disp: list[float] | None = None
        if isinstance(raw_macro_ci, list) and len(raw_macro_ci) == 2:
            mlo = rc._opt_float(raw_macro_ci[0])
            mhi = rc._opt_float(raw_macro_ci[1])
            if mlo is not None and mhi is not None:
                macro_ci_raw = [mlo, mhi]
                macro_ci_disp = [round(mlo, 2), round(mhi, 2)]

        raw_boot = d.get("bootstrap_resamples") if d.get("bootstrap_resamples") is not None else d.get("n_bootstrap")
        boot_n = int(raw_boot) if isinstance(raw_boot, (int, float)) and not isinstance(raw_boot, bool) and int(raw_boot) > 0 else None

        rec = {
            "id": cp.stem,
            "family_key": fam_key,
            "family_short": fam_short,
            "family_display": fam_disp,
            "baseline_arm": base_name,
            "candidate_arm": cand_name,
            "baseline_slug": base_rec["slug"] if base_rec else None,
            "candidate_slug": cand_rec["slug"] if cand_rec else None,
            "baseline_score_sha256": base_sha_cmp,
            "candidate_score_sha256": cand_sha_cmp,
            "slice": diff_slice_key,
            "verdict": str(d.get("verdict") or "UNKNOWN").upper(),
            "verdict_reason": rc.safe_text(str(d.get("verdict_reason") or "")),
            "base_macro_kl": rc._req_finite_nonneg(ma.get("base_macro_kl"), "macro_all.base_macro_kl", cp.name),
            "cand_macro_kl": rc._req_finite_nonneg(ma.get("cand_macro_kl"), "macro_all.cand_macro_kl", cp.name),
            "delta_abs": rc._opt_float(ma.get("delta_abs")),
            "delta_rel_pct": _r(rc._opt_float(ma.get("delta_rel_pct")), 2),
            "ci95_rel_pct": macro_ci_disp,
            "ci95_rel_pct_raw": macro_ci_raw,
            "bootstrap_resamples": boot_n,
            "core_delta_rel_pct": _r(rc._opt_float(mc.get("delta_rel_pct")), 2) if mc else None,
            "canary_delta_rel_pct": _r(rc._opt_float(mk.get("delta_rel_pct")), 2) if mk else None,
            "domains_won": domains_won,
            "domains_sig_won": domains_sig_won,
            "domains_sig_lost": domains_sig_lost,
            "domains_total": len(dom_deltas),
            "regressions_count": len(d.get("regressions") or []),
            "rows": int(ov.get("n_rows", 0)),
            "wins": int(ov.get("wins", 0)),
            "losses": int(ov.get("losses", 0)),
            "row_win_rate_pct": round(float(ov.get("win_rate", 0.0)) * 100.0, 1),
            "scored_tokens": int(ov.get("scored_tokens", 0)),
            "benchmax_status": str(bm.get("status") or "N/A").upper(),
            "benchmax_did_rel_pp": _r(rc._opt_float(bm.get("did_rel_pp")), 2),
            "benchmax_did_rel_pct": _r(rc._opt_float(bm.get("did_rel_pp")), 2),
            "benchmax_reason": rc.safe_text(str(bm.get("reason") or "")),
            "by_slice": by_slice_clean,
            "by_tier": by_tier_clean,
            "by_domain": dom_deltas,
            "paired_diagnostics": pdiag_clean,
            "card_path": "",
        }
        rc.assert_clean(
            json.dumps(rec, ensure_ascii=False, allow_nan=False),
            public=public,
            where=f"paired_diff({cp.stem})",
            allow_public_fitq=diff_allow_fitq,
        )
        diffs.append(rec)
        included_paths.append((cp, rec))

    return diffs, included_paths


# Static QuantMark leaderboard page (single self-contained HTML/CSS/JS file, no build step).
# Plain (non f-string) raw template: the only substitutions are the __PRIVATE_BANNER__,
# __PAGE_TITLE__ and __FOOTER_CREDIT__ placeholders filled in by build_index_html().
_INDEX_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__PAGE_TITLE__</title>
  <meta name="description" content="Kindling AI QuantMark: Open, deterministic token-level quantization benchmark measuring exact full-vocabulary KL divergence against unmodified native-precision teachers across 10 domains, 32K long-context, and procedural checks.">
  <meta name="theme-color" content="#FF6B1A">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="Kindling AI QuantMark">
  <meta property="og:url" content="https://kindlingai.github.io/quantmark/">
  <meta property="og:title" content="__PAGE_TITLE__">
  <meta property="og:description" content="Exact full-vocabulary KL for every quant: token-level divergence against unmodified native-precision teachers across 10 domains, 32K long-context, and procedural checks.">
  <meta property="og:image" content="https://kindlingai.github.io/quantmark/assets/og-quantmark.png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta property="og:image:type" content="image/png">
  <meta property="og:image:alt" content="Kindling AI QuantMark: Exact KL for every quant. Fidelity vs effective BPW chart with the Pareto frontier highlighted.">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="__PAGE_TITLE__">
  <meta name="twitter:description" content="Exact full-vocabulary KL for every quant: token-level divergence against unmodified native-precision teachers across 10 domains, 32K long-context, and procedural checks.">
  <meta name="twitter:image" content="https://kindlingai.github.io/quantmark/assets/og-quantmark.png">
  <meta name="twitter:image:alt" content="Kindling AI QuantMark: Exact KL for every quant. Fidelity vs effective BPW chart with the Pareto frontier highlighted.">
  <link rel="icon" href="./assets/favicon.svg" type="image/svg+xml">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<!-- Analytics Tracking Code -->
<script>
(function(w,d,s,u,t){w['AnalyticsObject']=t;w[t]=w[t]||function(){
(w[t].q=w[t].q||[]).push(arguments)};w[t].l=1*new Date();
var f=d.getElementsByTagName(s)[0],j=d.createElement(s);
j.async=1;j.src=u;f.parentNode.insertBefore(j,f);
})(window,document,'script','https://analytics.adaptdigitalsolutions.com/tracker.js','ac');
ac('init', 'AC-AFC80809');
ac('trackPageview');
</script>
  <style>
    :root {
      --ink: #16130F;
      --canvas: #13100D;
      --surface-0: #110E0B;
      --surface-1: #181410;
      --surface-2: #1E1914;
      --surface-3: #28211A;
      --paper: #F2EDE4;
      --muted: #A39A8C;
      --dim: #7D7468;
      --ember: #FF6B1A;
      --ember-deep: #E8590C;
      --amber: #FFC24A;
      --gold: #EAB531;
      --white-hot: #FFF6E3;
      --good: #6EE7A0;
      --good-bg: rgba(110, 231, 160, 0.13);
      --warn: #FFC24A;
      --warn-bg: rgba(255, 194, 74, 0.14);
      --bad: #EF6A50;
      --bad-bg: rgba(239, 106, 80, 0.16);
      --comm: #FFC24A;
      --comm-bg: rgba(234, 181, 49, 0.13);
      --line: rgba(242, 237, 228, 0.09);
      --line-strong: rgba(242, 237, 228, 0.17);
      --line-ignited: rgba(255, 107, 26, 0.45);
      --font-display: "Space Grotesk", ui-sans-serif, system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
      --radius: 12px;
      --radius-sm: 8px;
      --hover-row: #2A1B12;
      color-scheme: dark;
    }

    * { box-sizing: border-box; }
    html {
      accent-color: var(--ember);
      scrollbar-color: var(--surface-3) var(--canvas);
      scroll-behavior: smooth;
      scroll-padding-top: 76px;
    }
    body {
      margin: 0;
      background:
        radial-gradient(900px 420px at 85% -6%, rgba(255, 107, 26, 0.11), transparent 60%),
        radial-gradient(700px 360px at 12% 4%, rgba(255, 194, 74, 0.06), transparent 60%),
        var(--canvas);
      color: var(--paper);
      font-family: var(--font-display);
      font-size: 15px;
      line-height: 1.5;
      min-height: 100vh;
      overflow-x: clip;
      -webkit-font-smoothing: antialiased;
    }
    a { color: var(--amber); text-underline-offset: 3px; }
    a:hover { color: var(--white-hot); }
    code, pre, .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
    button, input, select { font-family: inherit; color: inherit; }
    :focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }
    .sr-only {
      position: absolute !important; width: 1px; height: 1px; padding: 0; margin: -1px;
      overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
    }
    .skip-link {
      position: absolute; left: 12px; top: -48px; z-index: 100;
      background: var(--ember); color: var(--ink); font-weight: 700;
      padding: 8px 14px; border-radius: 8px; text-decoration: none;
    }
    .skip-link:focus { top: 10px; color: var(--ink); }

    .wrap { max-width: 1400px; margin: 0 auto; padding: 0 18px; }
    @media (min-width: 720px) { .wrap { padding: 0 24px; } }

    /* Private preview banner (omitted in --public builds) */
    .priv-banner {
      background: var(--bad-bg);
      border-bottom: 1px solid rgba(239, 106, 80, 0.45);
      color: var(--paper);
      font-size: 12.5px;
      padding: 8px 0;
    }
    .priv-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .priv-pill {
      background: var(--bad); color: var(--ink); font-weight: 700; font-size: 11px;
      padding: 2px 8px; border-radius: 999px; letter-spacing: 0.05em;
    }

    /* Header (matches BusinessMark) */
    .site-header {
      position: sticky; top: 0; z-index: 30;
      background: rgba(19, 16, 13, 0.86);
      backdrop-filter: blur(12px) saturate(1.2);
      border-bottom: 1px solid var(--line);
    }
    .header-row { display: flex; align-items: center; justify-content: space-between; height: 64px; gap: 16px; }
    .brand { display: flex; align-items: center; gap: 14px; text-decoration: none; color: var(--paper); min-width: 0; overflow: hidden; }
    .brand img { height: 28px; width: auto; display: block; flex-shrink: 0; }
    .brand-sep { width: 1px; height: 20px; background: var(--line-strong); flex-shrink: 0; }
    .brand-sub {
      font-size: 13px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
      color: var(--amber); white-space: nowrap;
    }
    .brand-beta {
      display: inline-flex; align-items: center;
      font-family: var(--font-mono); font-size: 10px; font-weight: 700;
      letter-spacing: 0.09em; text-transform: uppercase; line-height: 1;
      color: var(--amber); background: rgba(255, 107, 26, 0.16);
      border: 1px solid rgba(255, 155, 66, 0.45);
      padding: 3px 6px; border-radius: 999px;
      flex-shrink: 0; white-space: nowrap;
    }
    .nav { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
    .nav a, .nav .nav-btn {
      text-decoration: none; color: var(--muted); font-size: 14px; font-weight: 500;
      padding: 7px 11px; border-radius: 8px; transition: color 0.15s, background 0.15s;
      background: transparent; border: 0; cursor: pointer; white-space: nowrap;
    }
    .nav a:hover, .nav .nav-btn:hover { color: var(--paper); background: var(--surface-2); }
    .nav .nav-cta {
      background: rgba(255, 107, 26, 0.14); color: var(--amber);
      border: 1px solid var(--line-ignited); font-weight: 600;
    }
    .nav .nav-cta:hover { background: var(--ember); color: var(--ink); border-color: var(--ember); }

    /* Hero + Compact KPI Strip */
    .hero { padding: 18px 0 12px; }
    .hero-grid { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 20px; align-items: center; }
    @media (max-width: 960px) { .hero-grid { grid-template-columns: minmax(0, 1fr); gap: 12px; } }
    .hero-grid > * { min-width: 0; }
    h1 {
      font-size: clamp(24px, 3.2vw, 38px); line-height: 1.08;
      letter-spacing: -0.03em; margin: 0 0 6px; font-weight: 700; color: var(--white-hot);
    }
    .ember { color: var(--ember); }
    .lede { color: var(--muted); font-size: 14px; max-width: 66ch; margin: 0; line-height: 1.45; }

    .aperture { position: relative; min-width: 0; }
    .recent { margin-top: 10px; border: 1px solid var(--line); border-radius: var(--radius-sm); background: var(--surface-1); overflow: hidden; }
    .recent-head { display: flex; align-items: baseline; justify-content: space-between; padding: 7px 12px; border-bottom: 1px solid var(--line); }
    .recent-head h2 { margin: 0; font-size: 12px; font-weight: 600; color: var(--paper); }
    .recent-count { font-family: var(--font-mono); font-size: 10.5px; color: var(--muted); }
    .recent-list { height: 132px; overflow-y: auto; scrollbar-width: thin; }
    .recent-row {
      display: grid; grid-template-columns: 56px minmax(0, 1fr) auto 52px; align-items: center; gap: 10px; width: 100%; height: 30px;
      padding: 0 12px; border: 0; border-bottom: 1px solid var(--line); background: none; color: var(--paper);
      font-family: inherit; font-size: 12.5px; text-align: left; cursor: pointer;
    }
    .recent-row:hover, .recent-row:focus-visible { background: var(--hover-row); }
    .recent-row:focus-visible { outline: 2px solid var(--ember); outline-offset: -2px; }
    .recent-when, .recent-fid { font-family: var(--font-mono); font-size: 11px; color: var(--muted); white-space: nowrap; }
    .recent-fid { text-align: right; color: var(--paper); }
    .recent-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .recent-name span { color: var(--muted); }
    .chamfer {
      --c: 10px; position: relative;
      background: linear-gradient(160deg, var(--surface-2), var(--surface-1));
      clip-path: polygon(var(--c) 0, calc(100% - var(--c)) 0, 100% var(--c), 100% calc(100% - var(--c)),
        calc(100% - var(--c)) 100%, var(--c) 100%, 0 calc(100% - var(--c)), 0 var(--c));
      padding: 10px 14px;
    }
    .chamfer::before {
      content: ""; position: absolute; inset: 0; pointer-events: none;
      border: 1px solid var(--line-ignited);
      --cut: transparent calc(50% - 1px), var(--line-ignited) calc(50% - 1px) calc(50% + 1px), transparent calc(50% + 1px);
      background:
        linear-gradient(to bottom right, var(--cut)) top left,
        linear-gradient(to bottom left, var(--cut)) top right,
        linear-gradient(to top right, var(--cut)) bottom left,
        linear-gradient(to top left, var(--cut)) bottom right;
      background-size: var(--c) var(--c); background-repeat: no-repeat; background-origin: border-box;
    }
    .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px 10px; }
    .kpi { padding: 4px 6px; min-width: 0; border-radius: 7px; display: block; color: inherit; text-decoration: none; }
    .kpi-link { transition: background 0.14s; }
    .kpi-link:hover { background: rgba(255, 107, 26, 0.08); color: inherit; }
    .kpi-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); white-space: nowrap; }
    .kpi-val {
      font-family: var(--font-mono); font-size: 16px; font-weight: 700;
      color: var(--white-hot); font-variant-numeric: tabular-nums; margin-top: 2px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .kpi-val .accent { color: var(--amber); font-size: 12px; font-weight: 600; }
    .kpi-val .kpi-of { color: var(--muted); font-size: 13px; }
    .kpi-sub { font-size: 11px; color: var(--muted); margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

    /* Model Selector: searchable combobox + quick-switch pills + model summary */
    .model-section { margin: 4px 0 14px; }
    .model-row { display: flex; align-items: stretch; gap: 14px; flex-wrap: wrap; }
    .combo { position: relative; flex: 0 1 420px; min-width: 0; }
    .combo-kicker {
      display: block; font-size: 11px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
      color: var(--muted); margin: 0 0 5px 2px;
    }
    .combo-btn {
      width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 10px 14px; border-radius: 10px; cursor: pointer; text-align: left;
      background: var(--surface-2); border: 1px solid var(--line-ignited);
      box-shadow: 0 8px 26px -18px rgba(255, 107, 26, 0.9);
      transition: border-color 0.14s, background 0.14s;
    }
    .combo-btn:hover, .combo-btn[aria-expanded="true"] { border-color: var(--ember); background: #231D17; }
    .combo-main { display: flex; flex-direction: column; min-width: 0; }
    .combo-name { font-size: 17px; font-weight: 700; color: var(--white-hot); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .combo-sub { font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .combo-caret {
      flex-shrink: 0; width: 28px; height: 28px; border-radius: 7px; display: inline-flex; align-items: center; justify-content: center;
      background: rgba(255, 107, 26, 0.16); color: var(--amber); font-size: 13px; transition: transform 0.15s;
    }
    .combo-btn[aria-expanded="true"] .combo-caret { transform: rotate(180deg); }
    .combo-pop {
      position: absolute; top: calc(100% + 6px); left: 0; z-index: 40;
      width: min(560px, calc(100vw - 28px));
      background: var(--surface-1); border: 1px solid var(--line-strong); border-radius: 12px;
      box-shadow: 0 28px 70px rgba(0, 0, 0, 0.75);
      overflow: hidden;
    }
    .combo-pop[hidden] { display: none; }
    .combo-search-wrap { padding: 10px; border-bottom: 1px solid var(--line); background: var(--surface-2); }
    .combo-search {
      width: 100%; padding: 9px 12px; border-radius: 8px;
      border: 1px solid var(--line-strong); background: var(--surface-0); color: var(--paper); font-size: 14px;
    }
    .combo-search:focus { outline: none; border-color: var(--ember); }
    .combo-search::placeholder { color: var(--dim); }
    .combo-list { list-style: none; margin: 0; padding: 6px; max-height: min(420px, 60vh); overflow-y: auto; }
    .m-group {
      font-size: 10.5px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
      color: var(--muted); padding: 8px 10px 4px;
    }
    .m-opt {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 8px 10px; border-radius: 8px; cursor: pointer; border: 1px solid transparent;
    }
    .m-opt:hover, .m-opt.active { background: rgba(255, 107, 26, 0.10); border-color: rgba(255, 107, 26, 0.28); }
    .m-opt[aria-selected="true"] .m-opt-name { color: var(--amber); }
    .m-opt[aria-selected="true"] .m-opt-name::before { content: "\2713  "; color: var(--ember); }
    .m-opt-main { min-width: 0; display: flex; flex-direction: column; }
    .m-opt-name { font-weight: 600; font-size: 14px; color: var(--white-hot); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .m-opt-arch { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .m-opt-meta { display: flex; flex-direction: column; align-items: flex-end; flex-shrink: 0; }
    .m-opt-count { font-family: var(--font-mono); font-size: 12px; font-weight: 600; color: var(--paper); }
    .m-opt-sub { font-family: var(--font-mono); font-size: 11px; color: var(--muted); }
    .m-opt.queued .m-opt-count { color: var(--muted); }
    .combo-empty { padding: 18px 12px; color: var(--muted); font-size: 13px; text-align: center; }
    .combo-foot { padding: 8px 12px; border-top: 1px solid var(--line); font-size: 11.5px; color: var(--muted); background: var(--surface-2); }
    .combo-foot kbd {
      font-family: var(--font-mono); font-size: 10.5px; padding: 1px 5px; border-radius: 4px;
      border: 1px solid var(--line-strong); background: var(--surface-0); color: var(--paper);
    }

    .quick-wrap { flex: 1 1 360px; min-width: 0; display: flex; flex-direction: column; justify-content: flex-end; }
    .quick-label {
      display: block; font-size: 11px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
      color: var(--muted); margin: 0 0 5px 2px;
    }
    .model-bar { display: flex; align-items: center; gap: 7px; overflow-x: auto; padding: 2px 2px 4px; scrollbar-width: thin; }
    .model-pill {
      display: inline-flex; align-items: center; gap: 8px;
      padding: 9px 13px; border-radius: 9px;
      border: 1px solid var(--line-strong);
      background: var(--surface-1); color: var(--muted);
      font-family: var(--font-display); font-size: 13.5px; font-weight: 600;
      white-space: nowrap; cursor: pointer; transition: all 0.15s; flex-shrink: 0;
    }
    .model-pill:hover { color: var(--paper); border-color: var(--muted); background: var(--surface-2); }
    .model-pill.active {
      background: var(--ember); border-color: var(--ember); color: var(--ink);
      box-shadow: 0 4px 14px -4px rgba(255, 107, 26, 0.65);
    }
    .model-pill.queued { opacity: 0.65; }
    .model-pill.queued:hover, .model-pill.queued.active { opacity: 1; }
    .model-count {
      font-family: var(--font-mono); font-size: 11px; font-weight: 600;
      padding: 1px 6px; border-radius: 999px; background: rgba(242, 237, 228, 0.08); color: var(--muted);
    }
    .model-pill.active .model-count { background: rgba(0, 0, 0, 0.22); color: var(--ink); }
    .model-more {
      flex-shrink: 0; font-size: 12.5px; font-weight: 600; color: var(--amber); background: transparent;
      border: 1px dashed var(--line-ignited); border-radius: 9px; padding: 8px 12px; cursor: pointer; white-space: nowrap;
    }
    .model-more:hover { background: rgba(255, 107, 26, 0.1); }

    .teacher-strip {
      margin: 0 0 10px; padding: 9px 14px;
      background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius);
      display: flex; align-items: center; justify-content: space-between; gap: 8px 16px; flex-wrap: wrap;
      font-size: 13px; color: var(--muted);
    }
    .ms-line { display: flex; align-items: center; gap: 6px 10px; flex-wrap: wrap; min-width: 0; flex: 1 1 320px; }
    .ms-name { color: var(--white-hot); font-size: 14.5px; font-weight: 700; white-space: nowrap; }
    .ms-sep { color: var(--dim); }
    .ms-meta-item { font-size: 12.5px; color: var(--muted); white-space: nowrap; }
    .ms-meta-item strong { color: var(--paper); font-family: var(--font-mono); font-weight: 600; }
    .ms-meta-item.ms-cap { color: var(--amber); font-family: var(--font-mono); font-size: 12px; font-weight: 600; }
    .teacher-hint { font-size: 12.5px; color: var(--muted); }

    /* Primary Split-in-Half Chooser: Choose a Model OR Choose Your Hardware */
    .primary-chooser {
      margin: 0 0 10px;
      display: flex; flex-direction: column;
    }
    .chooser-grid {
      display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
      gap: 10px; align-items: stretch;
    }
    .chooser-half {
      display: flex; flex-direction: column; gap: 8px; min-width: 0;
      padding: 11px 13px; border-radius: var(--radius);
      background: var(--surface-1); border: 1.5px solid var(--line-strong);
      transition: border-color 0.16s, box-shadow 0.16s, background 0.16s, opacity 0.16s;
    }
    .chooser-half:not(.is-active) { opacity: 0.82; cursor: pointer; }
    .chooser-half:not(.is-active):hover { opacity: 1; border-color: var(--muted); }
    .chooser-half.is-active {
      border-color: var(--ember);
      background: linear-gradient(180deg, rgba(255, 107, 26, 0.06) 0%, var(--surface-1) 56px);
      box-shadow: 0 0 0 1px rgba(255, 107, 26, 0.22);
    }
    .chooser-half-title {
      font-size: 13.5px; font-weight: 700; color: var(--white-hot); margin: 0;
      letter-spacing: -0.01em;
    }
    .chooser-or {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      position: relative; width: 28px; flex-shrink: 0;
    }
    .chooser-or::before {
      content: ""; position: absolute; top: 8px; bottom: 8px; left: 50%; width: 1px;
      background: var(--line-strong); transform: translateX(-50%);
    }
    .chooser-or span {
      position: relative; z-index: 1; display: inline-flex; align-items: center; justify-content: center;
      width: 26px; height: 26px; border-radius: 999px;
      background: var(--surface-2); border: 1px solid var(--line-ignited);
      font-family: var(--font-mono); font-size: 10px; font-weight: 800; letter-spacing: 0.06em;
      color: var(--amber);
    }
    .chooser-half .combo { flex: 0 0 auto; width: 100%; }
    .chooser-half .combo-btn { padding: 7px 11px; }
    .chooser-half .combo-name { font-size: 15px; }
    .chooser-half .combo-sub { font-size: 11.5px; }
    .chooser-half .quick-wrap { flex: 0 0 auto; width: 100%; }
    .chooser-half .model-bar { flex-wrap: wrap; overflow-x: visible; padding: 0; gap: 5px; }
    .chooser-half .model-pill { padding: 5px 9px; font-size: 12px; border-radius: 7px; gap: 5px; }
    .chooser-half .model-more { padding: 5px 9px; font-size: 11.5px; border-radius: 7px; }
    .hw-preset-groups { display: flex; flex-direction: column; gap: 6px; }
    .hw-preset-line { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
    .hw-tier-tag {
      font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--dim); min-width: 54px; white-space: nowrap;
    }
    .hw-tier-pill {
      display: inline-flex; align-items: center; justify-content: center;
      padding: 5px 9px; border-radius: 7px;
      border: 1px solid var(--line-strong); background: var(--surface-0); color: var(--paper);
      font-family: var(--font-display); font-size: 12px; font-weight: 600; line-height: 1.2;
      cursor: pointer; transition: all 0.14s; white-space: nowrap; flex-shrink: 0;
    }
    .hw-tier-pill:hover { border-color: var(--muted); background: var(--surface-2); }
    .hw-tier-pill.active {
      background: var(--ember); border-color: var(--ember); color: var(--ink); font-weight: 700;
      box-shadow: 0 3px 12px -4px rgba(255, 107, 26, 0.65);
    }

    /* Context Strip below Primary Chooser (Model Summary OR Hardware Summary + Fitting Models) */
    .hw-context-box[hidden], .teacher-strip[hidden] { display: none !important; }
    .hw-context-box {
      margin: 0 0 10px; padding: 9px 14px;
      background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius);
      display: flex; flex-direction: column; gap: 8px;
    }
    .hw-summary-strip {
      display: flex; align-items: center; justify-content: space-between; gap: 8px 16px; flex-wrap: wrap;
    }
    .hw-model-strip-wrap { display: flex; flex-direction: column; gap: 4px; padding-top: 7px; border-top: 1px solid var(--line); }
    .hw-model-strip { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .hw-model-chip {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 9px; border-radius: 7px;
      border: 1px solid var(--line-strong); background: var(--surface-0); color: var(--paper);
      cursor: pointer; transition: all 0.14s; text-align: left; min-width: 0;
    }
    .hw-model-chip:hover { border-color: var(--muted); background: var(--surface-2); }
    .hw-model-chip.active {
      border-color: var(--mf-col, var(--ember));
      background: rgba(255, 107, 26, 0.12);
      box-shadow: inset 3px 0 0 var(--mf-col, var(--ember));
    }
    .hw-model-chip.dimmed { opacity: 0.42; }
    .hw-model-chip-top { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; font-weight: 600; color: var(--white-hot); white-space: nowrap; }
    .hw-model-chip-cnt {
      font-family: var(--font-mono); font-size: 10px; font-weight: 600;
      padding: 0 5px; border-radius: 999px; background: rgba(242, 237, 228, 0.08); color: var(--muted);
    }
    .hw-model-all-btn {
      display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px; border-radius: 7px;
      border: 1px solid var(--line-strong); background: var(--surface-0); color: var(--muted);
      font-family: var(--font-display); font-size: 12px; font-weight: 600; cursor: pointer; white-space: nowrap;
    }
    .hw-model-all-btn:hover { color: var(--paper); border-color: var(--muted); }
    .hw-model-all-btn.active { background: var(--paper); color: var(--ink); border-color: var(--paper); }
    .model-fam-badge {
      display: inline-flex; align-items: center; gap: 5px;
      font-family: var(--font-display); font-size: 11px; font-weight: 700;
      padding: 1px 7px; border-radius: 999px; white-space: nowrap;
      color: var(--white-hot); background: rgba(242, 237, 228, 0.08);
      border: 1px solid var(--mf-col, var(--line-strong));
    }
    .model-fam-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--mf-col, var(--ember)); flex-shrink: 0; }
    .leg-item.leg-clickable { cursor: pointer; padding: 2px 6px; border-radius: 6px; border: 1px solid transparent; transition: background 0.12s, opacity 0.12s; }
    .leg-item.leg-clickable:hover { background: rgba(242, 237, 228, 0.07); }
    .leg-item.leg-clickable.dimmed { opacity: 0.4; }
    .leg-hw-cap { width: 18px; height: 0; border-top: 2px dashed #FFC24A; display: inline-block; }
    .hw-row[hidden] { display: none !important; }

    /* Controls Panel: Compact Bar + Collapsible Advanced Filters Drawer (Desktop + Mobile) */
    .controls-shell {
      background: var(--surface-2); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 10px 14px; margin-bottom: 12px; display: flex; flex-direction: column; gap: 8px;
    }
    .toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .toolbar-top { display: flex; align-items: center; gap: 8px; width: 100%; flex-wrap: wrap; }
    .toolbar-extra { display: none; }
    .controls-shell.filters-open .toolbar-extra {
      display: flex; align-items: center; gap: 8px; flex-wrap: wrap; width: 100%;
      padding-top: 10px; border-top: 1px solid var(--line);
    }
    .mobile-filters-btn {
      display: inline-flex; align-items: center; gap: 6px; height: 36px; padding: 0 12px; border-radius: 8px;
      border: 1px solid var(--line-strong); background: var(--surface-0); color: var(--paper);
      font-family: var(--font-display); font-size: 13px; font-weight: 600; white-space: nowrap; flex-shrink: 0; cursor: pointer;
      transition: border-color 0.14s, background 0.14s, color 0.14s;
    }
    .mobile-filters-btn:hover { border-color: var(--muted); color: var(--white-hot); }
    .mobile-filters-btn svg { width: 14px; height: 14px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; flex-shrink: 0; }
    .mobile-filters-btn.has-active, .mobile-filters-btn[aria-expanded="true"] {
      border-color: var(--line-ignited); color: var(--amber); background: rgba(255, 107, 26, 0.10);
    }
    .mf-badge {
      display: inline-flex; align-items: center; justify-content: center;
      min-width: 18px; height: 18px; padding: 0 5px; border-radius: 999px;
      background: var(--ember); color: var(--ink); font-family: var(--font-mono); font-size: 10.5px; font-weight: 700;
    }
    .mf-badge[hidden] { display: none; }
    .mf-caret { font-size: 10px; color: var(--muted); transition: transform 0.14s; }
    .mobile-filters-btn[aria-expanded="true"] .mf-caret { transform: rotate(180deg); color: var(--amber); }
    .mf-reset {
      display: inline-flex; align-items: center; height: 34px; padding: 0 10px; border-radius: 8px;
      border: 1px solid var(--line-ignited); background: rgba(255, 107, 26, 0.10);
      color: var(--amber); font-size: 12px; font-weight: 600; cursor: pointer; white-space: nowrap;
    }
    .mf-reset:hover { background: rgba(255, 107, 26, 0.20); }
    .mf-reset[hidden] { display: none !important; }
    .controls-shell .hw-row, .controls-shell .rig-row { display: none; }
    .controls-shell.filters-open .hw-row:not([hidden]) { display: flex; }
    .controls-shell.filters-open .rig-row { display: flex; border-top: 1px solid var(--line); padding-top: 10px; }
    .adv-filters-label {
      font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em;
      color: var(--dim); width: 100%; margin-bottom: -2px;
    }
    .search-input {
      flex: 1 1 220px; min-width: 160px; height: 36px; padding: 6px 12px; border-radius: 8px;
      border: 1px solid var(--line-strong); background: var(--surface-0); color: var(--paper); font-size: 13.5px;
    }
    .search-input::placeholder { color: var(--dim); }
    .search-input:focus, .filter-select:focus { outline: none; border-color: var(--ember); }
    .filter-select {
      padding: 8px 10px; border-radius: 8px; border: 1px solid var(--line-strong);
      background: var(--surface-0); color: var(--paper); font-size: 13px; cursor: pointer; max-width: 100%;
    }
    .makers { position: relative; flex-shrink: 0; }
    .makers-btn {
      display: inline-flex; align-items: center; justify-content: space-between; gap: 12px; height: 42px; min-width: 164px; padding: 0 16px;
      border: 0; border-radius: 9px; background: var(--ember); color: var(--ink); cursor: pointer; white-space: nowrap;
      font-family: var(--font-display); font-size: 15.5px; font-weight: 700; box-shadow: 0 4px 18px -4px rgba(255, 107, 26, 0.7);
      transition: background 0.14s;
    }
    .makers-btn:hover, .makers-btn[aria-expanded="true"] { background: var(--amber); }
    .makers-btn .mf-caret { font-size: 13px; color: inherit; }
    .makers-btn[aria-expanded="true"] .mf-caret { transform: rotate(180deg); }
    .makers-bar { display: flex; align-items: center; gap: 6px; padding: 8px 10px; border-bottom: 1px solid var(--line); background: var(--surface-2); }
    .makers-act {
      min-height: 30px; padding: 0 14px; border-radius: 7px; border: 1px solid var(--line-strong);
      background: var(--surface-0); color: var(--paper); font-size: 12.5px; font-weight: 600; cursor: pointer;
    }
    .makers-act:hover { border-color: var(--ember); color: var(--white-hot); }
    .makers-hint { margin-left: auto; font-size: 11.5px; color: var(--muted); }
    .maker-opt {
      display: flex; align-items: center; gap: 9px; padding: 6px 10px; border-radius: 7px; cursor: pointer;
      font-size: 13.5px; color: var(--paper);
    }
    .maker-opt:hover { background: rgba(255, 107, 26, 0.10); }
    .maker-opt input { width: 16px; height: 16px; margin: 0; flex-shrink: 0; accent-color: var(--ember); cursor: pointer; }
    .maker-opt.empty { opacity: 0.5; }
    .maker-opt[hidden] { display: none; }
    .makers-search-wrap { position: relative; padding: 10px 10px 8px; background: var(--surface-2); }
    .makers-search-wrap .combo-search { padding-right: 38px; }
    .makers-clear {
      position: absolute; top: 10px; right: 10px; bottom: 8px; width: 38px; border: 0; background: transparent;
      color: var(--muted); font-size: 18px; line-height: 1; cursor: pointer;
    }
    .makers-clear:hover { color: var(--white-hot); }
    .makers-clear[hidden] { display: none; }
    .maker-name { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .maker-count { font-family: var(--font-mono); font-size: 12px; color: var(--muted); }
    @media (min-width: 769px) { .makers-pop { width: 310px; } }
    .seg-group { display: inline-flex; background: var(--surface-0); padding: 3px; border-radius: 9px; border: 1px solid var(--line); }
    .seg-btn {
      border: 0; background: transparent; padding: 5px 11px; border-radius: 6px;
      font-size: 12.5px; font-weight: 600; color: var(--muted); cursor: pointer; transition: all 0.14s; white-space: nowrap;
    }
    .seg-btn:hover { color: var(--paper); }
    .seg-btn.active { background: var(--ember); color: var(--ink); box-shadow: 0 2px 10px -3px rgba(255, 107, 26, 0.6); }
    .qm-score-btn.active {
      background: linear-gradient(135deg, #FFC24A 0%, #FF6B1A 100%);
      color: var(--ink); font-weight: 700;
      box-shadow: 0 2px 14px -2px rgba(255, 194, 74, 0.65);
    }

    /* Grouped Hardware-Capacity Leaderboard */
    .hw-grouped-shell { display: flex; flex-direction: column; gap: 14px; padding: 14px; background: var(--surface-0); }
    .hw-grouped-shell[hidden] { display: none; }
    .tier-jump-bar {
      display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
      padding: 8px 10px; border-radius: 10px;
      background: var(--surface-1); border: 1px solid var(--line);
    }
    .tier-jump-label {
      font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em;
      color: var(--muted); margin-right: 4px; white-space: nowrap;
    }
    .tier-jump-chip {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 10px; border-radius: 999px; cursor: pointer;
      background: var(--surface-2); border: 1px solid color-mix(in srgb, var(--tc, #FFC24A) 42%, transparent);
      color: var(--paper); font-family: var(--font-mono); font-size: 11.5px; font-weight: 600;
      transition: transform 0.12s, background 0.12s, border-color 0.12s; white-space: nowrap;
    }
    .tier-jump-chip:hover {
      background: color-mix(in srgb, var(--tc, #FFC24A) 18%, var(--surface-2));
      border-color: var(--tc, #FFC24A); transform: translateY(-1px);
    }
    .tier-jump-chip.is-empty { opacity: 0.58; }
    .tier-jump-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--tc, #FFC24A); flex-shrink: 0; }
    .tier-jump-cnt { color: var(--muted); font-weight: 500; font-size: 10.5px; }
    .tier-gate-note {
      margin-left: auto; font-size: 11.5px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px;
    }
    .tier-gate-note strong { color: var(--amber); font-weight: 600; }
    .hw-group-section {
      background: var(--surface-1); border: 1px solid var(--line);
      border-left: 4px solid var(--tc, var(--ember)); border-radius: var(--radius);
      overflow: hidden; scroll-margin-top: 84px;
    }
    .hw-group-head {
      display: flex; align-items: center; justify-content: space-between; gap: 10px 14px; flex-wrap: wrap;
      padding: 11px 14px;
      background: linear-gradient(90deg, color-mix(in srgb, var(--tc, #FFC24A) 14%, var(--surface-2)) 0%, var(--surface-2) 55%);
      border-bottom: 1px solid var(--line);
    }
    .hw-group-head.is-collapsed { border-bottom: 0; cursor: pointer; }
    .hw-group-head.is-collapsed:hover {
      background: linear-gradient(90deg, color-mix(in srgb, var(--tc, #FFC24A) 22%, var(--surface-2)) 0%, var(--surface-2) 60%);
    }
    .hw-group-head-l { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; min-width: 0; }
    .hw-group-badge {
      display: inline-flex; align-items: center; gap: 7px;
      font-family: var(--font-display); font-size: 14px; font-weight: 700; color: var(--white-hot);
      padding: 3px 10px; border-radius: 8px;
      background: color-mix(in srgb, var(--tc, #FFC24A) 20%, rgba(18, 15, 11, 0.8));
      border: 1px solid color-mix(in srgb, var(--tc, #FFC24A) 55%, transparent);
    }
    .hw-group-meta { font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); }
    .hw-group-meta strong { color: var(--paper); font-weight: 600; }
    .hw-group-head-r { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .hw-group-pick {
      font-family: var(--font-mono); font-size: 11.5px; color: var(--good);
      background: rgba(110, 231, 160, 0.09); border: 1px solid rgba(110, 231, 160, 0.28);
      padding: 3px 8px; border-radius: 6px; white-space: nowrap;
    }
    .hw-group-btn {
      font-family: var(--font-mono); font-size: 11.5px; font-weight: 600;
      padding: 4px 10px; border-radius: 7px; cursor: pointer;
      background: var(--surface-0); color: var(--paper); border: 1px solid var(--line-strong);
      transition: border-color 0.12s, color 0.12s;
    }
    .hw-group-btn:hover { border-color: var(--tc, var(--amber)); color: var(--white-hot); }
    .hw-group-table-wrap { overflow-x: auto; }
    .hw-group-table { width: 100%; border-collapse: collapse; min-width: 1060px; font-variant-numeric: tabular-nums; }
    .hw-group-table thead th {
      background: rgba(24, 20, 16, 0.9); border-bottom: 1px solid var(--line);
      padding: 7px 10px; font-size: 10.5px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); text-align: left; white-space: nowrap;
    }
    .hw-group-table thead th.right { text-align: right; }
    .hw-group-table thead th.center { text-align: center; }
    .hw-group-table tbody tr { border-bottom: 1px solid var(--line); cursor: pointer; transition: background 0.12s; }
    .hw-group-table tbody tr:last-child { border-bottom: 0; }
    .hw-group-table tbody tr:hover, .hw-group-table tbody tr:focus-visible { background: var(--hover-row); }
    .hw-group-table tbody td { padding: 9px 10px; vertical-align: middle; }
    .hw-group-table tbody td.right { text-align: right; }
    .hw-group-table tbody td.center { text-align: center; }
    .hw-group-empty {
      padding: 13px 16px; font-size: 12.5px; color: var(--muted); line-height: 1.45;
      background: rgba(18, 15, 11, 0.45);
    }
    .hw-group-empty strong { color: var(--paper); }
    .hw-group-mcards { display: none; padding: 10px; flex-direction: column; gap: 9px; }
    .ctx-main { font-family: var(--font-mono); font-weight: 700; font-size: 13px; color: var(--paper); white-space: nowrap; }
    .ctx-main.ctx-hi { color: var(--good); }
    .ctx-main.ctx-ok { color: var(--amber); }
    .ctx-main.ctx-unk { color: var(--muted); font-weight: 500; }
    .ctx-sub { font-family: var(--font-mono); font-size: 10.5px; color: var(--muted); white-space: nowrap; margin-top: 1px; }
    .ctx-est-tag {
      display: inline-block; margin-left: 4px; padding: 0 4px; border-radius: 4px;
      font-family: var(--font-mono); font-size: 9.5px; font-weight: 600;
      color: var(--gold); background: rgba(234, 181, 49, 0.12); border: 1px solid rgba(234, 181, 49, 0.30);
    }
    .qm-pill {
      display: inline-block; margin-top: 2px; font-family: var(--font-mono); font-size: 10.5px; font-weight: 700;
      padding: 0 6px; border-radius: 5px; white-space: nowrap;
      color: var(--amber); background: rgba(255, 194, 74, 0.12); border: 1px solid rgba(255, 194, 74, 0.34);
    }
    .qm-score-main { font-family: var(--font-mono); font-weight: 800; font-size: 15px; color: var(--amber); white-space: nowrap; }
    .qm-score-row { display: inline-flex; align-items: center; justify-content: flex-end; gap: 5px; }
    .qm-why-btn {
      display: inline-flex; align-items: center; justify-content: center;
      width: 19px; height: 19px; padding: 0; border-radius: 999px;
      font-family: var(--font-mono); font-size: 11px; font-weight: 700; line-height: 1;
      color: var(--muted); background: rgba(255, 255, 255, 0.05);
      border: 1px solid var(--line-strong); cursor: pointer; flex-shrink: 0;
      transition: color 0.14s, border-color 0.14s, background 0.14s;
    }
    .qm-why-btn:hover, .qm-why-btn[aria-expanded="true"] {
      color: var(--amber); border-color: rgba(255, 194, 74, 0.55); background: rgba(255, 194, 74, 0.14);
    }
    .qm-why-panel {
      margin-top: 9px; padding: 10px 12px; border-radius: 9px;
      background: var(--surface-0); border: 1px solid rgba(255, 194, 74, 0.30);
      font-size: 12px; line-height: 1.45; color: var(--paper); text-align: left;
      cursor: default; max-width: 100%; box-sizing: border-box; overflow-wrap: anywhere;
    }
    .qm-why-panel[hidden] { display: none; }
    .qm-why-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 5px; }
    .qm-why-title { font-weight: 700; font-size: 12.5px; color: var(--amber); }
    .qm-why-close {
      background: transparent; border: 1px solid var(--line-strong); border-radius: 6px;
      color: var(--muted); font-size: 11px; padding: 2px 7px; cursor: pointer; flex-shrink: 0;
    }
    .qm-why-close:hover { color: var(--paper); border-color: var(--muted); }
    .qm-why-summary { color: var(--paper); margin: 0 0 7px; }
    .qm-why-formula {
      font-family: var(--font-mono); font-size: 11px; color: var(--white-hot);
      background: var(--surface-1); border: 1px solid var(--line); border-radius: 7px;
      padding: 6px 8px; margin-bottom: 7px; overflow-wrap: anywhere;
    }
    .qm-why-terms { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
    .qm-why-term {
      background: var(--surface-1); border: 1px solid var(--line); border-radius: 7px;
      padding: 6px 8px; min-width: 0;
    }
    .qm-why-term-k { font-family: var(--font-mono); font-size: 10.5px; font-weight: 700; color: var(--amber); }
    .qm-why-term-v { font-size: 11px; color: var(--muted); margin-top: 2px; line-height: 1.35; }
    tr.qm-why-row, tr.qm-why-row:hover { background: var(--surface-0); }
    tr.qm-why-row td { padding: 0 12px 10px; border-top: 0; }
    tr.qm-why-row .qm-why-panel { margin-top: 0; }
    @media (max-width: 720px) {
      .qm-why-terms { grid-template-columns: 1fr; }
      .qm-why-btn { width: 22px; height: 22px; font-size: 12px; }
    }
    .host-need-ok { font-family: var(--font-mono); font-size: 11px; color: var(--gold); white-space: nowrap; margin-top: 1px; }
    .host-need-none { font-family: var(--font-mono); font-size: 11px; color: var(--muted); white-space: nowrap; margin-top: 1px; }
    .leg-band { width: 14px; height: 10px; border-radius: 3px; display: inline-block; border: 1px solid var(--tc, #FFC24A); background: color-mix(in srgb, var(--tc, #FFC24A) 22%, transparent); }
    .p-band-lbl-g { cursor: pointer; }
    .p-band-lbl-g:hover rect { fill-opacity: 0.96; }
    .hw-row {
      display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
      padding-top: 10px; border-top: 1px solid var(--line);
    }
    .hw-label {
      font-size: 11.5px; font-weight: 600; color: var(--muted); text-transform: uppercase;
      letter-spacing: 0.07em; margin-right: 4px; white-space: nowrap;
    }
    .chip {
      font-family: var(--font-display); font-size: 12.5px; font-weight: 500;
      padding: 5px 11px; border-radius: 999px; cursor: pointer;
      border: 1px solid var(--line-strong); background: transparent; color: var(--muted);
      transition: all 0.14s; white-space: nowrap; flex-shrink: 0;
    }
    .chip:hover { color: var(--paper); border-color: var(--muted); }
    .chip.active { background: var(--paper); color: var(--ink); border-color: var(--paper); font-weight: 600; }
    .custom-gb { display: inline-flex; align-items: center; gap: 6px; margin-left: auto; font-size: 12.5px; color: var(--muted); white-space: nowrap; flex-shrink: 0; }
    .custom-gb input {
      width: 92px; padding: 5px 9px; border-radius: 8px; border: 1px solid var(--line-strong); background: var(--surface-0);
      font-family: var(--font-mono); font-size: 12.5px; color: var(--paper);
    }
    .custom-gb input:focus { outline: none; border-color: var(--ember); }

    /* Mobile Sort Row (matches BusinessMark) */
    .mobile-sort-row { display: none; width: 100%; align-items: center; gap: 8px; }
    .mobile-sort-label { font-size: 12px; color: var(--muted); white-space: nowrap; }
    .mobile-sort-select {
      flex: 1; min-width: 0; background: var(--surface-0); border: 1px solid var(--line-strong);
      border-radius: 8px; padding: 7px 10px; color: var(--paper); font-size: 13px;
    }
    .mobile-sort-select:focus { outline: none; border-color: var(--ember); }
    .mobile-sort-dir {
      background: var(--surface-0); border: 1px solid var(--line-strong); border-radius: 8px; padding: 7px 11px;
      color: var(--amber); font-family: var(--font-mono); font-size: 12px; font-weight: 600; cursor: pointer; white-space: nowrap;
    }

    /* Scope Bar (Sweet Spot vs All) above Pareto Chart + Table */
    .scope-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 8px 14px; flex-wrap: wrap;
      background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 9px 14px; margin-bottom: 12px;
    }
    .scope-bar-l { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; min-width: 0; }
    .scope-rule { font-size: 12.2px; color: var(--muted); line-height: 1.4; min-width: 0; }
    .scope-rule strong { color: var(--paper); font-weight: 600; }
    .scope-bar-r { font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); white-space: nowrap; }

    /* Pareto Frontier Panel (visible by default) */
    .pareto-card {
      background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 14px 16px 12px; margin-bottom: 14px; display: none;
    }
    .pareto-card.open { display: block; }
    .pareto-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px 16px; flex-wrap: wrap; margin-bottom: 8px; }
    .pareto-head-l { min-width: 0; flex: 1 1 320px; }
    .pareto-title { font-size: 15px; font-weight: 700; color: var(--white-hot); margin: 0; }
    .pareto-sub { font-size: 12.5px; color: var(--muted); margin: 2px 0 0; }
    .pareto-controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .pareto-wrap { position: relative; width: 100%; max-width: 100%; overflow: visible; }
    #pareto-svg { width: 100%; height: auto; display: block; touch-action: pan-y; }
    .p-dot { cursor: pointer; outline: none; transition: r 0.12s, fill-opacity 0.12s; }
    .p-dot:focus, .p-dot.hl { stroke: var(--amber); stroke-width: 3; }
    .p-dot.pinned { stroke: #FFF6E3; stroke-width: 2.2; }
    .p-dot.dimmed { fill-opacity: 0.28; stroke-opacity: 0.35; }
    .p-pin-ring { pointer-events: none; fill: none; stroke: var(--amber); stroke-width: 2; stroke-opacity: 0.92; }
    .pareto-pin-bar {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 3px 6px 3px 10px; border-radius: 999px;
      background: rgba(255, 194, 74, 0.12); border: 1px solid rgba(255, 194, 74, 0.42);
      font-family: var(--font-mono); font-size: 11.5px; font-weight: 600; color: var(--amber);
      white-space: nowrap;
    }
    .pareto-pin-bar[hidden] { display: none; }
    .approx-toggle {
      display: inline-flex; align-items: center; gap: 7px; min-height: 32px; padding: 0 10px; border-radius: 9px; cursor: pointer;
      border: 1px solid var(--line); background: var(--surface-0); color: var(--muted); font-size: 12.5px; font-weight: 600; white-space: nowrap;
    }
    .approx-toggle:hover, .approx-toggle:focus-within { border-color: var(--ember); color: var(--white-hot); }
    .approx-toggle[hidden] { display: none; }
    .approx-toggle input { width: 15px; height: 15px; margin: 0; accent-color: var(--ember); cursor: pointer; }
    .pareto-pin-clear {
      font-family: var(--font-mono); font-size: 11px; font-weight: 700;
      color: var(--ink); background: var(--amber); border: 0; border-radius: 999px;
      padding: 2px 8px; cursor: pointer; transition: background 0.12s;
    }
    .pareto-pin-clear:hover, .pareto-pin-clear:focus-visible { background: #FFD57A; outline: none; }
    .pareto-zoom-dock {
      position: absolute; right: 36px; bottom: 56px; z-index: 6;
      display: inline-flex; align-items: center; gap: 3px;
      background: rgba(18, 15, 11, 0.86); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
      padding: 4px; border-radius: 10px;
      border: 1px solid rgba(242, 237, 228, 0.18);
      box-shadow: 0 8px 22px rgba(0, 0, 0, 0.55);
    }
    .pareto-zoom-btn {
      min-width: 30px; height: 28px; padding: 0 8px;
      display: inline-flex; align-items: center; justify-content: center;
      background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(242, 237, 228, 0.10); border-radius: 7px;
      color: var(--paper); font-family: var(--font-mono); font-size: 15px; font-weight: 700;
      line-height: 1; cursor: pointer; touch-action: manipulation; -webkit-tap-highlight-color: transparent;
      transition: background 0.12s, color 0.12s, border-color 0.12s, opacity 0.12s;
    }
    .pareto-zoom-btn:hover:not(:disabled), .pareto-zoom-btn:focus-visible:not(:disabled) {
      background: rgba(255, 107, 26, 0.24); border-color: rgba(255, 107, 26, 0.5); color: var(--white-hot); outline: none;
    }
    .pareto-zoom-btn:active:not(:disabled) { background: rgba(255, 107, 26, 0.36); }
    .pareto-zoom-btn:disabled { opacity: 0.34; cursor: default; }
    .pareto-zoom-reset {
      height: 28px; padding: 0 9px;
      display: inline-flex; align-items: center; gap: 4px;
      background: rgba(255, 194, 74, 0.16); border: 1px solid rgba(255, 194, 74, 0.42);
      border-radius: 7px; color: var(--amber);
      font-family: var(--font-mono); font-size: 11px; font-weight: 700;
      cursor: pointer; white-space: nowrap; touch-action: manipulation; -webkit-tap-highlight-color: transparent;
      transition: background 0.12s, color 0.12s;
    }
    .pareto-zoom-reset:hover, .pareto-zoom-reset:focus-visible { background: var(--amber); color: var(--ink); outline: none; }
    .pareto-zoom-reset[hidden] { display: none; }
    #pareto-svg.is-zoomed { cursor: grab; touch-action: none; user-select: none; -webkit-user-select: none; }
    #pareto-svg.is-panning { cursor: grabbing; touch-action: none; user-select: none; -webkit-user-select: none; }
    .pareto-legend { display: flex; gap: 6px 14px; flex-wrap: wrap; margin-top: 8px; font-size: 12px; color: var(--muted); }
    .leg-item { display: inline-flex; align-items: center; gap: 6px; }
    .leg-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
    .leg-line { width: 16px; height: 2px; background: var(--ember); display: inline-block; border-radius: 2px; }
    .leg-pin-line { width: 18px; height: 0; border-top: 2px dashed var(--amber); display: inline-block; }
    .leg-ref-top { width: 18px; height: 0; border-top: 2px dashed #6EE7A0; display: inline-block; }
    .leg-ref-vert { width: 18px; height: 0; border-top: 2px dashed #60A5FA; display: inline-block; }
    .p-ref-edge-btn { cursor: pointer; }
    .p-ref-edge-btn:hover rect { fill: rgba(96, 165, 250, 0.22); }
    /* Pareto dwell tooltip: opens after a 250ms hover on one dot (see P_TIP_DWELL_MS) */
    .p-tip {
      position: fixed; left: 0; top: 0; z-index: 50; box-sizing: border-box;
      width: max-content; min-width: 240px; max-width: min(368px, calc(100vw - 16px));
      background: var(--surface-2); border: 1px solid var(--line-ignited); border-radius: var(--radius-sm);
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.6); padding: 10px 12px 9px;
      color: var(--paper); font-size: 12.5px; line-height: 1.35; cursor: pointer;
      opacity: 0; transition: opacity 0.1s ease;
    }
    .p-tip[hidden] { display: none; }
    .p-tip.show { opacity: 1; }
    .p-tip-name { font-weight: 700; color: var(--white-hot); font-size: 13.5px; overflow-wrap: anywhere; }
    .p-tip-meta { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-top: 4px; }
    .p-tip-prov { display: inline-flex; align-items: center; gap: 5px; color: var(--muted); font-size: 12px; }
    .p-tip-grid { display: grid; grid-template-columns: minmax(0, auto) minmax(0, 1fr); gap: 4px 14px; align-items: baseline; margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--line); }
    .p-tip-k { color: var(--muted); font-size: 12px; white-space: nowrap; }
    .p-tip-v { color: var(--white-hot); font-family: var(--font-mono); font-size: 12px; text-align: right; overflow-wrap: anywhere; }
    .p-tip-hint { margin-top: 8px; color: var(--ember); font-size: 11.5px; font-weight: 600; }
    .p-tip-note { margin-top: 6px; color: var(--gold); font-size: 11.5px; }
    /* Educational glossary hover tooltip (works on page + inside slide-over drawer) */
    .g-tip {
      position: fixed; left: 0; top: 0; z-index: 120; box-sizing: border-box; pointer-events: none;
      width: max-content; max-width: min(336px, calc(100vw - 20px));
      background: rgba(18, 15, 11, 0.97); backdrop-filter: blur(10px);
      border: 1px solid var(--line-ignited); border-radius: 10px;
      box-shadow: 0 18px 44px rgba(0, 0, 0, 0.75), 0 0 0 1px rgba(255, 107, 26, 0.14);
      padding: 10px 12px; color: var(--paper); font-family: var(--font-display);
      font-size: 12.2px; line-height: 1.45; opacity: 0; transform: translateY(3px);
      transition: opacity 0.11s ease, transform 0.11s ease;
    }
    .g-tip[hidden] { display: none; }
    .g-tip.show { opacity: 1; transform: translateY(0); }
    .g-tip-t { font-weight: 700; color: var(--amber); font-size: 12.5px; margin-bottom: 4px; letter-spacing: 0.01em; }
    .g-tip-b { color: var(--paper); font-weight: 400; }
    .g-tip-h { margin-top: 7px; padding-top: 6px; border-top: 1px solid var(--line); color: var(--gold); font-size: 11.4px; line-height: 1.4; }
    .g-tip-h strong { color: var(--amber); font-weight: 600; }
    .tip-hit {
      text-decoration: underline dotted rgba(255, 194, 74, 0.44);
      text-underline-offset: 3px; text-decoration-thickness: 1px; cursor: help;
    }
    .tip-hit:hover, .tip-hit:focus-visible { color: var(--white-hot); text-decoration-color: var(--amber); outline: none; }
    .kv-k[data-tip], .kpi-lbl[data-tip], .sub-h[data-tip] {
      display: inline-flex; align-items: center; gap: 5px; cursor: help; max-width: 100%;
    }
    .kv-k[data-tip]::after, .kpi-lbl[data-tip]::after, .sub-h[data-tip]::after {
      content: "?"; display: inline-flex; align-items: center; justify-content: center;
      width: 13px; height: 13px; border-radius: 999px; flex-shrink: 0;
      font-family: var(--font-mono); font-size: 9px; font-weight: 700; line-height: 1;
      color: var(--muted); border: 1px solid var(--line-strong); background: rgba(255, 255, 255, 0.03);
      text-transform: none; letter-spacing: 0; transition: color 0.12s, border-color 0.12s, background 0.12s;
    }
    .kv-k[data-tip]:hover, .kpi-lbl[data-tip]:hover, .sub-h[data-tip]:hover { color: var(--amber); }
    .kv-k[data-tip]:hover::after, .kpi-lbl[data-tip]:hover::after, .sub-h[data-tip]:hover::after,
    .kv-k[data-tip]:focus-visible::after, .kpi-lbl[data-tip]:focus-visible::after, .sub-h[data-tip]:focus-visible::after {
      color: var(--ink); background: var(--amber); border-color: var(--amber);
    }
    .dom-lbl[data-tip] { cursor: help; }
    .dom-lbl[data-tip]:hover { color: var(--amber); }
    .dom-row.dom-head [data-tip] { cursor: help; text-decoration: underline dotted rgba(255, 194, 74, 0.42); text-underline-offset: 3px; }
    .dom-row.dom-head [data-tip]:hover { color: var(--amber); }
    .th-btn[data-tip]:hover, .th-static[data-tip]:hover { text-decoration: underline dotted rgba(255, 194, 74, 0.55); text-underline-offset: 3px; }
    .th-static[data-tip], .tier-key-item[data-tip], .pos-col[data-tip],
    .fmt-badge[data-tip], .badge-tier[data-tip], .frontier-badge[data-tip],
    .pin-badge[data-tip], .mode-badge[data-tip], .scope-badge[data-tip], .warn-badge[data-tip] { cursor: help; }
    .cmp-table th[data-tip], .cmp-table td[data-tip], .receipt-stats dt[data-tip] {
      cursor: help; text-decoration: underline dotted rgba(255, 194, 74, 0.36); text-underline-offset: 3px;
    }
    .cmp-table th[data-tip]:hover, .cmp-table td[data-tip]:hover, .receipt-stats dt[data-tip]:hover {
      color: var(--amber); text-decoration-color: var(--amber);
    }
    .drawer-tip-hint { font-size: 11.5px; color: var(--muted); margin: 0 0 12px; display: flex; align-items: center; gap: 6px; }
    .drawer-tip-hint .q-pill {
      display: inline-flex; align-items: center; justify-content: center; width: 14px; height: 14px; border-radius: 999px;
      font-family: var(--font-mono); font-size: 9.5px; font-weight: 700; color: var(--amber);
      border: 1px solid rgba(255, 194, 74, 0.45); background: rgba(255, 194, 74, 0.08); flex-shrink: 0;
    }
    /* Memory footprint: GPU VRAM (default) vs Total (VRAM + System RAM offload) */
    .mem-sub { font-family: var(--font-mono); font-size: 11px; color: var(--gold); white-space: nowrap; margin-top: 1px; }
    .fit-pill {
      display: inline-block; margin-top: 3px; font-family: var(--font-mono); font-size: 10px; font-weight: 600;
      padding: 0 6px; border-radius: 5px; white-space: nowrap; border: 1px solid var(--line-strong); color: var(--muted);
    }
    .fit-pill.fit-vram { color: var(--good); background: var(--good-bg); border-color: rgba(110, 231, 160, 0.35); }
    .fit-pill.fit-off { color: var(--gold); background: var(--comm-bg); border-color: rgba(234, 181, 49, 0.35); }
    .fit-pill.fit-uni { color: var(--amber); background: var(--warn-bg); border-color: rgba(255, 194, 74, 0.35); }
    .hw-group { font-size: 10.5px; font-weight: 600; color: var(--dim); text-transform: uppercase; letter-spacing: 0.07em; margin-left: 6px; white-space: nowrap; flex-shrink: 0; }
    .rig-row { display: flex; align-items: center; gap: 8px 12px; flex-wrap: wrap; padding-top: 8px; }
    .rig-row .custom-gb { margin-left: 0; }
    .rig-row .custom-gb input { width: 78px; }
    .rig-row .custom-gb input:disabled { opacity: 0.4; cursor: not-allowed; }
    .rig-unified { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--muted); white-space: nowrap; cursor: pointer; }
    .rig-unified input { accent-color: var(--ember); width: 15px; height: 15px; margin: 0; }
    .rig-unified input:disabled + span { opacity: 0.55; }
    .rig-summary { font-size: 12px; color: var(--muted); margin-left: auto; }
    .rig-summary b { color: var(--paper); font-weight: 600; }
    .kpi-box .kpi-sub { font-size: 10.5px; margin-top: 1px; color: var(--gold); }
    .m-stat-sub { font-family: var(--font-mono); font-size: 10px; color: var(--gold); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

    .scope-badge {
      display: inline-block; font-family: var(--font-mono); font-size: 10px; font-weight: 500;
      color: var(--muted); margin-top: 2px; white-space: nowrap;
    }
    .mode-badge {
      display: inline-block; max-width: 100%; overflow: hidden; text-overflow: ellipsis; vertical-align: middle;
      font-family: var(--font-mono); font-size: 10px; font-weight: 600;
      padding: 1px 6px; border-radius: 5px; margin-left: 4px;
      background: rgba(239, 106, 80, 0.14); color: var(--bad); border: 1px solid rgba(239, 106, 80, 0.34); white-space: nowrap;
    }
    .warn-badge {
      display: inline-block; max-width: 100%; overflow: hidden; text-overflow: ellipsis; vertical-align: middle;
      font-family: var(--font-mono); font-size: 10px; font-weight: 600;
      padding: 1px 6px; border-radius: 5px;
      background: rgba(255, 194, 74, 0.14); color: var(--amber); border: 1px solid rgba(255, 194, 74, 0.38); white-space: nowrap;
    }
    .qat-notice {
      margin: 0 0 12px; padding: 9px 12px; border-radius: 8px;
      background: rgba(255, 194, 74, 0.11); border: 1px solid rgba(255, 194, 74, 0.38);
      color: var(--amber); font-size: 12px; line-height: 1.45;
    }
    .pin-badge {
      display: inline-block; font-family: var(--font-mono); font-size: 10px; font-weight: 500;
      padding: 0 5px; border-radius: 5px; color: var(--muted); border: 1px solid var(--line-strong); white-space: nowrap;
    }
    .frontier-badge {
      display: inline-flex; align-items: center; gap: 3px; font-family: var(--font-mono); font-size: 10px; font-weight: 700;
      padding: 0 6px; border-radius: 5px; color: var(--ember); background: rgba(255, 107, 26, 0.12);
      border: 1px solid rgba(255, 107, 26, 0.4); white-space: nowrap;
    }
    .frontier-badge.frontier-inline {
      display: inline-block; padding: 0; margin-left: 5px; border: 0; background: transparent;
      color: var(--ember); font-size: 11px; line-height: 1; vertical-align: baseline;
    }
    .quarantine-banner {
      flex: 1 1 100%; margin-top: 8px; padding: 10px 12px; border-radius: 9px;
      background: rgba(255, 194, 74, 0.09); border: 1px solid rgba(255, 194, 74, 0.42);
      color: var(--paper); font-size: 12px; line-height: 1.45; min-width: 0;
    }
    .q-ban-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 5px; }
    .q-ban-pill {
      display: inline-flex; align-items: center; font-family: var(--font-mono); font-size: 10px; font-weight: 700;
      letter-spacing: 0.06em; padding: 2px 7px; border-radius: 999px;
      background: rgba(255, 194, 74, 0.20); color: var(--amber); border: 1px solid rgba(255, 194, 74, 0.50);
      white-space: nowrap;
    }
    .q-ban-list { margin: 0; padding-left: 18px; color: var(--muted); font-size: 11.5px; }
    .q-ban-list li { margin: 2px 0; overflow-wrap: anywhere; }
    .q-ban-list code { font-family: var(--font-mono); color: var(--amber); font-size: 11px; }
    .quality-strip {
      display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px;
      padding: 8px 11px; margin: 0 0 12px; border-radius: 8px;
      background: var(--surface-2); border: 1px solid var(--line); font-size: 12px; color: var(--muted);
    }
    .quality-strip strong { font-family: var(--font-mono); color: var(--white-hot); font-weight: 600; }

    /* Desktop Table Shell (matches BusinessMark) */
    .table-shell {
      background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius);
      overflow: hidden; box-shadow: 0 20px 50px -28px rgba(0, 0, 0, 0.85);
    }
    .table-shell.view-hidden { display: none; }
    .table-scroll { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
    #lb-table { min-width: 1210px; }
    thead th {
      background: var(--surface-2); border-bottom: 1px solid var(--line-strong);
      padding: 9px 10px; font-size: 11px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);
      text-align: left; white-space: nowrap; vertical-align: bottom;
    }
    thead th.right { text-align: right; }
    thead th.center { text-align: center; }
    .th-btn {
      font: inherit; text-transform: inherit; letter-spacing: inherit; color: inherit;
      background: transparent; border: 0; padding: 2px 0; cursor: pointer; text-align: inherit;
      display: inline-flex; flex-direction: column; align-items: inherit;
    }
    thead th.right .th-btn { align-items: flex-end; }
    thead th.center .th-btn { align-items: center; }
    .th-btn:hover, thead th.sort-active .th-btn { color: var(--amber); }
    .th-sub { display: block; font-size: 9.5px; font-weight: 500; letter-spacing: 0.04em; color: var(--dim); text-transform: none; }
    .th-static { display: inline-flex; flex-direction: column; }
    thead th .arrow { display: inline-block; margin-left: 4px; font-size: 10px; opacity: 0.9; }
    tbody tr { border-bottom: 1px solid var(--line); cursor: pointer; transition: background 0.12s; }
    tbody tr:last-child { border-bottom: 0; }
    tbody tr:hover, tbody tr:focus-visible { background: var(--hover-row); }
    tbody tr:focus-visible { outline: 2px solid var(--amber); outline-offset: -2px; }
    tbody td { padding: 10px 10px; vertical-align: middle; }
    tbody td.right { text-align: right; }
    tbody td.center { text-align: center; }
    th.sticky-col, td.sticky-col { position: sticky; left: 0; z-index: 1; }
    td.sticky-col { background: var(--surface-1); }
    th.sticky-col { z-index: 2; }
    tbody tr:hover td.sticky-col, tbody tr:focus-visible td.sticky-col { background: var(--hover-row); }

    /* Visual Fidelity Tier Bands (S / A / B / C / D) */
    .tier-key {
      display: flex; align-items: center; flex-wrap: wrap; gap: 6px 14px;
      padding: 8px 14px; background: var(--surface-2); border-bottom: 1px solid var(--line);
      font-size: 11px; color: var(--muted);
    }
    .tier-key-title { font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--paper); font-size: 10.5px; }
    .tier-key-item { display: inline-flex; align-items: center; gap: 5px; font-family: var(--font-mono); white-space: nowrap; }
    .tier-key-dot { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
    .tier-rail-th { width: 32px; min-width: 32px; max-width: 32px; padding: 9px 2px !important; text-align: center !important; }
    tbody td.tier-rail {
      width: 32px; min-width: 32px; max-width: 32px; padding: 14px 0; text-align: center;
      vertical-align: top; cursor: default; border-right: 1px solid var(--line);
      border-left: 3px solid var(--tier-fg, var(--line-strong));
      background: var(--tier-rail-bg, var(--surface-2)) !important;
      position: relative;
    }
    .tier-rail-lbl {
      position: sticky; top: 82px;
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      writing-mode: vertical-rl; transform: rotate(180deg);
      font-family: var(--font-mono); font-size: 10px; font-weight: 700; letter-spacing: 0.08em;
      text-transform: uppercase; color: var(--tier-fg, var(--muted));
      white-space: nowrap; user-select: none; padding: 4px 0;
    }
    .tier-rail-lbl .tier-range-tag { font-weight: 500; opacity: 0.72; font-size: 9px; letter-spacing: 0.04em; }
    .tier-rail-mini {
      display: inline-flex; align-items: center; justify-content: center;
      width: 20px; height: 20px; border-radius: 5px;
      font-family: var(--font-mono); font-size: 10.5px; font-weight: 700;
      color: var(--tier-fg, var(--muted));
      background: var(--tier-pill-bg, transparent);
      border: 1px solid var(--tier-border, var(--line));
    }
    tbody tr.tier-s { --tier-fg: #6EE7A0; --tier-row-bg: #141D18; --tier-rail-bg: #16261E; --tier-border: rgba(110, 231, 160, 0.36); --tier-pill-bg: rgba(110, 231, 160, 0.12); }
    tbody tr.tier-a { --tier-fg: #FFC24A; --tier-row-bg: #1D1A12; --tier-rail-bg: #272115; --tier-border: rgba(255, 194, 74, 0.36); --tier-pill-bg: rgba(255, 194, 74, 0.12); }
    tbody tr.tier-b { --tier-fg: #FF8542; --tier-row-bg: #1E1612; --tier-rail-bg: #291C15; --tier-border: rgba(255, 133, 66, 0.36); --tier-pill-bg: rgba(255, 133, 66, 0.12); }
    tbody tr.tier-c { --tier-fg: #8FB3C9; --tier-row-bg: #141A20; --tier-rail-bg: #18232D; --tier-border: rgba(143, 179, 201, 0.34); --tier-pill-bg: rgba(143, 179, 201, 0.12); }
    tbody tr.tier-d { --tier-fg: #F87171; --tier-row-bg: #201516; --tier-rail-bg: #2A191A; --tier-border: rgba(248, 113, 113, 0.36); --tier-pill-bg: rgba(248, 113, 113, 0.12); }
    tbody tr.tier-u { --tier-fg: #8A8175; --tier-row-bg: var(--surface-1); --tier-rail-bg: var(--surface-2); --tier-border: var(--line-strong); --tier-pill-bg: rgba(138, 129, 117, 0.10); }
    tbody tr.tier-row { background: var(--tier-row-bg); }
    tbody tr.tier-row td.sticky-col { background: var(--tier-row-bg); left: 70px; }
    thead th.sticky-col { left: 70px; }
    tbody tr.tier-row:hover, tbody tr.tier-row:focus-visible,
    tbody tr.tier-row:hover td.sticky-col, tbody tr.tier-row:focus-visible td.sticky-col { background: var(--hover-row); }
    tbody tr.row-pinned, tbody tr.row-pinned td.sticky-col {
      background: rgba(255, 194, 74, 0.11) !important;
    }
    tbody tr.row-pinned td.pin-col {
      box-shadow: inset 2px 0 0 var(--amber);
    }
    .pin-col-th { width: 38px; min-width: 38px; max-width: 38px; padding: 9px 4px !important; text-align: center !important; }
    tbody td.pin-col {
      width: 38px; min-width: 38px; max-width: 38px; padding: 4px !important; text-align: center;
      vertical-align: middle; cursor: pointer;
    }
    .pin-check-wrap {
      display: inline-flex; align-items: center; justify-content: center;
      width: 28px; height: 28px; border-radius: 6px; cursor: pointer;
      transition: background 0.12s;
    }
    .pin-check-wrap:hover { background: rgba(255, 194, 74, 0.14); }
    .pin-check {
      appearance: none; -webkit-appearance: none;
      width: 16px; height: 16px; margin: 0; border-radius: 4px;
      border: 1.5px solid rgba(255, 194, 74, 0.55); background: rgba(19, 16, 13, 0.72);
      cursor: pointer; position: relative; flex-shrink: 0;
      accent-color: var(--amber);
      transition: background 0.12s, border-color 0.12s, box-shadow 0.12s;
    }
    .pin-check:hover { border-color: var(--amber); box-shadow: 0 0 0 2px rgba(255, 194, 74, 0.18); }
    .pin-check:focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }
    .pin-check:checked {
      background: var(--amber); border-color: var(--amber);
    }
    .pin-check:checked::after {
      content: ""; position: absolute; left: 4px; top: 1px;
      width: 5px; height: 9px; border: solid var(--ink); border-width: 0 2.2px 2.2px 0;
      transform: rotate(45deg);
    }
    .m-card.row-pinned {
      border-color: rgba(255, 194, 74, 0.65) !important;
      box-shadow: 0 0 0 1px rgba(255, 194, 74, 0.25);
    }
    .m-pin-wrap { margin-top: -1px; margin-right: -2px; flex-shrink: 0; }
    tbody tr.tier-start td { border-top: 2px solid var(--tier-border); }
    tbody tr.tier-start:first-child td { border-top: 0; }
    .m-tier-head {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      padding: 6px 11px; border-radius: 8px; margin-top: 6px;
      font-family: var(--font-mono); font-size: 11px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
      color: var(--tier-fg); background: var(--tier-rail-bg); border: 1px solid var(--tier-border);
      border-left: 3px solid var(--tier-fg);
    }
    .m-tier-head:first-child { margin-top: 0; }
    .m-tier-head .m-tier-rng { font-weight: 500; opacity: 0.85; text-transform: none; letter-spacing: 0.02em; }
    .m-tier-head.tier-s, .m-card.tier-s { --tier-fg: #6EE7A0; --tier-row-bg: #141D18; --tier-rail-bg: #16261E; --tier-border: rgba(110, 231, 160, 0.34); }
    .m-tier-head.tier-a, .m-card.tier-a { --tier-fg: #FFC24A; --tier-row-bg: #1D1A12; --tier-rail-bg: #272115; --tier-border: rgba(255, 194, 74, 0.34); }
    .m-tier-head.tier-b, .m-card.tier-b { --tier-fg: #FF8542; --tier-row-bg: #1E1612; --tier-rail-bg: #291C15; --tier-border: rgba(255, 133, 66, 0.34); }
    .m-tier-head.tier-c, .m-card.tier-c { --tier-fg: #8FB3C9; --tier-row-bg: #141A20; --tier-rail-bg: #18232D; --tier-border: rgba(143, 179, 201, 0.32); }
    .m-tier-head.tier-d, .m-card.tier-d { --tier-fg: #F87171; --tier-row-bg: #201516; --tier-rail-bg: #2A191A; --tier-border: rgba(248, 113, 113, 0.34); }
    .m-tier-head.tier-u, .m-card.tier-u { --tier-fg: #8A8175; --tier-row-bg: var(--surface-2); --tier-rail-bg: var(--surface-2); --tier-border: var(--line-strong); }
    .m-card.tier-card { background: var(--tier-row-bg); border-left: 3px solid var(--tier-fg); }

    .q-cell { display: flex; align-items: center; gap: 10px; min-width: 0; max-width: 330px; }
    .rank-num { font-family: var(--font-mono); font-size: 12px; font-weight: 700; color: var(--muted); width: 26px; text-align: center; flex-shrink: 0; }
    tr.top-1 .rank-num { color: var(--amber); }
    tr.top-2 .rank-num, tr.top-3 .rank-num { color: var(--paper); }
    .q-text { min-width: 0; }
    .q-name { font-weight: 600; font-size: 14px; color: var(--white-hot); line-height: 1.3; }
    .q-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; margin-top: 3px; font-size: 12px; color: var(--muted); }

    .fmt-badge {
      display: inline-block; font-family: var(--font-mono); font-size: 10.5px; font-weight: 600;
      padding: 0 6px; border-radius: 5px;
      background: rgba(255, 107, 26, 0.14); color: #FF9352; border: 1px solid rgba(255, 107, 26, 0.32); white-space: nowrap;
    }
    .fmt-badge.fmt-fp8 { background: rgba(234, 181, 49, 0.12); color: var(--gold); border-color: rgba(234, 181, 49, 0.30); }
    .fmt-badge.fmt-exlr8 { background: rgba(255, 107, 26, 0.22); color: var(--amber); border-color: rgba(255, 107, 26, 0.45); }
    .base-badge {
      display: inline-flex; align-items: center; padding: 0 6px; border-radius: 5px;
      font-family: var(--font-mono); font-size: 10.5px; font-weight: 700; letter-spacing: 0.02em;
      background: rgba(255, 194, 74, 0.16); color: var(--gold); border: 1px solid rgba(255, 194, 74, 0.42);
      white-space: nowrap; margin-left: 5px; vertical-align: middle; cursor: help;
    }
    .size-main, .cell-main { font-family: var(--font-mono); font-weight: 600; font-size: 13px; color: var(--paper); white-space: nowrap; }
    .size-sub, .cell-sub { font-family: var(--font-mono); font-size: 11px; color: var(--muted); white-space: nowrap; margin-top: 1px; }
    .cell-na { font-family: var(--font-mono); color: var(--dim); }
    .score-main { font-family: var(--font-mono); font-weight: 700; font-size: 14.5px; color: var(--white-hot); white-space: nowrap; }
    .score-sub { font-family: var(--font-mono); font-size: 11px; color: var(--muted); white-space: nowrap; margin-top: 1px; }
    .score-hi { color: var(--good); }
    .score-mid { color: var(--amber); }
    .score-lo { color: var(--bad); }
    .rel-bar { height: 4px; border-radius: 999px; background: var(--surface-3); margin-top: 5px; overflow: hidden; width: 72px; margin-left: auto; }
    .rel-bar span { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--amber), var(--ember)); }
    .long-cell { display: inline-flex; align-items: center; gap: 8px; justify-content: flex-end; }
    .spark { display: block; color: var(--amber); overflow: visible; }
    .spark .spark-base { stroke: var(--line-strong); }

    /* Compact 10-Domain Strip (6 core | 4 held-out canary) */
    .dom-strip-wrap { display: flex; flex-direction: column; gap: 4px; min-width: 150px; }
    .dom-strip { display: flex; align-items: flex-end; gap: 3px; height: 18px; }
    .dom-bar { width: 10px; border-radius: 2px; min-height: 3px; transition: transform 0.1s; }
    .dom-bar.canary { opacity: 0.9; box-shadow: inset 0 0 0 1px rgba(19, 16, 13, 0.55); }
    .dom-bar:hover { transform: scaleY(1.15); }
    .dom-sep { width: 1px; height: 18px; background: var(--line-strong); margin: 0 2px; align-self: stretch; }
    .dom-range { font-family: var(--font-mono); font-size: 11px; color: var(--muted); }

    /* Status & Benchmax Badges */
    .badge-tier {
      display: inline-flex; align-items: center; gap: 4px; padding: 0 6px; border-radius: 5px;
      font-family: var(--font-mono); font-size: 10.5px; font-weight: 600; white-space: nowrap;
    }
    .tier-verified { background: var(--good-bg); color: var(--good); border: 1px solid rgba(110, 231, 160, 0.28); }
    .tier-community { background: var(--comm-bg); color: var(--gold); border: 1px solid rgba(234, 181, 49, 0.30); }
    .bm-ok { color: var(--good); font-weight: 600; }
    .bm-base { color: var(--gold); font-weight: 600; }
    .bm-watch { color: var(--warn); font-weight: 600; }
    .bm-flag { color: var(--bad); font-weight: 600; }
    .bm-na { color: var(--dim); }
    .bm-pill {
      display: inline-block; font-family: var(--font-mono); font-size: 11px; padding: 1px 8px; border-radius: 999px;
      border: 1px solid currentColor; background: rgba(242, 237, 228, 0.04); white-space: nowrap;
    }
    .bm-pill.bm-ok { background: var(--good-bg); border-color: rgba(110, 231, 160, 0.35); }
    .bm-pill.bm-base { background: rgba(255, 194, 74, 0.12); border-color: rgba(255, 194, 74, 0.35); }
    .bm-pill.bm-watch { background: var(--warn-bg); border-color: rgba(255, 194, 74, 0.4); }
    .bm-pill.bm-flag { background: var(--bad-bg); border-color: rgba(239, 106, 80, 0.45); }

    .row-actions { display: inline-flex; gap: 8px; align-items: center; }
    .act-link {
      font-family: var(--font-mono); font-size: 11.5px; font-weight: 500;
      color: var(--muted); background: transparent; border: 0; padding: 3px 4px; border-radius: 5px;
      cursor: pointer; text-decoration: none; white-space: nowrap; transition: color 0.14s, background 0.14s;
    }
    .act-link:hover, .act-link:focus-visible { color: var(--amber); background: rgba(255, 107, 26, 0.08); text-decoration: none; outline: none; }
    .repo-pill {
      display: inline-flex; align-items: center; gap: 3px; font-family: var(--font-mono); font-size: 11px; font-weight: 500;
      padding: 3px 4px; border-radius: 5px; text-decoration: none; white-space: nowrap;
      color: var(--muted); background: transparent; border: 0;
      transition: color 0.14s, background 0.14s;
    }
    .repo-pill:hover { color: var(--amber); background: rgba(255, 107, 26, 0.08); text-decoration: none; }
    .drawer-hf-link {
      display: inline-flex; align-items: center; gap: 5px; height: 32px; padding: 0 10px; border-radius: 7px;
      border: 1px solid rgba(255, 107, 26, 0.42); background: rgba(255, 107, 26, 0.12); color: var(--amber);
      font-family: var(--font-mono); font-size: 11.5px; font-weight: 600; line-height: 1;
      text-decoration: none; white-space: nowrap; flex-shrink: 0; transition: all 0.14s;
    }
    .drawer-hf-link:hover { background: var(--ember); color: var(--ink); border-color: var(--ember); text-decoration: none; }
    .download-card {
      background: var(--surface-2); border: 1px solid var(--line-strong); border-radius: 10px; padding: 12px 14px; margin-bottom: 14px;
    }
    .download-card-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
    .download-repo-name { font-family: var(--font-mono); font-size: 13px; font-weight: 600; color: var(--white-hot); word-break: break-all; }
    .download-links { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
    .recipe-list { display: flex; flex-direction: column; gap: 10px; }
    .recipe-card {
      background: var(--surface-2); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px;
    }
    .recipe-card.is-tessera {
      border-color: rgba(255, 107, 26, 0.48); background: linear-gradient(180deg, rgba(255, 107, 26, 0.07) 0%, var(--surface-2) 100%);
    }
    .recipe-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 6px; }
    .recipe-title-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; min-width: 0; }
    .recipe-title { font-size: 13.5px; font-weight: 700; color: var(--white-hot); }
    .recipe-badge {
      font-family: var(--font-mono); font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
      padding: 2px 6px; border-radius: 5px; background: var(--surface-3); color: var(--paper); border: 1px solid var(--line-strong);
    }
    .recipe-badge.tessera { color: var(--ink); background: var(--amber); border-color: var(--amber); }
    .recipe-badge.alt { color: var(--muted); background: transparent; border-color: var(--line); }
    .recipe-hw { font-family: var(--font-mono); font-size: 11px; color: var(--muted); }
    .recipe-summary { font-size: 12.5px; color: var(--paper); line-height: 1.45; margin: 0 0 8px; }
    .recipe-foot { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-top: 8px; }
    .recipe-ext {
      font-family: var(--font-mono); font-size: 11.5px; font-weight: 600; color: var(--amber); text-decoration: none;
    }
    .recipe-ext:hover { text-decoration: underline; color: var(--white-hot); }

    .btn {
      display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: 8px;
      border: 1px solid var(--line-strong); background: var(--surface-3); color: var(--paper);
      font-size: 13px; font-weight: 600; cursor: pointer; text-decoration: none;
      transition: border-color 0.14s, background 0.14s;
    }
    .btn:hover { border-color: var(--muted); background: #332B22; color: var(--white-hot); }
    .btn-primary { background: var(--ember); border-color: var(--ember); color: var(--ink); }
    .btn-primary:hover { background: #FF823D; border-color: #FF823D; color: var(--ink); }
    .btn-ghost { background: transparent; }

    .table-foot {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
      padding: 11px 16px; background: var(--surface-2); border-top: 1px solid var(--line); font-size: 12.5px; color: var(--muted);
    }
    .empty-state { padding: 40px 20px; text-align: center; color: var(--muted); }
    .empty-state h3 { margin: 0 0 6px; color: var(--white-hot); font-size: 16px; }

    /* Mobile Score Cards (matches BusinessMark) */
    .mobile-cards { display: none; padding: 10px; gap: 10px; flex-direction: column; }
    .m-card {
      background: var(--surface-2); border: 1px solid var(--line-strong); border-radius: 11px;
      padding: 12px 13px; cursor: pointer; transition: border-color 0.14s, background 0.14s;
    }
    .m-card:active, .m-card:hover { border-color: var(--line-ignited); background: #231D17; }
    .m-card.top-1 { border-color: rgba(255, 194, 74, 0.42); background: linear-gradient(175deg, rgba(255, 194, 74, 0.07), var(--surface-2) 48%); }
    .m-card-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
    .m-card-id { display: flex; align-items: flex-start; gap: 9px; min-width: 0; flex: 1; }
    .m-rank {
      font-family: var(--font-mono); font-size: 12px; font-weight: 700; min-width: 26px; height: 26px; border-radius: 7px;
      background: var(--surface-0); border: 1px solid var(--line-strong); color: var(--muted);
      display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; margin-top: 1px;
    }
    .m-card.top-1 .m-rank { color: var(--amber); border-color: rgba(255, 194, 74, 0.45); background: rgba(255, 194, 74, 0.12); }
    .m-card.top-2 .m-rank, .m-card.top-3 .m-rank { color: var(--paper); }
    .m-title-wrap { min-width: 0; flex: 1; }
    .m-title { font-weight: 700; font-size: 14.5px; line-height: 1.25; color: var(--white-hot); word-break: break-word; }
    .m-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; margin-top: 4px; font-size: 11.5px; color: var(--muted); }
    .m-score-box { text-align: right; flex-shrink: 0; display: flex; flex-direction: column; align-items: flex-end; gap: 2px; }
    .m-score-num { font-family: var(--font-mono); font-size: 17px; font-weight: 700; line-height: 1.1; color: var(--white-hot); font-variant-numeric: tabular-nums; }
    .m-score-sub { font-family: var(--font-mono); font-size: 10.5px; color: var(--muted); }
    .m-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; margin-top: 10px; padding-top: 9px; border-top: 1px solid var(--line); }
    .m-stat { background: var(--surface-1); border: 1px solid var(--line); border-radius: 8px; padding: 6px 8px; min-width: 0; }
    .m-stat-label { font-size: 9.5px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .m-stat-val { font-family: var(--font-mono); font-size: 12.5px; font-weight: 700; color: var(--paper); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .m-card-foot { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-top: 9px; flex-wrap: wrap; }

    /* Section heads, paired receipts, deep-feature explainers */
    .sec-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 8px 16px; flex-wrap: wrap; margin: 0 0 12px; }
    .sec-head h2, .sec-head h3 { margin: 0; color: var(--white-hot); letter-spacing: -0.02em; }
    .sec-head h2 { font-size: 22px; }
    .sec-head h3 { font-size: 17px; }
    .sec-head p { margin: 2px 0 0; color: var(--muted); font-size: 13.5px; max-width: 80ch; }
    .receipts { margin-top: 22px; }
    .receipts[hidden] { display: none; }
    .receipt-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 420px), 1fr)); gap: 12px; }
    .receipt {
      background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; min-width: 0;
    }
    .receipt.current { border-color: var(--line-ignited); }
    .receipt-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
    .receipt-fam { font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); }
    .receipt-title { font-weight: 700; color: var(--white-hot); font-size: 14.5px; line-height: 1.3; word-break: break-word; }
    .receipt-title .vs { color: var(--muted); font-weight: 500; margin: 0 4px; }
    .verdict { font-family: var(--font-mono); font-size: 11.5px; font-weight: 700; padding: 2px 9px; border-radius: 999px; white-space: nowrap; border: 1px solid; }
    .verdict-pass { color: var(--good); background: var(--good-bg); border-color: rgba(110, 231, 160, 0.35); }
    .verdict-fail { color: var(--bad); background: var(--bad-bg); border-color: rgba(239, 106, 80, 0.45); }
    .verdict-neu { color: var(--amber); background: var(--warn-bg); border-color: rgba(255, 194, 74, 0.4); }
    .receipt-delta { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
    .receipt-delta .big { font-family: var(--font-mono); font-size: 22px; font-weight: 700; }
    .receipt-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 0; }
    @media (max-width: 560px) { .receipt-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .receipt-stats > div { background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 6px 8px; min-width: 0; }
    .receipt-stats dt { font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
    .receipt-stats dd { margin: 2px 0 0; font-family: var(--font-mono); font-size: 12.5px; font-weight: 600; color: var(--paper); overflow-wrap: anywhere; }
    .receipt-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }

    .ci-bar { position: relative; height: 22px; border-radius: 6px; background: var(--surface-0); border: 1px solid var(--line); }
    .ci-zero { position: absolute; top: 2px; bottom: 2px; width: 1px; background: var(--muted); }
    .ci-range { position: absolute; top: 6px; height: 8px; border-radius: 999px; min-width: 3px; }
    .ci-good .ci-range { background: var(--good); }
    .ci-bad .ci-range { background: var(--bad); }
    .ci-neu .ci-range { background: var(--amber); }
    .ci-pt { position: absolute; top: 3px; width: 3px; height: 14px; margin-left: -1px; border-radius: 2px; background: var(--white-hot); }
    .ci-lbl { position: absolute; top: 3px; font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--dim); }
    .ci-lbl-l { left: 6px; }
    .ci-lbl-r { right: 6px; }

    .info-section { padding: 40px 0 52px; }
    .feat-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr)); gap: 12px; margin-bottom: 22px; }
    .feat {
      background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 16px 18px; display: flex; flex-direction: column; gap: 8px; min-width: 0;
    }
    .feat:target { border-color: var(--ember); box-shadow: 0 0 0 1px var(--ember) inset; }
    .feat-k { font-family: var(--font-mono); font-size: 11px; color: var(--ember); font-weight: 700; letter-spacing: 0.08em; }
    .feat h3 { margin: 0; font-size: 16px; color: var(--white-hot); letter-spacing: -0.01em; }
    .feat p { margin: 0; color: var(--muted); font-size: 13.5px; }
    .feat-foot { margin-top: auto; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; padding-top: 6px; border-top: 1px solid var(--line); }
    .feat-stat { font-family: var(--font-mono); font-size: 12.5px; color: var(--amber); font-weight: 600; }
    .link-btn { background: transparent; border: 0; color: var(--amber); font-size: 12.5px; font-weight: 600; cursor: pointer; padding: 2px 0; text-decoration: underline; text-underline-offset: 3px; }
    .link-btn:hover { color: var(--white-hot); }

    .info-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.12fr); gap: 22px; }
    @media (max-width: 900px) { .info-grid { grid-template-columns: minmax(0, 1fr); } }
    .panel { background: var(--surface-2); border: 1px solid var(--line); border-radius: var(--radius); padding: 22px 24px; min-width: 0; }
    .panel h2 { font-size: 20px; margin: 0 0 10px; letter-spacing: -0.02em; color: var(--white-hot); }
    .panel p { margin: 0 0 12px; color: var(--muted); font-size: 14px; }
    .panel ul { margin: 0; padding-left: 18px; color: var(--muted); font-size: 13.5px; }
    .panel li { margin: 6px 0; }
    .panel li strong { color: var(--paper); }

    .code-box {
      position: relative; background: #0E0C09; border: 1px solid var(--line-strong); border-radius: 9px;
      padding: 12px 66px 12px 14px; overflow-x: auto; font-family: var(--font-mono); font-size: 12px; line-height: 1.55;
      color: var(--paper); margin: 10px 0 12px; white-space: pre-wrap; word-break: break-word;
    }
    .code-box .cm { color: var(--muted); }
    .code-box .kw { color: var(--amber); }
    .copy-btn {
      position: absolute; top: 8px; right: 8px; font-family: var(--font-mono); font-size: 11px; font-weight: 600;
      padding: 3px 9px; border-radius: 6px; cursor: pointer;
      background: var(--surface-3); color: var(--amber); border: 1px solid var(--line-strong);
    }
    .copy-btn:hover { background: var(--ember); color: var(--ink); border-color: var(--ember); }

    /* Footer (matches BusinessMark) */
    .site-footer { border-top: 1px solid var(--line); padding: 20px 0 32px; color: var(--muted); font-size: 13px; }
    .footer-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
    .footer-links { display: flex; flex-wrap: wrap; gap: 16px; }
    .footer-links a { color: var(--muted); text-decoration: none; }
    .footer-links a:hover { color: var(--amber); }

    /* Slide-Over Detail Drawer */
    .backdrop { position: fixed; inset: 0; background: rgba(10, 8, 6, 0.80); backdrop-filter: blur(6px); z-index: 60; display: none; }
    .backdrop.open { display: block; }
    .drawer {
      position: fixed; top: 0; right: 0; height: 100vh; height: 100dvh; width: min(800px, 100vw);
      background: var(--surface-1); border-left: 1px solid var(--line-strong); box-shadow: 0 32px 80px rgba(0, 0, 0, 0.78);
      z-index: 70; transform: translateX(100%); transition: transform 0.2s ease; display: flex; flex-direction: column;
    }
    .drawer.open { transform: translateX(0); }
    .drawer-head {
      padding: 16px 20px; background: var(--surface-2); border-bottom: 1px solid var(--line);
      display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
    }
    .drawer-head-actions { display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0; }
    .drawer-title { font-size: 17px; font-weight: 700; color: var(--white-hot); margin: 0 0 4px; word-break: break-word; }
    .drawer-sub { font-size: 12.5px; color: var(--muted); display: flex; gap: 6px 8px; flex-wrap: wrap; align-items: center; }
    .close-btn {
      border: 1px solid var(--line-strong); background: var(--surface-3); color: var(--paper); border-radius: 8px;
      width: 32px; height: 32px; font-size: 18px; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    }
    .close-btn:hover { border-color: var(--ember); color: var(--amber); }
    .x-share {
      display: inline-flex; align-items: center; gap: 5px; height: 30px; padding: 0 9px; border-radius: 7px;
      border: 1px solid var(--line); background: transparent; color: var(--muted);
      font-family: var(--font-display); font-size: 11.5px; font-weight: 500; line-height: 1;
      text-decoration: none; cursor: pointer; white-space: nowrap; flex-shrink: 0;
      transition: color 0.14s ease, border-color 0.14s ease, background 0.14s ease;
    }
    .x-share svg { width: 12px; height: 12px; fill: currentColor; flex-shrink: 0; }
    .x-share:hover, .x-share:focus-visible {
      color: var(--paper); border-color: var(--line-ignited); background: rgba(255, 107, 26, 0.08); text-decoration: none;
    }
    .x-share.x-quiet { height: 28px; padding: 0 8px; font-size: 11px; }
    .drawer-head-actions .x-share { height: 32px; }
    .ms-head-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
    .receipt-actions { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    @media (max-width: 560px) {
      .drawer-head-actions .x-share .x-lbl { display: none; }
      .drawer-head-actions .x-share { width: 32px; padding: 0; justify-content: center; }
      .drawer-head-actions .drawer-hf-link .hf-lbl { display: none; }
      .drawer-head-actions .drawer-hf-link { padding: 0 8px; }
    }
    .drawer-kpis {
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px;
      padding: 10px 20px; background: var(--surface-0); border-bottom: 1px solid var(--line);
    }
    @media (max-width: 560px) { .drawer-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .kpi-box { background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 6px 9px; min-width: 0; }
    .kpi-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .kpi-box .kpi-val {
      font-size: 13.5px; line-height: 1.25; margin-top: 2px;
      white-space: normal; overflow: visible; text-overflow: clip; overflow-wrap: anywhere;
    }
    .drawer-tabs { display: flex; border-bottom: 1px solid var(--line); padding: 0 14px; gap: 2px; background: var(--surface-2); overflow-x: auto; scrollbar-width: none; }
    .dtab {
      padding: 10px 11px; border: 0; border-bottom: 2px solid transparent; background: transparent;
      font-size: 13px; font-weight: 600; color: var(--muted); cursor: pointer; white-space: nowrap;
    }
    .dtab:hover { color: var(--paper); }
    .dtab.active { color: var(--amber); border-bottom-color: var(--ember); }
    .drawer-body { flex: 1; overflow-y: auto; padding: 16px 20px 28px; }
    .sub-h { font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.07em; color: var(--amber); margin: 18px 0 8px; }
    .sub-h:first-child { margin-top: 0; }
    .note { margin: 10px 0 0; font-size: 12px; color: var(--muted); }

    /* Domain Breakdown Bars in Drawer */
    .dom-row {
      display: grid; grid-template-columns: 130px minmax(0, 1fr) 64px 76px 78px;
      align-items: center; gap: 10px; padding: 7px 0; border-bottom: 1px solid var(--line); font-size: 13px;
    }
    .dom-row:last-child { border-bottom: 0; }
    .dom-row.dom-head { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); padding: 2px 0 6px; }
    .dom-row.dom-head > div:nth-child(n+3) { text-align: right; }
    .dom-lbl { min-width: 0; }
    .dom-sub { display: none; font-family: var(--font-mono); font-size: 10.5px; color: var(--muted); }
    .dom-bar-track { height: 9px; background: var(--surface-3); border-radius: 999px; overflow: hidden; }
    .dom-bar-fill { height: 100%; border-radius: 999px; }
    .dom-fid { font-family: var(--font-mono); font-weight: 700; text-align: right; color: var(--white-hot); }
    .dom-kl { font-family: var(--font-mono); font-size: 12px; color: var(--muted); text-align: right; }
    .dom-gap { font-family: var(--font-mono); font-size: 12px; color: var(--muted); text-align: right; }
    .dom-gap.gap-flag { color: var(--bad); font-weight: 700; }

    /* Reliability tab visuals */
    .pos-chart { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; align-items: end; padding: 10px 12px; background: var(--surface-2); border: 1px solid var(--line); border-radius: 10px; margin-bottom: 8px; }
    .pos-col { display: flex; flex-direction: column; align-items: center; gap: 4px; min-width: 0; }
    .pos-bar-wrap { height: 84px; width: 100%; display: flex; align-items: flex-end; justify-content: center; }
    .pos-bar { width: min(46px, 70%); border-radius: 6px 6px 2px 2px; background: linear-gradient(180deg, var(--amber), var(--ember)); min-height: 3px; }
    .pos-val { font-family: var(--font-mono); font-size: 12px; font-weight: 600; color: var(--paper); }
    .pos-lbl { font-size: 11px; color: var(--muted); white-space: nowrap; }
    .pos-tok { font-family: var(--font-mono); font-size: 10px; color: var(--dim); white-space: nowrap; }
    .vs-bars { display: flex; flex-direction: column; gap: 8px; padding: 10px 12px; background: var(--surface-2); border: 1px solid var(--line); border-radius: 10px; margin-bottom: 8px; }
    .vs-row { display: grid; grid-template-columns: 150px minmax(0, 1fr) 70px; gap: 10px; align-items: center; font-size: 12.5px; }
    .vs-row .dom-fid { font-size: 12.5px; }

    /* Card Preview Tab inside Drawer */
    .card-preview-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
    .card-preview-frame { background: #0E0C09; border: 1px solid var(--line-strong); border-radius: 10px; padding: 10px; display: flex; justify-content: center; }
    .card-preview-frame img { max-width: 100%; height: auto; display: block; border-radius: 8px; }

    /* Compare Tab */
    .cmp-picker { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; }
    .cmp-picker select { flex: 1; min-width: 200px; max-width: 100%; }
    .cmp-picker .x-share { margin-left: auto; }
    .cmp-summary { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-bottom: 14px; }
    .receipt-banner { margin-bottom: 12px; display: flex; flex-direction: column; gap: 8px; }
    .cmp-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    .cmp-table th {
      text-align: left; padding: 8px 8px; background: var(--surface-2); border-bottom: 1px solid var(--line-strong);
      font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted);
    }
    .cmp-table td { padding: 7px 8px; border-bottom: 1px solid var(--line); font-family: var(--font-mono); color: var(--paper); }
    .cmp-table td:first-child { font-family: var(--font-display); font-weight: 500; }
    .delta-good { color: var(--good); font-weight: 600; }
    .delta-bad { color: var(--bad); font-weight: 600; }
    .delta-neu { color: var(--muted); }
    .sig-win { color: var(--good); }
    .sig-loss { color: var(--bad); }
    .sig-tie { color: var(--muted); }

    /* Technical Appendix */
    .kv-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-bottom: 14px; }
    .kv-grid.kv-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    @media (max-width: 560px) { .kv-grid, .kv-grid.kv-3 { grid-template-columns: 1fr; } }
    .kv-item { padding: 8px 10px; border: 1px solid var(--line); border-radius: 8px; background: var(--surface-2); min-width: 0; }
    .kv-k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kv-v { font-family: var(--font-mono); font-size: 12.5px; color: var(--paper); margin-top: 2px; word-break: break-all; }
    .kv-s { font-size: 11.5px; color: var(--muted); margin-top: 2px; }

    /* Submit Modal */
    .modal {
      position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%);
      width: min(660px, calc(100vw - 24px)); max-height: 88vh; overflow-y: auto;
      background: var(--surface-1); border: 1px solid var(--line-strong); border-radius: 14px;
      box-shadow: 0 32px 80px rgba(0, 0, 0, 0.80); z-index: 80; padding: 20px 22px; display: none;
    }
    .modal.open { display: block; }
    .nav .nav-fb {
      display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--line-strong);
      background: transparent; color: var(--muted); font-family: var(--font-display); font-size: 13.5px;
      font-weight: 500; padding: 6px 11px; border-radius: 8px; cursor: pointer; white-space: nowrap;
      transition: color 0.15s, border-color 0.15s, background 0.15s;
    }
    .nav .nav-fb svg { width: 13px; height: 13px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; flex-shrink: 0; }
    .nav .nav-fb:hover, .nav .nav-fb:focus-visible { color: var(--paper); border-color: var(--line-ignited); background: rgba(255, 107, 26, 0.08); }
    .footer-fb { background: transparent; border: 0; padding: 0; color: var(--muted); font: inherit; cursor: pointer; }
    .footer-fb:hover { color: var(--amber); }
    .fb-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 6px; }
    .fb-head h2 { margin: 0; font-size: 18px; color: var(--white-hot); }
    .fb-sub { margin: 0 0 14px; font-size: 13px; color: var(--muted); }
    .fb-topics { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
    .fb-topic { border: 1px solid var(--line-strong); background: var(--surface-2); color: var(--muted); border-radius: 999px; padding: 5px 11px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.14s; }
    .fb-topic:hover { color: var(--paper); border-color: var(--line-ignited); }
    .fb-topic.active { background: rgba(255, 107, 26, 0.16); color: var(--amber); border-color: var(--ember); }
    .fb-field { display: flex; flex-direction: column; gap: 5px; margin-bottom: 11px; }
    .fb-field label { font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
    .fb-input, .fb-textarea { width: 100%; border-radius: 8px; border: 1px solid var(--line-strong); background: var(--surface-0); color: var(--paper); font-family: var(--font-display); font-size: 13.5px; padding: 9px 11px; }
    .fb-textarea { min-height: 104px; resize: vertical; line-height: 1.5; }
    .fb-input:focus, .fb-textarea:focus { outline: none; border-color: var(--ember); }
    .fb-ctx { font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 7px 10px; margin-bottom: 14px; overflow-wrap: anywhere; }
    .fb-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; justify-content: space-between; }
    .fb-actions-r { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .fb-hp { position: absolute; left: -9999px; width: 1px; height: 1px; opacity: 0; pointer-events: none; overflow: hidden; }
    .fb-msg { font-size: 12px; color: var(--good); margin-bottom: 10px; display: none; }
    .fb-msg.show { display: block; }
    .step-list { display: flex; flex-direction: column; gap: 12px; margin-top: 14px; }
    .step-card { padding: 12px 14px; border: 1px solid var(--line); border-radius: 10px; background: var(--surface-2); }
    .step-title { font-weight: 600; color: var(--white-hot); margin-bottom: 6px; font-size: 13.5px; }

    /* Responsive Breakpoints (360 / 390 / 768 / 1440px zero overflow) */
    @media (max-width: 1180px) { .nav .nav-ext { display: none; } }
    @media (max-width: 960px) { .nav a:not(.nav-cta) { display: none; } }
    @media (max-width: 900px) {
      .chooser-grid { grid-template-columns: minmax(0, 1fr); gap: 10px; }
      .chooser-or { width: 100%; height: 26px; flex-direction: row; }
      .chooser-or::before { top: 50%; bottom: auto; left: 8px; right: 8px; width: auto; height: 1px; transform: translateY(-50%); }
      .table-scroll { display: none; }
      .mobile-cards { display: flex; }
      .mobile-sort-row { display: flex; }
      .cmp-summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 720px) {
      .wrap { padding: 0 14px; }
      .header-row { height: 56px; gap: 10px; }
      .brand { gap: 10px; }
      .brand img { height: 22px; }
      .brand-sep { height: 16px; }
      .brand-sub { font-size: 11.5px; letter-spacing: 0.06em; }
      .brand-beta { font-size: 9px; padding: 2px 5px; letter-spacing: 0.06em; }
      .nav { gap: 6px; }
      .nav a:not(.nav-cta), .nav .nav-btn { display: none; }
      .nav .nav-fb { font-size: 12px; padding: 6px 9px; }
      .nav .nav-cta { font-size: 12px; padding: 6px 10px; }
    }
    @media (max-width: 540px) {
      .wrap { padding: 0 12px; }
      .header-row { gap: 8px; }
      .brand { gap: 7px; }
      .brand img { height: 19px; }
      .brand-sep { height: 14px; }
      .brand-sub { font-size: 10.5px; letter-spacing: 0.04em; }
      .brand-beta { font-size: 8.5px; padding: 2px 4px; letter-spacing: 0.05em; }
      .nav { gap: 5px; }
      .nav .nav-fb { font-size: 11.5px; padding: 5px 8px; gap: 4px; }
      .nav .nav-fb svg { width: 12px; height: 12px; }
      .nav .nav-cta { font-size: 11.5px; padding: 5px 9px; }
      .nav .nav-cta .nav-cta-extra { display: none; }
    }
    @media (max-width: 375px) {
      .brand img { height: 17px; }
      .brand-sub { font-size: 10px; letter-spacing: 0.03em; }
      .brand-beta { font-size: 8px; padding: 1.5px 4px; }
      .nav .nav-fb svg { display: none; }
    }
    @media (max-width: 720px) {

      .hero { padding: 12px 0 8px; }
      h1 { font-size: clamp(22px, 6.4vw, 30px); margin-bottom: 5px; }
      .lede { font-size: 13px; line-height: 1.42; }
      .hero-grid { gap: 10px; }

      .chamfer { padding: 9px 10px; --c: 8px; }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 8px; }
      .kpi { padding: 3px 4px; }
      .kpi-label { font-size: 9.5px; }
      .kpi-val { font-size: 15px; }

      .combo { flex: 1 1 100%; }
      .quick-wrap { flex: 1 1 100%; }
      .model-section { margin: 2px 0 8px; }
      .primary-chooser { margin: 0 0 8px; }
      .chooser-half { padding: 9px 10px; gap: 7px; }
      .chooser-half-title { font-size: 13px; }
      .chooser-half .model-bar { flex-wrap: nowrap; overflow-x: auto; padding-bottom: 2px; scrollbar-width: none; -webkit-overflow-scrolling: touch; }
      .hw-preset-line { flex-wrap: nowrap; overflow-x: auto; padding-bottom: 2px; scrollbar-width: none; -webkit-overflow-scrolling: touch; }
      .hw-tier-tag { min-width: auto; font-size: 9.5px; }
      .hw-tier-pill { padding: 5px 8px; font-size: 11.5px; }
      .hw-context-box { padding: 8px 10px; gap: 6px; margin-bottom: 8px; }
      .hw-summary-strip { gap: 6px 10px; }
      .hw-model-strip { flex-wrap: nowrap; overflow-x: auto; padding-bottom: 2px; scrollbar-width: none; -webkit-overflow-scrolling: touch; }
      .hw-model-chip { flex-shrink: 0; padding: 4px 8px; }
      .model-row { gap: 8px; }
      .combo-btn { padding: 7px 10px; }
      .combo-name { font-size: 14.5px; }
      .combo-sub { font-size: 11px; }
      .model-pill { padding: 5px 9px; font-size: 12px; gap: 5px; border-radius: 7px; }
      .model-more { padding: 5px 9px; font-size: 11.5px; border-radius: 7px; }
      .teacher-strip { margin: 0 0 8px; padding: 8px 10px; font-size: 12px; gap: 6px 10px; }
      .ms-line { flex: 1 1 100%; gap: 4px 7px; }
      .ms-name, .ms-meta-item { white-space: normal; overflow-wrap: anywhere; }
      .controls-shell { padding: 8px 10px; gap: 6px; margin-bottom: 10px; }
      .toolbar { gap: 6px; }
      .toolbar-top { display: flex; align-items: center; gap: 6px; width: 100%; flex-wrap: wrap; }
      .toolbar-top #scope-group { order: 3; flex: 1 1 100%; }
      .toolbar-top #rank-mode-group { order: 4; flex: 1 1 100%; }
      .toolbar-top #layout-group { order: 5; flex: 1 1 100%; }
      .toolbar-top .makers { flex: 1 1 100%; }
      .makers-btn { width: 100%; height: 44px; }
      .toolbar-top #view-group { order: 6; flex: 1 1 100%; }
      .hw-grouped-shell { padding: 8px; gap: 10px; }
      .hw-group-table-wrap { display: none; }
      .hw-group-mcards { display: flex; }
      .tier-gate-note { margin-left: 0; flex-basis: 100%; font-size: 11px; }
      .hw-group-head { padding: 9px 10px; gap: 6px; }
      .hw-group-badge { font-size: 13px; padding: 2px 8px; }
      .hw-group-pick { display: none; }
      .search-input { flex: 1 1 140px; min-width: 0; height: 36px; padding: 5px 10px; line-height: 1.2; }
      .mobile-filters-btn { padding: 0 10px; font-size: 12.5px; gap: 5px; }
      .controls-shell.filters-open .toolbar-extra { gap: 6px; padding-top: 6px; }
      .filter-select { flex: 1 1 calc(50% - 3px); min-width: 0; height: 36px; padding: 4px 8px; line-height: 1.2; }
      .seg-group { flex: 1 1 auto; display: flex; padding: 2px; border-radius: 7px; }
      .seg-btn { flex: 1; text-align: center; padding: 5px 6px; font-size: 11.5px; line-height: 1.2; min-height: 30px; }
      .mobile-sort-row { gap: 6px; }
      .mobile-sort-label { font-size: 11.5px; }
      .mobile-sort-select { height: 34px; padding: 4px 8px; line-height: 1.2; }
      .mobile-sort-dir { height: 34px; padding: 0 9px; font-size: 11.5px; }
      .controls-shell.filters-open .hw-row:not([hidden]) {
        flex-wrap: nowrap; overflow-x: auto; padding-top: 6px; padding-bottom: 1px; gap: 5px;
        scrollbar-width: none; -webkit-overflow-scrolling: touch;
      }
      .hw-label { font-size: 10.5px; margin-right: 2px; }
      .hw-group { font-size: 9.5px; margin-left: 3px; }
      .chip { padding: 3px 9px; font-size: 11.5px; line-height: 1.2; min-height: 28px; }
      .controls-shell.filters-open .rig-row {
        flex-wrap: wrap; gap: 6px 8px; padding-top: 6px;
      }
      .rig-row .seg-group { flex: 1 1 100%; }
      .custom-gb { margin-left: 0; font-size: 11.5px; gap: 5px; }
      .rig-row .custom-gb input { width: 68px; height: 34px; padding: 4px 7px; line-height: 1.2; }
      .rig-unified { font-size: 11.5px; }
      .rig-summary { margin-left: 0; flex-basis: 100%; font-size: 11px; }

      .pareto-card { padding: 10px 10px 8px; }
      .pareto-head { gap: 6px; margin-bottom: 6px; }
      .pareto-sub { font-size: 12px; line-height: 1.38; }
      .pareto-controls { gap: 5px; width: 100%; }
      .pareto-controls .seg-group { width: 100%; }
      .pareto-legend { gap: 4px 10px; font-size: 11px; }
      .pareto-zoom-dock { padding: 4px; gap: 4px; border-radius: 11px; }
      .pareto-zoom-btn { min-width: 38px; height: 38px; padding: 0; font-size: 18px; border-radius: 8px; }
      .pareto-zoom-reset { height: 38px; padding: 0 10px; font-size: 12px; border-radius: 8px; }
      .table-foot { padding: 10px 12px; font-size: 11.5px; }
      .m-card-foot { justify-content: center; }
      .m-card-foot .dom-strip-wrap { align-items: center; width: 100%; }
      .m-card-foot .dom-strip { justify-content: center; }
      .m-card-foot .row-actions { justify-content: center; }
      .info-section { padding: 26px 0 40px; }
      .panel { padding: 16px 16px; }
      .panel h2 { font-size: 18px; }
      .sec-head h2 { font-size: 19px; }
      .code-box { font-size: 11.5px; padding: 10px 58px 10px 11px; }

      .drawer-head { padding: 13px 14px; }
      .drawer-kpis { padding: 8px 12px; }
      .drawer-body { padding: 14px 14px 24px; }
      .dom-row { grid-template-columns: 96px minmax(0, 1fr) 58px 62px; gap: 6px; font-size: 12px; }
      .dom-row .dom-kl { display: none; }
      .dom-sub { display: block; }
      .vs-row { grid-template-columns: 104px minmax(0, 1fr) 58px; }
      .pos-chart { gap: 6px; padding: 8px; }
    }
    /* Mobile / touch UX: iOS never auto-zooms (inputs >= 16px), the model picker is a full-width
       bottom sheet with 44px+ rows, and modal/sheet controls keep generous touch targets while
       inline filter bars stay compact. */
    .touch-only { display: none; }
    .combo-sheet-head { display: none; }
    .combo-backdrop { display: none; }
    @media (max-width: 768px), (pointer: coarse) {
      input:not([type="checkbox"]):not([type="radio"]):not([type="hidden"]), select, textarea { font-size: 16px !important; }
    }
    @media (pointer: coarse), (max-width: 768px) {
      .touch-only { display: inline; }
      .mouse-only { display: none; }
    }
    @media (pointer: coarse) {
      .copy-btn, .close-btn, .dtab, .fb-topic, .fb-btn, .nav-fb, .nav-btn, .pareto-pin-clear { min-height: 44px; }
      .m-opt { min-height: 52px; }
      .maker-opt, .makers-act, .approx-toggle { min-height: 44px; }
      .combo-foot { display: none; }
    }
    @media (max-width: 768px) {
      html.sheet-open, html.sheet-open body { overflow: hidden; }
      .combo-backdrop:not([hidden]) {
        display: block; position: fixed; inset: 0; z-index: 90; background: rgba(0, 0, 0, 0.62);
      }
      .combo-pop {
        position: fixed; top: auto; left: 0; right: 0; bottom: 0; z-index: 91;
        width: 100%; max-width: 100%; max-height: 82vh; max-height: 82dvh;
        display: flex; flex-direction: column;
        border-radius: 16px 16px 0 0; border-left: 0; border-right: 0; border-bottom: 0;
        padding-bottom: env(safe-area-inset-bottom, 0px);
      }
      /* Fixed height: a short search result must not slide the sheet down behind the keyboard. */
      .makers-pop { height: 82vh; height: 82dvh; }
      .combo-pop[hidden] { display: none; }
      .combo-sheet-head {
        display: flex; align-items: center; justify-content: space-between; gap: 12px;
        padding: 10px 10px 10px 16px; border-bottom: 1px solid var(--line); background: var(--surface-2);
      }
      .combo-sheet-title { font-size: 15px; font-weight: 700; color: var(--white-hot); }
      .combo-sheet-close {
        min-width: 44px; min-height: 44px; border-radius: 10px; border: 1px solid var(--line-strong);
        background: var(--surface-0); color: var(--paper); font-size: 20px; line-height: 1; cursor: pointer;
      }
      .combo-list { flex: 1 1 auto; max-height: none; min-height: 0; overscroll-behavior: contain; -webkit-overflow-scrolling: touch; }
      .m-opt { padding: 10px 12px; }
      .m-opt-name { font-size: 15px; }
    }
    @media (prefers-reduced-motion: reduce) {
      html { scroll-behavior: auto; }
      *, *::before, *::after { transition: none !important; animation: none !important; }
    }
  </style>
</head>
<body>
  <a class="skip-link" href="#leaderboard">Skip to leaderboard</a>
__PRIVATE_BANNER__
  <header class="site-header">
    <div class="wrap header-row">
      <a class="brand" href="#">
        <img src="./assets/kindling-lockup-on-dark.svg" alt="Kindling AI" height="28">
        <span class="brand-sep"></span>
        <span class="brand-sub">QuantMark</span>
        <span class="brand-beta" title="QuantMark is in beta; metrics and UI are actively evolving">BETA</span>
      </a>
      <nav class="nav" aria-label="Primary">
        <a href="#leaderboard">Leaderboard</a>
        <a href="#pareto-panel" data-goto="frontier">Frontier</a>
        <a href="#methodology">Methodology</a>
        <a href="./about.html">About</a>
        <button class="nav-btn" type="button" id="submit-modal-btn">Submit a Quant</button>
        <a class="nav-ext" href="https://kindlingai.github.io/businessmark/" target="_blank" rel="noopener">BusinessMark</a>
        <a class="nav-ext" href="https://github.com/kindlingai/realmark" target="_blank" rel="noopener">RealMark</a>
        <button class="nav-fb" type="button" id="feedback-btn" aria-haspopup="dialog"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg><span>Feedback</span></button>
        <a class="nav-cta" href="https://github.com/kindlingai/quantmark" target="_blank" rel="noopener">GitHub<span class="nav-cta-extra"> Repo</span></a>
      </nav>
    </div>
  </header>

  <main class="wrap">
    <section class="hero">
      <div class="hero-grid">
        <div>
          <h1>Quantization fidelity, <span class="ember">token-for-token</span> measured.</h1>
          <p class="lede">Exact FP64 full-vocabulary KL divergence against native-precision teachers across 10 domains, 32K context, and procedural splits.</p>
        </div>
        <div class="aperture">
          <div class="chamfer">
            <div class="kpi-grid" id="kpi-grid">
              <div class="kpi"><div class="kpi-label">Frontier</div><div class="kpi-val">...</div></div>
              <div class="kpi"><div class="kpi-label">Quants</div><div class="kpi-val">...</div></div>
              <div class="kpi"><div class="kpi-label">Tokens</div><div class="kpi-val">...</div></div>
              <div class="kpi"><div class="kpi-label">Benchmax</div><div class="kpi-val">...</div></div>
            </div>
          </div>
          <section class="recent" aria-labelledby="recent-title">
            <div class="recent-head"><h2 id="recent-title">Recently Added</h2><span class="recent-count" id="recent-count"></span></div>
            <div class="recent-list" id="recent-list" role="region" aria-labelledby="recent-title" tabindex="0"></div>
          </section>
        </div>
      </div>
    </section>

    <section id="leaderboard" aria-labelledby="lb-title">
      <h2 class="sr-only" id="lb-title">QuantMark Leaderboard</h2>

      <!-- 1. Split-in-Half Primary Chooser: Choose a Model OR Choose Your Hardware -->
      <div class="primary-chooser" id="primary-chooser" role="region" aria-label="Choose a model or choose your hardware">
        <div class="chooser-grid">
          <!-- Left Half: Choose a Model -->
          <div class="chooser-half is-active" id="chooser-model" data-chooser="model" aria-label="Choose a Model">
            <h3 class="chooser-half-title">Choose a Model</h3>
            <div class="combo" id="model-combo">
              <button type="button" class="combo-btn" id="model-combo-btn" aria-haspopup="listbox" aria-expanded="false" aria-controls="model-pop" aria-label="Choose a base model">
                <span class="combo-main">
                  <span class="combo-name" id="model-combo-name">Loading models...</span>
                  <span class="combo-sub" id="model-combo-sub">Search all models</span>
                </span>
                <span class="combo-caret" aria-hidden="true">&#9662;</span>
              </button>
              <div class="combo-backdrop" id="model-backdrop" hidden></div>
              <div class="combo-pop" id="model-pop" hidden>
                <div class="combo-sheet-head">
                  <span class="combo-sheet-title">Choose a base model</span>
                  <button type="button" class="combo-sheet-close" id="model-pop-close" aria-label="Close model list">&times;</button>
                </div>
                <div class="combo-search-wrap">
                  <input type="text" id="model-search" class="combo-search" role="combobox" aria-autocomplete="list" aria-expanded="true" aria-controls="model-listbox" aria-label="Search models" placeholder="Search models, teachers, providers..." autocomplete="off" spellcheck="false">
                </div>
                <ul class="combo-list" id="model-listbox" role="listbox" aria-label="Models"></ul>
                <div class="combo-foot" id="model-pop-foot"><kbd>&uarr;</kbd> <kbd>&darr;</kbd> to move · <kbd>Enter</kbd> to select · <kbd>Esc</kbd> to close</div>
              </div>
            </div>
            <div class="quick-wrap">
              <div class="model-bar" id="model-picker" role="group" aria-label="Quick switch models"></div>
            </div>
          </div>

          <!-- Center OR Divider -->
          <div class="chooser-or" aria-hidden="true"><span>OR</span></div>

          <!-- Right Half: Choose Your Hardware -->
          <div class="chooser-half" id="chooser-hardware" data-chooser="hardware" aria-label="Choose Your Hardware">
            <h3 class="chooser-half-title">Choose Your Hardware</h3>
            <div class="hw-preset-groups" id="hw-browse-presets" role="group" aria-label="Hardware tier presets"></div>
          </div>
        </div>
      </div>

      <!-- 1b. Active Context Summary Strip (Model Summary in By Model mode OR Hardware Summary + Fitting Models in By Hardware mode) -->
      <div class="teacher-strip" id="teacher-explainer" aria-live="polite"></div>
      <div class="hw-context-box" id="hw-context-box" aria-label="Hardware Fit Summary" hidden>
        <div class="hw-summary-strip" id="hw-summary-strip" aria-live="polite"></div>
        <div class="hw-model-strip-wrap" id="hw-model-strip-wrap" hidden>
          <div class="hw-model-strip" id="hw-model-strip" role="group" aria-label="Filter fitting models"></div>
        </div>
      </div>

      <!-- 2. Single-Row Search, Sweet Spot, View & Collapsible Filters Drawer -->
      <div class="controls-shell" id="controls-shell" aria-label="Search and filter controls">
        <div class="toolbar" aria-label="Filters">
          <div class="toolbar-top">
            <div class="makers" id="makers">
              <button class="makers-btn" id="makers-btn" type="button" aria-haspopup="dialog" aria-expanded="false" aria-controls="makers-pop">
                <span id="makers-label">Makers: All</span>
                <span class="mf-caret" aria-hidden="true">&#9662;</span>
              </button>
              <div class="combo-backdrop" id="makers-backdrop" hidden></div>
              <div class="combo-pop makers-pop" id="makers-pop" role="dialog" aria-label="Choose makers" hidden>
                <div class="combo-sheet-head">
                  <span class="combo-sheet-title">Choose makers</span>
                  <button type="button" class="combo-sheet-close" id="makers-close" aria-label="Close maker list">&times;</button>
                </div>
                <div class="makers-search-wrap">
                  <input type="text" id="makers-search" class="combo-search" aria-label="Search makers" placeholder="Search makers..." autocomplete="off" autocapitalize="off" spellcheck="false">
                  <button class="makers-clear" type="button" id="makers-clear" aria-label="Clear search" hidden>&times;</button>
                </div>
                <div class="makers-bar">
                  <button class="makers-act" type="button" id="makers-all">All</button>
                  <button class="makers-act" type="button" id="makers-none">None</button>
                  <span class="makers-hint">Quants shown</span>
                </div>
                <div class="combo-list" id="makers-list"></div>
                <div class="combo-empty" id="makers-empty" role="status" hidden>No makers match.</div>
              </div>
            </div>
            <input class="search-input" id="search-input" type="search" placeholder="Search quants, models, providers, repos..." autocomplete="off" aria-label="Search quants">
            <div class="seg-group" id="scope-group" role="group" aria-label="Quant scope" data-tip="sweet_spot">
              <button class="seg-btn active" type="button" data-scope="sweet" id="scope-sweet-btn" aria-pressed="true">Sweet Spot</button>
              <button class="seg-btn" type="button" data-scope="all" id="scope-all-btn" aria-pressed="false">All</button>
            </div>
            <div class="seg-group" id="rank-mode-group" role="group" aria-label="Ranking method">
              <button class="seg-btn qm-score-btn active" type="button" data-rankmode="qmscore" id="rank-qmscore-btn" aria-pressed="true" data-tip="qm_score">QuantMark Score</button>
              <button class="seg-btn" type="button" data-rankmode="kl" id="rank-kl-btn" aria-pressed="false" data-tip="macro_kl">Pure KL</button>
            </div>
            <div class="seg-group" id="layout-group" role="group" aria-label="List layout">
              <button class="seg-btn active" type="button" data-layout="grouped" id="layout-grouped-btn" aria-pressed="true" data-tip="hw_tiers">By Hardware</button>
              <button class="seg-btn" type="button" data-layout="flat" id="layout-flat-btn" aria-pressed="false">All Quants</button>
            </div>
            <div class="seg-group" id="view-group" role="group" aria-label="View mode">
              <button class="seg-btn active" type="button" data-view="split" aria-pressed="true">Chart + Table</button>
              <button class="seg-btn" type="button" data-view="table" aria-pressed="false">Table</button>
              <button class="seg-btn" type="button" data-view="pareto" aria-pressed="false">Chart</button>
            </div>
            <button class="mobile-filters-btn" id="mobile-filters-btn" type="button" aria-expanded="false" aria-controls="mobile-filters-extra hw-preset-bar rig-row">
              <svg viewBox="0 0 24 24" aria-hidden="true"><line x1="4" y1="6" x2="20" y2="6"/><line x1="7" y1="12" x2="17" y2="12"/><line x1="10" y1="18" x2="14" y2="18"/></svg>
              <span>Filters</span>
              <span class="mf-badge" id="mobile-filters-badge" hidden>0</span>
              <span class="mf-caret" aria-hidden="true">&#9662;</span>
            </button>
            <button class="mf-reset" id="mobile-filters-reset" type="button" hidden>Reset</button>
          </div>
          <div class="toolbar-extra" id="mobile-filters-extra">
            <span class="adv-filters-label">Advanced Filters</span>
            <select class="filter-select" id="format-select" aria-label="Filter by format">
              <option value="ALL">All formats</option>
            </select>
            <div class="seg-group" id="tier-group" role="group" aria-label="Trust tier">
              <button class="seg-btn active" type="button" data-tier="ALL" aria-pressed="true">All</button>
              <button class="seg-btn" type="button" data-tier="verified" aria-pressed="false">Verified</button>
              <button class="seg-btn" type="button" data-tier="community" aria-pressed="false">Community</button>
            </div>
          </div>

          <div class="mobile-sort-row">
            <label class="mobile-sort-label" for="mobile-sort">Sort by</label>
            <select class="mobile-sort-select" id="mobile-sort" aria-label="Sort quants">
              <option value="qm">QuantMark Score</option>
              <option value="kl">Overall Fidelity / KL</option>
              <option value="size">Size (GiB)</option>
              <option value="model">Model Family</option>
              <option value="cvar">Tail Risk (CVaR-5%)</option>
              <option value="long">Long-Context 32K KL</option>
              <option value="proc">Layer-2 Procedural KL</option>
              <option value="bm">Benchmax DiD</option>
              <option value="name">Quant Name</option>
            </select>
            <button class="mobile-sort-dir" id="mobile-sort-dir" type="button" title="Toggle sort direction">ASC ▲</button>
          </div>
        </div>
        <div class="hw-row" id="hw-preset-bar">
          <span class="hw-label">Fits my machine:</span>
        </div>
        <div class="rig-row" id="rig-row">
          <div class="seg-group" id="size-group" role="group" aria-label="Size shown">
            <button class="seg-btn active" type="button" data-size="vram" aria-pressed="true" title="GPU VRAM the quant keeps on the GPU">GPU VRAM</button>
            <button class="seg-btn" type="button" data-size="total" aria-pressed="false" title="GPU VRAM plus System RAM offload (PLE / Engram tables)">Total (VRAM + RAM)</button>
          </div>
          <div class="seg-group" id="quality-group" role="group" aria-label="Quality metric view">
            <button class="seg-btn active" type="button" data-qmode="macro" aria-pressed="true" data-tip="macro_kl">Macro KL (10)</button>
            <button class="seg-btn" type="button" data-qmode="nkl" aria-pressed="false" data-tip="nkl_control">NKL</button>
            <button class="seg-btn" type="button" data-qmode="excl_rm" aria-pressed="false" data-tip="excl_realmark">Excl. RealMark (9)</button>
          </div>
          <label class="custom-gb" title="Custom rig memory in GiB (in By Hardware mode, 12% KV headroom is reserved automatically; in By Model mode, exact weight limit)"><span id="rig-vram-label">VRAM GiB</span>
            <input id="rig-vram-input" type="number" min="1" step="1" placeholder="24" aria-label="Custom rig VRAM GiB">
          </label>
          <label class="custom-gb" title="System RAM available for offloaded tables (PLE / Engram) in GiB. Leave empty to keep offloaded quants visible with their RAM need shown.">+ System RAM GiB
            <input id="rig-ram-input" type="number" min="0" step="1" placeholder="64" aria-label="Custom rig System RAM GiB">
          </label>
          <label class="rig-unified" title="Unified memory (e.g. DGX Spark): one shared pool holds the GPU weights and any offloaded tables, so the total footprint must fit"><input type="checkbox" id="rig-unified"><span>Unified memory</span></label>
          <span class="rig-summary" id="rig-summary" aria-live="polite"></span>
        </div>
      </div>

      <!-- 3. Pareto Frontier (shown by default; Chart / Table / Chart + Table views) -->
      <section class="pareto-card open" id="pareto-panel" aria-labelledby="pareto-title">
        <div class="pareto-head">
          <div class="pareto-head-l">
            <h3 class="pareto-title" id="pareto-title">Pareto Frontier · Size vs Quality</h3>
          </div>
          <div class="pareto-controls">
            <div class="pareto-pin-bar" id="pareto-pin-bar" hidden>
              <span id="pareto-pin-count" data-tip="chart_pin">Pinned (0)</span>
              <button class="pareto-pin-clear" id="pareto-pin-clear" type="button" aria-label="Clear pinned quants from chart">Clear</button>
            </div>
            <label class="approx-toggle" id="approx-toggle" data-tip="approx_dots" hidden>
              <input type="checkbox" id="approx-check"><span id="approx-label">Community top-20 approx</span>
            </label>
            <div class="seg-group" role="group" aria-label="X axis metric">
              <button class="seg-btn active" type="button" data-xmetric="vram" aria-pressed="true" data-tip="vram_bpw">GPU VRAM</button>
              <button class="seg-btn" type="button" data-xmetric="total" aria-pressed="false" data-tip="total_gib">Total GiB</button>
              <button class="seg-btn" type="button" data-xmetric="bpw" aria-pressed="false" data-tip="gpu_bpw">GPU BPW</button>
              <button class="seg-btn" type="button" data-xmetric="total_bpw" aria-pressed="false" data-tip="total_bpw">Total BPW</button>
            </div>
            <div class="seg-group" role="group" aria-label="Y axis metric">
              <button class="seg-btn active" type="button" data-ymetric="fidelity" aria-pressed="true" data-tip="fidelity">Fidelity %</button>
              <button class="seg-btn" type="button" data-ymetric="kl" aria-pressed="false" data-tip="macro_kl">Macro KL</button>
            </div>
          </div>
        </div>
        <div class="pareto-wrap" id="pareto-wrap">
          <svg id="pareto-svg" viewBox="0 0 960 360" preserveAspectRatio="xMidYMid meet" role="group" aria-label="Scatter chart of quant size versus quality with the Pareto frontier highlighted"></svg>
          <div class="pareto-zoom-dock" id="pareto-zoom-dock" role="group" aria-label="Pareto chart zoom controls">
            <button class="pareto-zoom-reset" id="pareto-zoom-reset" type="button" aria-label="Reset Pareto chart zoom" title="Reset zoom to 1x" hidden>1.0x Reset</button>
            <button class="pareto-zoom-btn" id="pareto-zoom-out" type="button" aria-label="Zoom out Pareto chart" title="Zoom out (Cmd + scroll down)" disabled>-</button>
            <button class="pareto-zoom-btn" id="pareto-zoom-in" type="button" aria-label="Zoom in Pareto chart" title="Zoom in (Cmd + scroll up)">+</button>
          </div>
        </div>
        <div class="pareto-legend" id="pareto-legend"></div>
      </section>

      <!-- 4. Desktop Table + Mobile Score Cards (Grouped Hardware Tiers by default in By Model mode) -->
      <section class="table-shell" id="table-shell" aria-label="Quantization leaderboard">
        <div class="hw-grouped-shell" id="hw-grouped-shell" hidden></div>
        <div class="table-scroll" id="flat-table-scroll">
          <table id="lb-table">
            <caption class="sr-only">Quants for the selected base model. Activate a row to open its 10-domain breakdown, reliability diagnostics, side-by-side compare, and PNG card.</caption>
            <thead>
              <tr>
                <th class="tier-rail-th" scope="col" data-tip="tier">Tier</th>
                <th class="pin-col-th center" scope="col"><span class="th-static" data-tip="chart_pin">Pin</span></th>
                <th class="sortable sticky-col" data-sort="name" aria-sort="none"><button class="th-btn" type="button">Quant / Provider<span class="arrow"></span></button></th>
                <th class="sortable right" data-sort="size" aria-sort="none"><button class="th-btn" type="button" data-tip="vram_bpw"><span id="size-th-label">VRAM / Host RAM</span><span class="arrow"></span></button></th>
                <th class="right" id="ctx-col-th" hidden><span class="th-static" data-tip="max_ctx">Est. Max Ctx<span class="th-sub">BF16 KV (128K min)</span></span></th>
                <th class="sortable right" data-sort="qm" id="qm-col-th" aria-sort="none"><button class="th-btn" type="button" data-tip="qm_score">QM Score<span class="th-sub">0-100 fit</span><span class="arrow"></span></button></th>
                <th class="sortable right sort-active" data-sort="kl" aria-sort="ascending"><button class="th-btn" type="button" data-tip="fidelity"><span id="kl-th-label">Fidelity / KL</span><span class="arrow"></span></button></th>
                <th><span class="th-static" data-tip="domains_10">10 Domains<span class="th-sub">6 core | 4 held-out</span></span></th>
                <th class="sortable right" data-sort="cvar" aria-sort="none"><button class="th-btn" type="button" data-tip="cvar5">Tail Risk<span class="th-sub">CVaR-5% KL</span><span class="arrow"></span></button></th>
                <th class="sortable right" data-sort="long" aria-sort="none"><button class="th-btn" type="button" data-tip="long_32k">Long Context<span class="th-sub">32K KL · position decay</span><span class="arrow"></span></button></th>
                <th class="sortable right" data-sort="proc" aria-sort="none"><button class="th-btn" type="button" data-tip="l2_proc">L2 Procedural<span class="th-sub">fidelity · KL</span><span class="arrow"></span></button></th>
                <th class="sortable center" data-sort="bm" aria-sort="none"><button class="th-btn" type="button" data-tip="benchmax">Benchmax<span class="th-sub">DiD / priv:pub</span><span class="arrow"></span></button></th>
                <th class="center"><span class="th-static">Actions</span></th>
              </tr>
            </thead>
            <tbody id="table-body"></tbody>
          </table>
        </div>
        <div class="mobile-cards" id="mobile-cards" aria-label="Leaderboard mobile view"></div>
        <div class="table-foot" id="table-foot" aria-live="polite"></div>
      </section>

      <!-- 5. Paired Compare Receipts (bootstrap 95% CI + Benchmax DiD) -->
      <section class="receipts" id="receipts" aria-labelledby="receipts-title" hidden>
        <div class="sec-head">
          <div>
            <h3 id="receipts-title">Paired Compare Receipts</h3>
            <p>Row-paired head-to-heads: bootstrap 95% CI on the macro-KL delta, per-domain significance, and a Benchmax difference-in-differences check that public and private-vault deltas agree.</p>
          </div>
        </div>
        <div class="receipt-grid" id="receipt-grid"></div>
      </section>
    </section>

    <!-- 6. Deep-feature explainers, Methodology & Submit (matches BusinessMark) -->
    <section class="info-section" id="methodology" aria-labelledby="methodology-title">
      <div class="sec-head">
        <div>
          <h2 id="methodology-title">What every quant is scored on</h2>
          <p>Seven independent lenses, all computed token-for-token against the same native-precision teacher. Each one is a column, chart, or drawer tab on this page.</p>
        </div>
      </div>
      <div class="feat-grid">
        <article class="feat" id="m-domains">
          <div class="feat-k">01 · 10 DOMAINS</div>
          <h3>10-domain fidelity</h3>
          <p>Macro KL is the unweighted mean of exact full-vocabulary KL over 6 core domains (agentic, code, multilingual, prose, RealMark sessions, reasoning) and 4 held-out canary domains (legal, literary, scientific, syslogs). Fidelity % = 100 &times; exp(-KL).</p>
          <div class="feat-foot"><span class="feat-stat" data-stat="domains"></span><button class="link-btn" type="button" data-sort-goto="kl">Rank by fidelity</button></div>
        </article>
        <article class="feat" id="m-frontier">
          <div class="feat-k">02 · PARETO</div>
          <h3>Size vs quality frontier</h3>
          <p>A quant is on the frontier when no other quant of the same model is both smaller (effective BPW) and closer to the teacher. The BPW-equivalent gap shows how many bits a frontier quant saves at the same KL.</p>
          <div class="feat-foot"><span class="feat-stat" data-stat="frontier"></span><button class="link-btn" type="button" data-goto="frontier">Open the chart</button></div>
        </article>
        <article class="feat" id="m-tail">
          <div class="feat-k">03 · TAIL RISK</div>
          <h3>CVaR-5% tail KL</h3>
          <p>The mean KL of the worst 5% of scored tokens: the failure tail that averages hide. Cliff@1 is the share of tokens above 1 nat, and Clean Run is the expected number of tokens between those cliffs.</p>
          <div class="feat-foot"><span class="feat-stat" data-stat="tail"></span><button class="link-btn" type="button" data-sort-goto="cvar">Rank by tail risk</button></div>
        </article>
        <article class="feat" id="m-long">
          <div class="feat-k">04 · LONG CONTEXT</div>
          <h3>32K long-context &amp; position decay</h3>
          <p>A dedicated 32K long-context slice plus per-position buckets (0-512, 512-2K, 2K-8K, 8K+) show whether fidelity holds or drifts deep into the context window.</p>
          <div class="feat-foot"><span class="feat-stat" data-stat="long"></span><button class="link-btn" type="button" data-sort-goto="long">Rank by 32K KL</button></div>
        </article>
        <article class="feat" id="m-benchmax">
          <div class="feat-k">05 · BENCHMAX</div>
          <h3>Overfitting verification</h3>
          <p>Every quant is scored on public prompts and on an offline private vault. Benchmax runs family-normalized paired Difference-in-Differences (IVW log-ratio DiD with Holm correction) against each model family's clean PTQ / non-QAT reference anchor (selected by safety, then neutrality tier Q8_0/FP8 &gt; neutral standard &gt; vendor, then lowest Macro KL) so intrinsic prompt difficulty cancels out and only genuine calibration overfitting triggers WATCH or ALARM.</p>
          <div class="feat-foot"><span class="feat-stat" data-stat="benchmax"></span><button class="link-btn" type="button" data-sort-goto="bm">Rank by Benchmax DiD</button></div>
        </article>
        <article class="feat" id="m-proc">
          <div class="feat-k">06 · LAYER-2</div>
          <h3>Procedural verification</h3>
          <p>Layer-2 suites are generated deterministically from a seed with zero network access (agentic tools, code diffs, JSON/SQL, math &amp; logic, long-context needles), so they cannot be memorized or calibrated against.</p>
          <div class="feat-foot"><span class="feat-stat" data-stat="proc"></span><button class="link-btn" type="button" data-sort-goto="proc">Rank by L2 KL</button></div>
        </article>
        <article class="feat" id="m-compare">
          <div class="feat-k">07 · PAIRED COMPARE</div>
          <h3>Side-by-side with receipts</h3>
          <p>Head-to-heads pair the same rows for both quants and bootstrap a 95% CI on the macro-KL delta, with per-domain significance and a Benchmax difference-in-differences check. Open any quant and choose Compare.</p>
          <div class="feat-foot"><span class="feat-stat" data-stat="compare"></span><button class="link-btn" type="button" data-goto="receipts">See receipts</button></div>
        </article>
      </div>

      <div class="info-grid" id="submit">
        <div class="panel">
          <h2>Scoring &amp; Methodology</h2>
          <p>
            Every quantization is evaluated token-for-token in FP64 against the unmodified native-precision base-model
            teacher (BF16, or native FP8/FP4 checkpoint with BF16 compute where released as FP8/FP4) across a frozen multi-domain corpus. No LLM judge, no WikiText-only blind spots.
          </p>
          <ul>
            <li><strong>Macro KL &amp; Fidelity %:</strong> Unweighted mean exact full-vocabulary KL divergence across the 10 standard-length domains (<code>full_standard</code>, ~418K scored tokens: 6 core + 4 held-out canary). Fidelity % = <code>100 * exp(-KL)</code>. Long-context 32K (<code>long_32k</code>, ~737K tokens) is scored separately. Exact 10-domain runs are ranked separately from partial or Top-K API lower-bound runs.</li>
            <li><strong>Evaluation Slices &amp; Weight Isolation:</strong> Per-tokenizer packed <code>full_release</code> (~1.15M total scored tokens = ~418K <code>full_standard</code> + ~737K <code>long_32k</code>) and <code>fast_core</code> (~145K-148K total / ~72K public-only tokens, an exact 10-domain prefix of <code>full_standard</code>), plus deterministic Layer-2 procedural verification. Verified runs use <code>dequant_ref_only</code> to isolate weight quantization from runtime kernels and KV cache.</li>
            <li><strong>Fits My Machine:</strong> Filter by measured on-disk weight footprint (GiB) with KV-cache headroom for 16 GiB to 512 GiB GPUs and unified memory nodes. Decoder-only scopes (e.g., models with external Engram tables) are explicitly badged with both scopes.</li>
            <li><strong>Benchmax Verification:</strong> Family-normalized IVW log-ratio Difference-in-Differences (DiD) with Holm correction against each family's clean PTQ / non-QAT reference anchor catches public vs. offline private canary overfitting (paired bootstrap 95% CIs are used for row-paired head-to-head comparisons).</li>
            <li><strong>Clean-Base Policy &amp; Disclosures:</strong> Main tables evaluate unmodified base-model quantizations pinned to exact HuggingFace commit SHAs. Activation-quantized formats (<code>W4A4 (FP4 acts)</code>) and retrained QAT checkpoints (<code>QAT (retrained)</code>) are explicitly badged.</li>
          </ul>
        </div>

        <div class="panel">
          <h2>How to submit to <code>kindlingai/quantmark</code></h2>
          <p>
            Download a precomputed public teacher pack from <a href="https://huggingface.co/datasets/kindlingai/quantmark-teacher-packs" target="_blank" rel="noopener">kindlingai/quantmark-teacher-packs</a>
            (no 400B teacher download required), score your locally served quantization via OpenAI-API top-K lower bound (<code>topk_api_k20</code>),
            or seal an existing exact local <code>scores/summary.json</code> receipt with <code>--from-summary</code> (receipt sealing only, does not run inference), and open a PR.
          </p>
          <div class="code-box"><button class="copy-btn" type="button" data-copy="git clone https://github.com/kindlingai/quantmark.git
cd quantmark && pip install -e .
hf download kindlingai/quantmark-teacher-packs --repo-type dataset --local-dir ./public_teacher_packs
quantmark eval --model Qwen/Qwen4-35B-A3B --quant unsloth/Qwen4-35B-A3B-GGUF --quant-format gguf --format openai-api --api-base http://127.0.0.1:8080/v1 --api-model Qwen4-35B-A3B-UD-Q4_K_XL --file UD-Q4_K_XL --commit-sha 3260a77d6f04ad2a5b227b1915b6a1d148140fad --disk-size-gib 33.75 --gpu-vram-gib 22.97 --ram-offload-gib 10.77 --effective-bpw 5.63 --teacher-pack ./public_teacher_packs/qwen4 --out submissions/qwen4/unsloth/ud-q4-k-xl.json
quantmark validate --check-hf submissions/qwen4/unsloth/ud-q4-k-xl.json">Copy</button><span class="cm"># 1. Install QuantMark CLI &amp; download public teacher packs</span>
git clone https://github.com/kindlingai/quantmark.git
cd quantmark &amp;&amp; pip install -e .
hf download kindlingai/quantmark-teacher-packs --repo-type dataset --local-dir ./public_teacher_packs

<span class="cm"># 2. Score an OpenAI-compatible server against the public teacher pack</span>
<span class="cm">#    (supports token-ID and decoded-string logprobs via --tokenizer;</span>
<span class="cm">#     --from-summary seals an existing local summary.json without running inference)</span>
quantmark eval --model <span class="kw">Qwen/Qwen4-35B-A3B</span> \
  --quant <span class="kw">unsloth/Qwen4-35B-A3B-GGUF</span> --quant-format gguf --format openai-api \
  --api-base http://127.0.0.1:8080/v1 --api-model Qwen4-35B-A3B-UD-Q4_K_XL \
  --file UD-Q4_K_XL --commit-sha 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --disk-size-gib 33.75 --gpu-vram-gib 22.97 --ram-offload-gib 10.77 --effective-bpw 5.63 \
  --teacher-pack ./public_teacher_packs/qwen4 \
  --out submissions/qwen4/unsloth/ud-q4-k-xl.json

<span class="cm"># 3. Validate provenance &amp; open a PR to kindlingai/quantmark</span>
quantmark validate --check-hf submissions/qwen4/unsloth/ud-q4-k-xl.json</div>
          <p style="margin-bottom:0">
            Automated CI verifies schema, HuggingFace repo/commit provenance, and corpus SHA256 for the
            <strong>Community</strong> badge; independent reproduction promotes entries to <strong>Verified</strong>.
          </p>
        </div>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <div class="wrap footer-row">
      <span>__FOOTER_CREDIT__</span>
      <div class="footer-links">
        <a href="./about.html">About</a>
        <a href="https://github.com/kindlingai/quantmark" target="_blank" rel="noopener">kindlingai/quantmark</a>
        <a href="https://github.com/kindlingai/businessmark" target="_blank" rel="noopener">kindlingai/businessmark</a>
        <a href="https://github.com/kindlingai/realmark" target="_blank" rel="noopener">kindlingai/realmark</a>
        <a href="https://huggingface.co/kindlingai" target="_blank" rel="noopener">Hugging Face</a>
        <button class="footer-fb" type="button" id="footer-feedback-btn">Send Feedback</button>
        <a href="./data/leaderboard.json" target="_blank" rel="noopener">Raw JSON</a>
      </div>
    </div>
  </footer>

  <!-- Backdrop -->
  <div class="backdrop" id="backdrop"></div>

  <!-- Slide-Over Detail Drawer -->
  <aside class="drawer" id="detail-drawer" role="dialog" aria-modal="true" aria-labelledby="d-title" aria-hidden="true" inert>
    <div class="drawer-head">
      <div style="min-width:0">
        <h2 class="drawer-title" id="d-title"></h2>
        <div class="drawer-sub" id="d-sub"></div>
      </div>
      <div class="drawer-head-actions">
        <a class="drawer-hf-link" id="d-hf-link" href="https://huggingface.co" target="_blank" rel="noopener noreferrer" title="Open quant repo on Hugging Face" hidden>HF <span class="hf-lbl">Repo</span> &#8599;</a>
        <a class="x-share" id="d-share-x" href="https://x.com/intent/tweet" target="_blank" rel="noopener noreferrer" title="Share scorecard on X" aria-label="Share scorecard on X"></a>
        <button class="close-btn" type="button" id="drawer-close" aria-label="Close details">&times;</button>
      </div>
    </div>
    <div class="drawer-kpis" id="d-kpis"></div>
    <div class="drawer-tabs" role="tablist" aria-label="Quant detail views">
      <button class="dtab active" type="button" role="tab" id="dtab-domains" aria-controls="d-body" aria-selected="true" data-dtab="domains">All 10 Domains</button>
      <button class="dtab" type="button" role="tab" id="dtab-recipes" aria-controls="d-body" aria-selected="false" tabindex="-1" data-dtab="recipes">Get &amp; Run</button>
      <button class="dtab" type="button" role="tab" id="dtab-reliability" aria-controls="d-body" aria-selected="false" tabindex="-1" data-dtab="reliability">Reliability</button>
      <button class="dtab" type="button" role="tab" id="dtab-compare" aria-controls="d-body" aria-selected="false" tabindex="-1" data-dtab="compare">Compare Side-by-Side</button>
      <button class="dtab" type="button" role="tab" id="dtab-card" aria-controls="d-body" aria-selected="false" tabindex="-1" data-dtab="card">PNG Card</button>
      <button class="dtab" type="button" role="tab" id="dtab-appendix" aria-controls="d-body" aria-selected="false" tabindex="-1" data-dtab="appendix">Technical Appendix</button>
    </div>
    <div class="drawer-body" id="d-body" role="tabpanel" aria-labelledby="dtab-domains" tabindex="0"></div>
  </aside>

  <!-- Pareto dot tooltip (filled and positioned by showPTip) -->
  <div class="p-tip" id="p-tip" role="tooltip" hidden></div>

  <!-- Glossary educational hover tooltip (filled and positioned by initGlossaryTips) -->
  <div class="g-tip" id="g-tip" role="tooltip" hidden></div>

  <!-- Community Submit Modal -->
  <div class="modal" id="submit-modal" role="dialog" aria-modal="true" aria-labelledby="submit-modal-title" aria-hidden="true" inert>
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
      <h2 id="submit-modal-title" style="margin:0;font-size:18px;color:var(--white-hot);">Run QuantMark Locally &amp; Submit a PR</h2>
      <button class="close-btn" type="button" id="submit-modal-close" aria-label="Close">&times;</button>
    </div>
    <p style="margin:8px 0 0;color:var(--muted);font-size:13.5px;">
      Score any quant locally against the precomputed public teacher pack (no 400B teacher download required) and submit a pull request to <code>kindlingai/quantmark</code>. Submissions pass automated CI for the <strong>Community</strong> badge and are promoted to <strong>Verified</strong> once independently reproduced against our held-out private canary split.
    </p>
    <div class="step-list">
      <div class="step-card">
        <div class="step-title">1. Install QuantMark CLI &amp; download public teacher packs</div>
        <div class="code-box">git clone https://github.com/kindlingai/quantmark.git &amp;&amp; cd quantmark &amp;&amp; pip install -e . &amp;&amp; hf download kindlingai/quantmark-teacher-packs --repo-type dataset --local-dir ./public_teacher_packs<button class="copy-btn" type="button" data-copy="git clone https://github.com/kindlingai/quantmark.git && cd quantmark && pip install -e . && hf download kindlingai/quantmark-teacher-packs --repo-type dataset --local-dir ./public_teacher_packs">Copy</button></div>
      </div>
      <div class="step-card">
        <div class="step-title">2. Score a served quant via OpenAI-API top-K lower bound (or seal a precomputed summary with --from-summary)</div>
        <div class="code-box">quantmark eval --model Qwen/Qwen4-35B-A3B --quant unsloth/Qwen4-35B-A3B-GGUF --quant-format gguf --format openai-api --api-base http://127.0.0.1:8080/v1 --api-model Qwen4-35B-A3B-UD-Q4_K_XL --file UD-Q4_K_XL --commit-sha 3260a77d6f04ad2a5b227b1915b6a1d148140fad --disk-size-gib 33.75 --gpu-vram-gib 22.97 --ram-offload-gib 10.77 --effective-bpw 5.63 --teacher-pack ./public_teacher_packs/qwen4 --out submissions/qwen4/unsloth/ud-q4-k-xl.json<button class="copy-btn" type="button" data-copy="quantmark eval --model Qwen/Qwen4-35B-A3B --quant unsloth/Qwen4-35B-A3B-GGUF --quant-format gguf --format openai-api --api-base http://127.0.0.1:8080/v1 --api-model Qwen4-35B-A3B-UD-Q4_K_XL --file UD-Q4_K_XL --commit-sha 3260a77d6f04ad2a5b227b1915b6a1d148140fad --disk-size-gib 33.75 --gpu-vram-gib 22.97 --ram-offload-gib 10.77 --effective-bpw 5.63 --teacher-pack ./public_teacher_packs/qwen4 --out submissions/qwen4/unsloth/ud-q4-k-xl.json">Copy</button></div>
      </div>
      <div class="step-card">
        <div class="step-title">3. Validate &amp; open a Pull Request</div>
        <div class="code-box">quantmark validate --check-hf submissions/qwen4/unsloth/ud-q4-k-xl.json<button class="copy-btn" type="button" data-copy="quantmark validate --check-hf submissions/qwen4/unsloth/ud-q4-k-xl.json">Copy</button></div>
        <div style="margin-top:6px;font-size:12px;color:var(--muted);">
          CI verifies the schema, HuggingFace repo/commit provenance, corpus SHA256, and metric bounds automatically. See <a href="https://huggingface.co/datasets/kindlingai/quantmark-teacher-packs" target="_blank" rel="noopener">public teacher packs</a> and <code>CONTRIBUTING.md</code> for format notes (GGUF, EXL3, NVFP4, INT4, FP8, AWQ, EXLR8).
        </div>
      </div>
    </div>
  </div>

  <!-- Feedback Modal -->
  <div class="modal" id="feedback-modal" role="dialog" aria-modal="true" aria-labelledby="fb-title" aria-hidden="true" inert>
    <div class="fb-head">
      <h2 id="fb-title">Send Feedback on QuantMark</h2>
      <button class="close-btn" type="button" id="fb-close" aria-label="Close feedback">&times;</button>
    </div>
    <p class="fb-sub">Spot a bug, want a model or quant scored, or have thoughts on metrics or the UI? Your note opens as a pre-filled GitHub issue on <code>kindlingai/quantmark</code>.</p>
    <div class="fb-topics" id="fb-topics" role="group" aria-label="Feedback category">
      <button class="fb-topic active" type="button" data-topic="Metric / Methodology" aria-pressed="true">Metric / Methodology</button>
      <button class="fb-topic" type="button" data-topic="UX / Chart" aria-pressed="false">UX / Chart</button>
      <button class="fb-topic" type="button" data-topic="Model / Quant Request" aria-pressed="false">Model / Quant Request</button>
      <button class="fb-topic" type="button" data-topic="Bug Report" aria-pressed="false">Bug Report</button>
      <button class="fb-topic" type="button" data-topic="General" aria-pressed="false">General</button>
    </div>
    <div class="fb-field">
      <label for="fb-summary">Short summary</label>
      <input class="fb-input" id="fb-summary" type="text" placeholder="e.g. Score a new quant repo or tweak the Pareto chart filter" maxlength="120">
    </div>
    <div class="fb-field">
      <label for="fb-notes">Details</label>
      <textarea class="fb-textarea" id="fb-notes" placeholder="Share what worked, what felt confusing, or what you would like to see next..."></textarea>
    </div>
    <div class="fb-hp" aria-hidden="true">
      <label for="fb-website">Leave this blank</label>
      <input id="fb-website" name="website" type="text" tabindex="-1" autocomplete="off" value="">
    </div>
    <div class="fb-ctx" id="fb-ctx"></div>
    <div class="fb-msg" id="fb-msg" role="status" aria-live="polite"></div>
    <div class="fb-actions">
      <a href="https://github.com/kindlingai/quantmark/issues" target="_blank" rel="noopener noreferrer" style="font-size:12.5px;color:var(--muted);">Browse open issues</a>
      <div class="fb-actions-r">
        <button class="btn" type="button" id="fb-copy">Copy text</button>
        <a class="btn btn-primary" id="fb-submit" href="https://github.com/kindlingai/quantmark/issues/new?labels=feedback" target="_blank" rel="noopener noreferrer">Open GitHub Issue</a>
      </div>
    </div>
  </div>

  <script>
    const GIB_BYTES = 1073741824;
    const MIN_CTX_TOKENS = 131072;   /* 128K context MINIMUM hard bar */
    const CTX_ZERO_ANCHOR = 8192;    /* QuantMark 8192_plus position bucket anchor */
    const CTX_FULL_ANCHOR = 262144;  /* 256K full-credit ceiling (2x min bar; native max of Qwen3.8/Gemma-4) */
    const FID_FLOOR_PCT = 80.0;      /* Site sweet_spot.min_fidelity_pct = 80.0 */
    const TIER_FALLBACK_MIN_FID_PCT = 75.0; /* Empty-tier fallback floor: show best >=75% fit when a tier has 0 >=80% qualifiers */
    const GROUPED_TIER_TOP_N = 5;
    const MAKER_MIN_SIZE_DIFF_PCT = 0.20;

    /* Real usable GPU/Spark capacities & matched chart/list color palette:
       Discrete N GiB: reserve = 0.02*N (driver) + 1.0 (engine) + 0.75 (margin), budget = N - reserve.
       DGX Spark 128 GB unified: 123.79 usable - 7.25 OS - 3.09 engine - 3.0 margin = 110.45 GiB per Spark. */
    const HW_PRESETS = [
      { id: "any",    slug: "any",      kind: null,      totalGib: null, reserveGib: null,  budgetGib: null,   maxGib: null,   kvGib: null,  ramClassGb: null, color: "#A39A8C", label: "Any Size",             shortLabel: "Any",          tip: "Show all hardware tiers" },
      { id: "1x8",    slug: "8gb",      kind: "gpu",     totalGib: 8,    reserveGib: 1.91,  budgetGib: 6.09,   maxGib: 6.09,   kvGib: 1.91,  ramClassGb: 16,   color: "#94A3B8", label: "8 GB GPU",             shortLabel: "8 GB",         tip: "8 GB GPU (6.09 GiB real usable after 1.91 GiB driver/engine reserve; paired 16 GB RAM)" },
      { id: "1x12",   slug: "12gb",     kind: "gpu",     totalGib: 12,   reserveGib: 1.99,  budgetGib: 10.01,  maxGib: 10.01,  kvGib: 1.99,  ramClassGb: 32,   color: "#F472B6", label: "12 GB GPU",            shortLabel: "12 GB",        tip: "12 GB GPU (10.01 GiB real usable after 1.99 GiB reserve; paired 32 GB RAM)" },
      { id: "1x16",   slug: "16gb",     kind: "gpu",     totalGib: 16,   reserveGib: 2.07,  budgetGib: 13.93,  maxGib: 13.93,  kvGib: 2.07,  ramClassGb: 32,   color: "#FB923C", label: "16 GB GPU",            shortLabel: "16 GB",        tip: "RTX 4080 / 5080 (13.93 GiB real usable after 2.07 GiB reserve; paired 32 GB RAM)" },
      { id: "1x24",   slug: "24gb",     kind: "gpu",     totalGib: 24,   reserveGib: 2.23,  budgetGib: 21.77,  maxGib: 21.77,  kvGib: 2.23,  ramClassGb: 64,   color: "#FACC15", label: "24 GB GPU",            shortLabel: "24 GB",        tip: "RTX 3090 / 4090 (21.77 GiB real usable after 2.23 GiB reserve; paired 64 GB RAM)" },
      { id: "1x32",   slug: "32gb",     kind: "gpu",     totalGib: 32,   reserveGib: 2.39,  budgetGib: 29.61,  maxGib: 29.61,  kvGib: 2.39,  ramClassGb: 64,   color: "#4ADE80", label: "32 GB GPU",            shortLabel: "32 GB",        tip: "RTX 5090 (29.61 GiB real usable after 2.39 GiB reserve; paired 64 GB RAM)" },
      { id: "1x48",   slug: "48gb",     kind: "gpu",     totalGib: 48,   reserveGib: 2.71,  budgetGib: 45.29,  maxGib: 45.29,  kvGib: 2.71,  ramClassGb: 128,  color: "#2DD4BF", label: "48 GB GPU",            shortLabel: "48 GB",        tip: "RTX A6000 / 6000 Ada / 2x24 GB (45.29 GiB real usable after 2.71 GiB reserve; paired 128 GB RAM)" },
      { id: "1x64g",  slug: "64gb-gpu", kind: "gpu",     totalGib: 64,   reserveGib: 3.03,  budgetGib: 60.97,  maxGib: 60.97,  kvGib: 3.03,  ramClassGb: 128,  color: "#38BDF8", label: "64 GB GPU",            shortLabel: "64 GB GPU",    tip: "64 GB Discrete GPU / 2x32 GB (60.97 GiB real usable after 3.03 GiB reserve; paired 128 GB RAM)" },
      { id: "1x96",   slug: "96gb",     kind: "gpu",     totalGib: 96,   reserveGib: 3.67,  budgetGib: 92.33,  maxGib: 92.33,  kvGib: 3.67,  ramClassGb: 256,  color: "#818CF8", label: "96 GB PRO 6000",       shortLabel: "96 GB",        tip: "1x RTX PRO 6000 (92.33 GiB real usable after 3.67 GiB reserve; paired 256 GB RAM)" },
      { id: "2x96",   slug: "192gb",    kind: "gpu",     totalGib: 192,  reserveGib: 7.34,  budgetGib: 184.66, maxGib: 184.66, kvGib: 7.34,  ramClassGb: 512,  color: "#A78BFA", label: "192 GB 2x PRO 6000",   shortLabel: "192 GB",       tip: "2x RTX PRO 6000 (184.66 GiB real usable after 7.34 GiB reserve; paired 512 GB RAM)" },
      { id: "1x64",   slug: "64gb",     kind: "unified", totalGib: 64,   reserveGib: 11.25, budgetGib: 50.64,  maxGib: 50.64,  kvGib: 11.25, ramClassGb: null, color: "#67E8F9", label: "64 GB Unified",        shortLabel: "64 GB",        tip: "64 GB Unified Memory / Apple Silicon (50.64 GiB shared pool usable for weights + KV)" },
      { id: "1x128",  slug: "128gb",    kind: "unified", totalGib: 128,  reserveGib: 13.34, budgetGib: 110.45, maxGib: 110.45, kvGib: 13.34, ramClassGb: null, color: "#C084FC", label: "128 GB (1x Spark)",    shortLabel: "128 GB (1x)",  tip: "1x DGX Spark 128 GB unified (110.45 GiB usable of 123.79 GiB after 13.34 GiB OS + engine + margin)" },
      { id: "2x128",  slug: "256gb",    kind: "unified", totalGib: 256,  reserveGib: 26.68, budgetGib: 220.90, maxGib: 220.90, kvGib: 26.68, ramClassGb: null, color: "#E879F9", label: "256 GB (2x Spark)",    shortLabel: "256 GB (2x)",  tip: "2x DGX Sparks (220.90 GiB shared pool usable for total weights + KV)" },
      { id: "4x128",  slug: "512gb",    kind: "unified", totalGib: 512,  reserveGib: 53.36, budgetGib: 441.80, maxGib: 441.80, kvGib: 53.36, ramClassGb: null, color: "#F97316", label: "512 GB (4x Spark)",    shortLabel: "512 GB (4x)",  tip: "4x DGX Sparks (441.80 GiB shared pool usable for total weights + KV)" },
      { id: "6x128",  slug: "768gb",    kind: "unified", totalGib: 768,  reserveGib: 80.04, budgetGib: 662.70, maxGib: 662.70, kvGib: 80.04, ramClassGb: null, color: "#14B8A6", label: "768 GB (6x Spark)",    shortLabel: "768 GB (6x)",  tip: "6x DGX Sparks (662.70 GiB shared pool usable for total weights + KV)" },
      { id: "8x128",  slug: "1024gb",   kind: "unified", totalGib: 1024, reserveGib: 106.72,budgetGib: 883.60, maxGib: 883.60, kvGib: 106.72,ramClassGb: null, color: "#60A5FA", label: "1024 GB (8x Spark)",   shortLabel: "1024 GB (8x)", tip: "8x DGX Sparks (883.60 GiB shared pool usable for total weights + KV)" },
    ];

    const DOMAIN_ORDER = [
      "agentic", "code", "multilingual", "prose", "realmark_sessions", "reasoning",
      "canary_legal", "canary_literary", "canary_scientific", "canary_syslogs"
    ];
    const DOMAIN_LABELS = {
      agentic: "Agentic", code: "Code", multilingual: "Multilingual", prose: "Prose",
      realmark_sessions: "RealMark Sess.", reasoning: "Reasoning",
      canary_legal: "Legal", canary_literary: "Literary", canary_scientific: "Scientific", canary_syslogs: "Syslogs"
    };
    const CORE_COUNT = 6;
    const POS_BUCKETS = [["0_512", "0-512"], ["512_2048", "512-2K"], ["2048_8192", "2K-8K"], ["8192_plus", "8K+"]];
    const GLOSSARY = {
      fidelity: {
        t: "Fidelity %",
        b: "Computed as 100 * exp(-Macro KL). Turns raw KL divergence into an intuitive 0-100% similarity score showing how closely the quant matches the unmodified native-precision teacher.",
        h: "Higher is better. >=97% is Near-Lossless (Tier S); 95-97% is High Fidelity (Tier A)."
      },
      macro_kl: {
        t: "Macro KL Divergence (nats)",
        b: "Unweighted average of exact FP64 full-vocabulary Kullback-Leibler divergence across all 10 domains. Measures how much the quantized model's next-token probabilities drift from the teacher.",
        h: "Lower is better. 0.00000 = identical to the teacher; below 0.030 is near-lossless."
      },
      tier: {
        t: "Fidelity Tier Bands (S / A / B / C / D)",
        b: "Visual grouping by Fidelity % so you can spot quality drop-offs at a glance while scrolling: S (>=97% Near-Lossless), A (95-97% High), B (92-95% Balanced), C (88-92% Compact), D (<88% Extreme).",
        h: "Band rails group rows when sorted by Fidelity / KL; compact tier badges appear on other sorts."
      },
      tier_s: { t: "Tier S · Near-Lossless (>=97%)", b: "Macro KL <= 0.0305. Virtually indistinguishable from the native-precision teacher across code, reasoning, and long context.", h: "Best choice when VRAM allows and zero quality compromise matters." },
      tier_a: { t: "Tier A · High Fidelity (95-97%)", b: "Macro KL roughly 0.0305 to 0.0513. Strong day-to-day fidelity with substantial memory savings over BF16/FP8.", h: "Sweet spot for most local daily-driver setups." },
      tier_b: { t: "Tier B · Balanced (92-95%)", b: "Macro KL roughly 0.0513 to 0.0834. Aggressive compression that stays coherent on most prompts with modest tail drift.", h: "Great for fitting large models onto single GPUs or unified-memory boxes." },
      tier_c: { t: "Tier C · Compact (88-92%)", b: "Macro KL roughly 0.0834 to 0.1278. Ultra-low-bit compression with noticeable divergence on strict syntax, code, or hard reasoning.", h: "Inspect the Reliability tab (CVaR-5% and Hard Flips) before using for coding/agents." },
      tier_d: { t: "Tier D · Extreme (<88%)", b: "Macro KL > 0.1278. Heavy probability distortion from extreme bit-width reduction.", h: "Best reserved for experimentation or ultra-constrained hardware." },
      vram_bpw: {
        t: "GPU VRAM & GPU BPW (excl. host table)",
        b: "Weight footprint resident on GPU (GiB) alongside GPU BPW (8 * GPU weight bytes / decoder parameters, excluding host-RAM PLE or Engram tables). Switch to Total (VRAM + RAM) to view full footprint and Total BPW.",
        h: "Smaller fits tighter GPUs; leave ~10-15% VRAM headroom for KV cache and activations."
      },
      total_gib: {
        t: "Total Footprint (VRAM + System RAM)",
        b: "Combined memory needed across GPU VRAM plus any weights offloaded to host System RAM (such as Per-Layer Embeddings or Engram tables).",
        h: "Critical for unified-memory machines (like DGX Spark or Apple Silicon) where GPU and CPU share one pool."
      },
      gpu_bpw: {
        t: "GPU BPW (excl. host table)",
        b: "Average bits per weight across GPU-resident decoder weights (excluding CPU-offloaded PLE or Engram lookup tables). Identical to Total BPW on models without host-offload tables.",
        h: "Measures GPU VRAM compression efficiency; use Total BPW to compare full disk/unified-memory footprint."
      },
      total_bpw: {
        t: "Total BPW (incl. host table)",
        b: "Total weight bytes across GPU VRAM plus host-offloaded tables multiplied by 8, divided by total model parameters.",
        h: "Accounts for the full memory and disk cost of offloaded PLE/Engram tables on unified-memory or host-RAM-constrained systems."
      },
      eff_bpw: {
        t: "GPU BPW (excl. host table) / Effective BPW",
        b: "Average bits per weight across GPU-resident decoder weights (excluding host-RAM tables on offload architectures, or all weights on standard models). Accounts for quantization scales, block metadata, and higher-precision sensitive layers.",
        h: "Lower = smaller GPU footprint. Switch to Total (VRAM + RAM) or Total BPW to include offloaded host tables."
      },
      excl_realmark: {
        t: "Macro KL Excl. RealMark (9 Domains)",
        b: "Unweighted mean exact KL across the 9 non-RealMark domains (5 core + 4 held-out canary), excluding realmark_sessions for cross-check transparency.",
        h: "Verify that rankings hold both with all 10 domains and when excluding RealMark multi-turn sessions."
      },
      routed_bpw: {
        t: "Effective vs Routed BPW",
        b: "Effective BPW averages across every weight stored on disk. Routed BPW averages only across the active parameters touched per generated token in a Mixture-of-Experts (MoE) model.",
        h: "Effective BPW governs memory footprint; Routed BPW governs decode memory bandwidth and tok/s speed."
      },
      top1_match: {
        t: "Top-1 Token Match %",
        b: "Percentage of scored positions where the quant's single highest-probability next token is identical to the teacher's top token.",
        h: "Higher is better (90%+ is strong). KL still catches subtle probability shifts even when Top-1 matches."
      },
      domains_10: {
        t: "10 Domains (6 Core + 4 Held-Out Canary)",
        b: "Every quant is scored across 6 core workloads (Agentic, Code, Multilingual, Prose, RealMark, Reasoning) plus 4 held-out canary domains (Legal, Literary, Scientific, Syslogs).",
        h: "Exposes domain blind spots that single-dataset perplexity checks (like WikiText) miss."
      },
      core_domains: {
        t: "Core Domains (6)",
        b: "Primary real-world workloads: Agentic tool calling, Code, Multilingual text, Prose, RealMark multi-turn sessions, and Reasoning.",
        h: "Each domain gets equal weight in Macro KL so no single long genre dominates the score."
      },
      canary_domains: {
        t: "Held-Out Canary Domains (4)",
        b: "Four harder out-of-distribution domains (Legal, Literary, Scientific, Syslogs) chosen to catch calibration datasets tuned too narrowly on web/code text.",
        h: "Healthy quants stay close to their Core Macro KL here instead of collapsing on specialized jargon."
      },
      priv_vs_pub: {
        t: "Private vs Public KL Gap (Benchmax)",
        b: "Relative difference between KL on Kindling's offline private vault and KL on public prompts for this domain: (private - public) / public.",
        h: "Near 0% means honest generalization. Large positive spikes (flagged) warn of overfitting to public calibration data."
      },
      cvar5: {
        t: "CVaR-5% Tail KL",
        b: "Conditional Value-at-Risk at 5%: the mean KL of the single worst 5% of all scored tokens. Average KL can look fine while rare catastrophic tokens break JSON, code, or reasoning.",
        h: "Lower is better. Always compare CVaR-5% when two quants have similar overall Fidelity %."
      },
      cliff1: {
        t: "Cliff@1 Rate (>1.0 nat)",
        b: "Share of scored tokens whose KL divergence exceeds 1.0 nat - a sharp mismatch where the quant drops below ~37% of the teacher's probability mass on the true distribution.",
        h: "Lower is better. Fewer cliffs mean fewer sudden syntax typos, broken tool calls, or hallucinations."
      },
      cliff2: {
        t: "Cliff@2 Rate (>2.0 nats)",
        b: "Share of scored tokens exceeding 2.0 nats of KL divergence - severe probability collapse on that token.",
        h: "Lower is better. High-fidelity quants typically hold Cliff@2 near 0.0%-0.2%."
      },
      clean_run: {
        t: "Clean Run (1-nat)",
        b: "Expected number of consecutive tokens generated before hitting a >1.0 nat divergence cliff (computed as 1 / Cliff@1 rate).",
        h: "Higher is better. E.g. 500 tok means ~500 clean tokens on average between sharp divergence spikes."
      },
      flip_regret: {
        t: "FlipRegret",
        b: "Probability-weighted cost when the quant picks a different top-1 token than the teacher. Sums how much teacher probability mass was lost by choosing the wrong token.",
        h: "Lower is better. Near 0 means disagreements only happen when the teacher itself was split on near-ties."
      },
      hard_flips: {
        t: "Hard Flips (p > 0.5)",
        b: "Percentage of tokens where the teacher was confident (>50% probability on one specific token) yet the quant chose a different top-1 token.",
        h: "Lower is better. Hard flips directly cause wrong variable names, broken JSON keys, or math slips."
      },
      long_32k: {
        t: "32K Long-Context KL",
        b: "Mean exact KL on long documents extending up to 32K tokens. Quantization errors can compound in attention keys/values and RoPE phases deep into context.",
        h: "Lower is better. Compare against overall Macro KL to verify the quant stays sharp on long prompts."
      },
      pos_buckets: {
        t: "Context Position Buckets (0-512 to 8K+)",
        b: "Breaks mean KL down by token depth inside the prompt: 0-512, 512-2K, 2K-8K, and 8K+ tokens.",
        h: "Flat bars across buckets mean stable long-context behavior; rising bars on the right indicate context decay."
      },
      pos_decay: {
        t: "Position Decay (8K+ vs 0-512)",
        b: "Relative percentage change in mean KL between early context (tokens 0-512) and deep context (tokens 8K+).",
        h: "Near 0% (or negative) means fidelity holds deep into long prompts. Large positive % flags context drift."
      },
      beta_ctx: {
        t: "beta_ctx Context Drift",
        b: "Fitted slope of KL degradation across log token position, paired with a PASS / WATCH / UNGRADED check.",
        h: "Near 0% means no measurable accuracy drop as prompts grow longer."
      },
      l2_proc: {
        t: "Layer-2 Procedural Verification",
        b: "Fresh, seed-deterministic test suites generated offline with zero network access (agentic tools, code diffs, JSON/SQL, math & logic, long-context needles) so they cannot be memorized or calibrated on.",
        h: "Higher Fidelity % / lower KL is better, and should closely track the primary 10-domain score."
      },
      benchmax: {
        t: "Benchmax Overfitting Check (Family-Normalized DiD)",
        b: "Runs slice-stratified IVW log-ratio Difference-in-Differences (DiD) with Holm correction on paired public vs offline private-vault prompts against each model family's clean PTQ / non-QAT reference anchor (selected by safety, then neutrality tier Q8_0/FP8 > neutral standard > vendor, then lowest Macro KL; Welch t + Holm fallback excluding n<5 strata when no family peer exists).",
        h: "Cancels out intrinsic private-vs-public doc difficulty. OK (~0% DiD) = generalizes honestly; WATCH or ALARM = public prompts look artificially better than unseen private text."
      },
      benchmax_ratio: {
        t: "Raw Private / Public KL Ratio",
        b: "Unadjusted ratio of offline private-vault KL divided by public-prompt KL. Can deviate from 1.00x when private and public docs differ in intrinsic difficulty; status is gated by family-normalized Benchmax DiD.",
        h: "Shown for transparency alongside family-normalized DiD."
      },
      benchmax_gap: {
        t: "Raw Private vs Public KL Gap",
        b: "Unadjusted signed percentage gap: (private KL - public KL) / public KL before baseline anchor normalization.",
        h: "Use Family DiD for apples-to-apples overfitting detection across intrinsic doc difficulty."
      },
      pareto: {
        t: "Pareto Frontier (GPU VRAM vs Total)",
        b: "A quant is on the active Pareto frontier when no other quant of the same base model is both smaller on the selected footprint scope (GPU VRAM / GPU BPW vs Total GiB / Total BPW) AND closer to the teacher (lower Macro KL).",
        h: "Switch between GPU VRAM and Total (VRAM + RAM) to see how offloaded host tables shift frontier membership."
      },
      chart_pin: {
        t: "Pin Quants to Chart",
        b: "Check any rows in the table to highlight their points, labels, and comparison curve on the top Pareto chart while dimming unselected points.",
        h: "Great for comparing a custom shortlist side by side. Use Clear above the chart to reset."
      },
      chart_zoom: {
        t: "Zoom & Pan Pareto Chart",
        b: "Hold Cmd (or Ctrl) + mouse scroll over the chart to zoom into tight clusters at your cursor, or click the + and - buttons. Drag the chart to pan while zoomed in.",
        h: "Double-click the chart or click Reset to return to 1x. Normal page scrolling works as usual when Cmd/Ctrl is not held."
      },
      bpw_eq_gap: {
        t: "BPW-Equivalent Gap",
        b: "How many bits per weight this quant saves (+) or spends (-) compared to the Pareto frontier interpolated at the exact same KL.",
        h: "Positive = saves bits vs the rest of the frontier at equal quality; negative = costs extra bits for the same quality."
      },
      paired_receipt: {
        t: "Paired Bootstrap Receipt",
        b: "Row-paired statistical head-to-head: matches the exact same prompts for both quants and bootstraps thousands of resamples to compute a 95% confidence interval on the KL delta.",
        h: "Eliminates prompt-mix noise so small fidelity wins can be verified with statistical rigor."
      },
      macro_kl_delta: {
        t: "Macro KL Delta",
        b: "Relative percentage difference in Macro KL: (Left Quant - Right Quant) / Right Quant.",
        h: "Negative % (green) means the left quant has lower KL and is closer to the teacher."
      },
      paired_ci: {
        t: "Paired Bootstrap 95% CI",
        b: "95% confidence interval on the per-domain or overall relative KL delta across paired rows.",
        h: "If both bounds are negative, the win is statistically significant (better); if the interval crosses 0%, it is not significant (n.s.)."
      },
      benchmax_did: {
        t: "Benchmax Difference-in-Differences (DiD)",
        b: "Checks whether one quant's KL advantage over another holds equally on unseen private prompts and public prompts (reported in percentage points).",
        h: "OK confirms the measured win is genuine and not an artifact of public calibration data."
      },
      row_win_rate: {
        t: "Row Win Rate",
        b: "Share of individual prompt rows where the candidate quant scored strictly lower KL than the baseline quant.",
        h: ">50% means the candidate wins consistently across prompts rather than on a few outliers."
      },
      domains_sig_won: {
        t: "Domains Significantly Won",
        b: "Number of domains (out of 10) where the paired bootstrap 95% confidence interval lies strictly below 0% (statistically significant lower KL).",
        h: "Broad wins across 8-10 domains show an across-the-board improvement."
      },
      fast_weighted: {
        t: "Fast Core Slice (Weighted Token Mean)",
        b: "Token-weighted mean KL across the ~145K-token fast_core prefix (an exact 10-domain subset of full_release). Longer domains carry more weight than in unweighted Macro KL.",
        h: "Useful for tracking exact token-level agreement on fast iterations."
      },
      fast_macro: {
        t: "Fast Core Macro KL (10-Domain)",
        b: "Unweighted 10-domain average KL on the ~145K-token fast_core slice - directly comparable to full_release Macro KL at ~8x faster eval time.",
        h: "Lower is better; closely tracks full_release Macro KL."
      },
      nkl_control: {
        t: "NKL (Entropy-Normalized KL) / ControlKL",
        b: "Normalized KL (NKL = Macro KL / teacher entropy) expresses quantization KL as a fraction of the teacher's intrinsic next-token entropy, normalizing away base-model entropy scale differences.",
        h: "Lower NKL % means less relative distortion of the teacher's distribution."
      },
      scoring_mode: {
        t: "Scoring Mode (Exact Full-Vocab vs Top-K LB)",
        b: "exact_full_vocab sums KL over every token in the entire vocabulary in FP64 (gold standard). Top-K LB uses API top-K logprobs and is only a lower bound, so it is ranked separately.",
        h: "Only exact_full_vocab runs with all 10 domains compete on the primary leaderboard."
      },
      approx_dots: {
        t: "Community top-20 approx",
        b: "These community runs compare only the 20 most likely tokens from an API. That gives a lower bound on KL, so the quant can look closer to the teacher than it is.",
        h: "Off by default: the chart shows exact full-vocab runs only. The table always lists both."
      },
      teacher_prec: {
        t: "Teacher Precision",
        b: "Native precision of the unmodified base-model checkpoint used as the reference teacher (BF16, or native FP8/FP4 weights with BF16 compute when released natively in FP8/FP4).",
        h: "Every quant of a base model is measured against the exact same frozen teacher logits."
      },
      corpus_sha: {
        t: "Corpus & Pack SHA256",
        b: "Cryptographic SHA-256 fingerprint of the exact tokenized evaluation pack used to score this quant.",
        h: "Guarantees every quant in a model family was evaluated on identical token sequences."
      },
      ple_prec: {
        t: "PLE Container / Precision",
        b: "Per-Layer Embeddings (PLE) format and numeric precision (used in models like Gemma-4 where large per-layer embedding tables can be stored separately or offloaded to CPU RAM).",
        h: "Higher PLE precision protects token fidelity while keeping GPU VRAM low when offloaded."
      },
      mem_footprint: {
        t: "Memory Footprint (GPU VRAM + RAM Offload)",
        b: "Breaks measured weight memory into GPU VRAM (active compute weights) plus System RAM offload (tables like PLE or Engram kept on host memory).",
        h: "Verify GPU VRAM fits your card and total VRAM + RAM fits your system (or unified pool)."
      },
      footprint_scope: {
        t: "Footprint Scope (Decoder-only vs Full)",
        b: "For architectures with external lookup tables (like Engram), separates the decoder-only weight size from the full footprint including external tables.",
        h: "Ensures fair apples-to-apples size comparisons across quant providers."
      },
      hf_pin: {
        t: "HuggingFace Repo / Commit Pin",
        b: "Exact 40-character Hugging Face Git commit SHA that was evaluated, locking provenance even if the upstream repo later updates its files.",
        h: "Unpinned entries have no recorded commit SHA and are badged accordingly."
      },
      bpw_consistency: {
        t: "BPW Consistency Check",
        b: "Cross-checks the provider-supplied effective BPW against the value computed directly from measured disk GiB and total model parameter count.",
        h: "Flags discrepancies caused by metadata overhead, uncounted vision towers, or offloaded tables."
      },
      trust_verified: {
        t: "Verified Badge",
        b: "Scored or independently reproduced by Kindling on the full public + offline private-vault corpus with verified provenance.",
        h: "Highest trust tier on QuantMark."
      },
      trust_community: {
        t: "Community Badge",
        b: "Submitted via PR using the public teacher pack and verified by automated CI (schema, Hugging Face commit provenance, corpus SHA256, and metric bounds).",
        h: "Promoted to Verified once independently reproduced against the private vault."
      },
      dom_agentic: { t: "Agentic Domain (Core)", b: "Multi-step tool calling, function schemas, structured JSON arguments, and agent planning traces.", h: "Sensitive to formatting and schema precision - watch for hard token flips." },
      dom_code: { t: "Code Domain (Core)", b: "Multi-language source code, patches, diffs, and syntax-critical programming sequences.", h: "Syntax tokens and identifiers expose quantization errors quickly." },
      dom_multilingual: { t: "Multilingual Domain (Core)", b: "Non-English languages and cross-lingual text across diverse scripts.", h: "Often one of the earliest domains to degrade when compression gets too aggressive." },
      dom_prose: { t: "Prose Domain (Core)", b: "Natural long-form writing, explanations, dialogue, and general instruction following.", h: "Usually the most forgiving domain; strong prose alone can hide weakness in code or reasoning." },
      dom_realmark_sessions: { t: "RealMark Sessions (Core)", b: "Real-world multi-turn engineering and coding agent sessions drawn from Kindling's RealMark suite.", h: "Tests sustained coherence across messy, practical agent transcripts." },
      dom_reasoning: { t: "Reasoning Domain (Core)", b: "Multi-step math, logic, and chain-of-thought deductions where a single wrong token can derail the solution.", h: "High sensitivity to tail KL and hard flips." },
      dom_canary_legal: { t: "Legal Domain (Held-Out Canary)", b: "Contracts, statutes, and dense legal drafting kept outside common public calibration mixes.", h: "Checks whether the quant generalizes to formal, precision-heavy phrasing." },
      dom_canary_literary: { t: "Literary Domain (Held-Out Canary)", b: "Rich literary prose, unusual vocabulary, and low-frequency stylistic tokens.", h: "Stress-tests rare vocabulary tokens where naive quantization loses nuance." },
      dom_canary_scientific: { t: "Scientific Domain (Held-Out Canary)", b: "Technical papers, equations, units, and dense STEM terminology.", h: "Exposes errors on technical symbols, formulas, and numeric precision." },
      dom_canary_syslogs: { t: "Syslogs Domain (Held-Out Canary)", b: "Machine logs, stack traces, timestamps, IPs, and high-entropy structured diagnostics.", h: "Harsh test for exact character/token fidelity on structured machine output." },
      fmt_exlr8: { t: "EXLR8 Quantization Format", b: "Kindling AI's Hessian-guided ultra-low-bit quantization format (K1.5 to K4) engineered for maximum token-for-token fidelity per bit.", h: "Designed to push the Pareto frontier at 1.5-4 effective bits per weight." },
      fmt_gguf: { t: "GGUF Format (llama.cpp)", b: "Single-file quantization container for llama.cpp supporting K-quants, I-quants, and dynamic mixed-precision recipes (such as UD-Q4_K_XL).", h: "Widely supported across CPU, NVIDIA, Apple Silicon, and hybrid offload setups." },
      fmt_exl3: { t: "EXL3 Format (ExLlamaV3)", b: "ExLlamaV3's trellis/QTIP quantization format built for high accuracy at 2-6 bits per weight on GPUs.", h: "Strong GPU fidelity-per-bit across 2-5 bpw." },
      fmt_nvfp4: { t: "NVFP4 Format (Blackwell FP4)", b: "NVIDIA Blackwell native 4-bit floating-point format (E2M1 with FP8 micro-block scaling) for hardware FP4 tensor cores.", h: "Fast hardware execution with near-4-bit footprint." },
      fmt_int4: { t: "INT4 Format (Packed 4-bit Integer)", b: "4-bit integer safetensors quantization (group-scaled INT4 weights, such as packed fractional_q4 or W4A16 INT4 checkpoints).", h: "Compact ~4-bit footprint; check whether the checkpoint uses PTQ or QAT retraining." },
      fmt_int8: { t: "INT8 Format (8-bit Integer)", b: "8-bit integer safetensors weights with per-channel or group scales, roughly half the size of BF16 weights.", h: "Distinct from FP8 (8-bit floating point); check the model card for activation precision (W8A16 or W8A8)." },
      fmt_mxfp4: { t: "MXFP4 Format (Microscaling FP4)", b: "OCP Microscaling 4-bit floating-point format sharing a power-of-two scale exponent across 32-weight blocks.", h: "Hardware-friendly 4-bit format used in several native MoE checkpoints." },
      fmt_fp8: { t: "FP8 Format (8-bit Floating Point)", b: "8-bit floating-point weights (typically E4M3), halving BF16 weight memory while staying near-lossless.", h: "Common high-fidelity baseline (~99%+ fidelity)." },
      fmt_bf16: { t: "BF16 Official Base Weights", b: "Unmodified upstream Brain Float 16 (BF16) base checkpoint used as the QuantMark reference teacher (KL = 0.00000, 100.00% fidelity by identity).", h: "Zero quantization loss when your hardware has enough VRAM and KV headroom." },
      fmt_native_base: { t: "Official Native-Precision Base Weights", b: "Unmodified upstream checkpoint shipping in native mixed FP8/FP4 or FP8+MXFP4 precision and used as the QuantMark reference teacher (KL = 0.00000, 100.00% fidelity by identity).", h: "Ranked directly in Hardware Tiers so you can see when the official base model fits your machine." },
      official_base: { t: "Official Upstream Base Weight", b: "Unmodified official release checkpoint and exact QuantMark reference teacher for this model family (KL = 0.00000, 100.00% fidelity by identity). Shown in Hardware Tiers and All scope whenever it fits the tier's usable VRAM and 128K context bar.", h: "Pick the Base checkpoint when your hardware fits it cleanly; pick a compressed quant when you need smaller VRAM or more context headroom." },
      fmt_awq: { t: "AWQ Format (Activation-Aware)", b: "Activation-Aware Weight Quantization (typically W4A16) that protects salient weight channels using activation statistics.", h: "Fast standard 4-bit GPU format supported by vLLM, SGLang, and TensorRT-LLM." },
      fmt_utq: { t: "UTQ Format (Unified Trellis Quantization, utq.v1)", b: "Open cross-backend 1.0-6.0 bpw trellis quantization format (Apache-2.0) running unmodified safetensors shards on both NVIDIA CUDA (vLLM) and Apple Silicon (MLX/oMLX).", h: "PLE stored as NF4, FP8, or BF16; auxiliary projections optionally INT8." },
      fmt_stq: { t: "STQ Format (Trellis Quantization, PAIR1)", b: "Weight-only Hadamard-rotated trellis quantization (PAIR1 codebook) supporting mixed per-expert bitrates for NVIDIA CUDA and CPU inference.", h: "Offloaded host-RAM tables (PLE/Engram) are reported separately from GPU VRAM." },
      fmt_lamq: { t: "Quantization Format", b: "Weight compression format used to quantize this model checkpoint.", h: "Compare across formats on the Pareto chart to see which gives the best fidelity at your size budget." },
      eval_backend_dequant: {
        t: "Eval Backend: dequant_ref_only",
        b: "Verified QuantMark runs dequantize checkpoint weights into BF16 and compute exact FP64 full-vocabulary KL against the native base teacher. This isolates weight quantization quality from runtime kernel approximations and KV-cache quantization.",
        h: "Apples-to-apples weight fidelity; live serving speed and runtime kernel behavior are measured separately."
      },
      act_quant_w4a4: {
        t: "Activation Quantization (W4A4 / W4A8 vs W*A16)",
        b: "NVFP4 quantizes both weights and activations to 4-bit FP4 (W4A4), and MXFP4xFP8 pairs 4-bit weights with FP8 activations (W4A8), whereas weight-only formats (GGUF, EXL3, EXLR8, INT4, AWQ) keep activations in BF16/FP16 (W*A16).",
        h: "Activation quantization adds extra distribution shift beyond weight quantization alone."
      },
      qat_disclosure: {
        t: "QAT (Quantization-Aware Training)",
        b: "QAT checkpoints are retrained with quantization in the loop, shifting weights away from the unmodified base checkpoint. Because the reference teacher is the original base model, QAT KL divergence is not directly comparable to pure Post-Training Quantization (PTQ).",
        h: "Evaluate QAT checkpoints separately from PTQ rows when comparing teacher KL."
      },
      sweet_spot: {
        t: "Sweet Spot vs All View",
        b: "Sweet Spot focuses the chart and table on practical quants that meaningfully shrink official base weights (<= 6.0 GPU bpw for BF16/FP8-base models, or <= 90% of official decoder size for native FP4/MXFP4 models) while keeping >= 80% teacher fidelity.",
        h: "Every benchmarked quant stays 1 click away under All and in the API, share cards, and SEO pages."
      },
      below_sweet_floor: {
        t: "Below 80% Sweet Spot Floor (Empty-Tier Fallback)",
        b: "This quant sits just below the 80% Sweet Spot fidelity floor (75-80%). It is shown here because no >= 80% quant for this model fits this hardware tier at 128K context. Its 10-domain QuantMark Score stays 0.0 because the 80% QualityFit floor is unchanged.",
        h: "Check Fidelity / KL and domain scores before deploying, or move up a hardware tier for >= 80% fidelity."
      },
      qm_score: {
        t: "QuantMark Score (0-100, Zero-Slider Formula)",
        b: "Composite hardware-tier score = 100 * QualityFit * ContextFit * HostFit among quants that pass the real usable VRAM budget, 128K context minimum, and host-RAM fit gate. QualityFit = clamp((Fidelity - 80) / 20); ContextFit = clamp(log2(MaxCtx / 8K) / log2(256K / 8K)) with hard floor >= 128K; HostFit checks offloaded tables against paired system RAM (1.0 on unified memory).",
        h: "Toggle between QuantMark Score (default, balances fidelity with 128K-256K context headroom and host-RAM fit) and Pure KL (highest fidelity fitting >= 128K context)."
      },
      max_ctx: {
        t: "Estimated Max Context (BF16 KV, 128K Min Bar)",
        b: "Estimated single-session context length from remaining usable memory after driver/OS, engine working memory, and safety margin (discrete N GiB: reserve 2% + 1.75 GiB; DGX Spark 128 GB: 110.45 GiB shared pool), divided by the model family's BF16 KV bytes/token. Quants below 131,072 tokens (128K) are excluded from that hardware tier.",
        h: "Published KV specs come from verified model recipes; config-derived values are marked est. and unmeasured families are labeled KV unknown."
      },
      hw_tiers: {
        t: "Grouped Hardware-Capacity Lists",
        b: "Ranks qualifying quants separately for each GPU / Spark size (8 GB, 12 GB, 16 GB, 24 GB, 32 GB, 48 GB, 64 GB, 96 GB, DGX Spark 128 GB, etc.) using real usable capacity and the 128K minimum context bar. Colors match the shaded bands on the Pareto chart above.",
        h: "Switch to All Quants anytime to view all sizes together in one table."
      }
    };
    function fmtTipKey(fmtLabel) {
      const u = String(fmtLabel || "").toUpperCase();
      if (u === "EXLR8") return "fmt_exlr8";
      if (u === "GGUF") return "fmt_gguf";
      if (u === "EXL3") return "fmt_exl3";
      if (u === "NVFP4") return "fmt_nvfp4";
      if (u === "INT4") return "fmt_int4";
      if (u === "INT8") return "fmt_int8";
      if (u === "MXFP4") return "fmt_mxfp4";
      if (u === "FP8") return "fmt_fp8";
      if (u === "BF16") return "fmt_bf16";
      if (u === "FP8/FP4" || u === "FP8+MXFP4") return "fmt_native_base";
      if (u === "AWQ") return "fmt_awq";
      if (u === "UTQ") return "fmt_utq";
      if (u === "STQ") return "fmt_stq";
      return "fmt_lamq";
    }
    function domTipKey(domKey) {
      const k = `dom_${domKey}`;
      return GLOSSARY[k] ? k : "domains_10";
    }
    const PROVIDER_PALETTE = [
      "#FF6B1A", "#6EE7A0", "#FFC24A", "#60A5FA", "#F472B6",
      "#34D399", "#C084FC", "#FB923C", "#38BDF8", "#FACC15"
    ];
    const MODEL_PALETTE = [
      "#FF6B1A", "#60A5FA", "#6EE7A0", "#F472B6", "#FFC24A",
      "#C084FC", "#38BDF8", "#FB7185", "#34D399", "#FACC15"
    ];

    const DEFAULT_TOP_N = 15;
    const QUICK_PILLS_MAX = 6;

    let RAW = null;
    let lastFocusedEl = null;
    let lastParetoW = 0;
    /* Touch / small-screen devices: no keyboard-popping autofocus, tap wording instead of click/hover. */
    const IS_TOUCH = window.matchMedia("(pointer: coarse)").matches || window.innerWidth <= 768;
    const state = {
      browseMode: "model", hwBrowsePreset: "1x32", hwModelsSelected: new Set(),
      model: null, hwPreset: "any", customVram: null, customRam: null, unified: false, sizeMode: "vram",
      qualityMode: "macro", scopeMode: "sweet",
      rankMode: "qmscore", layoutMode: "grouped", tierExpanded: new Set(), tierOpenOverrides: new Map(),
      search: "", format: "ALL", makers: null, approx: false, tier: "ALL", /* approx: plot top-K lower-bound runs; makers: null = all, else a Set of provider names */
      view: "split", xMetric: "vram", yMetric: "fidelity", sortKey: "kl", sortDir: "asc", showAll: false,
      activeSlug: null, drawerTab: "domains", compareSlug: null, comboItems: [], comboActive: -1,
      pinnedSlugs: new Set(),
    };
    function modelKvSpec(familyKey) {
      const meta = modelMetaByKey(familyKey);
      if (meta && meta.kv_spec && typeof meta.kv_spec === "object") return meta.kv_spec;
      return { bytes_per_token_bf16: null, fixed_swa_bytes: 0, native_max_ctx: null, source: "unknown", source_label: "KV geometry not published (unknown)" };
    }
    function kv128GibForFamily(familyKey) {
      const kv = modelKvSpec(familyKey);
      if (!isNum(kv.bytes_per_token_bf16) || Number(kv.bytes_per_token_bf16) <= 0) return null;
      return (MIN_CTX_TOKENS * Number(kv.bytes_per_token_bf16) + Number(kv.fixed_swa_bytes || 0)) / GIB_BYTES;
    }
    function fmtCtxTokens(n) {
      if (!isNum(n) || Number(n) <= 0) return "0";
      const v = Number(n);
      if (v >= 1000000) return `${(v / 1048576).toFixed(v >= 1048576 ? 1 : 2)}M`;
      if (v >= 1024) return `${Math.round(v / 1024)}K`;
      return String(Math.round(v));
    }
    function customRigBudget(totalGib, unified) {
      const n = Number(totalGib);
      if (!Number.isFinite(n) || n <= 0) return { reserveGib: 0, budgetGib: 0, ramClassGb: null };
      if (unified) {
        const usableTotal = 0.967 * n;
        const reserveGib = Math.round(((13.34 / 128.0) * n) * 100) / 100;
        const budgetGib = Math.max(0, Math.round((usableTotal - reserveGib) * 100) / 100);
        return { reserveGib, budgetGib, ramClassGb: null };
      }
      const reserveGib = Math.round((0.02 * n + 1.75) * 100) / 100;
      const budgetGib = Math.max(0, Math.round((n - reserveGib) * 100) / 100);
      const ramClassGb = n <= 8 ? 16 : (n <= 16 ? 32 : (n <= 32 ? 64 : (n <= 64 ? 128 : (n <= 96 ? 256 : 512))));
      return { reserveGib, budgetGib, ramClassGb };
    }
    function isNvmeStreamedOffload(arm) {
      if (!arm) return false;
      const mm = modelMetaByKey(arm.family_key);
      if (mm && mm.offload_storage === "nvme") return true;
      return arm.family_key === "ds41";
    }
    function runtimeFootprintGib(arm, unified) {
      const m = memOf(arm);
      return (unified && !isNvmeStreamedOffload(arm)) ? m.total : m.vram;
    }
    function bestFitTierEval(arm) {
      const candidates = [
        ...HW_PRESETS.filter(p => p.kind === "gpu"),
        ...HW_PRESETS.filter(p => p.kind === "unified"),
      ];
      for (const tier of candidates) {
        const ev = tierEvaluation(arm, tier, state.customRam);
        if (ev.qualifies) return { tier, ev };
      }
      return null;
    }
    function tierEvaluation(arm, tier, customRamGib = null, allowBelowFloorFallback = false, forceSweetCheck = false) {
      const m = memOf(arm);
      const kv = modelKvSpec(arm.family_key);
      const unified = tier.kind === "unified";
      const nvmeOffload = isNvmeStreamedOffload(arm);
      const foot = (unified && !nvmeOffload) ? m.total : m.vram;
      const budgetGib = isNum(tier.budgetGib) ? Number(tier.budgetGib) : (isNum(tier.cap) ? Number(tier.cap) : null);
      if (foot === null || budgetGib === null) {
        return { qualifies: false, isBelowFloorFallback: false, reason: "Missing weight size", score: 0, maxCtx: null, freeGib: null, kv128Gib: null, qFit: 0, cFit: 0, hFit: 0, hostUsableGib: null, hostClassGb: null, kvSource: kv.source || "unknown", kvLabel: kv.source_label || "" };
      }
      const freeGib = budgetGib - foot;
      let maxCtx = null;
      let kv128Gib = null;
      if (isNum(kv.bytes_per_token_bf16) && Number(kv.bytes_per_token_bf16) > 0) {
        const bpt = Number(kv.bytes_per_token_bf16);
        const swaFixed = Number(kv.fixed_swa_bytes || 0);
        kv128Gib = (MIN_CTX_TOKENS * bpt + swaFixed) / GIB_BYTES;
        const availBytes = Math.max(0, freeGib) * GIB_BYTES - swaFixed;
        const rawCtx = availBytes > 0 ? Math.floor(availBytes / bpt) : 0;
        const capCtx = isNum(kv.native_max_ctx) ? Number(kv.native_max_ctx) : 1048576;
        maxCtx = Math.min(capCtx, rawCtx);
      }
      let hFit = 1.0;
      let hostUsableGib = null;
      let hostClassGb = null;
      if (!unified && m.ram > 0 && !nvmeOffload) {
        if (customRamGib !== null && isNum(customRamGib)) {
          hostClassGb = Number(customRamGib);
          hostUsableGib = Number(customRamGib);
          hFit = m.ram <= hostUsableGib + 1e-9 ? 1.0 : 0.0;
        } else if (isNum(tier.ramClassGb)) {
          hostClassGb = Number(tier.ramClassGb);
          hostUsableGib = 0.965 * hostClassGb - 8.0;
          hFit = Math.max(0, Math.min(1, 1.0 - (m.ram - hostUsableGib) / 8.0));
        }
      }
      const sl = primarySlice(arm);
      const fid = sl ? qualityFidVal(sl) : null;
      const rawFid = (sl && isNum(sl.fidelity_pct)) ? Number(sl.fidelity_pct) : null;
      const qFit = fid !== null ? Math.max(0, Math.min(1, (fid - FID_FLOOR_PCT) / (100.0 - FID_FLOOR_PCT))) : 0;
      let ctxOk = false;
      let cFit = 0;
      if (maxCtx !== null) {
        ctxOk = maxCtx >= MIN_CTX_TOKENS;
        if (ctxOk) {
          const ctxFull = Math.min(
        (isNum(kv.native_max_ctx) && Number(kv.native_max_ctx) > CTX_ZERO_ANCHOR) ? Number(kv.native_max_ctx) : CTX_FULL_ANCHOR,
        CTX_FULL_ANCHOR,
      );
          const denom = Math.max(1e-9, Math.log2(ctxFull / CTX_ZERO_ANCHOR));
          cFit = Math.max(0, Math.min(1, Math.log2(maxCtx / CTX_ZERO_ANCHOR) / denom));
        }
      } else {
        ctxOk = freeGib > 0;
        cFit = ctxOk ? 1.0 : 0.0;
      }
      const effectiveScope = forceSweetCheck ? "sweet" : state.scopeMode;
      const fidOk = fid !== null && fid >= FID_FLOOR_PCT - 1e-9;
      const rawFidOk = rawFid !== null && rawFid >= FID_FLOOR_PCT - 1e-9;
      const hostOk = hFit > 1e-6;
      const fitsBudgetAndCtx = freeGib > 0 && ctxOk && hostOk;
      const isBelowFloorFallback = Boolean(
        allowBelowFloorFallback
        && effectiveScope === "sweet"
        && fitsBudgetAndCtx
        && !rawFidOk
        && rawFid !== null
        && rawFid >= TIER_FALLBACK_MIN_FID_PCT - 1e-9
        && passesSweetSizeCap(arm)
      );
      const qualifies = fitsBudgetAndCtx && (effectiveScope === "all" ? (fid !== null) : (fidOk || isBelowFloorFallback));
      const score = (ctxOk && hostOk && qFit > 0) ? (100.0 * qFit * cFit * hFit) : 0.0;
      let reason = "";
      if (freeGib <= 0) reason = `Weights exceed usable ${budgetGib.toFixed(1)} GiB budget by ${Math.abs(freeGib).toFixed(2)} GiB`;
      else if (!ctxOk && maxCtx !== null) reason = `Est. ${fmtCtxTokens(maxCtx)} ctx (below 128K minimum)`;
      else if (!hostOk) reason = `Needs ${m.ram.toFixed(1)} GiB host RAM (exceeds ${hostClassGb} GB system profile)`;
      else if (!fidOk) reason = `Fidelity ${fid !== null ? fid.toFixed(1) : "?"}% is below 80% floor`;
      return {
        qualifies, isBelowFloorFallback, reason, score, maxCtx, freeGib, kv128Gib, qFit, cFit, hFit,
        hostUsableGib, hostClassGb, kvSource: kv.source || "unknown", kvLabel: kv.source_label || "",
      };
    }
    function selectDiverseTierTop(items, tier, limit = GROUPED_TIER_TOP_N, minSizeDiff = MAKER_MIN_SIZE_DIFF_PCT) {
      const out = [];
      const seenByMaker = new Map();
      const isUnified = Boolean(tier && tier.kind === "unified");
      for (const entry of items) {
        const arm = entry.arm || entry;
        const maker = String(arm.provider || "").trim().toLowerCase();
        const rawFoot = runtimeFootprintGib(arm, isUnified);
        const sz = isNum(rawFoot) ? Number(rawFoot) : (memOf(arm).vram ?? memOf(arm).total ?? 0);
        const prevSizes = maker ? (seenByMaker.get(maker) || []) : [];
        if (maker && prevSizes.some(ps => Math.abs(sz - ps) / Math.max(ps, sz, 0.1) < minSizeDiff)) {
          continue;
        }
        out.push(entry);
        if (maker) {
          prevSizes.push(sz);
          seenByMaker.set(maker, prevSizes);
        }
        if (out.length >= limit) break;
      }
      return out;
    }
    function activeTiersForModel(familyKey, poolArms, fallbackPool = []) {
      const discrete = HW_PRESETS.filter(p => p.kind === "gpu");
      const unified = HW_PRESETS.filter(p => p.kind === "unified");
      const eligibleFallback = fallbackPool.filter(isEligibleNearFloorFallbackArm);
      const unfilteredFamilySweet = familyArms(familyKey).filter(
        a => inSweetSpot(a, modelMetaByKey(familyKey)) || a.is_official_base === true
      );
      const allPool = eligibleFallback.length ? [...poolArms, ...eligibleFallback] : poolArms;
      const maxArmVram = allPool.reduce((mx, a) => Math.max(mx, memOf(a).vram ?? 0), 0);
      const maxArmUni = allPool.reduce((mx, a) => Math.max(mx, runtimeFootprintGib(a, true) ?? 0), 0);
      const minArmUni = allPool.reduce((mn, a) => Math.min(mn, runtimeFootprintGib(a, true) ?? 9999), 9999);
      const ladder = [];
      /* Standard single-machine discrete tiers up to 96 GB, plus 192 GB if model needs >96 GB */
      for (const p of discrete) {
        if (p.totalGib === 192 && maxArmVram <= 85) continue;
        ladder.push(p);
      }
      /* Always include DGX Spark 128 GB when model fits <= 110.45 GiB, plus multi-Spark when model exceeds 110 GiB */
      const spark1 = unified.find(p => p.id === "1x128");
      if (spark1 && minArmUni <= spark1.budgetGib) ladder.push(spark1);
      if (maxArmUni > 105) {
        let prevSpBudget = spark1 ? spark1.budgetGib : 110.45;
        for (const id of ["2x128", "4x128", "6x128", "8x128"]) {
          const sp = unified.find(p => p.id === id);
          if (!sp) continue;
          if (maxArmUni > prevSpBudget + 1e-9 || minArmUni > prevSpBudget + 1e-9) {
            ladder.push(sp);
          }
          prevSpBudget = sp.budgetGib;
        }
      }
      const evaluated = ladder.map(tier => {
        const items = [];
        for (const a of poolArms) {
          const ev = tierEvaluation(a, tier, state.customRam, false);
          if (ev.qualifies) items.push({ arm: a, ev });
        }
        let isBelowFloorTier = false;
        if (items.length === 0 && state.scopeMode === "sweet" && eligibleFallback.length > 0) {
          const familyHasSweetOnTier = unfilteredFamilySweet.some(
            a => tierEvaluation(a, tier, state.customRam, false, true).qualifies
          );
          if (!familyHasSweetOnTier) {
            for (const a of eligibleFallback) {
              const ev = tierEvaluation(a, tier, state.customRam, true);
              if (ev.qualifies && ev.isBelowFloorFallback) items.push({ arm: a, ev });
            }
            if (items.length > 0) isBelowFloorTier = true;
          }
        }
        items.sort((x, y) => {
          const g = rankGroup(x.arm) - rankGroup(y.arm);
          if (g !== 0) return g;
          if (state.rankMode === "qmscore") {
            const ds = y.ev.score - x.ev.score;
            if (Math.abs(ds) > 1e-6) return ds;
          }
          const dkl = (metricVal(x.arm, "kl") ?? 999) - (metricVal(y.arm, "kl") ?? 999);
          if (Math.abs(dkl) > 1e-9) return dkl;
          return (memOf(x.arm).total ?? 999) - (memOf(y.arm).total ?? 999);
        });
        return { tier, items, isBelowFloorTier };
      });
      /* Smart pruning: drop empty tiers strictly below the one tier immediately preceding the first qualifying tier,
         and drop empty multi-node tiers above the ceiling; keep every tier that adds qualifiers or is DGX Spark 128 GB. */
      const firstQualIdx = evaluated.findIndex(e => e.items.length > 0);
      const kept = [];
      let prevDiscreteSig = "";
      for (let i = 0; i < evaluated.length; i++) {
        const entry = evaluated[i];
        const { tier, items } = entry;
        if (items.length === 0) {
          /* Keep the one tier immediately before the first qualifying tier if it has arms under nominal size (e.g. 12 GB Qwen4) or is the 8 GB floor right below 12 GB (e.g. Muse-Glimmer) */
          const isJustBelow = firstQualIdx > 0 && i === firstQualIdx - 1;
          const hasUnderNominal = poolArms.some(a => {
            const f = runtimeFootprintGib(a, tier.kind === "unified");
            return f !== null && f <= tier.totalGib;
          });
          if (isJustBelow && (hasUnderNominal || tier.id === "1x8")) {
            kept.push({ ...entry, redundantOf: null });
          }
          continue;
        }
        const topSigItems = selectDiverseTierTop(items, tier);
        const sig = `${items.length}|${topSigItems.map(x => x.arm.slug).join(",")}`;
        let redundantOf = null;
        if (tier.kind === "gpu" && prevDiscreteSig && sig === prevDiscreteSig) {
          const prevGpu = [...kept].reverse().find(k => k.tier.kind === "gpu" && k.items.length > 0);
          if (prevGpu) redundantOf = prevGpu.tier.label;
        }
        if (tier.kind === "gpu") prevDiscreteSig = sig;
        kept.push({ ...entry, redundantOf });
      }
      return kept;
    }
    function ctxCellHtml(ev, compact = false) {
      if (!ev) return '<span class="cell-na">-</span>';
      if (ev.maxCtx === null) {
        return `<div class="ctx-main ctx-unk" title="${esc(ev.kvLabel || "KV geometry unknown")}">KV unknown</div>${ev.freeGib !== null ? `<div class="ctx-sub">${ev.freeGib.toFixed(1)} GiB free</div>` : ""}`;
      }
      const cls = ev.maxCtx >= CTX_FULL_ANCHOR ? "ctx-hi" : (ev.maxCtx >= MIN_CTX_TOKENS ? "ctx-ok" : "ctx-unk");
      const estTag = ev.kvSource === "estimated" ? '<span class="ctx-est-tag" title="Derived from pinned HF config.json">est.</span>' : "";
      const tip = `${fmtCtxTokens(ev.maxCtx)} max tokens (${ev.freeGib.toFixed(2)} GiB free for KV) · ${ev.kvLabel}`;
      if (compact) return `<span class="ctx-main ${cls}" title="${esc(tip)}">${esc(fmtCtxTokens(ev.maxCtx))}${estTag}</span>`;
      return `<div class="ctx-main ${cls}" title="${esc(tip)}">${esc(fmtCtxTokens(ev.maxCtx))} ctx${estTag}</div><div class="ctx-sub">${ev.freeGib.toFixed(1)} GiB KV free</div>`;
    }
    function hostRamCellHtml(a, tier) {
      const m = memOf(a);
      const nvme = isNvmeStreamedOffload(a);
      if (nvme) {
        return m.ram > 0
          ? `<div class="host-need-ok">+${m.ram.toFixed(1)} GiB NVMe (${esc(offloadShort(m.note))})</div>`
          : `<div class="host-need-none">0 GiB offload</div>`;
      }
      if (tier && tier.kind === "unified") {
        return m.ram > 0
          ? `<div class="host-need-ok">Shared ${m.total.toFixed(1)} GiB (${m.vram.toFixed(1)}+${m.ram.toFixed(1)})</div>`
          : `<div class="host-need-none">Shared pool · 0 GiB offload</div>`;
      }
      if (m.ram > 0) {
        return `<div class="host-need-ok">+${m.ram.toFixed(1)} GiB host RAM (${esc(offloadShort(m.note))})</div>`;
      }
      return `<div class="host-need-none">0 GiB host RAM</div>`;
    }
    function rankWhyPanelHtml(arm, ev, opts = {}) {
      if (!arm || !ev) return "";
      const {
        whyId = "",
        closeId = whyId,
        rankIdx = null,
        totalInGroup = null,
        tierLabel = "",
        isUnified = false,
        isQmRanked = true,
        isBestFitFallback = false,
        rowWrapped = false,
      } = opts;
      const s = primarySlice(arm);
      const fid = s ? qualityFidVal(s) : null;
      const kl = s ? qualityKlVal(s) : null;
      const kv = modelKvSpec(arm.family_key);
      const ctxFull = Math.min(
        (isNum(kv.native_max_ctx) && Number(kv.native_max_ctx) > CTX_ZERO_ANCHOR) ? Number(kv.native_max_ctx) : CTX_FULL_ANCHOR,
        CTX_FULL_ANCHOR,
      );
      const ctxFullLbl = fmtCtxTokens(ctxFull);
      const nvme = isNvmeStreamedOffload(arm);
      const m = memOf(arm);
      const titleTxt = (rankIdx !== null && tierLabel && !isBestFitFallback)
        ? `Why #${rankIdx + 1} on ${tierLabel}?`
        : (tierLabel
          ? `Why this QuantMark Score? (${isBestFitFallback ? "best fit: " : ""}${tierLabel})`
          : "How QuantMark Score works");
      let summaryTxt = "";
      if (ev.isBelowFloorFallback && tierLabel) {
        const rawFid = (s && isNum(s.fidelity_pct)) ? Number(s.fidelity_pct) : fid;
        const mLbl = modelShortName(arm) || "model";
        summaryTxt = `Shown on ${tierLabel} because no >= 80% ${mLbl} quant fits this tier at 128K context. 10-domain fidelity is ${rawFid !== null ? rawFid.toFixed(2) + "%" : "-"} (just below the 80% Sweet Spot floor); QualityFit = ${ev.qFit.toFixed(3)} and QuantMark Score is ${ev.score.toFixed(1)} / 100.`;
      } else if (isQmRanked && rankIdx !== null && totalInGroup && tierLabel && !isBestFitFallback) {
        summaryTxt = `Ranked #${rankIdx + 1} of ${totalInGroup} qualifying quants on ${tierLabel} by QuantMark Score (${ev.score.toFixed(1)} / 100), balancing fidelity, context headroom (>= 128K min), and host RAM fit.`;
      } else if (!isQmRanked && rankIdx !== null && totalInGroup && tierLabel && !isBestFitFallback) {
        summaryTxt = `Ranked #${rankIdx + 1} of ${totalInGroup} qualifying quants on ${tierLabel} by Pure KL (${fid !== null ? fid.toFixed(2) + "%" : "-"} fidelity, ${kl !== null ? kl.toFixed(5) : "-"} KL). Its QuantMark Score on this tier is ${ev.score.toFixed(1)} / 100.`;
      } else {
        summaryTxt = `QuantMark Score is ${ev.score.toFixed(1)} / 100 on ${tierLabel || "this hardware tier"}, balancing fidelity, >= 128K context headroom, and host RAM fit.`;
      }
      const ctxZeroLbl = fmtCtxTokens(CTX_ZERO_ANCHOR);
      const ctxMinFit = Math.max(0, Math.min(1, Math.log2(MIN_CTX_TOKENS / CTX_ZERO_ANCHOR) / Math.max(1e-9, Math.log2(ctxFull / CTX_ZERO_ANCHOR)))).toFixed(2);
      const ctxTermDesc = ev.maxCtx !== null
        ? `log2(MaxCtx / ${ctxZeroLbl}) / log2(${ctxFullLbl} / ${ctxZeroLbl}). Fits ${fmtCtxTokens(ev.maxCtx)} BF16 KV (${ev.freeGib !== null ? ev.freeGib.toFixed(1) + " GiB free" : "budget gate"}; 128K min = ${ctxMinFit}, ${ctxFullLbl}+ = 1.00).`
        : `KV geometry unknown; gated by usable memory budget (${ev.freeGib !== null ? ev.freeGib.toFixed(1) + " GiB free" : "fit"}).`;
      let hostTermDesc = "";
      if (nvme && m.ram > 0) {
        hostTermDesc = `Engram (+${m.ram.toFixed(1)} GiB) streams from NVMe with no host RAM penalty (1.00).`;
      } else if (isUnified) {
        hostTermDesc = `Unified memory pool holds weights and offloaded tables together (1.00).`;
      } else if (m.ram <= 0) {
        hostTermDesc = `0 GiB host RAM offload needed (1.00).`;
      } else {
        const profTxt = ev.hostClassGb ? `${ev.hostClassGb} GB system profile` : "host RAM profile";
        const useTxt = ev.hostUsableGib !== null ? `${ev.hostUsableGib.toFixed(1)} GiB usable` : "fit";
        hostTermDesc = `Needs +${m.ram.toFixed(1)} GiB host RAM vs ${profTxt} (${useTxt}; tapers to 0 above budget).`;
      }
      const hiddenAttr = rowWrapped ? "" : " hidden";
      const idAttr = (!rowWrapped && whyId) ? ` id="${esc(whyId)}"` : "";
      return `
        <div class="qm-why-panel"${idAttr}${hiddenAttr} role="region" aria-label="${esc(titleTxt)}">
          <div class="qm-why-head">
            <span class="qm-why-title">${esc(titleTxt)}</span>
            <button class="qm-why-close" type="button" data-why-close="${esc(closeId)}">Hide</button>
          </div>
          <p class="qm-why-summary">${esc(summaryTxt)}</p>
          <div class="qm-why-formula">
            <div>QM Score = 100 &times; QualityFit &times; ContextFit &times; HostFit</div>
            <div>= 100 &times; ${ev.qFit.toFixed(3)} &times; ${ev.cFit.toFixed(3)} &times; ${ev.hFit.toFixed(2)} = <strong>${ev.score.toFixed(1)}</strong> / 100</div>
          </div>
          <div class="qm-why-terms">
            <div class="qm-why-term">
              <div class="qm-why-term-k">QualityFit = ${ev.qFit.toFixed(3)}</div>
              <div class="qm-why-term-v">(Fidelity - 80%) / 20%. This quant: ${fid !== null ? fid.toFixed(2) + "%" : "-"} (80% floor = 0.00, 100% = 1.00).</div>
            </div>
            <div class="qm-why-term">
              <div class="qm-why-term-k">ContextFit = ${ev.cFit.toFixed(3)}</div>
              <div class="qm-why-term-v">${esc(ctxTermDesc)}</div>
            </div>
            <div class="qm-why-term">
              <div class="qm-why-term-k">HostFit = ${ev.hFit.toFixed(2)}</div>
              <div class="qm-why-term-v">${esc(hostTermDesc)}</div>
            </div>
          </div>
        </div>`;
    }
    function wireWhyToggles(root) {
      if (!root) return;
      const syncRunRowspan = (whyRow, delta) => {
        if (!whyRow || !whyRow.dataset || !whyRow.dataset.tierRun) return;
        const rail = root.querySelector(`td.tier-rail[data-tier-run="${CSS.escape(whyRow.dataset.tierRun)}"]`);
        if (rail) {
          const base = Number(rail.dataset.baseSpan || rail.rowSpan || 1);
          const openCnt = root.querySelectorAll(`tr.qm-why-row[data-tier-run="${CSS.escape(whyRow.dataset.tierRun)}"]:not([hidden])`).length;
          rail.rowSpan = Math.max(1, base + openCnt);
        }
      };
      const setOpen = (id, open) => {
        const target = id ? document.getElementById(id) : null;
        if (!target) return;
        if (target.dataset && target.dataset.dynamicRow === "1") {
          const anchor = root.querySelector(`tr[data-why-anchor="${CSS.escape(id)}"]`);
          const existing = root.querySelector(`tr.qm-why-row[data-why-live="${CSS.escape(id)}"]`);
          if (open && !existing && anchor) {
            const tr = document.createElement("tr");
            tr.className = "qm-why-row";
            tr.dataset.whyLive = id;
            if (anchor.dataset.tierRun) tr.dataset.tierRun = anchor.dataset.tierRun;
            const td = document.createElement("td");
            td.colSpan = Number(target.dataset.colspan || 11);
            td.innerHTML = target.innerHTML;
            tr.appendChild(td);
            anchor.insertAdjacentElement("afterend", tr);
            tr.addEventListener("click", (ev) => ev.stopPropagation());
            tr.querySelectorAll("[data-why-close]").forEach(cb => cb.addEventListener("click", (ev) => {
              ev.stopPropagation();
              setOpen(id, false);
            }));
            syncRunRowspan(tr, 1);
          } else if (!open && existing) {
            const runId = existing.dataset.tierRun;
            existing.remove();
            if (runId) {
              const rail = root.querySelector(`td.tier-rail[data-tier-run="${CSS.escape(runId)}"]`);
              if (rail) {
                const base = Number(rail.dataset.baseSpan || 1);
                const openCnt = root.querySelectorAll(`tr.qm-why-row[data-tier-run="${CSS.escape(runId)}"]`).length;
                rail.rowSpan = Math.max(1, base + openCnt);
              }
            }
          }
        } else {
          target.hidden = !open;
        }
        root.querySelectorAll(`[data-why-toggle="${CSS.escape(id)}"]`).forEach(b => {
          b.setAttribute("aria-expanded", String(open));
        });
      };
      root.querySelectorAll("[data-why-toggle]").forEach(btn => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const id = btn.dataset.whyToggle;
          const isOpen = btn.getAttribute("aria-expanded") === "true";
          setOpen(id, !isOpen);
        });
      });
      root.querySelectorAll("[data-why-close]").forEach(btn => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          setOpen(btn.dataset.whyClose, false);
        });
      });
      root.querySelectorAll(".qm-why-panel, .qm-why-row").forEach(el => {
        el.addEventListener("click", (e) => e.stopPropagation());
      });
    }
    function isHardwareMode() { return state.browseMode === "hardware"; }
    function modelMetaByKey(key) {
      if (!RAW || !key) return null;
      return (RAW.models || []).find(m => m.key === key) || null;
    }
    function currentModelMeta() {
      return modelMetaByKey(state.model);
    }
    function modelColor(familyKey) {
      const models = (RAW && RAW.models) || [];
      const idx = models.findIndex(m => m.key === familyKey);
      if (idx >= 0) return MODEL_PALETTE[idx % MODEL_PALETTE.length];
      let h = 0;
      const s = String(familyKey || "");
      for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
      return MODEL_PALETTE[h % MODEL_PALETTE.length];
    }
    function modelShortName(arm) {
      if (!arm) return "";
      const meta = modelMetaByKey(arm.family_key);
      return (meta && (meta.short_name || meta.display_name)) || arm.family_short || arm.family_display || arm.family_key || "";
    }
    function modelBadgeHtml(arm) {
      if (!isHardwareMode() || !arm) return "";
      const col = modelColor(arm.family_key);
      const lbl = modelShortName(arm);
      return `<span class="model-fam-badge" style="--mf-col:${col}" title="${esc(arm.family_display || lbl)}"><span class="model-fam-dot"></span>${esc(lbl)}</span>`;
    }
    function modelSweetSpotSpec(meta) {
      if (meta && meta.sweet_spot && typeof meta.sweet_spot === "object") return meta.sweet_spot;
      return {
        mode: "bpw",
        max_gpu_bpw: 6.0,
        min_fidelity_pct: 80.0,
        rule_text: "<= 6.0 GPU bpw and >= 80% fidelity (hides near-base Q6/Q8/FP8 and broken ultra-low-bit quants)",
      };
    }
    function passesSweetSizeCap(arm, meta) {
      const spec = modelSweetSpotSpec(meta || modelMetaByKey(arm && arm.family_key));
      if (spec.mode === "ratio_of_base" && isNum(spec.max_gpu_vram_gib)) {
        const v = memOf(arm).vram;
        if (v !== null) return v <= Number(spec.max_gpu_vram_gib) + 1e-9;
      }
      if (isNum(spec.max_gpu_bpw)) {
        const b = gpuBpwVal(arm);
        if (b !== null && b > Number(spec.max_gpu_bpw) + 1e-9) return false;
      }
      return true;
    }
    function isEligibleNearFloorFallbackArm(arm) {
      if (!arm || arm.is_official_base === true) return false;
      const meta = modelMetaByKey(arm.family_key);
      if (inSweetSpot(arm, meta) || !passesSweetSizeCap(arm, meta)) return false;
      const sl = primarySlice(arm);
      const rawFid = (sl && isNum(sl.fidelity_pct)) ? Number(sl.fidelity_pct) : null;
      return rawFid !== null && rawFid >= TIER_FALLBACK_MIN_FID_PCT - 1e-9 && rawFid < FID_FLOOR_PCT - 1e-9;
    }
    function inSweetSpot(arm, meta) {
      const spec = modelSweetSpotSpec(meta || modelMetaByKey(arm && arm.family_key));
      const sl = primarySlice(arm);
      if (isNum(spec.min_fidelity_pct) && sl && isNum(sl.fidelity_pct)) {
        if (Number(sl.fidelity_pct) < Number(spec.min_fidelity_pct) - 1e-9) return false;
      }
      return passesSweetSizeCap(arm, meta);
    }
    function modelScopeCounts() {
      const arms = activePoolArms();
      const hwFb = isHardwareMode() ? hardwareFallbackSlugsForRig(rigSpec(), true) : null;
      const sweet = arms.filter(a => inSweetSpot(a, modelMetaByKey(a.family_key)) || (hwFb && hwFb.has(a.slug))).length;
      return { sweet, all: arms.length };
    }
    function renderScopeBar() {
      const grp = document.getElementById("scope-group");
      const sweetBtn = document.getElementById("scope-sweet-btn");
      const allBtn = document.getElementById("scope-all-btn");
      if (!grp || !sweetBtn || !allBtn) return;
      const { sweet, all } = modelScopeCounts();
      grp.hidden = all === 0;
      sweetBtn.textContent = `Sweet Spot (${sweet})`;
      allBtn.textContent = `All (${all})`;
      sweetBtn.disabled = sweet === 0;
      setSegActive("#scope-group [data-scope]", "scope", state.scopeMode);
      const hiddenN = Math.max(0, all - sweet);
      const tipExtra = isHardwareMode()
        ? `Practical quants (>= 80% fidelity, meaningfully compressed) fitting selected hardware.${hiddenN > 0 ? ` ${hiddenN} outside Sweet Spot.` : ""}`
        : `${modelSweetSpotSpec(currentModelMeta()).rule_text || ""}${hiddenN > 0 ? ` (${hiddenN} outside Sweet Spot)` : ""}`;
      grp.setAttribute("data-tip-extra", tipExtra);
      grp.title = tipExtra;
    }
    function setScopeMode(mode) {
      const next = mode === "all" ? "all" : "sweet";
      const { sweet } = modelScopeCounts();
      state.scopeMode = (next === "sweet" && sweet === 0) ? "all" : next;
      state.showAll = false;
      paretoZoom = null;
      syncBrowseUrl();
      renderScopeBar();
      refreshShareLinks();
      renderTable();
      renderPareto();
      if (state.activeSlug) renderDrawer();
    }
    function modelPinnedSlugs() {
      const valid = new Set(activePoolArms().map(a => a.slug));
      return Array.from(state.pinnedSlugs).filter(sl => valid.has(sl));
    }
    function syncPinUi() {
      const cur = new Set(modelPinnedSlugs());
      const n = cur.size;
      const bar = document.getElementById("pareto-pin-bar");
      const cnt = document.getElementById("pareto-pin-count");
      if (bar && cnt) {
        bar.hidden = n === 0;
        cnt.textContent = `Pinned (${n})`;
      }
      document.querySelectorAll("input.pin-check[data-pin-slug]").forEach(cb => {
        const on = cur.has(cb.dataset.pinSlug);
        if (cb.checked !== on) cb.checked = on;
      });
      document.querySelectorAll("#table-body tr[data-slug], #mobile-cards article[data-slug], #hw-grouped-shell tr[data-slug], #hw-grouped-shell article[data-slug]").forEach(el => {
        el.classList.toggle("row-pinned", cur.has(el.dataset.slug));
      });
    }
    function togglePinSlug(slug, forceState) {
      if (!slug) return;
      const next = typeof forceState === "boolean" ? forceState : !state.pinnedSlugs.has(slug);
      if (next) state.pinnedSlugs.add(slug);
      else state.pinnedSlugs.delete(slug);
      syncPinUi();
      renderPareto();
    }
    function clearModelPins() {
      for (const sl of modelPinnedSlugs()) state.pinnedSlugs.delete(sl);
      syncPinUi();
      renderPareto();
    }

    const PARETO_MIN_SPAN = 0.05;
    const PARETO_BTN_STEP = 1.45;
    let paretoZoom = null;
    let paretoGeom = null;
    let paretoDidDrag = false;
    function paretoZoomFactor() {
      if (!paretoZoom) return 1;
      const span = Math.max(PARETO_MIN_SPAN, Math.min(1, paretoZoom.u1 - paretoZoom.u0));
      return 1 / span;
    }
    function isParetoZoomed() {
      return paretoZoom !== null && (paretoZoom.u1 - paretoZoom.u0) < 0.995;
    }
    function syncParetoZoomUi() {
      const btnOut = document.getElementById("pareto-zoom-out");
      const btnIn = document.getElementById("pareto-zoom-in");
      const btnReset = document.getElementById("pareto-zoom-reset");
      const svg = document.getElementById("pareto-svg");
      const z = paretoZoomFactor();
      const zoomed = isParetoZoomed();
      const atMax = paretoZoom !== null && (paretoZoom.u1 - paretoZoom.u0) <= PARETO_MIN_SPAN + 1e-4;
      if (btnOut) btnOut.disabled = !zoomed;
      if (btnIn) btnIn.disabled = atMax || !paretoGeom;
      if (btnReset) {
        btnReset.hidden = !zoomed;
        btnReset.textContent = `${z.toFixed(1)}x Reset`;
      }
      if (svg) svg.classList.toggle("is-zoomed", zoomed);
    }
    function resetParetoZoom(rerender) {
      const had = paretoZoom !== null;
      paretoZoom = null;
      syncParetoZoomUi();
      if (rerender && had) renderPareto();
    }
    function applyParetoZoom(factor, fx, fy) {
      if (!paretoGeom) return;
      const cur = paretoZoom || { u0: 0, u1: 1, v0: 0, v1: 1 };
      const oldSpan = cur.u1 - cur.u0;
      const newSpan = Math.max(PARETO_MIN_SPAN, Math.min(1, oldSpan / factor));
      if (newSpan >= 0.995) {
        paretoZoom = null;
        renderPareto();
        return;
      }
      const cfx = Math.max(0, Math.min(1, Number.isFinite(fx) ? fx : 0.5));
      const cfy = Math.max(0, Math.min(1, Number.isFinite(fy) ? fy : 0.5));
      const uCur = cur.u0 + cfx * oldSpan;
      const u0 = Math.max(0, Math.min(1 - newSpan, uCur - cfx * newSpan));
      const u1 = u0 + newSpan;
      let v0, v1;
      if (paretoGeom.yMetric === "kl") {
        const vCur = cur.v0 + cfy * oldSpan;
        v0 = Math.max(0, Math.min(1 - newSpan, vCur - cfy * newSpan));
        v1 = v0 + newSpan;
      } else {
        const vCur = cur.v1 - cfy * oldSpan;
        v1 = Math.max(newSpan, Math.min(1, vCur + cfy * newSpan));
        v0 = v1 - newSpan;
      }
      paretoZoom = { u0, u1, v0, v1 };
      renderPareto();
    }

    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, c => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[c]));
    }
    function isNum(v) { return v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v)); }
    function primarySlice(arm) { return arm.full || arm.fast || null; }
    function gpuBpwVal(a) {
      if (isNum(a.gpu_bpw)) return Number(a.gpu_bpw);
      if (isNum(a.bpw_for_plot)) return Number(a.bpw_for_plot);
      return isNum(a.effective_bpw) ? Number(a.effective_bpw) : null;
    }
    function totalBpwVal(a) {
      if (isNum(a.total_bpw)) return Number(a.total_bpw);
      const m = memOf(a);
      if (m.ram <= 0.01) return gpuBpwVal(a);
      return null;
    }
    function activeBpwVal(a) {
      return state.sizeMode === "total" ? (totalBpwVal(a) ?? gpuBpwVal(a)) : gpuBpwVal(a);
    }
    function qualityModeLbl() {
      if (state.qualityMode === "excl_rm") return "Excl. RealMark (9)";
      if (state.qualityMode === "nkl") return "NKL";
      return "Macro KL (10)";
    }
    function extractParetoHullJs(pts) {
      if (!pts.length) return [];
      const ordered = [...pts].sort((a, b) => (a.x - b.x) || (a.q - b.q));
      const hull = [];
      let bestQ = Infinity;
      for (const p of ordered) {
        if (hull.length && Math.abs(p.x - hull[hull.length - 1].x) <= 1e-12) {
          if (p.q < hull[hull.length - 1].q - 1e-12) {
            hull[hull.length - 1] = p;
            bestQ = p.q;
          }
          continue;
        }
        if (p.q < bestQ - 1e-12) {
          hull.push(p);
          bestQ = p.q;
        }
      }
      return hull;
    }
    function interpBpwAtKlJs(hull, klVal) {
      if (hull.length < 2 || !isNum(klVal) || klVal <= 0) return null;
      if (klVal > hull[0].q + 1e-12 || klVal < hull[hull.length - 1].q - 1e-12) return null;
      const logK = Math.log(Math.max(klVal, 1e-12));
      for (let i = 0; i < hull.length - 1; i++) {
        const p0 = hull[i], p1 = hull[i + 1];
        if (p1.q - 1e-12 <= klVal && klVal <= p0.q + 1e-12) {
          if (Math.abs(p0.q - p1.q) < 1e-12) return p0.x;
          const lk0 = Math.log(Math.max(p0.q, 1e-12));
          const lk1 = Math.log(Math.max(p1.q, 1e-12));
          const t = (logK - lk0) / (lk1 - lk0);
          return p0.x + t * (p1.x - p0.x);
        }
      }
      return null;
    }
    let _frontierCacheKey = "";
    let _frontierCacheMap = null;
    function computeActiveFrontierMap(useFullScope = false) {
      const scopeTag = (!useFullScope && state.scopeMode === "sweet") ? "sweet" : "all";
      if (state.qualityMode === "macro" && scopeTag === "all") return null;
      const arms = (RAW && RAW.arms) || [];
      const key = `${state.sizeMode}|${state.qualityMode}|${scopeTag}|${arms.length}`;
      if (_frontierCacheKey === key && _frontierCacheMap) return _frontierCacheMap;
      const out = new Map();
      const groups = new Map();
      for (const a of arms) {
        if (a.is_primary_ranked === false || (a.scoring_mode || "exact_full_vocab") !== "exact_full_vocab") continue;
        if (scopeTag === "sweet" && !inSweetSpot(a)) continue;
        const s = primarySlice(a);
        const qv = qualityKlVal(s);
        if (!s || !isNum(qv)) continue;
        const gKey = `${a.family_key}|${a.scoring_mode || "exact_full_vocab"}|${a.is_full_10_domain !== false}`;
        if (!groups.has(gKey)) groups.set(gKey, []);
        groups.get(gKey).push({ arm: a, q: Number(qv) });
      }
      for (const grp of groups.values()) {
        let useBpw = true;
        const pts = [];
        if (state.sizeMode === "total") {
          const allTotBpw = grp.every(it => isNum(totalBpwVal(it.arm)));
          const allTotGib = grp.every(it => isNum(sizeVal(it.arm, "total")));
          if (!allTotBpw && !allTotGib) continue;
          useBpw = allTotBpw;
          for (const it of grp) {
            const xv = useBpw ? totalBpwVal(it.arm) : sizeVal(it.arm, "total");
            if (isNum(xv)) pts.push({ slug: it.arm.slug, x: Number(xv), q: it.q });
          }
        } else {
          for (const it of grp) {
            const xv = gpuBpwVal(it.arm);
            if (isNum(xv)) pts.push({ slug: it.arm.slug, x: Number(xv), q: it.q });
          }
        }
        const fullHull = extractParetoHullJs(pts);
        for (let idx = 0; idx < pts.length; idx++) {
          const p = pts[idx];
          const isPar = fullHull.some(h => Math.abs(p.x - h.x) <= 1e-12 && Math.abs(p.q - h.q) <= 1e-12);
          let refBpw = null, deltaBpw = null;
          if (useBpw) {
            const refHull = isPar ? extractParetoHullJs(pts.filter((_, j) => j !== idx)) : fullHull;
            const bRef = interpBpwAtKlJs(refHull, p.q);
            if (bRef !== null) {
              refBpw = Math.round(bRef * 1000) / 1000;
              deltaBpw = Math.round((bRef - p.x) * 1000) / 1000;
            }
          }
          out.set(p.slug, { isPareto: isPar, refBpw, deltaBpw });
        }
      }
      _frontierCacheKey = key;
      _frontierCacheMap = out;
      return out;
    }
    function isParetoActive(arm, s, useFullScope = false) {
      if (!s) return false;
      const scopeTag = (!useFullScope && state.scopeMode === "sweet") ? "sweet" : "all";
      if ((state.qualityMode !== "macro" || scopeTag === "sweet") && arm && arm.slug) {
        const fmap = computeActiveFrontierMap(useFullScope);
        const hit = fmap && fmap.get(arm.slug);
        return Boolean(hit && hit.isPareto);
      }
      if (state.sizeMode === "total") {
        if (typeof s.is_pareto_total === "boolean") return s.is_pareto_total;
        return s.is_pareto_optimal === true;
      }
      if (typeof s.is_pareto_vram === "boolean") return s.is_pareto_vram;
      return s.is_pareto_optimal === true;
    }
    function activeDeltaBpw(arm, s, useFullScope = false) {
      if (!s) return null;
      const scopeTag = (!useFullScope && state.scopeMode === "sweet") ? "sweet" : "all";
      if ((state.qualityMode !== "macro" || scopeTag === "sweet") && arm && arm.slug) {
        const fmap = computeActiveFrontierMap(useFullScope);
        const hit = fmap && fmap.get(arm.slug);
        return (hit && isNum(hit.deltaBpw)) ? Number(hit.deltaBpw) : null;
      }
      if (state.sizeMode === "total" && Object.prototype.hasOwnProperty.call(s, "delta_bpw_eq_total")) {
        return isNum(s.delta_bpw_eq_total) ? Number(s.delta_bpw_eq_total) : null;
      }
      if (state.sizeMode === "vram" && Object.prototype.hasOwnProperty.call(s, "delta_bpw_eq_vram")) {
        return isNum(s.delta_bpw_eq_vram) ? Number(s.delta_bpw_eq_vram) : null;
      }
      return isNum(s.delta_bpw_eq) ? Number(s.delta_bpw_eq) : null;
    }
    function activeRefBpw(arm, s, useFullScope = false) {
      if (!s) return null;
      const scopeTag = (!useFullScope && state.scopeMode === "sweet") ? "sweet" : "all";
      if ((state.qualityMode !== "macro" || scopeTag === "sweet") && arm && arm.slug) {
        const fmap = computeActiveFrontierMap(useFullScope);
        const hit = fmap && fmap.get(arm.slug);
        return (hit && isNum(hit.refBpw)) ? Number(hit.refBpw) : null;
      }
      if (state.sizeMode === "total" && Object.prototype.hasOwnProperty.call(s, "ref_bpw_at_kl_total")) {
        return isNum(s.ref_bpw_at_kl_total) ? Number(s.ref_bpw_at_kl_total) : null;
      }
      if (state.sizeMode === "vram" && Object.prototype.hasOwnProperty.call(s, "ref_bpw_at_kl_vram")) {
        return isNum(s.ref_bpw_at_kl_vram) ? Number(s.ref_bpw_at_kl_vram) : null;
      }
      return isNum(s.ref_bpw_at_kl) ? Number(s.ref_bpw_at_kl) : null;
    }
    function exclRmKl(s) {
      if (!s) return null;
      if (isNum(s.macro_excl_realmark_kl)) return Number(s.macro_excl_realmark_kl);
      if (s.by_domain && typeof s.by_domain === "object") {
        const vals = Object.entries(s.by_domain)
          .filter(([dk, dv]) => dk !== "realmark_sessions" && dv && isNum(dv.mean_kl))
          .map(([, dv]) => Number(dv.mean_kl));
        if (vals.length) return vals.reduce((acc, x) => acc + x, 0) / vals.length;
      }
      return null;
    }
    function exclRmFid(s) {
      if (!s) return null;
      if (isNum(s.fidelity_excl_realmark_pct)) return Number(s.fidelity_excl_realmark_pct);
      const kl = exclRmKl(s);
      return kl !== null ? 100 * Math.exp(-kl) : null;
    }
    function qualityKlVal(s) {
      if (!s) return null;
      if (state.qualityMode === "nkl") return isNum(s.nkl) ? Number(s.nkl) : null;
      if (state.qualityMode === "excl_rm") return exclRmKl(s);
      return isNum(s.macro_all_kl) ? Number(s.macro_all_kl) : null;
    }
    function qualityFidVal(s) {
      if (!s) return null;
      if (state.qualityMode === "excl_rm") return exclRmFid(s);
      if (state.qualityMode === "nkl") return isNum(s.nkl) ? 100 * Math.exp(-Number(s.nkl)) : null;
      return isNum(s.fidelity_pct) ? Number(s.fidelity_pct) : null;
    }
    function isNulledLegacyCvar(s) {
      if (!s || isNum(s.cvar5_kl)) return false;
      const m = String(s.cvar5_method || "").toLowerCase();
      return Boolean(m && (m.includes("legacy") || m.startsWith("row_")));
    }
    function rankGroup(arm) {
      if ((arm.scoring_mode || "exact_full_vocab") !== "exact_full_vocab") return 3;
      if (arm.is_full_10_domain === false) return 2;
      if (arm.has_full) return 0;
      return 1;
    }
    function fmtNum(v, d = 5) { return isNum(v) ? Number(v).toFixed(d) : "-"; }
    function fmtKl(v) {
      if (!isNum(v)) return "-";
      const n = Number(v);
      return n.toFixed(n < 0.001 ? 5 : (n < 0.1 ? 4 : 3));
    }
    function fmtFid(v) { return isNum(v) ? `${Number(v).toFixed(2)}%` : "-"; }
    function fmtPct3(v) { return isNum(v) ? `${(Number(v) * 100).toFixed(3)}%` : "-"; }
    function fmtSignedPct(v, d = 2) { const n = Number(v); return `${n >= 0 ? "+" : ""}${n.toFixed(d)}%`; }
    function fmtSigned(v, d = 2) { const n = Number(v); return `${n >= 0 ? "+" : ""}${n.toFixed(d)}`; }
    function fmtGib(v, d = 1) { return isNum(v) ? `${Number(v).toFixed(d)} GiB` : "-"; }
    function fmtTokensCompact(n) {
      if (!isNum(n) || Number(n) <= 0) return "-";
      const v = Number(n);
      if (v >= 1000000) return `${(v / 1000000).toFixed(v >= 100000000 ? 0 : (v >= 10000000 ? 1 : 2))}M`;
      if (v >= 1000) return `${(v / 1000).toFixed(1)}K`;
      return String(Math.round(v));
    }
    function fmtScoreClass(kl) {
      if (kl === null || kl === undefined) return "";
      if (kl <= 0.04) return "score-hi";
      if (kl <= 0.10) return "score-mid";
      return "score-lo";
    }
    function fmtBadgeClass(fmtLabel) {
      const u = String(fmtLabel || "").toUpperCase();
      if (u === "EXLR8") return "fmt-badge fmt-exlr8";
      if (u === "FP8" || u === "NVFP4" || u === "BF16" || u === "FP8/FP4" || u === "FP8+MXFP4") return "fmt-badge fmt-fp8";
      return "fmt-badge";
    }
    function bmClass(st) {
      const s = String(st || "N/A").toUpperCase();
      if (s === "OK") return "bm-ok";
      if (s === "BASE") return "bm-base";
      if (s === "WATCH") return "bm-watch";
      if (s === "ALARM" || s === "FLAG" || s === "FAIL" || s === "ALERT") return "bm-flag";
      return "bm-na";
    }
    function domColor(kl) {
      if (kl <= 0.04) return "var(--good)";
      if (kl <= 0.08) return "var(--amber)";
      if (kl <= 0.14) return "var(--ember)";
      return "var(--bad)";
    }
    function makersNamed() {
      return Boolean(state.makers) && state.makers.size > 0 && state.makers.size <= MODEL_PALETTE.length;
    }
    function providerColor(prov) {
      /* A short maker selection gets one distinct color each; the hash below can give two makers the same color.
         Start at 1: color 0 is the orange of the frontier line. */
      if (makersNamed() && state.makers.has(prov)) return MODEL_PALETTE[([...state.makers].indexOf(prov) + 1) % MODEL_PALETTE.length];
      let h = 0;
      const s = String(prov || "");
      for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
      return PROVIDER_PALETTE[h % PROVIDER_PALETTE.length];
    }
    const X_SVG = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z"/></svg>`;
    const QM_SITE_FALLBACK = "https://kindlingai.github.io/quantmark/";
    function shareBaseUrl() {
      if (window.location.protocol === "http:" || window.location.protocol === "https:") {
        return window.location.origin + window.location.pathname;
      }
      return QM_SITE_FALLBACK;
    }
    function xIntentUrl(text, url) {
      return `https://x.com/intent/tweet?text=${encodeURIComponent(text)}&url=${encodeURIComponent(url)}`;
    }
    function xBtnInner(label) {
      return `${X_SVG}<span class="x-lbl">${esc(label)}</span>`;
    }
    function quantHash(slug, tab, vsSlug) {
      let h = `#quant=${encodeURIComponent(slug)}`;
      if (tab && tab !== "domains") h += `&tab=${encodeURIComponent(tab)}`;
      if (tab === "compare" && vsSlug) h += `&vs=${encodeURIComponent(vsSlug)}`;
      return h + viewHash();
    }
    function syncDrawerHash() {
      if (!state.activeSlug) return;
      const next = quantHash(state.activeSlug, state.drawerTab, state.compareSlug);
      if (window.location.hash !== next) window.history.replaceState(null, "", next);
    }
    function armShareText(arm) {
      const s = primarySlice(arm);
      const fam = arm.family_display || arm.family_short || "";
      const name = arm.display_label || arm.arm;
      const parts = [];
      if (s && isNum(s.fidelity_pct)) parts.push(`${Number(s.fidelity_pct).toFixed(2)}% fidelity (KL ${Number(s.macro_all_kl).toFixed(5)})`);
      const sz = sizeVal(arm);
      if (sz !== null) parts.push(`${sz.toFixed(1)} GiB ${state.sizeMode === "total" ? "total" : "VRAM"}`);
      const bpw = activeBpwVal(arm);
      if (bpw !== null) parts.push(`${bpw.toFixed(2)} ${state.sizeMode === "total" ? "total" : "GPU"} bpw`);
      const fr = isParetoActive(arm, s) ? ` · Pareto frontier (${state.sizeMode === "total" ? "Total" : "VRAM"}, ${qualityModeLbl()})` : "";
      return `${fam} · ${name} on QuantMark: ${parts.join(" · ")}${fr}.`;
    }
    function compareShareText(arm, peer, s, ps, klDeltaPct, wins, total, incomparable, rcpt, forwardDiff, reverseDiff) {
      const fam = arm.family_display || arm.family_short || "";
      const aName = arm.display_label || arm.arm;
      const bName = peer.display_label || peer.arm;
      if (incomparable) {
        return `QuantMark side-by-side (${fam}): ${aName} vs ${bName}.`;
      }
      const dTxt = klDeltaPct !== null ? `${fmtSignedPct(klDeltaPct)} macro KL` : "";
      let ciPart = "";
      if (forwardDiff && Array.isArray(forwardDiff.ci95_rel_pct) && forwardDiff.ci95_rel_pct.length === 2) {
        ciPart = ` (95% CI [${fmtSignedPct(forwardDiff.ci95_rel_pct[0])}, ${fmtSignedPct(forwardDiff.ci95_rel_pct[1])}])`;
      } else if (reverseDiff) {
        const inv = invertRelPctCi(reverseDiff.ci95_rel_pct_raw || reverseDiff.ci95_rel_pct);
        if (inv) ciPart = ` (95% CI [${fmtSignedPct(inv[0])}, ${fmtSignedPct(inv[1])}])`;
      }
      const winPart = total ? `, ${wins}/${total} domains better` : "";
      const aFid = s && isNum(s.fidelity_pct) ? `${Number(s.fidelity_pct).toFixed(2)}%` : "";
      const bFid = ps && isNum(ps.fidelity_pct) ? `${Number(ps.fidelity_pct).toFixed(2)}%` : "";
      const fidNote = (aFid && bFid) ? ` (${aFid} vs ${bFid})` : "";
      return `QuantMark comparison (${fam}): ${aName} vs ${bName}${fidNote}${dTxt ? ` · ${dTxt}${ciPart}` : ""}${winPart}.`;
    }
    function receiptShareText(d, cand, base) {
      const fam = d.family_display || cand.family_display || "";
      const ci = Array.isArray(d.ci95_rel_pct) && d.ci95_rel_pct.length === 2
        ? `95% CI [${fmtSignedPct(d.ci95_rel_pct[0])}, ${fmtSignedPct(d.ci95_rel_pct[1])}]`
        : "";
      const delta = isNum(d.delta_rel_pct) ? `${fmtSignedPct(d.delta_rel_pct)} macro KL` : "";
      const doms = (isNum(d.domains_sig_won) && isNum(d.domains_total)) ? `${d.domains_sig_won}/${d.domains_total} domains sig. won` : "";
      const bits = [delta, ci, doms].filter(Boolean).join(" · ");
      return `QuantMark paired receipt (${d.verdict || "COMPARE"}): ${fam} - ${cand.display_label || cand.arm} vs ${base.display_label || base.arm}${bits ? ` · ${bits}` : ""}.`;
    }
    function familyShareText(cur, arms, fids) {
      const range = fids.length ? ` (${Math.min(...fids).toFixed(1)}-${Math.max(...fids).toFixed(1)}% fidelity)` : "";
      return `${cur.display_name} on QuantMark: ${arms.length} quants scored token-for-token against ${cur.teacher_precision} teacher${range}.`;
    }
    function tierHtml(a, showVerified = false) {
      if (a.trust_tier === "verified") {
        return showVerified ? `<span class="badge-tier tier-verified" data-tip="trust_verified">Verified</span>` : "";
      }
      return `<span class="badge-tier tier-community" data-tip="trust_community">Community</span>`;
    }
    function frontierBadgeHtml(a, fullPill = false) {
      const s = primarySlice(a);
      if (!isParetoActive(a, s)) return "";
      const scopeTxt = `${state.sizeMode === "total" ? "Total GiB / Total BPW" : "GPU VRAM / GPU BPW"} Pareto frontier (${qualityModeLbl()})`;
      if (fullPill) {
        return `<span class="frontier-badge" data-tip="pareto" data-tip-extra="${esc(scopeTxt)}" data-pareto-scope="${esc(state.sizeMode)}" data-pareto-qmode="${esc(state.qualityMode)}">&#9670; Frontier</span>`;
      }
      return `<span class="frontier-badge frontier-inline" data-tip="pareto" data-tip-extra="${esc(scopeTxt)}" data-pareto-scope="${esc(state.sizeMode)}" data-pareto-qmode="${esc(state.qualityMode)}" title="${esc(scopeTxt)}" aria-label="Pareto frontier">&#9670;</span>`;
    }
    function pinBadgeHtml(arm) {
      return arm.is_pinned === false
        ? `<span class="pin-badge" data-tip="hf_pin">Unpinned</span>`
        : "";
    }
    function footprintScopeBadgeHtml(arm) {
      const scopes = arm.footprint_scopes || {};
      const dec = scopes.decoder_only;
      const fullEng = scopes.full_with_engram;
      const scope = String(arm.footprint_scope || "").trim().toLowerCase();
      if (scope !== "decoder_only" && scope !== "full_with_engram" && !fullEng) return "";
      const parts = [];
      if (dec) {
        parts.push(`Decoder-only: ${dec.disk_size_gib != null ? Number(dec.disk_size_gib).toFixed(1) + " GiB" : "-"} / ${dec.effective_bpw != null ? Number(dec.effective_bpw).toFixed(2) + " bpw" : "-"}`);
      } else if (scope === "decoder_only" && arm.disk_size_gib != null) {
        parts.push(`Decoder-only: ${Number(arm.disk_size_gib).toFixed(1)} GiB`);
      }
      if (fullEng) {
        parts.push(`Full w/ Engram: ${fullEng.disk_size_gib != null ? Number(fullEng.disk_size_gib).toFixed(1) + " GiB" : "-"} / ${fullEng.effective_bpw != null ? Number(fullEng.effective_bpw).toFixed(2) + " bpw" : "-"}`);
      }
      const badgeLabel = scope === "decoder_only" ? "Decoder-only" : "Full w/ Engram";
      return `<div class="scope-badge" data-tip="footprint_scope" data-tip-extra="${esc(parts.join(" | "))}">${esc(badgeLabel)}</div>`;
    }
    function scoringModeBadgeHtml(arm) {
      if ((arm.scoring_mode || "exact_full_vocab") !== "exact_full_vocab") {
        return `<span class="mode-badge" data-tip="scoring_mode" data-tip-extra="Top-K API lower bound (${esc(arm.kl_mode || "topk")}); ranked separately from exact full-vocab runs.">Top-K LB</span>`;
      }
      if (arm.is_full_10_domain === false) {
        return `<span class="mode-badge" data-tip="domains_10" data-tip-extra="Partial domain coverage (${arm.domains_count || 0}/10 domains); ranked separately from full 10-domain runs.">Partial ${arm.domains_count || 0}/10</span>`;
      }
      return "";
    }
    function baseBadgeHtml(arm) {
      if (arm && arm.is_official_base === true) {
        return `<span class="base-badge" data-tip="official_base" tabindex="0">Base</span>`;
      }
      return "";
    }
    function belowFloorBadgeHtml(arm, ev) {
      if (ev && ev.isBelowFloorFallback) {
        return ` <span class="warn-badge" data-tip="below_sweet_floor" tabindex="0">&lt;80%</span>`;
      }
      return "";
    }
    function actQuantBadgeHtml(arm) {
      const aq = String(arm.activation_quant || "");
      if (/^w4a[48]/i.test(aq)) {
        return `<span class="warn-badge" data-tip="act_quant_w4a4" tabindex="0">${esc(aq)}</span>`;
      }
      return "";
    }
    function qatBadgeHtml(arm) {
      if (arm.is_qat === true) {
        return `<span class="warn-badge" data-tip="qat_disclosure" tabindex="0">QAT (retrained)</span>`;
      }
      return "";
    }
    function qatDrawerNoticeHtml(arm) {
      if (arm.is_qat !== true) return "";
      return `<div class="qat-notice" data-tip="qat_disclosure" tabindex="0"><strong>QAT (retrained - non-comparable to PTQ KL):</strong> This checkpoint underwent Quantization-Aware Training, shifting its distribution from the unmodified base teacher. Compare QAT runs separately from pure PTQ KL scores.</div>`;
    }
    function metricVal(a, key) {
      const s = primarySlice(a);
      if (key === "size") return sizeVal(a);
      if (key === "cvar") return s && isNum(s.cvar5_kl) ? Number(s.cvar5_kl) : null;
      if (key === "long") return s && isNum(s.long_32k_kl) ? Number(s.long_32k_kl) : null;
      if (key === "proc") return a.proc && isNum(a.proc.macro_all_kl) ? Number(a.proc.macro_all_kl) : null;
      if (key === "bm") {
        if (!s) return null;
        if (isNum(s.benchmax_did_pct)) return Number(s.benchmax_did_pct);
        return isNum(s.benchmax_ratio) ? (Number(s.benchmax_ratio) - 1.0) * 100.0 : null;
      }
      return qualityKlVal(s);
    }
    function posDecayPct(s) {
      const pb = s && s.by_pos_bucket;
      if (!pb) return null;
      const a = pb["0_512"], b = pb["8192_plus"];
      if (!a || !b || !isNum(a.mean_kl) || !isNum(b.mean_kl) || Number(a.mean_kl) <= 0) return null;
      return (Number(b.mean_kl) / Number(a.mean_kl) - 1) * 100;
    }
    function posSpark(s, w = 58, h = 20) {
      const pb = s && s.by_pos_bucket;
      if (!pb) return "";
      const vals = POS_BUCKETS.map(([k]) => (pb[k] && isNum(pb[k].mean_kl)) ? Number(pb[k].mean_kl) : null);
      const have = vals.filter(v => v !== null);
      if (have.length < 2) return "";
      const v0 = vals[0] !== null ? vals[0] : have[0];
      if (!(v0 > 0)) return "";
      const rel = vals.map(v => v === null ? null : v / v0 - 1);
      const m = Math.max(0.25, ...rel.filter(r => r !== null).map(r => Math.abs(r)));
      const pts = [];
      rel.forEach((r, i) => {
        if (r === null) return;
        const x = 3 + i * (w - 6) / (POS_BUCKETS.length - 1);
        const y = h / 2 - (r / m) * (h / 2 - 3);
        pts.push([x, y]);
      });
      const tip = POS_BUCKETS.map(([, l], i) => `${l}: ${vals[i] === null ? "-" : fmtKl(vals[i])}`).join(" · ");
      return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><title>${esc("KL by context position: " + tip)}</title>`
        + `<line class="spark-base" x1="2" y1="${h / 2}" x2="${w - 2}" y2="${h / 2}" stroke-dasharray="2,2" stroke-width="1"/>`
        + `<polyline points="${pts.map(p => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ")}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>`
        + pts.map(p => `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="1.9" fill="currentColor"/>`).join("") + `</svg>`;
    }
    /* ---------- Memory footprint: GPU VRAM (default) vs Total (VRAM + System RAM offload) ---------- */
    function memOf(a) {
      const d = isNum(a.disk_size_gib) ? Number(a.disk_size_gib) : null;
      const vram = isNum(a.gpu_vram_gib) ? Number(a.gpu_vram_gib) : d;
      const ram = isNum(a.ram_offload_gib) ? Math.max(0, Number(a.ram_offload_gib)) : 0;
      const total = isNum(a.total_footprint_gib) ? Number(a.total_footprint_gib) : (vram !== null ? vram + ram : null);
      return { vram, ram, total, note: ram > 0 ? String(a.offload_note || "System RAM offload") : "", recorded: isNum(a.gpu_vram_gib) && a.vram_split_recorded !== false };
    }
    function sizeVal(a, mode = state.sizeMode) {
      const m = memOf(a);
      return mode === "total" ? m.total : m.vram;
    }
    function offloadShort(note) {
      const s = String(note || "").trim();
      if (!s) return "offload";
      if (/\bple\b|per-layer/i.test(s)) return "PLE";
      if (/\bengram\b/i.test(s)) return "Engram";
      const i = s.indexOf(" in ");
      const head = i > 0 ? s.slice(0, i) : s;
      return head.length > 24 ? head.slice(0, 23).trimEnd() + "..." : head;
    }
    function memSummary(a, d = 1) {
      const m = memOf(a);
      if (m.vram === null) return "-";
      const offKind = isNvmeStreamedOffload(a) ? "NVMe" : "RAM";
      return m.ram > 0
        ? `${m.vram.toFixed(d)} GiB VRAM + ${m.ram.toFixed(d)} GiB ${offKind} (${offloadShort(m.note)})`
        : `${m.vram.toFixed(d)} GiB VRAM`;
    }
    function memTitle(a) {
      const m = memOf(a);
      if (m.vram === null) return "";
      if (m.ram > 0) {
        if (isNvmeStreamedOffload(a)) {
          return `${m.vram.toFixed(3)} GiB GPU VRAM + ${m.ram.toFixed(3)} GiB NVMe-streamed Engram (does not consume GPU VRAM or unified RAM) = ${m.total.toFixed(3)} GiB total storage`;
        }
        return `${m.vram.toFixed(3)} GiB GPU VRAM + ${m.ram.toFixed(3)} GiB System RAM (${m.note}) = ${m.total.toFixed(3)} GiB total`;
      }
      return m.recorded ? `${m.vram.toFixed(3)} GiB GPU VRAM, no System RAM offload` : `${m.vram.toFixed(2)} GiB on-disk size (no VRAM / RAM split recorded)`;
    }
    function presetById(id) { return HW_PRESETS.find(x => x.id === id) || HW_PRESETS[0]; }
    function presetBySlug(slug) {
      const norm = String(slug || "").trim().toLowerCase();
      return HW_PRESETS.find(x => x.slug === norm || x.id.toLowerCase() === norm) || null;
    }
    function parseHardwareParam(raw) {
      if (!raw) return null;
      const s = String(raw).trim().toLowerCase().replace(/\s+/g, "");
      if (!s) return null;
      const aliases = {
        "rtx5090": "1x32", "5090": "1x32", "rtx4090": "1x24", "4090": "1x24", "3090": "1x24",
        "rtx4080": "1x16", "5080": "1x16", "pro6000": "1x96", "2xpro6000": "2x96",
        "spark": "1x128", "1xspark": "1x128", "2xspark": "2x128", "2xsparks": "2x128",
        "4xspark": "4x128", "4xsparks": "4x128", "6xspark": "6x128", "6xsparks": "6x128",
        "8xspark": "8x128", "8xsparks": "8x128",
      };
      if (aliases[s]) return { presetId: aliases[s], customGb: null, unified: null };
      const exact = presetBySlug(s.replace(/-(gpu|vram|unified)$/i, ""));
      const wantUni = /unified|spark/i.test(s);
      const wantGpu = /gpu|vram/i.test(s);
      if (exact && exact.id !== "any") {
        if ((wantUni && exact.kind === "gpu") || (wantGpu && exact.kind === "unified")) {
          return { presetId: null, customGb: exact.totalGib, unified: wantUni };
        }
        return { presetId: exact.id, customGb: null, unified: exact.kind === "unified" };
      }
      const m = s.match(/^(\d+(?:\.\d+)?)(?:gb|gib)?(?:-(gpu|vram|unified))?$/i);
      if (m) {
        const gb = Number(m[1]);
        if (Number.isFinite(gb) && gb >= 4 && gb <= 4096) {
          const kind = m[2] ? m[2].toLowerCase() : null;
          const bySize = HW_PRESETS.find(p => p.totalGib === gb && (!kind || (kind === "unified" ? p.kind === "unified" : p.kind === "gpu")));
          if (bySize) return { presetId: bySize.id, customGb: null, unified: bySize.kind === "unified" };
          return { presetId: null, customGb: gb, unified: kind === "unified" };
        }
      }
      return null;
    }
    function rigSpec() {
      if (isHardwareMode()) {
        if (state.customVram !== null) {
          const totalGib = Number(state.customVram);
          const unified = Boolean(state.unified);
          const calc = customRigBudget(totalGib, unified);
          const ram = unified ? null : state.customRam;
          const label = `${totalGib} GB ${unified ? "Unified" : "GPU"}`;
          const slug = `${totalGib}gb${unified ? "-unified" : ""}`;
          return {
            cap: calc.budgetGib, budgetGib: calc.budgetGib, totalGib, kvGib: calc.reserveGib,
            reserveGib: calc.reserveGib, ramClassGb: calc.ramClassGb, ram, unified,
            kind: unified ? "unified" : "gpu", preset: null, label, slug, color: "#FFC24A",
          };
        }
        let p = presetById(state.hwBrowsePreset);
        if (!p || p.id === "any") p = presetById("1x32");
        const unified = p.kind === "unified";
        return {
          cap: p.budgetGib, budgetGib: p.budgetGib, totalGib: p.totalGib, kvGib: p.reserveGib,
          reserveGib: p.reserveGib, ramClassGb: p.ramClassGb, ram: unified ? null : state.customRam,
          unified, kind: p.kind, preset: p, label: p.label, slug: p.slug, color: p.color,
        };
      }
      const p = presetById(state.hwPreset);
      const custom = state.customVram !== null;
      const unified = custom ? state.unified : (p.kind === "unified" || (p.kind === null && state.unified));
      if (!custom && p.id === "any" && state.customRam === null) return null;
      if (custom) {
        const calc = customRigBudget(state.customVram, unified);
        return {
          cap: calc.budgetGib, budgetGib: calc.budgetGib, totalGib: state.customVram, kvGib: calc.reserveGib,
          reserveGib: calc.reserveGib, ramClassGb: calc.ramClassGb, ram: unified ? null : state.customRam,
          unified, kind: unified ? "unified" : "gpu", preset: null, label: `${state.customVram} GB ${unified ? "Unified" : "GPU"}`, slug: `${state.customVram}gb`, color: "#FFC24A",
        };
      }
      if (p.id === "any") {
        return {
          cap: null, budgetGib: null, totalGib: null, kvGib: null, reserveGib: null, ramClassGb: null,
          ram: unified ? null : state.customRam, unified, kind: unified ? "unified" : "gpu",
          preset: null, label: `${state.customRam} GiB RAM`, slug: "any", color: "#A39A8C",
        };
      }
      return {
        cap: p.budgetGib, budgetGib: p.budgetGib, totalGib: p.totalGib, kvGib: p.reserveGib,
        reserveGib: p.reserveGib, ramClassGb: p.ramClassGb, ram: unified ? null : state.customRam,
        unified, kind: p.kind, preset: p, label: p.label, slug: p.slug, color: p.color,
      };
    }
    function rigLabel(rig) {
      if (!rig) return "";
      if (rig.unified) return `${rig.budgetGib.toFixed(1)} GiB usable shared pool (128K min ctx)`;
      const v = rig.budgetGib !== null ? `${rig.budgetGib.toFixed(1)} GiB usable VRAM (128K min ctx)` : "any VRAM";
      const rTxt = rig.ram !== null ? ` + <=${rig.ram} GiB RAM` : (rig.ramClassGb ? ` · ${rig.ramClassGb} GB RAM class` : "");
      return v + rTxt;
    }
    function kvHeadroomGib(a, rig) {
      if (!rig || !isNum(rig.budgetGib)) return null;
      const used = runtimeFootprintGib(a, rig.unified);
      if (used === null) return null;
      return Math.max(0, Number(rig.budgetGib) - used);
    }
    // false = does not fit; "vram" = fits in GPU VRAM (>=128K); "off" = VRAM fits + host RAM fits; "uni" = fits unified pool (>=128K)
    function rigFit(a, rig, allowBelowFloorFallback = false) {
      if (!rig) return null;
      const m = memOf(a);
      const nvme = isNvmeStreamedOffload(a);
      if (rig.budgetGib === null) {
        if (!rig.unified && rig.ram !== null && !nvme && m.ram > rig.ram + 1e-9) return false;
        return (m.ram > 0 && !nvme) ? "off" : "vram";
      }
      const ev = tierEvaluation(a, rig, rig.ram, allowBelowFloorFallback);
      if (!ev.qualifies) return false;
      if (rig.unified) return "uni";
      return (m.ram > 0 && !nvme) ? "off" : "vram";
    }
    let _hwFbCacheKey = "";
    let _hwFbCacheSet = null;
    function hardwareFallbackSlugsForRig(rig, ignoreScopeMode = false) {
      if (!RAW || !rig || rig.budgetGib === null) return new Set();
      if (!ignoreScopeMode && state.scopeMode !== "sweet") return new Set();
      const arms = RAW.arms || [];
      const key = `${rig.slug}|${rig.budgetGib}|${rig.ram}|${rig.unified}|${state.qualityMode}|${ignoreScopeMode ? "any" : state.scopeMode}|${arms.length}`;
      if (_hwFbCacheKey === key && _hwFbCacheSet) return _hwFbCacheSet;
      const out = new Set();
      const famsWithSweet = new Set();
      for (const a of arms) {
        if (!(inSweetSpot(a, modelMetaByKey(a.family_key)) || a.is_official_base === true)) continue;
        if (tierEvaluation(a, rig, rig.ram, false, true).qualifies) famsWithSweet.add(a.family_key);
      }
      for (const a of arms) {
        if (famsWithSweet.has(a.family_key) || !isEligibleNearFloorFallbackArm(a)) continue;
        const ev = tierEvaluation(a, rig, rig.ram, true, true);
        if (ev.qualifies && ev.isBelowFloorFallback) out.add(a.slug);
      }
      _hwFbCacheKey = key;
      _hwFbCacheSet = out;
      return out;
    }
    function fitPillHtml(a, precomputedFbSlugs = null) {
      const rig = rigSpec();
      if (!rig) return "";
      const fbSet = precomputedFbSlugs || (isHardwareMode() ? hardwareFallbackSlugsForRig(rig) : null);
      const allowFb = Boolean(fbSet && fbSet.has(a.slug));
      const f = rigFit(a, rig, allowFb);
      if (!f) return "";
      const m = memOf(a);
      const nvme = isNvmeStreamedOffload(a);
      const ev = rig.budgetGib !== null ? tierEvaluation(a, rig, rig.ram, allowFb) : null;
      const ctxPart = ev && ev.maxCtx !== null ? ` · ${fmtCtxTokens(ev.maxCtx)} ctx` : "";
      const kvLeft = kvHeadroomGib(a, rig);
      const kvTxt = kvLeft !== null ? ` · ${kvLeft.toFixed(1)} GiB KV left` : "";
      const nvmeNote = (nvme && m.ram > 0) ? `; ${m.ram.toFixed(1)} GiB Engram streamed from NVMe` : "";
      if (f === "vram") return `<span class="fit-pill fit-vram" title="${esc(`Fits ${rig.label} (${rigLabel(rig)})${kvLeft !== null ? `, ${kvLeft.toFixed(1)} GiB KV free` : ""}${nvmeNote}`)}">Fits VRAM${esc(ctxPart || kvTxt)}</span>`;
      if (f === "off") return `<span class="fit-pill fit-off" title="${esc(`GPU VRAM fits (${m.vram.toFixed(1)} GiB); needs ${m.ram.toFixed(1)} GiB host RAM (${m.note})${kvLeft !== null ? `, ${kvLeft.toFixed(1)} GiB KV free` : ""}`)}">VRAM + ${m.ram.toFixed(1)} GiB RAM${esc(ctxPart || kvTxt)}</span>`;
      if (f === "uni") return `<span class="fit-pill fit-uni" title="${esc(`${nvme ? `Decoder ${m.vram.toFixed(1)} GiB` : `Total ${m.total.toFixed(1)} GiB`} fits ${rigLabel(rig)}${kvLeft !== null ? `, ${kvLeft.toFixed(1)} GiB KV free` : ""}${nvmeNote}`)}">Fits unified${esc(ctxPart || kvTxt)}</span>`;
      return "";
    }
    function familyArms(familyKey) {
      if (!RAW || !familyKey) return [];
      return (RAW.arms || []).filter(a => a.family_key === familyKey);
    }
    function modelArms() {
      return familyArms(state.model);
    }
    function hardwareAllFittingArms() {
      if (!RAW) return [];
      const rig = rigSpec();
      if (!rig) return [...(RAW.arms || [])];
      const fbSlugs = hardwareFallbackSlugsForRig(rig);
      return (RAW.arms || []).filter(a => rigFit(a, rig) !== false || fbSlugs.has(a.slug));
    }
    function activePoolArms() {
      if (!isHardwareMode()) return modelArms();
      const allFit = hardwareAllFittingArms();
      if (state.hwModelsSelected.size === 0) return allFit;
      return allFit.filter(a => state.hwModelsSelected.has(a.family_key));
    }
    function compareRank(a, b) {
      const g = rankGroup(a) - rankGroup(b);
      if (g !== 0) return g;
      return (metricVal(a, "kl") ?? 999) - (metricVal(b, "kl") ?? 999);
    }
    function filteredArms(ignoreScope = false, ignoreMakers = false, includeBaseInSweet = false) {
      const q = state.search.trim().toLowerCase();
      const rig = rigSpec();
      const pool = activePoolArms();
      const allowBase = Boolean(includeBaseInSweet || isHardwareMode());
      const hwFbSlugs = (isHardwareMode() && rig) ? hardwareFallbackSlugsForRig(rig) : null;
      const rows = pool.filter(a => {
        const isHwFb = Boolean(hwFbSlugs && hwFbSlugs.has(a.slug));
        if (!ignoreScope && state.scopeMode === "sweet" && !isHwFb && !inSweetSpot(a, modelMetaByKey(a.family_key)) && !(allowBase && a.is_official_base === true)) return false;
        if (state.format !== "ALL" && a.format_label !== state.format) return false;
        if (!ignoreMakers && state.makers && !state.makers.has(a.provider)) return false;
        if (state.tier !== "ALL" && a.trust_tier !== state.tier) return false;
        if (rig && !isHwFb && rigFit(a, rig) === false) return false;
        if (q) {
          const hay = `${a.display_label} ${a.arm} ${a.provider} ${a.format_label} ${a.family_display || ""} ${a.family_short || ""} ${a.family_key || ""} ${a.hf_repo || ""}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      const dir = state.sortDir === "asc" ? 1 : -1;
      const key = state.sortKey;
      rows.sort((a, b) => {
        if (key === "name") return dir * String(a.display_label || a.arm).localeCompare(String(b.display_label || b.arm));
        if (key === "model") return (dir * String(a.family_display || a.family_key || "").localeCompare(String(b.family_display || b.family_key || ""))) || compareRank(a, b);
        if (key === "qm") {
          const sa = (rig && rig.budgetGib !== null)
            ? tierEvaluation(a, rig, rig.ram).score
            : (bestFitTierEval(a)?.ev.score ?? -1);
          const sb = (rig && rig.budgetGib !== null)
            ? tierEvaluation(b, rig, rig.ram).score
            : (bestFitTierEval(b)?.ev.score ?? -1);
          if (Math.abs(sb - sa) > 1e-6) return dir * (sb - sa);
          return compareRank(a, b);
        }
        if (key === "kl") {
          const g = rankGroup(a) - rankGroup(b);
          if (g !== 0) return g;
          if (state.rankMode === "qmscore" && rig && rig.budgetGib !== null) {
            const sa = tierEvaluation(a, rig, rig.ram).score;
            const sb = tierEvaluation(b, rig, rig.ram).score;
            if (Math.abs(sb - sa) > 1e-6) return dir * (sb - sa);
          }
        }
        const va = metricVal(a, key), vb = metricVal(b, key);
        if (va === null && vb === null) return compareRank(a, b);
        if (va === null) return 1;
        if (vb === null) return -1;
        return (dir * (va - vb)) || compareRank(a, b);
      });
      return rows;
    }
    function receiptMatchesEndpoints(d, candArm, baseArm) {
      if (!d || !candArm || !baseArm) return false;
      const cm = candArm.scoring_mode || "exact_full_vocab";
      const bm = baseArm.scoring_mode || "exact_full_vocab";
      if (cm !== bm) return false;
      const slKey = d.slice === "fast" ? "fast" : "full";
      const cShaLive = candArm[`${slKey}_scorecard_sha256`] || "";
      const bShaLive = baseArm[`${slKey}_scorecard_sha256`] || "";
      if (d.candidate_score_sha256 && (!cShaLive || d.candidate_score_sha256 !== cShaLive)) return false;
      if (d.baseline_score_sha256 && (!bShaLive || d.baseline_score_sha256 !== bShaLive)) return false;
      const cs = candArm[slKey];
      const bs = baseArm[slKey];
      if (!cs || !bs) return false;
      if (d.cand_macro_kl != null) {
        const cLive = Number(cs.macro_all_kl);
        if (Math.abs(Number(d.cand_macro_kl) - cLive) > Math.max(1e-5, 1e-4 * Math.max(cLive, 1))) return false;
      }
      if (d.base_macro_kl != null) {
        const bLive = Number(bs.macro_all_kl);
        if (Math.abs(Number(d.base_macro_kl) - bLive) > Math.max(1e-5, 1e-4 * Math.max(bLive, 1))) return false;
      }
      return true;
    }
    function validReceipts() {
      if (!RAW) return [];
      const bySlug = new Map((RAW.arms || []).map(a => [a.slug, a]));
      return (RAW.paired_diffs || [])
        .map(d => ({ d, cand: bySlug.get(d.candidate_slug), base: bySlug.get(d.baseline_slug) }))
        .filter(r => r.cand && r.base && receiptMatchesEndpoints(r.d, r.cand, r.base));
    }
    function invertRelPctCi(ciRaw) {
      if (!Array.isArray(ciRaw) || ciRaw.length !== 2) return null;
      const lo = Number(ciRaw[0]), hi = Number(ciRaw[1]);
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
      const dLo = 1 + lo / 100, dHi = 1 + hi / 100;
      if (dLo <= 0 || dHi <= 0) return null;
      return [(100 / dHi) - 100, (100 / dLo) - 100];
    }
    function ciBarHtml(lo, hi, pt) {
      if (!isNum(lo) || !isNum(hi)) return "";
      lo = Number(lo); hi = Number(hi);
      const M = Math.max(Math.abs(lo), Math.abs(hi), isNum(pt) ? Math.abs(Number(pt)) : 0, 1) * 1.6;
      const pos = v => ((v + M) / (2 * M)) * 100;
      const cls = hi < 0 ? "ci-good" : (lo > 0 ? "ci-bad" : "ci-neu");
      return `<div class="ci-bar ${cls}" aria-hidden="true"><span class="ci-lbl ci-lbl-l">closer</span><span class="ci-lbl ci-lbl-r">further</span>`
        + `<span class="ci-zero" style="left:50%"></span>`
        + `<span class="ci-range" style="left:${pos(lo).toFixed(2)}%;width:${Math.max(0.6, pos(hi) - pos(lo)).toFixed(2)}%"></span>`
        + (isNum(pt) ? `<span class="ci-pt" style="left:${pos(Number(pt)).toFixed(2)}%"></span>` : "") + `</div>`;
    }

    /* ---------- Hero KPIs (benchmark-wide; stay meaningful at 100+ models) ---------- */
    function benchStats() {
      const arms = RAW.arms || [];
      const models = RAW.models || [];
      const out = {
        arms: arms.length, active: models.filter(m => m.arms_count > 0).length,
        queued: models.filter(m => !(m.arms_count > 0)).length,
        providers: new Set(arms.map(a => a.provider)).size,
        frontier: 0, frontierModels: new Set(), bmOk: 0, bmWatch: 0, bmAlarm: 0, bmNa: 0,
        tok: 0, procTok: 0, full10: 0, hasCvar: 0, hasLong: 0, hasProc: 0,
      };
      arms.forEach(a => {
        const s = primarySlice(a);
        if (isParetoActive(a, s, true)) { out.frontier += 1; out.frontierModels.add(a.family_key); }
        const c = bmClass(s ? s.benchmax_status : "N/A");
        if (c === "bm-ok") out.bmOk += 1; else if (c === "bm-watch") out.bmWatch += 1; else if (c === "bm-flag") out.bmAlarm += 1; else out.bmNa += 1;
        if (a.is_official_base !== true) {
          if (s && isNum(s.scored_tokens)) out.tok += Number(s.scored_tokens);
          if (a.proc && isNum(a.proc.scored_tokens)) out.procTok += Number(a.proc.scored_tokens);
        }
        if (a.is_full_10_domain !== false && (a.domains_count || 0) >= 10) out.full10 += 1;
        if (s && isNum(s.cvar5_kl)) out.hasCvar += 1;
        if (s && isNum(s.long_32k_kl)) out.hasLong += 1;
        if (a.proc && isNum(a.proc.macro_all_kl)) out.hasProc += 1;
      });
      return out;
    }
    function renderHeroKpis() {
      const grid = document.getElementById("kpi-grid");
      if (!RAW || !grid) return;
      const b = benchStats();
      const checked = b.bmOk + b.bmWatch + b.bmAlarm;
      grid.innerHTML = `
        <a class="kpi kpi-link" href="#pareto-panel" data-goto="frontier" data-tip="pareto">
          <div class="kpi-label">Frontier</div>
          <div class="kpi-val">${b.frontier} <span class="accent">quants</span></div>
        </a>
        <div class="kpi">
          <div class="kpi-label">${b.active} Models</div>
          <div class="kpi-val">${b.arms} <span class="accent">quants</span></div>
        </div>
        <div class="kpi" data-tip="macro_kl">
          <div class="kpi-label">Tokens</div>
          <div class="kpi-val">${fmtTokensCompact(b.tok)}</div>
        </div>
        <a class="kpi kpi-link" href="#m-benchmax" data-tip="benchmax">
          <div class="kpi-label">Benchmax</div>
          <div class="kpi-val">${b.bmOk}<span class="kpi-of">/${checked}</span> <span class="accent">OK</span></div>
        </a>`;
    }
    function renderFeatureStats() {
      if (!RAW) return;
      const b = benchStats();
      const n = b.arms;
      const rc = validReceipts().length;
      const set = (k, v) => document.querySelectorAll(`[data-stat="${k}"]`).forEach(el => { el.textContent = v; });
      set("domains", `${b.full10}/${n} quants on all 10 domains`);
      set("frontier", `${b.frontier} frontier quants · ${b.frontierModels.size} models`);
      set("tail", `Reported for ${b.hasCvar}/${n} quants`);
      set("long", `32K slice scored for ${b.hasLong}/${n} quants`);
      set("benchmax", `${b.bmOk} OK · ${b.bmWatch} watch · ${b.bmAlarm} alarm`);
      set("proc", `Run for ${b.hasProc}/${n} quants`);
      set("compare", `${rc} verified paired receipt${rc === 1 ? "" : "s"}`);
    }

    /* ---------- Model selector: searchable combobox + quick pills + model summary ---------- */
    function sortedModels() {
      const models = [...(RAW.models || [])];
      const active = models.filter(m => m.arms_count > 0).sort((a, b) => (b.arms_count - a.arms_count) || String(a.display_name).localeCompare(String(b.display_name)));
      const queued = models.filter(m => !(m.arms_count > 0)).sort((a, b) => String(a.display_name).localeCompare(String(b.display_name)));
      return { active, queued };
    }
    /* Scope and makers, in every link, so an opened link shows the same comparison. */
    function viewHash() {
      /* encodeURIComponent keeps parentheses, and chat apps cut a link at ")". */
      const enc = m => encodeURIComponent(m).replace(/[!'()*]/g, c => "%" + c.charCodeAt(0).toString(16).toUpperCase());
      return (state.scopeMode === "all" ? "&scope=all" : "")
        + (state.rankMode === "kl" ? "&rank=kl" : "")
        + (state.layoutMode === "flat" ? "&layout=flat" : "")
        + (state.approx ? "&approx=1" : "")
        + (state.makers && state.makers.size ? `&makers=${[...state.makers].map(enc).join(",")}` : "");
    }
    function browseHash() {
      if (!isHardwareMode()) return state.model ? `#model=${encodeURIComponent(state.model)}${viewHash()}` : "";
      const rig = rigSpec();
      let h = `#hardware=${encodeURIComponent((rig && rig.slug) || "32gb")}${viewHash()}`;
      if (state.customRam !== null && rig && !rig.unified) h += `&ram=${encodeURIComponent(String(state.customRam))}`;
      return h;
    }
    function syncBrowseUrl() {
      const h = browseHash();
      if (h) window.history.replaceState(null, "", window.location.pathname + h);
    }
    function refreshShareLinks() {
      if (isHardwareMode()) renderHwContext(); else renderModelSummary(currentModelMeta());
      renderReceipts();
    }
    function selectModel(key) {
      if (!RAW || !(RAW.models || []).some(m => m.key === key)) return;
      state.browseMode = "model";
      state.model = key;
      state.format = "ALL";
      state.makers = null;
      state.showAll = false;
      state.tierExpanded.clear();
      state.tierOpenOverrides.clear();
      paretoZoom = null;
      const sc = modelScopeCounts();
      if (sc.all > 0 && sc.sweet === 0) state.scopeMode = "all";
      syncBrowseUrl();
      renderAll();
    }
    function setBrowseMode(mode, opts = {}) {
      const next = mode === "hardware" ? "hardware" : "model";
      state.browseMode = next;
      state.format = "ALL";
      state.makers = null;
      state.showAll = false;
      state.tierExpanded.clear();
      state.tierOpenOverrides.clear();
      paretoZoom = null;
      if (next === "hardware") {
        if (!state.hwBrowsePreset || state.hwBrowsePreset === "any") state.hwBrowsePreset = "1x32";
        const rig = rigSpec();
        if (rig) {
          const wantSize = rig.unified ? "total" : "vram";
          state.sizeMode = wantSize;
          if (state.xMetric === "vram" || state.xMetric === "total") state.xMetric = wantSize;
          setSegActive("#size-group [data-size]", "size", state.sizeMode);
          setSegActive("[data-xmetric]", "xmetric", state.xMetric);
        }
      }
      const sc = modelScopeCounts();
      if (sc.all > 0 && sc.sweet === 0) state.scopeMode = "all";
      if (!opts.skipUrl) syncBrowseUrl();
      renderAll();
    }
    function selectHardwarePreset(id) {
      const p = presetById(id);
      if (!p || p.id === "any") return;
      state.hwBrowsePreset = p.id;
      state.customVram = null;
      state.unified = p.kind === "unified";
      state.hwModelsSelected.clear();
      const vIn = document.getElementById("rig-vram-input");
      if (vIn) vIn.value = "";
      setBrowseMode("hardware");
    }
    function toggleHwModelFamily(familyKey) {
      if (!familyKey) {
        state.hwModelsSelected.clear();
      } else {
        if (state.hwModelsSelected.has(familyKey)) state.hwModelsSelected.delete(familyKey);
        else state.hwModelsSelected.add(familyKey);
      }
      state.showAll = false;
      paretoZoom = null;
      renderHwContext();
      renderFilterDropdowns();
      renderScopeBar();
      renderTable();
      renderPareto();
    }
    function renderPrimaryChooser() {
      const hwOn = isHardwareMode();
      const mHalf = document.getElementById("chooser-model");
      const hHalf = document.getElementById("chooser-hardware");
      const tEl = document.getElementById("teacher-explainer");
      const hwBox = document.getElementById("hw-context-box");
      const hwPresetBar = document.getElementById("hw-preset-bar");
      if (mHalf) mHalf.classList.toggle("is-active", !hwOn);
      if (hHalf) hHalf.classList.toggle("is-active", hwOn);
      if (tEl) tEl.hidden = hwOn;
      if (hwBox) hwBox.hidden = !hwOn;
      if (hwPresetBar) hwPresetBar.hidden = hwOn;
      renderHwBrowsePresets();
      if (hwOn) renderHwContext();
    }
    function renderHwBrowsePresets() {
      const box = document.getElementById("hw-browse-presets");
      if (!box) return;
      const hwOn = isHardwareMode();
      const activeId = (hwOn && state.customVram === null) ? state.hwBrowsePreset : null;
      const pillHtml = p => {
        const on = p.id === activeId;
        return `<button class="hw-tier-pill${on ? " active" : ""}" type="button" data-hw-tier="${esc(p.id)}" data-hw-slug="${esc(p.slug)}" title="${esc(p.tip)}" aria-pressed="${on}">${esc(p.shortLabel)}</button>`;
      };
      const gpuPresets = HW_PRESETS.filter(p => p.kind === "gpu");
      const uniPresets = HW_PRESETS.filter(p => p.kind === "unified");
      box.innerHTML = `
        <div class="hw-preset-line">
          <span class="hw-tier-tag">GPU</span>
          ${gpuPresets.map(pillHtml).join("")}
        </div>
        <div class="hw-preset-line">
          <span class="hw-tier-tag">Spark</span>
          ${uniPresets.map(pillHtml).join("")}
        </div>`;
      box.querySelectorAll("[data-hw-tier]").forEach(btn => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          selectHardwarePreset(btn.dataset.hwTier);
        });
      });
    }
    function renderHwContext() {
      const sumEl = document.getElementById("hw-summary-strip");
      const stripWrap = document.getElementById("hw-model-strip-wrap");
      const stripEl = document.getElementById("hw-model-strip");
      if (!sumEl || !RAW) return;
      const rig = rigSpec();
      if (!rig) { sumEl.innerHTML = ""; if (stripWrap) stripWrap.hidden = true; return; }
      const allFit = hardwareAllFittingArms();
      const hwFbSlugs = hardwareFallbackSlugsForRig(rig);
      const scopedFit = state.scopeMode === "sweet"
        ? allFit.filter(a => inSweetSpot(a, modelMetaByKey(a.family_key)) || a.is_official_base === true || hwFbSlugs.has(a.slug))
        : allFit;
      const activeModelsTotal = (RAW.models || []).filter(m => m.arms_count > 0).length;
      const byModelAll = new Map();
      const byModelScoped = new Map();
      allFit.forEach(a => {
        if (!byModelAll.has(a.family_key)) byModelAll.set(a.family_key, []);
        byModelAll.get(a.family_key).push(a);
      });
      scopedFit.forEach(a => {
        if (!byModelScoped.has(a.family_key)) byModelScoped.set(a.family_key, []);
        byModelScoped.get(a.family_key).push(a);
      });
      const fids = scopedFit.map(a => primarySlice(a)).filter(Boolean).map(s => Number(s.fidelity_pct)).filter(Number.isFinite);
      const bestFid = fids.length ? `${Math.max(...fids).toFixed(1)}%` : "-";
      const ruleTxt = rig.unified
        ? `${rig.budgetGib.toFixed(1)} GiB usable shared pool (reserves ${rig.reserveGib.toFixed(1)} GiB OS/engine · 128K min ctx)`
        : `${rig.budgetGib.toFixed(1)} GiB usable VRAM (reserves ${rig.reserveGib.toFixed(1)} GiB driver/engine · 128K min ctx${rig.ram !== null ? ` · <= ${rig.ram} GiB RAM` : (rig.ramClassGb ? ` · ${rig.ramClassGb} GB RAM` : "")})`;
      const hwShareHref = xIntentUrl(
        `QuantMark on ${rig.label}: ${scopedFit.length} quants across ${byModelScoped.size} models fit (${ruleTxt}).`,
        shareBaseUrl() + browseHash()
      );
      sumEl.innerHTML = `
        <div class="ms-line">
          <span class="ms-name">${esc(rig.label)}</span>
          <span class="ms-sep">&middot;</span>
          <span class="ms-meta-item ms-cap">${esc(ruleTxt)}</span>
          <span class="ms-sep">&middot;</span>
          <span class="ms-meta-item"><strong data-hw-models-fit="${byModelScoped.size}">${byModelScoped.size}/${activeModelsTotal}</strong> models</span>
          <span class="ms-sep">&middot;</span>
          <span class="ms-meta-item"><strong data-hw-quants-fit="${scopedFit.length}">${scopedFit.length}</strong> quants</span>
          <span class="ms-sep">&middot;</span>
          <span class="ms-meta-item">Best <strong>${esc(bestFid)}</strong></span>
        </div>
        <a class="x-share x-quiet" href="${esc(hwShareHref)}" target="_blank" rel="noopener noreferrer" title="Share ${esc(rig.label)} fit list on X" aria-label="Share ${esc(rig.label)} fit list on X">${xBtnInner("Share")}</a>`;

      if (!stripWrap || !stripEl) return;
      const fittingFamilies = Array.from(byModelAll.keys())
        .map(k => {
          const meta = modelMetaByKey(k);
          const list = byModelScoped.get(k) || [];
          const allList = byModelAll.get(k) || [];
          return { key: k, meta, count: list.length, allCount: allList.length };
        })
        .sort((a, b) => (b.count - a.count) || (b.allCount - a.allCount));
      stripWrap.hidden = fittingFamilies.length === 0;
      const hasSel = state.hwModelsSelected.size > 0;
      const allBtn = `<button class="hw-model-all-btn${!hasSel ? " active" : ""}" type="button" data-hw-fam="" aria-pressed="${!hasSel}">All (${fittingFamilies.length})</button>`;
      stripEl.innerHTML = allBtn + fittingFamilies.map(f => {
        const col = modelColor(f.key);
        const name = (f.meta && (f.meta.short_name || f.meta.display_name)) || f.key;
        const on = hasSel && state.hwModelsSelected.has(f.key);
        const dim = hasSel && !on;
        return `<button class="hw-model-chip${on ? " active" : ""}${dim ? " dimmed" : ""}" type="button" data-hw-fam="${esc(f.key)}" style="--mf-col:${col}" aria-pressed="${on}" title="${esc(`${(f.meta && f.meta.display_name) || f.key}: ${f.count} quant(s) in current scope (${f.allCount} total fit)`)}">
          <span class="hw-model-chip-top"><span class="model-fam-dot"></span>${esc(name)}<span class="hw-model-chip-cnt">${f.count}</span></span>
        </button>`;
      }).join("");
      stripEl.querySelectorAll("[data-hw-fam]").forEach(btn => {
        btn.addEventListener("click", () => toggleHwModelFamily(btn.dataset.hwFam || ""));
      });
    }
    function renderModelPicker() {
      const el = document.getElementById("model-picker");
      const { active, queued } = sortedModels();
      const quick = active.slice(0, QUICK_PILLS_MAX);
      const cur = (RAW.models || []).find(m => m.key === state.model) || null;
      if (cur && !quick.some(m => m.key === cur.key)) quick.push(cur);
      const hidden = active.length + queued.length - quick.length;
      el.innerHTML = quick.map(m => `
        <button class="model-pill ${m.key === state.model ? "active" : ""} ${m.arms_count === 0 ? "queued" : ""}" type="button" data-model="${esc(m.key)}" aria-pressed="${m.key === state.model}">
          <span>${esc(m.display_name)}</span>
          <span class="model-count">${m.arms_count > 0 ? m.arms_count : "Queued"}</span>
        </button>`).join("")
        + (hidden > 0 ? `<button class="model-more" type="button" id="model-more-btn">+${hidden} more</button>` : "");
      el.querySelectorAll(".model-pill").forEach(btn => btn.addEventListener("click", (e) => { e.stopPropagation(); selectModel(btn.dataset.model); }));
      const more = document.getElementById("model-more-btn");
      if (more) more.addEventListener("click", (e) => { e.stopPropagation(); openCombo(); });

      document.getElementById("model-combo-name").textContent = cur ? cur.display_name : "Select a model";
      document.getElementById("model-combo-sub").textContent = cur
        ? `${cur.arms_count > 0 ? cur.arms_count + " quants" : "Queued"} · ${IS_TOUCH ? "tap to switch" : "click to search"}`
        : "Search all models";
      renderModelSummary(cur);
    }
    function renderModelSummary(cur) {
      const tEl = document.getElementById("teacher-explainer");
      if (!cur) { tEl.innerHTML = ""; return; }
      const arms = modelArms();
      const pool = arms.filter(a => primarySlice(a) && a.is_primary_ranked !== false && rankGroup(a) <= 1);
      const rp = pool.length ? pool : arms.filter(a => primarySlice(a));
      const fids = rp.map(a => primarySlice(a).fidelity_pct).filter(isNum).map(Number);
      const frontier = arms.filter(a => isParetoActive(a, primarySlice(a), true)).length;
      const qList = Array.isArray(cur.quarantined_arms) ? cur.quarantined_arms : [];
      const quarantineBannerHtml = qList.length ? `
        <div class="quarantine-banner" role="status" data-quarantine-count="${qList.length}">
          <div class="q-ban-head">
            <span class="q-ban-pill">QUARANTINED (${qList.length})</span>
            <span>Excluded from active rankings pending re-score on the canonical family teacher (max |row_teacher_entropy - canonical| &ge; 1e-3 nats):</span>
          </div>
          <ul class="q-ban-list">
            ${qList.map(q => {
              const md = isNum(q.max_teacher_entropy_diff) ? `max diff ${Number(q.max_teacher_entropy_diff).toFixed(6)} nats` : "teacher mismatch";
              const rowsTxt = isNum(q.affected_rows) && Number(q.affected_rows) > 0 ? ` across ${q.affected_rows} row(s)` : "";
              const worstTxt = q.worst_row_id ? ` (worst ${q.worst_row_id}${q.worst_slice ? " in " + q.worst_slice : ""})` : "";
              return `<li><code>${esc(q.slug || q.arm || "")}</code> (${esc(q.display_label || q.arm || "")}): ${esc(md + rowsTxt + worstTxt)}</li>`;
            }).join("")}
          </ul>
        </div>` : "";
      const famShareHref = xIntentUrl(familyShareText(cur, arms, fids), shareBaseUrl() + browseHash());
      const teacherTitle = `${cur.teacher_repo} (${cur.teacher_precision})${cur.explainer ? " - " + cur.explainer : ""}`;
      tEl.innerHTML = `
        <div class="ms-line">
          <span class="ms-name">${esc(cur.display_name)}</span>
          ${cur.arch_summary ? `<span class="ms-sep">&middot;</span><span class="ms-meta-item">${esc(cur.arch_summary)}</span>` : ""}
          <span class="ms-sep">&middot;</span>
          <span class="ms-meta-item" title="${esc(teacherTitle)}">Teacher: <strong>${esc(cur.teacher_precision)}</strong></span>
          ${arms.length
            ? `<span class="ms-sep">&middot;</span><span class="ms-meta-item"><strong>${arms.length}</strong> quants</span><span class="ms-sep">&middot;</span><span class="ms-meta-item"><strong data-ms-frontier="${frontier}">${frontier}</strong> frontier</span>`
            : `<span class="ms-sep">&middot;</span><span class="teacher-hint">Queued</span>`}
        </div>
        ${arms.length ? `<a class="x-share x-quiet" href="${esc(famShareHref)}" target="_blank" rel="noopener noreferrer" title="Share ${esc(cur.display_name)} leaderboard on X" aria-label="Share ${esc(cur.display_name)} leaderboard on X">${xBtnInner("Share")}</a>` : ""}
        ${quarantineBannerHtml}`;
    }
    function comboOpen() { return !document.getElementById("model-pop").hidden; }
    function isSheetLayout() { return window.matchMedia("(max-width: 768px)").matches; }
    function openCombo() {
      const pop = document.getElementById("model-pop");
      pop.hidden = false;
      document.getElementById("model-backdrop").hidden = false;
      if (isSheetLayout()) document.documentElement.classList.add("sheet-open");
      document.getElementById("model-combo-btn").setAttribute("aria-expanded", "true");
      const inp = document.getElementById("model-search");
      inp.value = "";
      renderModelList("");
      /* Never auto-focus the search box on touch / small screens: it pops the iOS keyboard over the list. */
      if (!IS_TOUCH) inp.focus();
    }
    function closeCombo(returnFocus) {
      const pop = document.getElementById("model-pop");
      if (pop.hidden) return;
      pop.hidden = true;
      document.getElementById("model-backdrop").hidden = true;
      document.documentElement.classList.remove("sheet-open");
      const inp = document.getElementById("model-search");
      if (document.activeElement === inp) inp.blur();
      document.getElementById("model-combo-btn").setAttribute("aria-expanded", "false");
      if (returnFocus && !IS_TOUCH) document.getElementById("model-combo-btn").focus();
    }
    function renderModelList(q) {
      const list = document.getElementById("model-listbox");
      const needle = String(q || "").trim().toLowerCase();
      const match = m => !needle || `${m.display_name} ${m.short_name || ""} ${m.key} ${m.teacher_repo || ""} ${m.arch_summary || ""} ${(m.providers || []).join(" ")} ${(m.formats || []).join(" ")}`.toLowerCase().includes(needle);
      const { active, queued } = sortedModels();
      const a = active.filter(match), qd = queued.filter(match);
      state.comboItems = [...a, ...qd].map(m => m.key);
      if (state.comboActive < 0 || state.comboActive >= state.comboItems.length) {
        const ci = state.comboItems.indexOf(state.model);
        state.comboActive = ci >= 0 ? ci : (state.comboItems.length ? 0 : -1);
      }
      let idx = 0;
      const opt = m => {
        const i = idx++;
        const sel = m.key === state.model;
        return `<li role="option" id="mopt-${i}" class="m-opt ${m.arms_count > 0 ? "" : "queued"} ${i === state.comboActive ? "active" : ""}" data-model="${esc(m.key)}" aria-selected="${sel}">
          <div class="m-opt-main"><span class="m-opt-name">${esc(m.display_name)}</span><span class="m-opt-arch">${esc(m.arch_summary || m.teacher_repo || "")}</span></div>
          <div class="m-opt-meta"><span class="m-opt-count">${m.arms_count > 0 ? m.arms_count + " quants" : "Queued"}</span><span class="m-opt-sub">${m.arms_count > 0 ? (m.providers || []).length + " providers" : esc(m.teacher_precision || "")}</span></div>
        </li>`;
      };
      let html = "";
      if (a.length) html += `<li role="presentation" class="m-group">Benchmarked · ${a.length}</li>` + a.map(opt).join("");
      if (qd.length) html += `<li role="presentation" class="m-group">Queued · ${qd.length}</li>` + qd.map(opt).join("");
      list.innerHTML = html || `<li role="presentation" class="combo-empty">No models match "${esc(q)}"</li>`;
      const inp = document.getElementById("model-search");
      inp.setAttribute("aria-activedescendant", state.comboActive >= 0 ? `mopt-${state.comboActive}` : "");
      list.querySelectorAll(".m-opt").forEach(li => {
        li.addEventListener("mousedown", e => e.preventDefault());
        li.addEventListener("click", () => { closeCombo(true); selectModel(li.dataset.model); });
      });
      const act = document.getElementById(`mopt-${state.comboActive}`);
      if (act) act.scrollIntoView({ block: "nearest" });
    }
    function wireCombo() {
      const btn = document.getElementById("model-combo-btn");
      const inp = document.getElementById("model-search");
      btn.addEventListener("click", () => comboOpen() ? closeCombo(true) : openCombo());
      btn.addEventListener("keydown", e => { if (e.key === "ArrowDown") { e.preventDefault(); openCombo(); } });
      inp.addEventListener("input", () => { state.comboActive = -1; renderModelList(inp.value); });
      inp.addEventListener("keydown", e => {
        const n = state.comboItems.length;
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          if (!n) return;
          state.comboActive = (state.comboActive + (e.key === "ArrowDown" ? 1 : -1) + n) % n;
          renderModelList(inp.value);
        } else if (e.key === "Enter") {
          e.preventDefault();
          const key = state.comboItems[state.comboActive];
          if (key) { closeCombo(true); selectModel(key); }
        } else if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          closeCombo(true);
        } else if (e.key === "Tab") {
          closeCombo(false);
        }
      });
      document.addEventListener("mousedown", e => {
        if (comboOpen() && !document.getElementById("model-combo").contains(e.target)) closeCombo(false);
      });
      document.getElementById("model-backdrop").addEventListener("click", () => closeCombo(false));
      document.getElementById("model-pop-close").addEventListener("click", () => closeCombo(false));
      document.addEventListener("keydown", e => { if (e.key === "Escape" && comboOpen()) closeCombo(true); });
    }

    /* ---------- Controls ---------- */
    function renderHwPresets() {
      const bar = document.getElementById("hw-preset-bar");
      const chip = p => `<button class="chip" type="button" data-hw="${p.id}" title="${esc(p.tip)}" aria-pressed="false">${esc(p.label)}</button>`;
      bar.innerHTML = `
        <span class="hw-label" title="GPU rigs: a quant fits when its GPU VRAM fits; offloaded tables (PLE / Engram) also need System RAM. Unified rigs: the whole footprint must fit the shared pool. Preset budgets keep KV-cache headroom.">Fits my machine:</span>
        ${chip(HW_PRESETS[0])}
        <span class="hw-group">GPU</span>
        ${HW_PRESETS.filter(p => p.kind === "gpu").map(chip).join("")}
        <span class="hw-group">Unified</span>
        ${HW_PRESETS.filter(p => p.kind === "unified").map(chip).join("")}`;
      bar.querySelectorAll("[data-hw]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.hwPreset = btn.dataset.hw;
          state.customVram = null;
          document.getElementById("rig-vram-input").value = "";
          syncRigUi();
          renderTable();
          renderPareto();
        });
      });
      syncRigUi();
    }
    function syncRigUi() {
      const hwOn = isHardwareMode();
      const p = hwOn ? presetById(state.hwBrowsePreset) : presetById(state.hwPreset);
      const custom = state.customVram !== null;
      document.querySelectorAll("#hw-preset-bar [data-hw]").forEach(b => {
        const on = !custom && b.dataset.hw === state.hwPreset;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      });
      const presetLocked = !custom && !hwOn && p.kind !== null;
      const unified = custom ? state.unified : (p.kind === "unified" || (p.kind === null && state.unified));
      const uIn = document.getElementById("rig-unified");
      const rIn = document.getElementById("rig-ram-input");
      if (uIn) { uIn.checked = unified; uIn.disabled = presetLocked; }
      if (rIn) rIn.disabled = unified;
      const vLbl = document.getElementById("rig-vram-label");
      if (vLbl) vLbl.textContent = hwOn ? (unified ? "Custom Unified GB" : "Custom GPU GB") : (unified ? "Unified GiB" : "VRAM GiB");
      const sum = document.getElementById("rig-summary");
      if (!sum) return;
      const rig = rigSpec();
      if (!rig) { sum.innerHTML = ""; return; }
      const arms = hwOn ? (RAW ? RAW.arms || [] : []) : modelArms();
      const rigFb = hwOn ? hardwareFallbackSlugsForRig(rig) : null;
      const fits = arms.map(a => rigFit(a, rig, Boolean(rigFb && rigFb.has(a.slug))));
      const nV = fits.filter(f => f === "vram").length, nO = fits.filter(f => f === "off").length;
      const nU = fits.filter(f => f === "uni").length, nNo = fits.filter(f => f === false).length;
      sum.innerHTML = rig.unified
        ? `${esc(rigLabel(rig))}: <b>${nU}</b> fit · ${nNo} too big`
        : `${esc(rigLabel(rig))}: <b>${nV}</b> fit in VRAM · <b>${nO}</b> with System RAM offload · ${nNo} too big`
          + (rig.ram === null && nO ? " · add System RAM to check offload" : "");
    }
    function setSizeMode(mode, explicitXMetric = null) {
      state.sizeMode = mode === "total" ? "total" : "vram";
      setSegActive("#size-group [data-size]", "size", state.sizeMode);
      if (explicitXMetric) {
        state.xMetric = explicitXMetric;
      } else if (state.xMetric === "bpw" || state.xMetric === "total_bpw") {
        state.xMetric = state.sizeMode === "total" ? "total_bpw" : "bpw";
      } else {
        state.xMetric = state.sizeMode;
      }
      setSegActive("[data-xmetric]", "xmetric", state.xMetric);
      paretoZoom = null;
      renderHeroKpis();
      renderFeatureStats();
      renderModelPicker();
      if (isHardwareMode()) renderHwContext();
      renderTable();
      renderPareto();
      if (state.activeSlug) renderDrawer();
    }
    function wireRigInputs() {
      const vIn = document.getElementById("rig-vram-input");
      const rIn = document.getElementById("rig-ram-input");
      const uIn = document.getElementById("rig-unified");
      const parse = (el, allowZero) => {
        const v = Number(el.value);
        return (el.value.trim() && Number.isFinite(v) && (allowZero ? v >= 0 : v > 0)) ? v : null;
      };
      const refresh = () => {
        syncRigUi();
        if (isHardwareMode()) {
          syncBrowseUrl();
          renderPrimaryChooser();
          renderFilterDropdowns();
          renderScopeBar();
        }
        renderTable();
        renderPareto();
      };
      vIn.addEventListener("input", () => {
        state.customVram = parse(vIn, false);
        if (state.customVram !== null && !isHardwareMode()) state.hwPreset = "any";
        refresh();
      });
      rIn.addEventListener("input", () => { state.customRam = parse(rIn, true); refresh(); });
      uIn.addEventListener("change", () => {
        state.unified = uIn.checked;
        if (isHardwareMode()) {
          if (state.customVram === null) {
            const p = presetById(state.hwBrowsePreset);
            if (p && p.totalGib) {
              state.customVram = p.totalGib;
              vIn.value = String(p.totalGib);
            }
          }
          state.sizeMode = state.unified ? "total" : "vram";
          if (state.xMetric === "vram" || state.xMetric === "total") state.xMetric = state.sizeMode;
          setSegActive("#size-group [data-size]", "size", state.sizeMode);
          setSegActive("[data-xmetric]", "xmetric", state.xMetric);
        }
        refresh();
      });
      document.querySelectorAll("#size-group [data-size]").forEach(btn => btn.addEventListener("click", () => setSizeMode(btn.dataset.size)));
    }
    function renderFilterDropdowns() {
      const arms = activePoolArms();
      const fmts = Array.from(new Set(arms.map(a => a.format_label))).sort();
      if (state.format !== "ALL" && !fmts.includes(state.format)) state.format = "ALL";
      if (state.makers && state.makers.size && !arms.some(a => state.makers.has(a.provider))) state.makers = null;
      const fSel = document.getElementById("format-select");
      fSel.innerHTML = `<option value="ALL">All formats (${fmts.length})</option>` +
        fmts.map(f => `<option value="${esc(f)}" ${state.format === f ? "selected" : ""}>${esc(f)}</option>`).join("");
    }
    function poolMakers() { return [...new Set(activePoolArms().map(a => a.provider))]; }
    function renderMakers() {
      const list = document.getElementById("makers-list");
      const counts = new Map(poolMakers().map(m => [m, 0]));
      filteredArms(false, true, useGroupedHardwareLayout() || isHardwareMode()).forEach(a => counts.set(a.provider, counts.get(a.provider) + 1));
      const makers = [...counts.keys()].sort((a, b) => a.localeCompare(b, "en", { sensitivity: "base" }));
      const picked = makers.filter(m => !state.makers || state.makers.has(m));
      const key = JSON.stringify([...counts]);
      if (list.dataset.key !== key) {
        /* Rebuild only when the makers or counts change, so ticking a box keeps focus and scroll position. */
        list.dataset.key = key;
        list.innerHTML = makers.map(m => `<label class="maker-opt${counts.get(m) ? "" : " empty"}">
          <input type="checkbox" value="${esc(m)}"><span class="leg-dot"></span><span class="maker-name" title="${esc(m)}">${esc(m)}</span><span class="maker-count">${counts.get(m)}</span></label>`).join("");
      }
      list.querySelectorAll(".maker-opt").forEach(row => {
        const box = row.querySelector("input"), dot = row.querySelector(".leg-dot");
        box.checked = picked.includes(box.value);
        dot.hidden = isHardwareMode();
        dot.style.background = box.checked ? providerColor(box.value) : "var(--line-strong)";
      });
      filterMakerList();
      document.getElementById("makers-label").textContent = !state.makers ? "Makers: All" : (picked.length ? `Makers (${picked.length})` : "Makers: None");
    }
    /* Search only hides rows. Ticked makers stay ticked, and All / None still act on every maker. */
    function filterMakerList() {
      const raw = document.getElementById("makers-search").value, q = raw.trim().toLowerCase();
      let shown = 0;
      document.querySelectorAll("#makers-list .maker-opt").forEach(row => {
        row.hidden = !row.querySelector("input").value.toLowerCase().includes(q);
        if (!row.hidden) shown++;
      });
      document.getElementById("makers-clear").hidden = !raw;
      document.getElementById("makers-empty").hidden = shown > 0;
      document.getElementById("makers-list").hidden = shown === 0;
    }
    function clearMakerSearch() {
      document.getElementById("makers-search").value = "";
      filterMakerList();
    }
    function setMakers(next) {
      state.makers = next && poolMakers().every(m => next.has(m)) ? null : next;
      state.showAll = false;
      paretoZoom = null;
      syncBrowseUrl();
      refreshShareLinks();
      updateMobileFiltersBadge();
      renderTable();
      renderPareto();
    }
    function makersOpen() { return !document.getElementById("makers-pop").hidden; }
    function toggleMakers(open, returnFocus) {
      const pop = document.getElementById("makers-pop");
      pop.hidden = !open;
      pop.style.left = "";
      clearMakerSearch();
      /* No auto-focus on touch: it would open the keyboard over the list. */
      if (open && !IS_TOUCH) document.getElementById("makers-search").focus();
      if (open && !isSheetLayout()) {
        /* Keep the menu inside the window when the button sits near the right edge. */
        const over = pop.getBoundingClientRect().right + 14 - document.documentElement.clientWidth;
        if (over > 0) pop.style.left = `${-over}px`;
      }
      document.getElementById("makers-backdrop").hidden = !open;
      document.getElementById("makers-btn").setAttribute("aria-expanded", String(open));
      document.documentElement.classList.toggle("sheet-open", open && isSheetLayout());
      if (returnFocus) document.getElementById("makers-btn").focus();
    }
    function wireMakers() {
      document.getElementById("makers-btn").addEventListener("click", () => toggleMakers(!makersOpen()));
      document.getElementById("makers-close").addEventListener("click", () => toggleMakers(false, true));
      document.getElementById("makers-backdrop").addEventListener("click", () => toggleMakers(false));
      document.getElementById("makers-search").addEventListener("input", () => { filterMakerList(); document.getElementById("makers-list").scrollTop = 0; });
      document.getElementById("makers-clear").addEventListener("click", () => { clearMakerSearch(); document.getElementById("makers-search").focus(); });
      document.getElementById("makers-all").addEventListener("click", () => setMakers(null));
      document.getElementById("makers-none").addEventListener("click", () => setMakers(new Set()));
      document.getElementById("makers-list").addEventListener("change", (e) => {
        const next = new Set(state.makers || poolMakers());
        if (e.target.checked) next.add(e.target.value); else next.delete(e.target.value);
        setMakers(next);
      });
      document.addEventListener("mousedown", (e) => {
        if (makersOpen() && !document.getElementById("makers").contains(e.target)) toggleMakers(false);
      });
    }
    function setSegActive(selector, attr, value) {
      document.querySelectorAll(selector).forEach(b => {
        const on = b.dataset[attr] === value;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      });
    }
    function setView(v) {
      state.view = v;
      setSegActive("#view-group [data-view]", "view", v);
      document.getElementById("table-shell").classList.toggle("view-hidden", v === "pareto");
      updateMobileFiltersBadge();
      renderPareto();
    }

    /* ---------- Leaderboard table + mobile cards ---------- */
    function domainMiniVisual(slice) {
      if (!slice || !slice.by_domain) return '<span class="cell-na">-</span>';
      const vals = DOMAIN_ORDER
        .filter(d => slice.by_domain[d])
        .map(d => ({ key: d, canary: DOMAIN_ORDER.indexOf(d) >= CORE_COUNT, ...slice.by_domain[d] }));
      if (!vals.length) return '<span class="cell-na">-</span>';
      const fids = vals.map(v => v.fidelity_pct).filter(isNum).map(Number);
      let bars = "";
      let sepDone = false;
      vals.forEach(v => {
        if (v.canary && !sepDone) {
          if (bars) bars += '<span class="dom-sep" aria-hidden="true"></span>';
          sepDone = true;
        }
        const fid = Number(v.fidelity_pct || 0);
        const h = Math.max(3, Math.min(18, Math.round(((fid - 70) / 30) * 18)));
        const tip = `${v.label || DOMAIN_LABELS[v.key] || v.key}${v.canary ? " (held-out)" : ""}: ${fmtFid(v.fidelity_pct)} (KL ${fmtNum(v.mean_kl, 4)})`;
        bars += `<span class="dom-bar${v.canary ? " canary" : ""}" style="height:${h}px;background:${domColor(v.mean_kl)}" title="${esc(tip)}"></span>`;
      });
      const range = fids.length ? `${Math.min(...fids).toFixed(1)}-${Math.max(...fids).toFixed(1)}%` : "-";
      return `
        <div class="dom-strip-wrap">
          <div class="dom-strip">${bars}</div>
          <span class="dom-range">${range} · ${vals.length}/10</span>
        </div>`;
    }
    function updateMobileFiltersBadge() {
      let n = 0;
      if (state.format !== "ALL") n++;
      if (state.tier !== "ALL") n++;
      if (!isHardwareMode() && state.hwPreset !== "any") n++;
      if (!isHardwareMode() && state.sizeMode !== "vram") n++;
      if (state.qualityMode !== "macro") n++;
      if (state.customVram !== null || state.customRam !== null) n++;
      if (!isHardwareMode() && state.unified) n++;
      const btn = document.getElementById("mobile-filters-btn");
      const badge = document.getElementById("mobile-filters-badge");
      const rst = document.getElementById("mobile-filters-reset");
      if (btn) btn.classList.toggle("has-active", n > 0);
      if (badge) { badge.textContent = String(n); badge.hidden = n === 0; }
      if (rst) rst.hidden = n === 0 && !state.makers;
    }
    function updateSortIndicators() {
      const rigNow = rigSpec();
      const qmRigActive = state.rankMode === "qmscore" && Boolean(rigNow && rigNow.budgetGib !== null);
      const effectiveSortKey = (state.sortKey === "kl" && qmRigActive) ? "qm" : state.sortKey;
      document.querySelectorAll("thead th.sortable").forEach(th => {
        const active = th.dataset.sort === effectiveSortKey;
        th.classList.toggle("sort-active", active);
        const isDescByDefault = th.dataset.sort === "qm";
        const visualAsc = isDescByDefault ? (state.sortDir !== "asc") : (state.sortDir === "asc");
        th.setAttribute("aria-sort", active ? (visualAsc ? "ascending" : "descending") : "none");
        const ar = th.querySelector(".arrow");
        if (ar) ar.textContent = active ? (visualAsc ? "▲" : "▼") : "";
      });
      const ms = document.getElementById("mobile-sort");
      if (ms) ms.value = effectiveSortKey;
      const md = document.getElementById("mobile-sort-dir");
      if (md) {
        const isDescByDefault = effectiveSortKey === "qm";
        const visualAsc = isDescByDefault ? (state.sortDir !== "asc") : (state.sortDir === "asc");
        md.textContent = visualAsc ? "ASC ▲" : "DESC ▼";
      }
      updateMobileFiltersBadge();
    }
    function sizeStrings(a) {
      const m = memOf(a);
      const v = sizeVal(a);
      const size = v !== null ? `${v.toFixed(1)} GiB` : "-";
      let memSub = "", memSubShort = "";
      if (m.ram > 0 && m.vram !== null) {
        const offKind = isNvmeStreamedOffload(a) ? "NVMe" : "RAM";
        memSub = state.sizeMode === "total"
          ? `${m.vram.toFixed(1)} VRAM + ${m.ram.toFixed(1)} ${offKind} (${offloadShort(m.note)})`
          : `+${m.ram.toFixed(1)} GiB ${offKind} (${offloadShort(m.note)})`;
        memSubShort = state.sizeMode === "total" ? `${m.vram.toFixed(1)} VRAM` : `+${m.ram.toFixed(1)} ${offKind}`;
      }
      const gBpw = gpuBpwVal(a);
      const tBpw = totalBpwVal(a);
      const actBpw = activeBpwVal(a);
      let bpw = "";
      if (state.sizeMode === "total") {
        bpw = tBpw !== null
          ? `${tBpw.toFixed(2)} total bpw`
          : (gBpw !== null ? `${gBpw.toFixed(2)} ${a.bpw_kind === "routed" ? "routed" : "GPU"} bpw` : "");
      } else if (gBpw !== null) {
        const lbl = a.bpw_kind === "routed" ? "routed bpw" : (m.ram > 0 ? "GPU bpw" : "eff. bpw");
        bpw = `${gBpw.toFixed(2)} ${lbl}`;
      }
      const bpwShort = actBpw !== null ? `${actBpw.toFixed(2)}` : "-";
      const bpwTipBits = [];
      if (gBpw !== null) bpwTipBits.push(`GPU BPW (excl. host table): ${gBpw.toFixed(3)}`);
      if (tBpw !== null && (gBpw === null || Math.abs(tBpw - gBpw) > 0.005)) bpwTipBits.push(`Total BPW: ${tBpw.toFixed(3)}`);
      const baseTip = memTitle(a);
      const memTip = bpwTipBits.length ? `${baseTip}${baseTip ? " · " : ""}${bpwTipBits.join(" | ")}` : baseTip;
      return { size, bpw, bpwShort, memSub, memSubShort, memTip };
    }
    function longCellHtml(s) {
      if (!s || !isNum(s.long_32k_kl)) return '<span class="cell-na">-</span>';
      const dec = posDecayPct(s);
      const sub = dec === null ? "" : `<div class="cell-sub" title="Mean KL at 8K+ positions vs 0-512 positions">8K+ ${fmtSignedPct(dec, 0)}</div>`;
      return `<div class="long-cell">${posSpark(s)}<div><div class="cell-main">${fmtKl(s.long_32k_kl)}</div>${sub}</div></div>`;
    }
    function procCellHtml(a) {
      const p = a.proc;
      if (!p || !isNum(p.macro_all_kl)) return '<span class="cell-na">-</span>';
      return `<div class="cell-main">${fmtFid(p.fidelity_pct)}</div><div class="cell-sub">${fmtKl(p.macro_all_kl)} KL</div>`;
    }
    function bmCellHtml(s) {
      const st = s ? (s.benchmax_status || "N/A") : "N/A";
      const hasDid = s && isNum(s.benchmax_did_pct);
      const hasRatio = s && isNum(s.benchmax_ratio);
      let sub = "";
      if (hasDid && hasRatio) {
        sub = `<div class="cell-sub">${fmtSignedPct(s.benchmax_did_pct, 1)} DiD · ${Number(s.benchmax_ratio).toFixed(2)}×</div>`;
      } else if (hasDid) {
        sub = `<div class="cell-sub">${fmtSignedPct(s.benchmax_did_pct, 1)} DiD</div>`;
      } else if (hasRatio) {
        sub = `<div class="cell-sub">${Number(s.benchmax_ratio).toFixed(2)}× priv/pub</div>`;
      }
      let tipTxt = "";
      if (hasDid) {
        const anc = s.benchmax_anchor_label || s.benchmax_anchor || "family anchor";
        const kind = s.benchmax_is_anchor ? "Anchor cross-check DiD" : "Family-normalized DiD";
        const rawPart = hasRatio ? ` (raw ${Number(s.benchmax_ratio).toFixed(2)}x priv/pub)` : "";
        tipTxt = `${kind} ${fmtSignedPct(s.benchmax_did_pct, 2)} vs ${anc}${rawPart}`;
      } else if (s && isNum(s.benchmax_gap_pct)) {
        tipTxt = `Private-vault vs public KL gap ${fmtSignedPct(s.benchmax_gap_pct, 1)}`;
      }
      const tip = tipTxt ? ` title="${esc(tipTxt)}"` : "";
      return `<span class="bm-pill ${bmClass(st)}"${tip}>${esc(st)}</span>${sub}`;
    }
    function useGroupedHardwareLayout() {
      if (isHardwareMode()) return false;
      if (state.layoutMode !== "grouped") return false;
      if (state.hwPreset !== "any" || state.customVram !== null) return false;
      return true;
    }
    function syncLayoutAndRankUi() {
      setSegActive("#rank-mode-group [data-rankmode]", "rankmode", state.rankMode);
      setSegActive("#layout-group [data-layout]", "layout", state.layoutMode);
      const lg = document.getElementById("layout-group");
      if (lg) lg.hidden = isHardwareMode() || state.hwPreset !== "any" || state.customVram !== null;
    }
    function jumpToTierSection(tierSlug) {
      const el = document.getElementById(`hw-tier-sec-${tierSlug}`);
      if (!el) return;
      if (state.tierOpenOverrides.get(tierSlug) !== true) {
        const hdr = el.querySelector(".hw-group-head.is-collapsed");
        if (hdr) {
          state.tierOpenOverrides.set(tierSlug, true);
          renderTable();
          const refreshed = document.getElementById(`hw-tier-sec-${tierSlug}`);
          if (refreshed) refreshed.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
          return;
        }
      }
      el.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
    }
    function renderGroupedTable(rows, allModelCount, fallbackRows = []) {
      const groupedEl = document.getElementById("hw-grouped-shell");
      const flatScroll = document.getElementById("flat-table-scroll");
      const mCards = document.getElementById("mobile-cards");
      const foot = document.getElementById("table-foot");
      if (flatScroll) flatScroll.hidden = true;
      if (mCards) mCards.hidden = true;
      if (groupedEl) groupedEl.hidden = false;

      const fk = state.model;
      const kv = modelKvSpec(fk);
      const kv128 = kv128GibForFamily(fk);
      const tiers = activeTiersForModel(fk, rows, fallbackRows);
      const isQm = state.rankMode === "qmscore";
      const scoreColLabel = isQm ? "QuantMark Score" : "Fidelity / KL";
      const scoreColSub = isQm ? "Quality x Ctx x Host" : "128K+ qualifiers";

      if (!tiers.length) {
        groupedEl.innerHTML = `<div class="empty-state"><h3>No qualifying quants in current tiers</h3><div>All matching quants exceed standard hardware budgets with 128K context. Switch to All Quants or All scope to inspect every quant.</div></div>`;
        foot.innerHTML = `<span>0 hardware tiers shown (${rows.length} matching quant${rows.length === 1 ? "" : "s"})</span>`;
        syncRigUi();
        return;
      }

      const jumpChips = tiers.map(({ tier, items }) => `
        <button class="tier-jump-chip${items.length === 0 ? " is-empty" : ""}" type="button" data-jump-tier="${esc(tier.slug)}" style="--tc:${tier.color}" title="${esc(tier.tip)}">
          <span class="tier-jump-dot"></span>
          <span>${esc(tier.shortLabel)}</span>
          <span class="tier-jump-cnt">(${items.length})</span>
        </button>`).join("");
      const kvNoteTxt = kv.source === "published"
        ? `128K min ctx · ${kv.source_label}`
        : (kv.source === "estimated"
          ? `128K min ctx · ${kv.source_label}`
          : `KV geometry unknown (budget gate only)`);
      const jumpBarHtml = `
        <div class="tier-jump-bar" aria-label="Hardware tier jump navigation">
          <span class="tier-jump-label">Hardware Tiers</span>
          ${jumpChips}
          <span class="tier-gate-note" data-tip="max_ctx"><strong>${isQm ? "QuantMark Score" : "Pure KL"}</strong> · ${esc(kvNoteTxt)}</span>
        </div>`;

      const sectionsHtml = tiers.map(({ tier, items, redundantOf, isBelowFloorTier }) => {
        const overrideOpen = state.tierOpenOverrides.get(tier.slug);
        const isCollapsed = overrideOpen !== undefined ? !overrideOpen : Boolean(redundantOf);
        const expandedAll = state.tierExpanded.has(tier.slug);
        const diverseTop = selectDiverseTierTop(items, tier);
        const visible = expandedAll ? items : diverseTop;
        const maxW128 = kv128 !== null ? Math.max(0, tier.budgetGib - kv128) : tier.budgetGib;
        const isNvmeModel = items.some(x => isNvmeStreamedOffload(x.arm)) || isNvmeStreamedOffload({ family_key: state.model });
        const ramInfo = tier.kind === "unified"
          ? (isNvmeModel ? "Unified pool (decoder VRAM; Engram streams from NVMe)" : "Unified pool (weights + host table)")
          : (isNvmeModel
              ? "Engram streams from NVMe"
              : (state.customRam !== null ? `Custom ${state.customRam} GiB RAM` : `${tier.ramClassGb} GB system RAM`));
        const capInfo = kv128 !== null
          ? `Usable <strong>${tier.budgetGib.toFixed(1)} GiB</strong> · Max <strong>&le; ${maxW128.toFixed(1)} GiB</strong> weights @ 128K · ${esc(ramInfo)}`
          : `Usable <strong>${tier.budgetGib.toFixed(1)} GiB</strong> · ${esc(ramInfo)}`;
        const topItem = items[0] || null;
        const topMetricTxt = topItem
          ? (topItem.ev.isBelowFloorFallback
            ? `${fmtFid(primarySlice(topItem.arm)?.fidelity_pct)} (<80%)`
            : (isQm ? `QM ${topItem.ev.score.toFixed(1)}` : fmtFid(primarySlice(topItem.arm)?.fidelity_pct)))
          : "";
        const topPickHtml = topItem
          ? `<span class="hw-group-pick">#1 ${esc(paretoShortLabel(topItem.arm, 22))} · ${topMetricTxt}${topItem.ev.maxCtx !== null ? ` · ${fmtCtxTokens(topItem.ev.maxCtx)}` : ""}</span>`
          : "";

        let rightBtns = "";
        if (isCollapsed) {
          rightBtns = `<button class="hw-group-btn" type="button" data-tier-toggle="${esc(tier.slug)}">Expand (${items.length})</button>`;
        } else {
          if (items.length > diverseTop.length) {
            const moreTip = expandedAll
              ? `Collapse back to top ${diverseTop.length} (best per maker within 20% size)`
              : `Showing best per maker (at least 20% apart in size). Click to show all ${items.length} qualifying quants.`;
            rightBtns += `<button class="hw-group-btn" type="button" data-tier-more="${esc(tier.slug)}" title="${esc(moreTip)}">${expandedAll ? `Top ${diverseTop.length}` : `Show all ${items.length}`}</button>`;
          }
          if (redundantOf) {
            rightBtns += `<button class="hw-group-btn" type="button" data-tier-toggle="${esc(tier.slug)}">Collapse</button>`;
          }
        }

        const collapsedNote = isCollapsed && redundantOf
          ? ` · Same top ${diverseTop.length} as ${esc(redundantOf)}`
          : "";

        let bodyHtml = "";
        if (!isCollapsed) {
          if (!items.length) {
            const footOf = (a) => runtimeFootprintGib(a, tier.kind === "unified");
            const smallest80 = rows
              .filter(a => {
                const f = primarySlice(a)?.fidelity_pct;
                return isNum(f) && Number(f) >= FID_FLOOR_PCT - 1e-9 && isNum(footOf(a));
              })
              .sort((a, b) => Number(footOf(a)) - Number(footOf(b)))[0];
            const smallestFoot = smallest80 ? Number(footOf(smallest80)) : null;
            const needTxt = smallest80 && isNum(smallestFoot) && kv128 !== null
              ? ` Smallest &ge;80% quant (<strong>${esc(smallest80.display_label || smallest80.arm)}</strong>, ${smallestFoot.toFixed(2)} GiB) needs <strong>${(smallestFoot + kv128).toFixed(1)} GiB</strong> usable budget for 128K context.`
              : "";
            bodyHtml = `<div class="hw-group-empty"><strong>0 quants qualify for ${esc(tier.label)} at 128K minimum context.</strong> After ${tier.reserveGib.toFixed(2)} GiB driver/engine reserve (${tier.budgetGib.toFixed(2)} GiB usable)${kv128 !== null ? ` and ${kv128.toFixed(2)} GiB for 128K BF16 KV` : ""}, weights must stay &le; ${maxW128.toFixed(2)} GiB.${needTxt}</div>`;
          } else {
            const maxCvar = Math.max(0, ...visible.map(x => metricVal(x.arm, "cvar") ?? 0));
            const deskRows = visible.map(({ arm: a, ev }, idx) => {
              const s = primarySlice(a);
              const { size, bpw, memTip } = sizeStrings(a);
              const scCls = s ? fmtScoreClass(s.macro_all_kl) : "";
              const topCls = idx === 0 ? "top-1" : (idx === 1 ? "top-2" : (idx === 2 ? "top-3" : ""));
              const isPinned = state.pinnedSlugs.has(a.slug);
              const pinLabel = `Pin ${a.display_label || a.arm} onto the Pareto chart`;
              const cvar = metricVal(a, "cvar");
              const cvarHtml = cvar === null
                ? (isNulledLegacyCvar(s) ? '<span class="cell-na" title="Excluded legacy CVaR-5%">Excluded</span>' : '<span class="cell-na">-</span>')
                : `<div class="cell-main">${fmtKl(cvar)}</div><div class="rel-bar" aria-hidden="true"><span style="width:${maxCvar > 0 ? Math.max(4, (cvar / maxCvar) * 100).toFixed(1) : 0}%"></span></div>`;
              const hfHref = a.hf_direct_url || a.hf_repo_url || "";
              const hfLink = hfHref
                ? `<a class="repo-pill" href="${esc(hfHref)}" target="_blank" rel="noopener noreferrer" title="Open ${esc(a.hf_repo || "quant")} on Hugging Face">HF &#8599;</a>`
                : "";
              const fidTxt = s ? (state.qualityMode === "excl_rm" ? fmtFid(exclRmFid(s)) : fmtFid(s.fidelity_pct)) : "-";
              const klTxt = s ? `${fmtNum(qualityKlVal(s), 5)} KL` : "-";
              const deskWhyId = `qm-why-grp-${tier.slug}-${idx}`;
              const qmTip = `QuantMark Score ${ev.score.toFixed(1)} = 100 * QualityFit(${ev.qFit.toFixed(3)}) * ContextFit(${ev.cFit.toFixed(3)}) * HostFit(${ev.hFit.toFixed(2)})`;
              const qmCellHtml = `
                <div class="qm-score-row">
                  <span class="qm-score-main" title="${esc(qmTip)}">${ev.score.toFixed(1)}</span>
                  <button class="qm-why-btn" type="button" data-why-toggle="${esc(deskWhyId)}" aria-expanded="false" aria-controls="${esc(deskWhyId)}" aria-label="Why is this ranked here?" title="Why is this ranked here?">?</button>
                </div>
                <div class="score-sub">/ 100</div>`;
              const fidCellHtml = `<div class="score-main ${scCls}">${esc(fidTxt)}</div><div class="score-sub">${esc(klTxt)}</div>`;
              const nvmeRow = isNvmeStreamedOffload(a);
              const vramMain = (tier.kind === "unified" && !nvmeRow) ? `${memOf(a).total.toFixed(1)} GiB total` : `${memOf(a).vram.toFixed(1)} GiB VRAM`;
              return `
                <tr class="${topCls}${isPinned ? " row-pinned" : ""}" data-slug="${esc(a.slug)}" tabindex="0">
                  <td class="pin-col center">
                    <label class="pin-check-wrap" title="${esc(pinLabel)}">
                      <input class="pin-check" type="checkbox" data-pin-slug="${esc(a.slug)}"${isPinned ? " checked" : ""} aria-label="${esc(pinLabel)}">
                    </label>
                  </td>
                  <td>
                    <div class="q-cell">
                      <span class="rank-num">${idx + 1}</span>
                      <div class="q-text">
                        <div class="q-name">${esc(a.display_label || a.arm)}${baseBadgeHtml(a)}${belowFloorBadgeHtml(a, ev)}${frontierBadgeHtml(a)}${scoringModeBadgeHtml(a)}</div>
                        <div class="q-meta">
                          <span>${esc(a.provider)}</span>
                          <span class="${fmtBadgeClass(a.format_label)}" data-tip="${fmtTipKey(a.format_label)}">${esc(a.format_label)}</span>
                          ${actQuantBadgeHtml(a)}${qatBadgeHtml(a)}${tierHtml(a)}${pinBadgeHtml(a)}
                        </div>
                      </div>
                    </div>
                  </td>
                  <td class="right" title="${esc(memTip)}">
                    <div class="size-main">${esc(vramMain)}</div>
                    ${hostRamCellHtml(a, tier)}
                    <div class="size-sub">${esc(bpw)}</div>
                  </td>
                  <td class="right">${ctxCellHtml(ev)}</td>
                  <td class="right">${qmCellHtml}</td>
                  <td class="right">${fidCellHtml}</td>
                  <td>${domainMiniVisual(s)}</td>
                  <td class="right">${cvarHtml}</td>
                  <td class="center">${bmCellHtml(s)}</td>
                  <td class="center">
                    <div class="row-actions">
                      <button class="act-link" type="button" data-compare-slug="${esc(a.slug)}">Compare</button>
                      ${hfLink}
                    </div>
                  </td>
                </tr>
                <tr class="qm-why-row" id="${esc(deskWhyId)}" hidden>
                  <td colspan="10">${rankWhyPanelHtml(a, ev, { whyId: deskWhyId, closeId: deskWhyId, rankIdx: idx, totalInGroup: items.length, tierLabel: tier.label, isUnified: tier.kind === "unified", isQmRanked: isQm, rowWrapped: true })}</td>
                </tr>`;
            }).join("");

            const mobCards = visible.map(({ arm: a, ev }, idx) => {
              const s = primarySlice(a);
              const scCls = s ? fmtScoreClass(s.macro_all_kl) : "";
              const isPinned = state.pinnedSlugs.has(a.slug);
              const pinLabel = `Pin ${a.display_label || a.arm} onto the Pareto chart`;
              const mHfHref = a.hf_direct_url || a.hf_repo_url || "";
              const mHfLink = mHfHref ? `<a class="repo-pill" href="${esc(mHfHref)}" target="_blank" rel="noopener noreferrer">HF &#8599;</a>` : "";
              const fidTxt = s ? fmtFid(s.fidelity_pct) : "-";
              const klTxt = s ? `${fmtNum(s.macro_all_kl, 5)} KL` : "-";
              const cvar = metricVal(a, "cvar");
              const cvarMobTxt = cvar === null ? (isNulledLegacyCvar(s) ? "Excl." : "-") : fmtKl(cvar);
              const st = s ? (s.benchmax_status || "N/A") : "N/A";
              const m = memOf(a);
              const mobWhyId = `qm-why-mob-${tier.slug}-${idx}`;
              const fourthStatHtml = isQm
                ? `<div class="m-stat"><div class="m-stat-label">Fidelity</div><div class="m-stat-val ${scCls}">${esc(fidTxt)}</div></div>`
                : `<div class="m-stat"><div class="m-stat-label">QM Score</div><div class="m-stat-val">${ev.score.toFixed(1)}</div></div>`;
              return `
                <article class="m-card${isPinned ? " row-pinned" : ""}" data-slug="${esc(a.slug)}" tabindex="0" style="border-left:3px solid ${tier.color}">
                  <div class="m-card-head">
                    <div class="m-card-id">
                      <label class="pin-check-wrap m-pin-wrap" title="${esc(pinLabel)}">
                        <input class="pin-check" type="checkbox" data-pin-slug="${esc(a.slug)}"${isPinned ? " checked" : ""} aria-label="${esc(pinLabel)}">
                      </label>
                      <span class="m-rank">${idx + 1}</span>
                      <div class="m-title-wrap">
                        <div class="m-title">${esc(a.display_label || a.arm)}${baseBadgeHtml(a)}${belowFloorBadgeHtml(a, ev)}${frontierBadgeHtml(a)}</div>
                        <div class="m-meta">
                          <span>${esc(a.provider)}</span>
                          <span class="${fmtBadgeClass(a.format_label)}">${esc(a.format_label)}</span>
                        </div>
                      </div>
                    </div>
                    <div class="m-score-box">
                      <div class="qm-score-row">
                        <span class="${isQm ? "qm-score-main" : `m-score-num ${scCls}`}">${isQm ? ev.score.toFixed(1) : esc(fidTxt)}</span>
                        <button class="qm-why-btn" type="button" data-why-toggle="${esc(mobWhyId)}" aria-expanded="false" aria-controls="${esc(mobWhyId)}" aria-label="Why is this ranked here?" title="Why is this ranked here?">?</button>
                      </div>
                      <div class="m-score-sub">${isQm ? "QM / 100" : esc(klTxt)}</div>
                    </div>
                  </div>
                  <div class="m-stats">
                    <div class="m-stat"><div class="m-stat-label">${(tier.kind === "unified" && !isNvmeStreamedOffload(a)) ? "Total Pool" : "GPU VRAM"}</div><div class="m-stat-val">${runtimeFootprintGib(a, tier.kind === "unified").toFixed(1)} GiB</div></div>
                    <div class="m-stat"><div class="m-stat-label">${isNvmeStreamedOffload(a) ? "NVMe Engram" : "Host RAM"}</div><div class="m-stat-val">${isNvmeStreamedOffload(a) ? (m.ram > 0 ? `+${m.ram.toFixed(1)} GiB` : "0 GiB") : (tier.kind === "unified" ? "Shared" : (m.ram > 0 ? `+${m.ram.toFixed(1)} GiB` : "0 GiB"))}</div></div>
                    <div class="m-stat"><div class="m-stat-label">Est. Max Ctx</div><div class="m-stat-val">${ev.maxCtx !== null ? esc(fmtCtxTokens(ev.maxCtx)) : "Unknown"}</div></div>
                    ${fourthStatHtml}
                    <div class="m-stat"><div class="m-stat-label">Tail CVaR-5%</div><div class="m-stat-val">${esc(cvarMobTxt)}</div></div>
                    <div class="m-stat"><div class="m-stat-label">Benchmax</div><div class="m-stat-val ${bmClass(st)}">${esc(st)}</div></div>
                  </div>
                  ${rankWhyPanelHtml(a, ev, { whyId: mobWhyId, closeId: mobWhyId, rankIdx: idx, totalInGroup: items.length, tierLabel: tier.label, isUnified: tier.kind === "unified", isQmRanked: isQm })}
                  <div class="m-card-foot">
                    ${domainMiniVisual(s)}
                    <div class="row-actions">
                      <button class="act-link" type="button" data-compare-slug="${esc(a.slug)}">Compare</button>
                      ${mHfLink}
                    </div>
                  </div>
                </article>`;
            }).join("");

            bodyHtml = `
              <div class="hw-group-table-wrap">
                <table class="hw-group-table">
                  <thead>
                    <tr>
                      <th class="pin-col-th center"><span class="th-static" data-tip="chart_pin">Pin</span></th>
                      <th>Quant / Provider</th>
                      <th class="right"><span class="th-static" data-tip="vram_bpw">VRAM &amp; Host RAM</span></th>
                      <th class="right"><span class="th-static" data-tip="max_ctx">Est. Max Ctx<span class="th-sub">BF16 KV (&ge;128K)</span></span></th>
                      <th class="sortable right${isQm ? " sort-active" : ""}" aria-sort="${isQm ? "descending" : "none"}"><button class="th-btn" type="button" data-group-rank="qmscore" data-tip="qm_score">QM Score<span class="th-sub">0-100 fit</span><span class="arrow">${isQm ? "▼" : ""}</span></button></th>
                      <th class="sortable right${!isQm ? " sort-active" : ""}" aria-sort="${!isQm ? "ascending" : "none"}"><button class="th-btn" type="button" data-group-rank="kl" data-tip="fidelity">Fidelity / KL<span class="th-sub">128K+ qualifiers</span><span class="arrow">${!isQm ? "▲" : ""}</span></button></th>
                      <th><span class="th-static" data-tip="domains_10">10 Domains</span></th>
                      <th class="right"><span class="th-static" data-tip="cvar5">Tail CVaR-5%</span></th>
                      <th class="center"><span class="th-static" data-tip="benchmax">Benchmax</span></th>
                      <th class="center">Actions</th>
                    </tr>
                  </thead>
                  <tbody>${deskRows}</tbody>
                </table>
              </div>
              <div class="hw-group-mcards">${mobCards}</div>`;
          }
        }

        return `
          <section class="hw-group-section" id="hw-tier-sec-${esc(tier.slug)}" data-hw-tier-section="${esc(tier.slug)}" style="--tc:${tier.color}">
            <div class="hw-group-head${isCollapsed ? " is-collapsed" : ""}" ${isCollapsed ? `data-tier-toggle="${esc(tier.slug)}" role="button" tabindex="0"` : ""}>
              <div class="hw-group-head-l">
                <span class="hw-group-badge"><span class="tier-jump-dot"></span>${esc(tier.label)}</span>
                <span class="hw-group-meta">${capInfo} · <strong>${items.length}</strong> ${isBelowFloorTier ? 'fits (<80% Sweet Spot)' : 'qualify'}${collapsedNote}</span>
              </div>
              <div class="hw-group-head-r">
                ${topPickHtml}
                ${rightBtns}
              </div>
            </div>
            ${bodyHtml}
          </section>`;
      }).join("");

      groupedEl.innerHTML = jumpBarHtml + sectionsHtml;

      const bindActivate = (el, slug) => {
        el.addEventListener("click", (e) => {
          if (e.target && e.target.closest && e.target.closest(".pin-col, .pin-check-wrap, .pin-check, a.repo-pill, [data-compare-slug], .qm-why-btn, .qm-why-panel, .qm-why-row")) return;
          openDrawer(slug, "domains");
        });
        el.addEventListener("keydown", (e) => {
          if (e.target !== el) return;
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openDrawer(slug, "domains"); }
        });
      };
      const hl = (slug, on) => {
        document.querySelectorAll(`#pareto-svg .p-dot[data-slug="${CSS.escape(slug)}"]`).forEach(d => d.classList.toggle("hl", on));
      };
      groupedEl.querySelectorAll("[data-group-rank]").forEach(btn => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          setRankMode(btn.dataset.groupRank);
        });
      });
      groupedEl.querySelectorAll("tr[data-slug]").forEach(tr => {
        bindActivate(tr, tr.dataset.slug);
        tr.addEventListener("mouseenter", () => hl(tr.dataset.slug, true));
        tr.addEventListener("mouseleave", () => hl(tr.dataset.slug, false));
      });
      groupedEl.querySelectorAll("article[data-slug]").forEach(card => bindActivate(card, card.dataset.slug));
      groupedEl.querySelectorAll("td.pin-col").forEach(td => {
        td.addEventListener("click", (e) => {
          e.stopPropagation();
          if (e.target && e.target.closest && e.target.closest(".pin-check-wrap")) return;
          const cb = td.querySelector("input.pin-check");
          if (cb) togglePinSlug(cb.dataset.pinSlug, !cb.checked);
        });
      });
      groupedEl.querySelectorAll(".pin-check-wrap").forEach(lbl => lbl.addEventListener("click", e => e.stopPropagation()));
      groupedEl.querySelectorAll("input.pin-check[data-pin-slug]").forEach(cb => {
        cb.addEventListener("click", e => e.stopPropagation());
        cb.addEventListener("change", e => { e.stopPropagation(); togglePinSlug(cb.dataset.pinSlug, cb.checked); });
      });
      groupedEl.querySelectorAll("a.repo-pill").forEach(lnk => lnk.addEventListener("click", e => e.stopPropagation()));
      groupedEl.querySelectorAll("[data-compare-slug]").forEach(btn => {
        btn.addEventListener("click", e => { e.stopPropagation(); openDrawer(btn.dataset.compareSlug, "compare"); });
      });
      groupedEl.querySelectorAll("[data-jump-tier]").forEach(btn => {
        btn.addEventListener("click", () => jumpToTierSection(btn.dataset.jumpTier));
      });
      groupedEl.querySelectorAll("[data-tier-more]").forEach(btn => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const sl = btn.dataset.tierMore;
          if (state.tierExpanded.has(sl)) state.tierExpanded.delete(sl);
          else state.tierExpanded.add(sl);
          renderTable();
        });
      });
      groupedEl.querySelectorAll("[data-tier-toggle]").forEach(btn => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const sl = btn.dataset.tierToggle;
          const sec = document.getElementById(`hw-tier-sec-${sl}`);
          const wasCollapsed = Boolean(sec && sec.querySelector(".hw-group-head.is-collapsed"));
          state.tierOpenOverrides.set(sl, wasCollapsed);
          renderTable();
        });
      });
      wireWhyToggles(groupedEl);

      syncPinUi();
      syncRigUi();
      const scCounts = modelScopeCounts();
      const shownFbSlugs = new Set();
      tiers.forEach(t => {
        if (t.isBelowFloorTier) t.items.forEach(it => shownFbSlugs.add(it.arm.slug));
      });
      const groupedInScope = activePoolArms().filter(
        a => inSweetSpot(a, modelMetaByKey(a.family_key)) || a.is_official_base === true || shownFbSlugs.has(a.slug)
      ).length;
      const matchedCount = rows.length + shownFbSlugs.size;
      const hiddenOutside = Math.max(0, scCounts.all - groupedInScope);
      const scopeFootNote = (state.scopeMode === "sweet" && hiddenOutside > 0)
        ? ` in Sweet Spot (${hiddenOutside} outside hidden)`
        : "";
      foot.innerHTML = `
        <span>Grouped into ${tiers.length} hardware tier${tiers.length === 1 ? "" : "s"} (${matchedCount} matching ${matchedCount === 1 ? "entry" : "entries"}${esc(scopeFootNote)}) · Ranked by <strong>${isQm ? "QuantMark Score" : "Pure KL"}</strong> with real usable VRAM &amp; 128K minimum context.</span>
        <div><button class="btn" type="button" id="switch-flat-btn">Switch to All Quants</button></div>`;
      const sf = document.getElementById("switch-flat-btn");
      if (sf) sf.addEventListener("click", () => setLayoutMode("flat"));
    }
    function renderTable() {
      syncLayoutAndRankUi();
      updateSortIndicators();
      renderMakers();
      const groupedEl = document.getElementById("hw-grouped-shell");
      const flatScroll = document.getElementById("flat-table-scroll");
      const body = document.getElementById("table-body");
      const mCards = document.getElementById("mobile-cards");
      const foot = document.getElementById("table-foot");
      const rows = filteredArms();
      const hwOn = isHardwareMode();
      const allModelCount = activePoolArms().length;
      const rigNow = rigSpec();
      const showCtxCol = Boolean(rigNow && rigNow.budgetGib !== null);
      const ctxTh = document.getElementById("ctx-col-th");
      if (ctxTh) ctxTh.hidden = !showCtxCol;

      if (useGroupedHardwareLayout()) {
        const groupedRows = filteredArms(false, false, true);
        const fallbackRows = state.scopeMode === "sweet"
          ? filteredArms(true, false, true).filter(isEligibleNearFloorFallbackArm)
          : [];
        if (groupedRows.length > 0 || (fallbackRows.length > 0 && activeTiersForModel(state.model, groupedRows, fallbackRows).some(t => t.items.length > 0))) {
          renderGroupedTable(groupedRows, allModelCount, fallbackRows);
          return;
        }
      }
      if (groupedEl) groupedEl.hidden = true;
      if (flatScroll) flatScroll.hidden = false;
      if (mCards) mCards.hidden = false;

      if (!rows.length) {
        const allMatches = state.scopeMode === "sweet" ? filteredArms(true).length : 0;
        const rigNowEmpty = rigSpec();
        const msg = (!hwOn && allModelCount === 0)
          ? "Evaluations for this model are queued in the 24/7 run pipeline and will appear automatically as they complete."
          : (state.makers && !state.makers.size)
          ? "No makers are selected. Pick one or more from the Makers menu."
          : (allMatches > 0
            ? `No quants in Sweet Spot match your current filters (${allMatches} matching quant${allMatches === 1 ? "" : "s"} available under All).`
            : (hwOn && rigNowEmpty
              ? `No benchmarked quants fit ${rigNowEmpty.label} (${rigLabel(rigNowEmpty)}) with your current filters. Try choosing a larger hardware tier or clearing Filters.`
              : "No quants match your current size or filter criteria. Try raising the hardware size preset or clearing filters."));
        const switchBtn = allMatches > 0
          ? `<div style="margin-top:10px"><button class="btn" type="button" data-empty-show-all="1">Show All (${allModelCount})</button></div>`
          : "";
        body.innerHTML = `<tr><td colspan="${showCtxCol ? 12 : 11}"><div class="empty-state"><h3>No matching quants</h3><div>${esc(msg)}</div>${switchBtn}</div></td></tr>`;
        mCards.innerHTML = `<div class="empty-state"><h3>No matching quants</h3><div>${esc(msg)}</div>${switchBtn}</div>`;
        foot.innerHTML = `<span>0 shown (${allModelCount} total ${hwOn ? "fitting this hardware" : "for this model"})</span>`;
        [body, mCards].forEach(root => {
          root.querySelectorAll("[data-empty-show-all]").forEach(btn => {
            btn.addEventListener("click", () => setScopeMode("all"));
          });
        });
        return;
      }

      const fidelityTier = (arm) => {
        const sl = primarySlice(arm);
        const f = sl ? (state.qualityMode === "excl_rm" ? exclRmFid(sl) : (isNum(sl.fidelity_pct) ? Number(sl.fidelity_pct) : null)) : null;
        if (f === null) return { id: "u", code: "-", name: "Unscored", short: "-", range: "n/a" };
        if (f >= 97.0) return { id: "s", code: "S", name: "Near-Lossless", short: "Lossless", range: ">=97%" };
        if (f >= 95.0) return { id: "a", code: "A", name: "High Fidelity", short: "High", range: "95-97%" };
        if (f >= 92.0) return { id: "b", code: "B", name: "Balanced", short: "Balanced", range: "92-95%" };
        if (f >= 88.0) return { id: "c", code: "C", name: "Compact", short: "Compact", range: "88-92%" };
        return { id: "d", code: "D", name: "Extreme", short: "Extreme", range: "<88%" };
      };
      const visible = state.showAll ? rows : rows.slice(0, DEFAULT_TOP_N);
      const tiers = visible.map(fidelityTier);
      const isQmRig = state.rankMode === "qmscore" && showCtxCol;
      const groupByTier = state.sortKey === "kl" && state.qualityMode !== "nkl" && !isQmRig;
      const runInfo = visible.map(() => ({ start: false, span: 1, runId: 0 }));
      if (groupByTier) {
        let i = 0;
        while (i < tiers.length) {
          let j = i + 1;
          while (j < tiers.length && tiers[j].id === tiers[i].id) j += 1;
          runInfo[i] = { start: true, span: j - i, runId: i };
          for (let k = i + 1; k < j; k++) runInfo[k] = { start: false, span: j - i, runId: i };
          i = j;
        }
      }
      const maxCvar = Math.max(0, ...rows.map(a => metricVal(a, "cvar") ?? 0));
      const flatWhyTemplates = [];
      const flatHwFbSlugs = (hwOn && showCtxCol) ? hardwareFallbackSlugsForRig(rigNow) : null;
      body.innerHTML = visible.map((a, idx) => {
        const s = primarySlice(a);
        const t = tiers[idx];
        const ri = runInfo[idx];
        const allowFb = Boolean(flatHwFbSlugs && flatHwFbSlugs.has(a.slug));
        const ev = showCtxCol ? tierEvaluation(a, rigNow, rigNow.ram, allowFb) : null;
        const { size, bpw, memSub, memTip } = sizeStrings(a);
        const scCls = s ? fmtScoreClass(s.macro_all_kl) : "";
        const topCls = idx === 0 ? "top-1" : (idx === 1 ? "top-2" : (idx === 2 ? "top-3" : ""));
        const isPinned = state.pinnedSlugs.has(a.slug);
        const rowCls = `${topCls} tier-row tier-${t.id}${groupByTier && ri.start ? " tier-start" : ""}${isPinned ? " row-pinned" : ""}`.trim();
        const pinLabel = `Pin ${a.display_label || a.arm} onto the Pareto chart`;
        const cvar = metricVal(a, "cvar");
        const scoreMainTxt = (() => {
          if (!s) return "-";
          if (state.qualityMode === "nkl") return isNum(s.nkl) ? `${(Number(s.nkl) * 100).toFixed(2)}%` : "-";
          if (state.qualityMode === "excl_rm") return fmtFid(exclRmFid(s));
          return fmtFid(s.fidelity_pct);
        })();
        const scoreSubTxt = (() => {
          if (!s) return "-";
          if (state.qualityMode === "nkl") return `NKL · ${fmtNum(s.macro_all_kl, 5)} KL`;
          if (state.qualityMode === "excl_rm") {
            const ekl = exclRmKl(s);
            return ekl !== null ? `${fmtNum(ekl, 5)} KL (9d)` : "-";
          }
          return `${fmtNum(s.macro_all_kl, 5)} KL`;
        })();
        const bestFit = !ev ? bestFitTierEval(a) : null;
        const flatEv = ev || (bestFit ? bestFit.ev : null);
        const flatTierLbl = ev ? (rigNow.shortLabel || rigNow.label || "") : (bestFit ? bestFit.tier.shortLabel : "");
        const flatTierFullLbl = ev ? (rigNow.label || rigNow.shortLabel || "") : (bestFit ? bestFit.tier.label : "");
        const flatIsUnified = ev ? Boolean(rigNow.unified) : Boolean(bestFit && bestFit.tier.kind === "unified");
        const flatWhyId = `qm-why-flat-${idx}`;
        if (flatEv) {
          const panelHtml = rankWhyPanelHtml(a, flatEv, {
            whyId: flatWhyId,
            closeId: flatWhyId,
            rankIdx: ev ? idx : null,
            totalInGroup: ev ? rows.length : null,
            tierLabel: flatTierFullLbl,
            isUnified: flatIsUnified,
            isQmRanked: isQmRig || state.sortKey === "qm",
            isBestFitFallback: !ev,
            rowWrapped: true,
          });
          const colSpan = (showCtxCol ? 13 : 12) - (groupByTier ? 1 : 0);
          flatWhyTemplates.push(`<template id="${esc(flatWhyId)}" data-dynamic-row="1" data-colspan="${colSpan}">${panelHtml}</template>`);
        }
        const qmCellFlatHtml = flatEv
          ? `<div class="qm-score-row"><span class="qm-score-main" title="${esc(`QuantMark Score ${flatEv.score.toFixed(1)} (${flatTierLbl}) = 100 * Q(${flatEv.qFit.toFixed(3)}) * C(${flatEv.cFit.toFixed(3)}) * H(${flatEv.hFit.toFixed(2)})`)}">${flatEv.score.toFixed(1)}</span><button class="qm-why-btn" type="button" data-why-toggle="${esc(flatWhyId)}" aria-expanded="false" aria-controls="${esc(flatWhyId)}" aria-label="Why is this ranked here?" title="Why is this ranked here?">?</button></div><div class="score-sub">${esc(flatTierLbl)}</div>`
          : `<span class="cell-na" title="Exceeds standard hardware tiers at 128K context">-</span>`;
        const scoreBlockHtml = `<div class="score-main ${scCls}">${esc(scoreMainTxt)}</div><div class="score-sub">${esc(scoreSubTxt)}</div>`;
        const cvarHtml = cvar === null
          ? (isNulledLegacyCvar(s)
            ? '<span class="cell-na" title="Excluded: legacy row-avg CVaR-5% awaiting global token-tail re-emit">Excluded</span>'
            : '<span class="cell-na">-</span>')
          : `<div class="cell-main">${fmtKl(cvar)}</div><div class="rel-bar" aria-hidden="true"><span style="width:${maxCvar > 0 ? Math.max(4, (cvar / maxCvar) * 100).toFixed(1) : 0}%"></span></div>`;
        const hfHref = a.hf_direct_url || a.hf_repo_url || "";
        const hfLink = hfHref
          ? `<a class="repo-pill" href="${esc(hfHref)}" target="_blank" rel="noopener noreferrer" title="Open ${esc(a.hf_repo || "quant")} on Hugging Face" aria-label="Hugging Face repo for ${esc(a.display_label || a.arm)}">HF &#8599;</a>`
          : "";
        let railCell = "";
        if (groupByTier) {
          if (ri.start) {
            const lbl = ri.span >= 3
              ? `<span class="tier-rail-lbl">${esc(t.code)} · ${esc(t.name)} <span class="tier-range-tag">${esc(t.range)}</span></span>`
              : (ri.span === 2
                ? `<span class="tier-rail-lbl">${esc(t.code)} · ${esc(t.short)}</span>`
                : `<span class="tier-rail-mini">${esc(t.code)}</span>`);
            railCell = `<td class="tier-rail tier-${t.id}" data-tier-run="${ri.runId}" data-base-span="${ri.span}" rowspan="${ri.span}" title="Tier ${esc(t.code)}: ${esc(t.name)} (${esc(t.range)} fidelity) - ${ri.span} quant${ri.span === 1 ? "" : "s"}">${lbl}</td>`;
          }
        } else {
          railCell = `<td class="tier-rail tier-${t.id}" title="Tier ${esc(t.code)}: ${esc(t.name)} (${esc(t.range)} fidelity)"><span class="tier-rail-mini">${esc(t.code)}</span></td>`;
        }
        return `
          <tr class="${rowCls}" data-slug="${esc(a.slug)}"${flatEv ? ` data-why-anchor="${esc(flatWhyId)}"` : ""}${groupByTier ? ` data-tier-run="${ri.runId}"` : ""} tabindex="0">
            ${railCell}
            <td class="pin-col center">
              <label class="pin-check-wrap" title="${esc(pinLabel)}">
                <input class="pin-check" type="checkbox" data-pin-slug="${esc(a.slug)}"${isPinned ? " checked" : ""} aria-label="${esc(pinLabel)}">
              </label>
            </td>
            <td class="sticky-col">
              <div class="q-cell">
                <span class="rank-num">${idx + 1}</span>
                <div class="q-text">
                  <div class="q-name">${esc(a.display_label || a.arm)}${baseBadgeHtml(a)}${belowFloorBadgeHtml(a, ev)}${frontierBadgeHtml(a)}${scoringModeBadgeHtml(a)}</div>
                  <div class="q-meta">
                    ${modelBadgeHtml(a)}
                    <span>${esc(a.provider)}</span>
                    <span class="${fmtBadgeClass(a.format_label)}" data-tip="${fmtTipKey(a.format_label)}">${esc(a.format_label)}</span>
                    ${actQuantBadgeHtml(a)}${qatBadgeHtml(a)}${tierHtml(a)}${pinBadgeHtml(a)}
                  </div>
                </div>
              </div>
            </td>
            <td class="right" title="${esc(memTip)}">
              <div class="size-main">${esc(size)}</div>
              ${memSub ? `<div class="mem-sub">${esc(memSub)}</div>` : `<div class="host-need-none">0 GiB host RAM</div>`}
              <div class="size-sub">${esc(bpw)}</div>
              ${footprintScopeBadgeHtml(a)}
              ${fitPillHtml(a, flatHwFbSlugs)}
            </td>
            ${showCtxCol ? `<td class="right">${ctxCellHtml(ev)}</td>` : ""}
            <td class="right">${qmCellFlatHtml}</td>
            <td class="right">
              ${scoreBlockHtml}
            </td>
            <td>${domainMiniVisual(s)}</td>
            <td class="right">${cvarHtml}</td>
            <td class="right">${longCellHtml(s)}</td>
            <td class="right">${procCellHtml(a)}</td>
            <td class="center">${bmCellHtml(s)}</td>
            <td class="center">
              <div class="row-actions">
                <button class="act-link" type="button" data-compare-slug="${esc(a.slug)}" aria-label="Compare ${esc(a.display_label || a.arm)} side by side">Compare</button>
                ${hfLink}
              </div>
            </td>
          </tr>`;
      }).join("");
      let whyHost = document.getElementById("flat-why-templates");
      if (!whyHost && flatScroll) {
        whyHost = document.createElement("div");
        whyHost.id = "flat-why-templates";
        whyHost.hidden = true;
        flatScroll.appendChild(whyHost);
      }
      if (whyHost) whyHost.innerHTML = flatWhyTemplates.join("");

      mCards.innerHTML = visible.map((a, idx) => {
        const s = primarySlice(a);
        const t = tiers[idx];
        const ri = runInfo[idx];
        const allowFb = Boolean(flatHwFbSlugs && flatHwFbSlugs.has(a.slug));
        const ev = showCtxCol ? tierEvaluation(a, rigNow, rigNow.ram, allowFb) : null;
        const { size, bpwShort, memSubShort, memTip } = sizeStrings(a);
        const scCls = s ? fmtScoreClass(s.macro_all_kl) : "";
        const topCls = idx === 0 ? "top-1" : (idx === 1 ? "top-2" : (idx === 2 ? "top-3" : ""));
        const st = s ? (s.benchmax_status || "N/A") : "N/A";
        const bmTxt = s && isNum(s.benchmax_did_pct)
          ? `${esc(st)} ${fmtSignedPct(s.benchmax_did_pct, 1)} DiD`
          : (s && isNum(s.benchmax_ratio) ? `${esc(st)} ${Number(s.benchmax_ratio).toFixed(2)}×` : esc(st));
        const mHead = (groupByTier && ri.start)
          ? `<div class="m-tier-head tier-${t.id}"><span>Tier ${esc(t.code)} · ${esc(t.name)}</span><span class="m-tier-rng">${esc(t.range)} fidelity · ${ri.span}</span></div>`
          : "";
        const isPinned = state.pinnedSlugs.has(a.slug);
        const pinLabel = `Pin ${a.display_label || a.arm} onto the Pareto chart`;
        const mHfHref = a.hf_direct_url || a.hf_repo_url || "";
        const mHfLink = mHfHref
          ? `<a class="repo-pill" href="${esc(mHfHref)}" target="_blank" rel="noopener noreferrer" title="Open ${esc(a.hf_repo || "quant")} on Hugging Face">HF &#8599;</a>`
          : "";
        const mScoreMain = (() => {
          if (!s) return "-";
          if (state.qualityMode === "nkl") return isNum(s.nkl) ? `${(Number(s.nkl) * 100).toFixed(2)}%` : "-";
          if (state.qualityMode === "excl_rm") return fmtFid(exclRmFid(s));
          return fmtFid(s.fidelity_pct);
        })();
        const mScoreSub = (() => {
          if (!s) return "-";
          if (state.qualityMode === "nkl") return `NKL · ${fmtNum(s.macro_all_kl, 5)} KL`;
          if (state.qualityMode === "excl_rm") {
            const ekl = exclRmKl(s);
            return ekl !== null ? `${fmtNum(ekl, 5)} KL (9d)` : "-";
          }
          return `${fmtNum(s.macro_all_kl, 5)} KL`;
        })();
        const bestFitMob = !ev ? bestFitTierEval(a) : null;
        const mobFlatEv = ev || (bestFitMob ? bestFitMob.ev : null);
        const mobFlatTierLbl = ev ? (rigNow.label || rigNow.shortLabel || "") : (bestFitMob ? bestFitMob.tier.label : "");
        const mobFlatUnified = ev ? Boolean(rigNow.unified) : Boolean(bestFitMob && bestFitMob.tier.kind === "unified");
        const mobFlatWhyId = `qm-why-mflat-${idx}`;
        const mobWhyBtn = mobFlatEv
          ? `<button class="qm-why-btn" type="button" data-why-toggle="${esc(mobFlatWhyId)}" aria-expanded="false" aria-controls="${esc(mobFlatWhyId)}" aria-label="Why is this ranked here?" title="Why is this ranked here?">?</button>`
          : "";
        const mScoreBoxHtml = (isQmRig && ev)
          ? `<div class="qm-score-row"><span class="m-score-num qm-score-main">${ev.score.toFixed(1)}</span>${mobWhyBtn}</div><div class="m-score-sub ${scCls}">${esc(mScoreMain)} · QM / 100</div>`
          : `<div class="qm-score-row"><span class="m-score-num ${scCls}">${esc(mScoreMain)}</span>${mobWhyBtn}</div><div class="m-score-sub">${esc(mScoreSub)}</div>${ev ? `<div class="m-score-sub">QM ${ev.score.toFixed(1)}</div>` : ""}`;
        const mCtxStatHtml = ev
          ? `<div class="m-stat"><div class="m-stat-label">Est. Max Ctx</div><div class="m-stat-val">${ctxCellHtml(ev, true)}</div></div>`
          : "";
        const mWhyPanelHtml = mobFlatEv
          ? rankWhyPanelHtml(a, mobFlatEv, {
              whyId: mobFlatWhyId,
              closeId: mobFlatWhyId,
              rankIdx: ev ? idx : null,
              totalInGroup: ev ? rows.length : null,
              tierLabel: mobFlatTierLbl,
              isUnified: mobFlatUnified,
              isQmRanked: isQmRig || state.sortKey === "qm",
              isBestFitFallback: !ev,
            })
          : "";
        return `${mHead}
          <article class="m-card tier-card tier-${t.id} ${topCls}${isPinned ? " row-pinned" : ""}" data-slug="${esc(a.slug)}" tabindex="0" aria-label="Inspect ${esc(a.display_label || a.arm)}">
            <div class="m-card-head">
              <div class="m-card-id">
                <label class="pin-check-wrap m-pin-wrap" title="${esc(pinLabel)}">
                  <input class="pin-check" type="checkbox" data-pin-slug="${esc(a.slug)}"${isPinned ? " checked" : ""} aria-label="${esc(pinLabel)}">
                </label>
                <span class="m-rank">${idx + 1}</span>
                <div class="m-title-wrap">
                  <div class="m-title">${esc(a.display_label || a.arm)}${baseBadgeHtml(a)}${belowFloorBadgeHtml(a, ev)}${frontierBadgeHtml(a)}${scoringModeBadgeHtml(a)}</div>
                  <div class="m-meta">
                    ${modelBadgeHtml(a)}
                    <span>${esc(a.provider)}</span>
                    <span class="${fmtBadgeClass(a.format_label)}" data-tip="${fmtTipKey(a.format_label)}">${esc(a.format_label)}</span>
                    ${actQuantBadgeHtml(a)}${qatBadgeHtml(a)}${tierHtml(a)}${pinBadgeHtml(a)}
                    ${footprintScopeBadgeHtml(a)}${fitPillHtml(a, flatHwFbSlugs)}
                  </div>
                </div>
              </div>
              <div class="m-score-box">
                ${mScoreBoxHtml}
              </div>
            </div>
            <div class="m-stats">
              <div class="m-stat" title="${esc(memTip)}"><div class="m-stat-label">${state.sizeMode === "total" ? "Total" : "GPU VRAM"}</div><div class="m-stat-val">${esc(size)}</div>${memSubShort ? `<div class="m-stat-sub">${esc(memSubShort)}</div>` : `<div class="m-stat-sub">0 GiB RAM</div>`}</div>
              ${mCtxStatHtml}
              <div class="m-stat"><div class="m-stat-label">${state.sizeMode === "total" ? "Total BPW" : "GPU BPW"}</div><div class="m-stat-val">${esc(bpwShort)}</div></div>
              <div class="m-stat"><div class="m-stat-label">Tail CVaR-5%</div><div class="m-stat-val">${s && isNum(s.cvar5_kl) ? fmtKl(s.cvar5_kl) : (isNulledLegacyCvar(s) ? "Excl." : "-")}</div></div>
              <div class="m-stat"><div class="m-stat-label">32K KL</div><div class="m-stat-val">${s && isNum(s.long_32k_kl) ? fmtKl(s.long_32k_kl) : "-"}</div></div>
              <div class="m-stat"><div class="m-stat-label">L2 Proc</div><div class="m-stat-val">${a.proc && isNum(a.proc.fidelity_pct) ? fmtFid(a.proc.fidelity_pct) : "-"}</div></div>
              <div class="m-stat"><div class="m-stat-label">Benchmax</div><div class="m-stat-val ${bmClass(st)}">${bmTxt}</div></div>
            </div>
            ${mWhyPanelHtml}
            <div class="m-card-foot">
              ${domainMiniVisual(s)}
              <div class="row-actions">
                <button class="act-link" type="button" data-compare-slug="${esc(a.slug)}">Compare</button>
                ${mHfLink}
              </div>
            </div>
          </article>`;
      }).join("");

      const bindActivate = (el, slug) => {
        el.addEventListener("click", (e) => {
          if (e.target && e.target.closest && e.target.closest(".tier-rail, .pin-col, .pin-check-wrap, .pin-check, a.repo-pill, .qm-why-btn, .qm-why-panel, .qm-why-row")) return;
          openDrawer(slug, "domains");
        });
        el.addEventListener("keydown", (e) => {
          if (e.target !== el) return;
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openDrawer(slug, "domains");
          }
        });
      };
      const hl = (slug, on) => {
        document.querySelectorAll(`#pareto-svg .p-dot[data-slug="${CSS.escape(slug)}"]`).forEach(d => d.classList.toggle("hl", on));
      };
      body.querySelectorAll("tr[data-slug]").forEach(tr => {
        bindActivate(tr, tr.dataset.slug);
        tr.addEventListener("mouseenter", () => hl(tr.dataset.slug, true));
        tr.addEventListener("mouseleave", () => hl(tr.dataset.slug, false));
        tr.addEventListener("focus", () => hl(tr.dataset.slug, true));
        tr.addEventListener("blur", () => hl(tr.dataset.slug, false));
      });
      mCards.querySelectorAll("article[data-slug]").forEach(card => bindActivate(card, card.dataset.slug));
      [body, mCards].forEach(root => {
        root.querySelectorAll("td.pin-col").forEach(td => {
          td.addEventListener("click", (e) => {
            e.stopPropagation();
            if (e.target && e.target.closest && e.target.closest(".pin-check-wrap")) return;
            const cb = td.querySelector("input.pin-check");
            if (cb) togglePinSlug(cb.dataset.pinSlug, !cb.checked);
          });
        });
        root.querySelectorAll(".pin-check-wrap").forEach(lbl => {
          lbl.addEventListener("click", (e) => { e.stopPropagation(); });
        });
        root.querySelectorAll("input.pin-check[data-pin-slug]").forEach(cb => {
          cb.addEventListener("click", (e) => { e.stopPropagation(); });
          cb.addEventListener("change", (e) => {
            e.stopPropagation();
            togglePinSlug(cb.dataset.pinSlug, cb.checked);
          });
        });
        root.querySelectorAll("[data-recipes-slug]").forEach(btn => {
          btn.addEventListener("click", (e) => { e.stopPropagation(); openDrawer(btn.dataset.recipesSlug, "recipes"); });
        });
        root.querySelectorAll("a.repo-pill").forEach(lnk => {
          lnk.addEventListener("click", (e) => { e.stopPropagation(); });
        });
        root.querySelectorAll("[data-card-slug]").forEach(btn => {
          btn.addEventListener("click", (e) => { e.stopPropagation(); openDrawer(btn.dataset.cardSlug, "card"); });
        });
        root.querySelectorAll("[data-compare-slug]").forEach(btn => {
          btn.addEventListener("click", (e) => { e.stopPropagation(); openDrawer(btn.dataset.compareSlug, "compare"); });
        });
      });
      wireWhyToggles(body);
      wireWhyToggles(mCards);
      syncPinUi();

      const fitNote = rigNow ? ` · filtered to ${rigLabel(rigNow)}` : "";
      const thLbl = document.getElementById("size-th-label");
      if (thLbl) thLbl.textContent = state.sizeMode === "total" ? "Total / Host RAM" : "VRAM / Host RAM";
      const klLbl = document.getElementById("kl-th-label");
      if (klLbl) {
        klLbl.textContent = state.qualityMode === "nkl"
          ? "NKL / KL"
          : (state.qualityMode === "excl_rm" ? "Excl. RealMark (9)" : "Fidelity / KL");
      }
      syncRigUi();
      const moreBtn = rows.length > DEFAULT_TOP_N
        ? `<button class="btn" type="button" id="see-all-btn">${state.showAll ? `Show top ${DEFAULT_TOP_N}` : `Show all ${rows.length} quants`}</button>`
        : "";
      const scCounts = modelScopeCounts();
      const flatInScope = hwOn
        ? activePoolArms().filter(a => inSweetSpot(a, modelMetaByKey(a.family_key)) || a.is_official_base === true || Boolean(flatHwFbSlugs && flatHwFbSlugs.has(a.slug))).length
        : scCounts.sweet;
      const hiddenOutsideFlat = Math.max(0, scCounts.all - flatInScope);
      const scopeFootNote = (state.scopeMode === "sweet" && hiddenOutsideFlat > 0)
        ? ` in Sweet Spot (${hiddenOutsideFlat} outside hidden)`
        : "";
      const hwFamCount = hwOn ? new Set(rows.map(a => a.family_key)).size : 0;
      const hwAcrossTxt = hwOn ? ` across ${hwFamCount} model${hwFamCount === 1 ? "" : "s"}` : "";
      foot.innerHTML = `
        <span>Showing ${visible.length} of ${rows.length} matching quant(s)${esc(hwAcrossTxt)}${esc(scopeFootNote)}${esc(fitNote)} · ${IS_TOUCH ? "Tap" : "Click"} any row for all 10 domains, reliability, compare &amp; PNG card.</span>
        <div>${moreBtn}</div>`;
      const seeAll = document.getElementById("see-all-btn");
      if (seeAll) {
        seeAll.addEventListener("click", () => {
          state.showAll = !state.showAll;
          renderTable();
        });
      }
    }

    /* ---------- Pareto dot dwell tooltip ----------
       Opens only after the pointer rests on ONE dot for P_TIP_DWELL_MS. The dwell timer is cleared on
       pointerleave, so sweeping across dense clusters never flashes a popup. The tooltip stays open
       while the dot or the tooltip itself is hovered (a short grace lets the pointer cross the gap),
       is clamped/flipped inside the chart panel and viewport, and closes on click, leave, Esc, or scroll. */
    const P_TIP_DWELL_MS = 250;
    const P_TIP_GRACE_MS = 90;
    let pTipTimer = null, pTipHideTimer = null, pTipSlug = null, pTipDot = null;
    let paretoTipData = new Map();
    function clearPTipTimers() {
      clearTimeout(pTipTimer); clearTimeout(pTipHideTimer);
      pTipTimer = null; pTipHideTimer = null;
    }
    function hidePTip() {
      clearPTipTimers();
      const el = document.getElementById("p-tip");
      if (el) { el.classList.remove("show"); el.hidden = true; el.removeAttribute("data-slug"); }
      if (pTipDot) pTipDot.removeAttribute("aria-describedby");
      pTipSlug = null; pTipDot = null;
    }
    function schedulePTipHide() {
      clearTimeout(pTipHideTimer);
      pTipHideTimer = setTimeout(hidePTip, P_TIP_GRACE_MS);
    }
    function pTipHtml(d) {
      const a = d.arm, s = primarySlice(a) || {};
      const hwOn = isHardwareMode();
      const rig = rigSpec();
      const kvLeft = hwOn ? kvHeadroomGib(a, rig) : null;
      const tipTier = rig && rig.budgetGib !== null
        ? rig
        : HW_PRESETS.filter(p => p.kind === (state.sizeMode === "total" ? "unified" : "gpu")).find(p => tierEvaluation(a, p, state.customRam).qualifies) || null;
      const tipEv = tipTier ? tierEvaluation(a, tipTier, state.customRam) : null;
      const t1 = a.top1_pct ? (a.top1_pct.full_release ?? a.top1_pct.full_standard ?? a.top1_pct.fast_core) : null;
      const gBpw = gpuBpwVal(a);
      const tBpw = totalBpwVal(a);
      const hasDistinctTotalBpw = tBpw !== null && (gBpw === null || Math.abs(tBpw - gBpw) > 0.005);
      const row = (k, v) => `<div class="p-tip-k">${k}</div><div class="p-tip-v">${v}</div>`;
      const rows = [
        ...(hwOn ? [row("Model", esc(a.family_display || modelShortName(a)))] : []),
        row("Fidelity (10d)", fmtFid(d.fid)),
        row("Macro KL (10d)", fmtKl(d.kl)),
        ...(exclRmKl(s) !== null ? [row("Excl. RealMark (9d)", `${fmtFid(exclRmFid(s))} (${fmtKl(exclRmKl(s))})`)] : []),
        ...(isNum(s.nkl) ? [row("NKL", `${(Number(s.nkl) * 100).toFixed(2)}%`)] : []),
        row(a.bpw_kind === "routed" ? "Routed BPW" : (memOf(a).ram > 0 ? "GPU BPW (excl. host)" : "GPU BPW"), gBpw !== null ? gBpw.toFixed(2) : "-"),
        ...(hasDistinctTotalBpw ? [row("Total BPW", tBpw.toFixed(2))] : []),
        row("GPU VRAM", fmtGib(memOf(a).vram, 2)),
        ...(memOf(a).ram > 0 ? [row(isNvmeStreamedOffload(a) ? "NVMe (Engram)" : "System RAM", `+${memOf(a).ram.toFixed(2)} GiB`), row(isNvmeStreamedOffload(a) ? "Total Storage" : "Total", fmtGib(memOf(a).total, 2))] : []),
        ...(kvLeft !== null && rig ? [row("KV Headroom", `${kvLeft.toFixed(1)} GiB left on ${rig.totalGib} GB`)] : []),
        ...(tipEv && tipTier ? [row(`Est. Max Ctx (${tipTier.shortLabel})`, tipEv.maxCtx !== null ? `${fmtCtxTokens(tipEv.maxCtx)} tok` : "KV unknown"), row(`QM Score (${tipTier.shortLabel})`, `${tipEv.score.toFixed(1)} / 100`)] : []),
        row("Top-1 match", isNum(t1) ? `${Number(t1).toFixed(2)}%` : "-"),
      ];
      if (isNum(s.cvar5_kl)) rows.push(row("Tail CVaR-5%", fmtKl(s.cvar5_kl)));
      else if (isNulledLegacyCvar(s)) rows.push(row("Tail CVaR-5%", "excluded (legacy)"));
      if (isNum(s.long_32k_kl)) rows.push(row("32K long KL", fmtKl(s.long_32k_kl)));
      const dotCol = hwOn ? modelColor(a.family_key) : providerColor(a.provider);
      return `<div class="p-tip-name">${esc(a.display_label || a.arm)}${baseBadgeHtml(a)}</div>
        <div class="p-tip-meta">
          ${hwOn ? `<span class="p-tip-prov"><span class="leg-dot" style="background:${dotCol}"></span>${esc(modelShortName(a))}</span>` : ""}
          <span class="p-tip-prov">${hwOn ? "" : `<span class="leg-dot" style="background:${dotCol}"></span>`}${esc(a.provider || "-")}</span>
          ${a.format_label ? `<span class="${fmtBadgeClass(a.format_label)}">${esc(a.format_label)}</span>` : ""}
          ${d.isFrontier ? `<span class="frontier-badge">&#9670; Pareto frontier</span>` : ""}
        </div>
        <div class="p-tip-grid">${rows.join("")}</div>
        ${memOf(a).ram > 0 ? `<div class="p-tip-note">${esc(memOf(a).note)}</div>` : (memOf(a).recorded ? "" : `<div class="p-tip-note">On-disk size; no VRAM / RAM split recorded</div>`)}
        ${d.overlapCount > 0 ? `<div class="p-tip-note">+${d.overlapCount} overlapping quant${d.overlapCount === 1 ? "" : "s"} here: zoom in or pick from the table below</div>` : ""}
        <div class="p-tip-hint">Click dot to open full teardown</div>`;
    }
    function placePTip(el, dot) {
      const r = dot.getBoundingClientRect();
      const plot = document.getElementById("pareto-svg").getBoundingClientRect();
      const m = 8, gap = 10;
      const w = el.offsetWidth, h = el.offsetHeight;
      // Clamp inside the SVG plot area (so it never covers the chart header / axis toggle pills),
      // and always inside the viewport. If the plot is too short for the tooltip, it may extend
      // below the plot (over the legend) but never above the plot top.
      let L = Math.max(m, plot.left + 4), R = Math.min(window.innerWidth - m, plot.right - 4);
      if (R - L < w) { L = m; R = window.innerWidth - m; }
      let T = Math.max(m, plot.top + 4), B = Math.min(window.innerHeight - m, plot.bottom - 4);
      if (B - T < h) B = window.innerHeight - m;
      if (B - T < h) T = m;
      const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      let x, y, side;
      if (r.right + gap + w <= R) { side = "right"; x = r.right + gap; y = cy - h / 2; }
      else if (r.left - gap - w >= L) { side = "left"; x = r.left - gap - w; y = cy - h / 2; }
      else {
        x = cx - w / 2;
        if (r.top - gap - h >= T) { side = "above"; y = r.top - gap - h; }
        else { side = "below"; y = r.bottom + gap; }
      }
      x = Math.max(L, Math.min(x, R - w));
      y = Math.max(T, Math.min(y, B - h));
      el.style.left = `${Math.round(x)}px`;
      el.style.top = `${Math.round(y)}px`;
      el.dataset.side = side;
    }
    function showPTip(dot) {
      const el = document.getElementById("p-tip");
      const d = paretoTipData.get(dot.dataset.slug);
      if (!el || !d || !dot.isConnected || !dot.matches(":hover")) return;
      el.innerHTML = pTipHtml(d);
      el.style.left = "0px"; el.style.top = "0px";
      el.hidden = false;
      placePTip(el, dot);
      el.dataset.slug = d.arm.slug;
      pTipSlug = d.arm.slug; pTipDot = dot;
      dot.setAttribute("aria-describedby", "p-tip");
      el.classList.add("show");
    }
    function bindParetoDot(dot) {
      dot.addEventListener("pointerenter", (e) => {
        if (e.pointerType === "touch") return;
        const slug = dot.dataset.slug;
        if (pTipSlug === slug) { clearTimeout(pTipHideTimer); pTipHideTimer = null; return; }
        if (pTipSlug) hidePTip();
        clearPTipTimers();
        pTipTimer = setTimeout(() => { pTipTimer = null; showPTip(dot); }, P_TIP_DWELL_MS);
      });
      dot.addEventListener("pointerleave", (e) => {
        clearTimeout(pTipTimer); pTipTimer = null;
        if (pTipSlug !== dot.dataset.slug) return;
        const tip = document.getElementById("p-tip");
        if (tip && e.relatedTarget && tip.contains(e.relatedTarget)) return;
        schedulePTipHide();
      });
      dot.addEventListener("click", () => {
        if (paretoDidDrag) return;
        hidePTip();
        openDrawer(dot.dataset.slug, "domains");
      });
      dot.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          hidePTip();
          openDrawer(dot.dataset.slug, "domains");
        }
      });
    }
    function initParetoTip() {
      const tip = document.getElementById("p-tip");
      if (!tip) return;
      tip.addEventListener("pointerenter", () => { clearTimeout(pTipHideTimer); pTipHideTimer = null; });
      tip.addEventListener("pointerleave", (e) => {
        if (pTipDot && e.relatedTarget === pTipDot) return;
        schedulePTipHide();
      });
      tip.addEventListener("click", () => {
        const slug = pTipSlug;
        hidePTip();
        if (slug) openDrawer(slug, "domains");
      });
      window.addEventListener("scroll", () => { if (pTipSlug) hidePTip(); }, { passive: true, capture: true });
    }

    /* ---------- Pareto frontier scatter (responsive viewBox) ---------- */
    function paretoShortLabel(a, maxLen) {
      let s = String(a.display_label || a.arm);
      if (!isHardwareMode()) {
        const fam = String(a.family_short || a.family_display || "").toLowerCase();
        const m = s.match(/^(\S+)\s+(.+)$/);
        if (m && fam && m[1].toLowerCase().slice(0, 4) === fam.slice(0, 4)) s = m[2];
      }
      if (s.length > maxLen) {
        const tail = Math.max(4, Math.floor(maxLen * 0.3));
        s = s.slice(0, maxLen - tail - 2) + ".." + s.slice(-tail);
      }
      return s;
    }
    function renderPareto() {
      hidePTip();
      paretoTipData = new Map();
      const panel = document.getElementById("pareto-panel");
      const show = state.view !== "table";
      panel.classList.toggle("open", show);
      if (!show) return;

      const hwOn = isHardwareMode();
      const rigNow = rigSpec();
      const titleEl = document.getElementById("pareto-title");
      if (titleEl) {
        titleEl.textContent = hwOn && rigNow
          ? `All Models That Fit · ${rigNow.label}`
          : "Pareto Frontier · Size vs Quality";
      }
      const svg = document.getElementById("pareto-svg");
      const leg = document.getElementById("pareto-legend");
      const wrap = document.getElementById("pareto-wrap");
      const cw = wrap.clientWidth || 960;
      const W = Math.round(Math.max(280, Math.min(960, cw)));
      const narrow = W < 560;
      const tall = state.view === "pareto";
      const H = tall ? (narrow ? 420 : 470) : (narrow ? 316 : 360);
      lastParetoW = W;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

      const isBpwAxis = state.xMetric === "bpw" || state.xMetric === "total_bpw";
      const xOf = a => {
        if (state.xMetric === "bpw") return gpuBpwVal(a);
        if (state.xMetric === "total_bpw") return totalBpwVal(a);
        return sizeVal(a, state.xMetric);
      };
      const yOf = s => {
        if (!s) return null;
        if (state.qualityMode === "nkl") {
          if (!isNum(s.nkl)) return null;
          return state.yMetric === "kl" ? Number(s.nkl) * 100.0 : 100.0 * Math.exp(-Number(s.nkl));
        }
        if (state.qualityMode === "excl_rm") {
          return state.yMetric === "kl" ? exclRmKl(s) : exclRmFid(s);
        }
        return state.yMetric === "kl" ? (isNum(s.macro_all_kl) ? Number(s.macro_all_kl) : null) : (isNum(s.fidelity_pct) ? Number(s.fidelity_pct) : null);
      };
      const plottable = filteredArms().filter(a => {
        const s = primarySlice(a);
        return s && isNum(xOf(a)) && isNum(yOf(s)) && isNum(qualityKlVal(s));
      });
      /* A top-K run is a lower bound on KL, so its dot can sit above the exact frontier. Plot it only on request, or when it is pinned. */
      const isApprox = a => (a.scoring_mode || "exact_full_vocab") !== "exact_full_vocab";
      const rows = plottable.filter(a => state.approx || !isApprox(a) || state.pinnedSlugs.has(a.slug));
      const nApprox = plottable.filter(isApprox).length;
      document.getElementById("approx-toggle").hidden = !nApprox;
      document.getElementById("approx-check").checked = state.approx;
      document.getElementById("approx-label").textContent = `Community top-20 approx (${nApprox})`;
      const dock = document.getElementById("pareto-zoom-dock");
      if (!rows.length) {
        paretoGeom = null;
        if (dock) dock.hidden = true;
        svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#A39A8C" font-size="13">${nApprox
          ? `Only approximate runs match.<tspan x="${W / 2}" dy="20">Tick "Community top-20 approx" to plot them.</tspan>`
          : "No plottable quants for the current filter."}</text>`;
        leg.innerHTML = "";
        syncParetoZoomUi();
        return;
      }

      const fs = narrow ? 11 : 12;
      const padL = narrow ? 58 : 72, padR = narrow ? 12 : 28, padT = 28, padB = narrow ? 44 : 48;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      if (dock) {
        dock.hidden = false;
        dock.style.right = `calc(${((padR / W) * 100).toFixed(2)}% + 8px)`;
        dock.style.bottom = `calc(${((padB / H) * 100).toFixed(2)}% + 8px)`;
      }
      const pts = rows.map(a => {
        const s = primarySlice(a);
        const x = Number(xOf(a));
        const y = Number(yOf(s));
        const qVal = Number(qualityKlVal(s));
        return { arm: a, x, y, qVal, kl: Number(s.macro_all_kl), fid: Number(s.fidelity_pct) };
      });

      const curMeta = hwOn ? null : currentModelMeta();
      const offRefs = (curMeta && curMeta.official_refs) || {};
      const topRef = hwOn
        ? { label: "Native Teacher", fidelity_pct: 100.0, kl: 0.0 }
        : (offRefs.top_line || {
            label: curMeta && curMeta.teacher_precision ? `Official ${curMeta.teacher_precision}` : "Official Base",
            fidelity_pct: 100.0,
            kl: 0.0,
          });
      const vertRef = hwOn ? null : (offRefs.vertical_ref || null);
      const vertRefX = (() => {
        if (!vertRef) return null;
        if (state.xMetric === "vram") return isNum(vertRef.gpu_vram_gib) ? Number(vertRef.gpu_vram_gib) : null;
        if (state.xMetric === "total") return isNum(vertRef.total_footprint_gib) ? Number(vertRef.total_footprint_gib) : null;
        if (state.xMetric === "bpw") return isNum(vertRef.gpu_bpw) ? Number(vertRef.gpu_bpw) : null;
        if (state.xMetric === "total_bpw") return isNum(vertRef.total_bpw) ? Number(vertRef.total_bpw) : null;
        return null;
      })();
      const hwCapX = (hwOn && rigNow && isNum(rigNow.cap) && !isBpwAxis && ((rigNow.unified && state.xMetric === "total") || (!rigNow.unified && state.xMetric === "vram")))
        ? Number(rigNow.cap)
        : null;

      let baseMinX = Math.min(...pts.map(p => p.x)), baseMaxX = Math.max(...pts.map(p => p.x));
      let baseMinY = Math.min(...pts.map(p => p.y)), baseMaxY = Math.max(...pts.map(p => p.y));
      if (Math.abs(baseMaxX - baseMinX) < 1e-6) { baseMinX -= 1; baseMaxX += 1; }
      if (Math.abs(baseMaxY - baseMinY) < 1e-6) { baseMinY -= 0.5; baseMaxY += 0.5; }
      const dx = (baseMaxX - baseMinX) * 0.08, dy = (baseMaxY - baseMinY) * 0.12;
      baseMinX = Math.max(0, baseMinX - dx); baseMaxX += dx;
      if (hwCapX !== null && hwCapX > baseMaxX) {
        const spanX = Math.max(1, hwCapX - baseMinX);
        baseMaxX = hwCapX + spanX * 0.04;
      }
      // In All mode, make sure the official vertical reference line (FP8 or Native FP8/FP4) sits cleanly in range;
      // in Sweet Spot mode, NEVER stretch the X-axis to the official base checkpoint.
      if (!hwOn && state.scopeMode === "all" && vertRefX !== null && vertRefX > baseMaxX) {
        const spanX = Math.max(1, vertRefX - baseMinX);
        baseMaxX = vertRefX + spanX * 0.04;
      }
      if (state.yMetric === "kl") {
        baseMinY = 0.0;
        baseMaxY = baseMaxY + dy;
      } else {
        baseMinY = Math.max(0, baseMinY - dy);
        baseMaxY = 100.0;
      }

      paretoGeom = { W, H, padL, padR, padT, padB, plotW, plotH, baseMinX, baseMaxX, baseMinY, baseMaxY, yMetric: state.yMetric, btnFx: 0.5, btnFy: 0.5 };
      const zoomed = isParetoZoomed();
      const zView = zoomed ? paretoZoom : { u0: 0, u1: 1, v0: 0, v1: 1 };
      const minX = baseMinX + zView.u0 * (baseMaxX - baseMinX);
      const maxX = baseMinX + zView.u1 * (baseMaxX - baseMinX);
      const minY = baseMinY + zView.v0 * (baseMaxY - baseMinY);
      const maxY = baseMinY + zView.v1 * (baseMaxY - baseMinY);
      svg.dataset.zoom = paretoZoomFactor().toFixed(2);
      svg.dataset.xmin = minX.toFixed(4);
      svg.dataset.xmax = maxX.toFixed(4);
      svg.dataset.ymin = minY.toFixed(4);
      svg.dataset.ymax = maxY.toFixed(4);

      const sx = x => padL + ((x - minX) / (maxX - minX)) * plotW;
      const sy = y => state.yMetric === "kl"
        ? padT + ((y - minY) / (maxY - minY)) * plotH
        : padT + plotH - ((y - minY) / (maxY - minY)) * plotH;

      let grid = "";
      const nY = 4, nX = narrow ? 3 : 4;
      const stepY = (maxY - minY) / nY;
      const stepX = (maxX - minX) / nX;
      const yIsPct = state.yMetric !== "kl" || state.qualityMode === "nkl";
      const yDec = state.yMetric === "kl"
        ? (state.qualityMode === "nkl" ? (stepY < 0.25 ? 2 : 1) : (stepY < 0.002 ? 4 : 3))
        : (stepY < 0.25 ? 2 : 1);
      const xDec = !isBpwAxis ? (stepX < 0.25 ? 2 : (stepX < 2.0 ? 1 : 0)) : (stepX < 0.05 ? 3 : 2);
      for (let i = 0; i <= nY; i++) {
        const t = i / nY;
        const gy = padT + t * plotH;
        const yv = state.yMetric === "kl" ? (minY + t * (maxY - minY)) : (maxY - t * (maxY - minY));
        grid += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="rgba(242,237,228,0.10)" stroke-dasharray="3,3"/>`;
        grid += `<text x="${padL - 8}" y="${(gy + 4).toFixed(1)}" text-anchor="end" fill="#A39A8C" font-size="${fs}" font-family="var(--font-mono)">${yIsPct ? yv.toFixed(yDec) + "%" : yv.toFixed(yDec)}</text>`;
      }
      for (let i = 0; i <= nX; i++) {
        const t = i / nX;
        const gx = padL + t * plotW;
        const xv = minX + t * (maxX - minX);
        grid += `<line x1="${gx.toFixed(1)}" y1="${padT}" x2="${gx.toFixed(1)}" y2="${H - padB}" stroke="rgba(242,237,228,0.10)" stroke-dasharray="3,3"/>`;
        const anchor = i === 0 ? "start" : (i === nX ? "end" : "middle");
        grid += `<text x="${gx.toFixed(1)}" y="${H - padB + 18}" text-anchor="${anchor}" fill="#A39A8C" font-size="${fs}" font-family="var(--font-mono)">${!isBpwAxis ? xv.toFixed(xDec) + " GiB" : xv.toFixed(xDec)}</text>`;
      }
      if (zoomed) {
        grid += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="rgba(255,194,74,0.22)" stroke-width="1"/>`;
      }
      const hintTxt = "↖ smaller & closer to teacher";
      const hintW = hintTxt.length * fs * 0.56 + 6;
      const showHint = !(narrow && zoomed);
      if (showHint) {
        grid += `<text x="${padL + 8}" y="${padT + 13}" fill="#6F675C" font-size="${fs}" font-family="var(--font-display)">${esc(hintTxt)}</text>`;
      }

      // Frontier line strictly across primary exact full-vocab runs (per model family in By Hardware mode)
      const primPts = pts.filter(p => p.arm.is_primary_ranked !== false && (p.arm.scoring_mode || "exact_full_vocab") === "exact_full_vocab");
      const pinSet = new Set(modelPinnedSlugs());
      const pinnedRaw = pts.filter(p => pinSet.has(p.arm.slug)).sort((a, b) => a.x - b.x || a.kl - b.kl);
      const hasPins = pinnedRaw.length > 0;
      let hull = [];
      let hullPath = "";
      if (hwOn) {
        const byFam = new Map();
        primPts.forEach(p => {
          const fk = p.arm.family_key;
          if (!byFam.has(fk)) byFam.set(fk, []);
          byFam.get(fk).push({ ...p, q: p.qVal });
        });
        const famPaths = [];
        for (const [fk, fpts] of byFam.entries()) {
          const fh = extractParetoHullJs(fpts);
          hull.push(...fh);
          if (fh.length > 1) {
            famPaths.push(`<polyline fill="none" stroke="${modelColor(fk)}" stroke-width="2.0" stroke-opacity="${hasPins ? "0.28" : "0.70"}" pointer-events="none" points="${fh.map(p => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}"/>`);
          }
        }
        hullPath = famPaths.join("");
      } else {
        hull = extractParetoHullJs(primPts.map(p => ({ ...p, q: p.qVal })));
        hullPath = hull.length > 1
          ? `<polyline fill="none" stroke="#FF6B1A" stroke-width="2.2" stroke-opacity="${hasPins ? "0.35" : "0.78"}" pointer-events="none" points="${hull.map(p => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}"/>`
          : "";
      }
      const hullSet = new Set(hull.map(p => p.arm.slug));
      const topkOnlyBanner = (!primPts.length && pts.length > 0)
        ? `<text x="${W - padR - 4}" y="${padT + 14}" text-anchor="end" fill="#F59E0B" font-size="11.5" font-weight="600" pointer-events="none">Top-K LB fallback only (no exact full-vocab frontier)</text>`
        : "";

      // Exact data coordinates for every dot (never displace/jitter dots off their true x/y values)
      const mappedPts = pts.map((p, idx) => {
        const tx = sx(p.x), ty = sy(p.y);
        const isFrontier = hullSet.has(p.arm.slug);
        const isPinned = pinSet.has(p.arm.slug);
        const inStrict = tx >= padL && tx <= W - padR && ty >= padT && ty <= H - padB;
        const inView = tx >= padL - 12 && tx <= W - padR + 12 && ty >= padT - 12 && ty <= H - padB + 12;
        const rDot = narrow ? (isPinned ? 6.5 : (isFrontier ? 5.5 : 4.2)) : (isPinned ? 7.5 : (isFrontier ? 6.5 : 5.0));
        return { ...p, idx, tx, ty, px: tx, py: ty, r: rDot, isFrontier, isPinned, inStrict, inView, overlapCount: 0 };
      }).sort((a, b) => String(a.arm.slug).localeCompare(String(b.arm.slug)));
      const placedPts = zoomed ? mappedPts.filter(p => p.inView) : mappedPts;
      const anchorPool = (() => {
        const visPinned = placedPts.filter(p => p.isPinned && p.inStrict);
        if (visPinned.length) return visPinned;
        const visStrict = placedPts.filter(p => p.inStrict);
        if (visStrict.length) return visStrict;
        return pinnedRaw.length ? mappedPts.filter(p => p.isPinned) : mappedPts;
      })();
      if (anchorPool.length) {
        const xs = anchorPool.map(p => (p.tx - padL) / plotW).sort((a, b) => a - b);
        const ys = anchorPool.map(p => (p.ty - padT) / plotH).sort((a, b) => a - b);
        const mid = Math.floor(xs.length / 2);
        paretoGeom.btnFx = Math.max(0.05, Math.min(0.95, xs[mid]));
        paretoGeom.btnFy = Math.max(0.05, Math.min(0.95, ys[mid]));
      }
      const overlapDist = narrow ? 7.5 : 9.0;
      for (let i = 0; i < placedPts.length; i++) {
        for (let j = i + 1; j < placedPts.length; j++) {
          const a = placedPts[i], b = placedPts[j];
          if (Math.hypot(b.px - a.px, b.py - a.py) <= overlapDist) {
            a.overlapCount += 1;
            b.overlapCount += 1;
          }
        }
      }

      // Bounding-box label placement, clamped inside [padL + 4, W - padR - 4] x [padT + 2, H - padB - 4]
      const dockBox = {
        x0: W - padR - (narrow ? (zoomed ? 186 : 102) : (zoomed ? 174 : 88)),
        y0: H - padB - (narrow ? 56 : 46),
        x1: W - padR,
        y1: H - padB,
      };
      const placedBoxes = [dockBox];
      if (showHint) placedBoxes.push({ x0: padL + 4, y0: padT + 1, x1: padL + 8 + hintW, y1: padT + 17 });

      // Official base weights reference lines (top horizontal BF16/Native teacher line + optional vertical Official FP8/Native line)
      let refLinesSvg = "";
      let refEdgeSvg = "";
      const refTopVal = state.yMetric === "kl" ? 0.0 : 100.0;
      const refTopY = sy(refTopVal);
      const topRefLabel = narrow
        ? `${topRef.label} (${state.yMetric === "kl" ? "KL=0" : "100%"})`
        : `${topRef.label} (${state.yMetric === "kl" ? "KL = 0 teacher" : "100% teacher"})`;
      if (refTopY >= padT - 1 && refTopY <= H - padB + 1) {
        const ly = Math.max(padT + 1, Math.min(H - padB - 1, refTopY));
        const topLblX = W - padR - 6;
        const topLblY = Math.min(H - padB - 6, ly + (narrow ? 12 : 13));
        const topLblW = topRefLabel.length * (fs - 1) * 0.62 + 12;
        refLinesSvg += `<line class="p-ref-top-line" data-ref="top" x1="${padL}" y1="${ly.toFixed(1)}" x2="${W - padR}" y2="${ly.toFixed(1)}" stroke="#6EE7A0" stroke-width="1.6" stroke-dasharray="6,4" stroke-opacity="0.78" pointer-events="none"/>`;
        if (!(!primPts.length && pts.length > 0)) {
          refLinesSvg += `<rect x="${(topLblX - topLblW + 4).toFixed(1)}" y="${(topLblY - fs + 1).toFixed(1)}" width="${topLblW.toFixed(1)}" height="${(fs + 3).toFixed(1)}" rx="4" fill="rgba(16,14,12,0.82)" stroke="rgba(110,231,160,0.34)" stroke-width="0.8" pointer-events="none"/>`;
          refLinesSvg += `<text class="p-ref-top-lbl" x="${topLblX.toFixed(1)}" y="${topLblY.toFixed(1)}" text-anchor="end" fill="#6EE7A0" font-size="${fs - 1}" font-weight="600" font-family="var(--font-mono)" pointer-events="none">${esc(topRefLabel)}</text>`;
          placedBoxes.push({ x0: topLblX - topLblW, y0: topLblY - fs - 1, x1: topLblX + 4, y1: topLblY + 5 });
        }
      }
      if (hwCapX !== null && hwCapX >= minX && hwCapX <= maxX) {
        const cxCap = sx(hwCapX);
        const capLblTxt = narrow
          ? `Cap <= ${hwCapX.toFixed(1)} GiB`
          : `${rigNow.label} cap · <= ${hwCapX.toFixed(1)} GiB weights`;
        const capLblW = capLblTxt.length * (fs - 1) * 0.62 + 12;
        const putLeft = (cxCap + 8 + capLblW) > (W - padR - 4);
        const capLblX = putLeft ? (cxCap - 8) : (cxCap + 8);
        const capAnchor = putLeft ? "end" : "start";
        const capLblY = padT + (narrow ? 28 : 31);
        const crx0 = putLeft ? (capLblX - capLblW + 4) : (capLblX - 4);
        refLinesSvg += `<line class="p-ref-hw-line" data-ref="hw-cap" x1="${cxCap.toFixed(1)}" y1="${padT}" x2="${cxCap.toFixed(1)}" y2="${H - padB}" stroke="#FFC24A" stroke-width="1.8" stroke-dasharray="5,4" stroke-opacity="0.88" pointer-events="none"/>`;
        refLinesSvg += `<rect x="${crx0.toFixed(1)}" y="${(capLblY - fs + 1).toFixed(1)}" width="${capLblW.toFixed(1)}" height="${(fs + 3).toFixed(1)}" rx="4" fill="rgba(16,14,12,0.88)" stroke="rgba(255,194,74,0.52)" stroke-width="0.9" pointer-events="none"/>`;
        refLinesSvg += `<text class="p-ref-hw-lbl" x="${capLblX.toFixed(1)}" y="${capLblY.toFixed(1)}" text-anchor="${capAnchor}" fill="#FFC24A" font-size="${fs - 1}" font-weight="600" font-family="var(--font-mono)" pointer-events="none">${esc(capLblTxt)}</text>`;
        placedBoxes.push({ x0: crx0 - 2, y0: capLblY - fs - 1, x1: crx0 + capLblW + 2, y1: capLblY + 5 });
      }
      const vertRefValFmt = vertRefX !== null
        ? (!isBpwAxis ? `${vertRefX.toFixed(1)} GiB` : `${vertRefX.toFixed(2)} bpw`)
        : "";
      if (vertRef && vertRefX !== null) {
        if (vertRefX >= minX && vertRefX <= maxX) {
          const vx = sx(vertRefX);
          const vShort = narrow ? vertRef.label.replace(/^Official\s+/i, "") : vertRef.label;
          const vLblTxt = `${vShort} · ${vertRefValFmt}`;
          const vLblW = vLblTxt.length * (fs - 1) * 0.62 + 12;
          const putLeft = (vx + 8 + vLblW) > (W - padR - 4);
          const vLblX = putLeft ? (vx - 8) : (vx + 8);
          const vAnchor = putLeft ? "end" : "start";
          const vLblY = padT + (narrow ? 28 : 31);
          const rx0 = putLeft ? (vLblX - vLblW + 4) : (vLblX - 4);
          refLinesSvg += `<line class="p-ref-vert-line" data-ref="vertical" x1="${vx.toFixed(1)}" y1="${padT}" x2="${vx.toFixed(1)}" y2="${H - padB}" stroke="#60A5FA" stroke-width="1.6" stroke-dasharray="5,4" stroke-opacity="0.82" pointer-events="none"/>`;
          refLinesSvg += `<rect x="${rx0.toFixed(1)}" y="${(vLblY - fs + 1).toFixed(1)}" width="${vLblW.toFixed(1)}" height="${(fs + 3).toFixed(1)}" rx="4" fill="rgba(16,14,12,0.86)" stroke="rgba(96,165,250,0.45)" stroke-width="0.9" pointer-events="none"/>`;
          refLinesSvg += `<text class="p-ref-vert-lbl" x="${vLblX.toFixed(1)}" y="${vLblY.toFixed(1)}" text-anchor="${vAnchor}" fill="#93C5FD" font-size="${fs - 1}" font-weight="600" font-family="var(--font-mono)" pointer-events="none">${esc(vLblTxt)}</text>`;
          placedBoxes.push({ x0: rx0 - 2, y0: vLblY - fs - 1, x1: rx0 + vLblW + 2, y1: vLblY + 5 });
        } else if (vertRefX > maxX) {
          const eShort = narrow ? vertRef.label.replace(/^Official\s+/i, "") : vertRef.label;
          const eTxt = `${eShort}: ${vertRefValFmt} ->`;
          const eW = eTxt.length * (fs - 1) * 0.62 + 14;
          const eX = W - padR - 6;
          const eY = padT + (narrow ? 28 : 31);
          const eRectX = eX - eW + 4;
          const eTip = `${vertRef.label} sits at ${vertRefValFmt} (right of current X axis). Click to show All quants.`;
          refEdgeSvg = `<g class="p-ref-edge-btn" data-ref-action="show-all" role="button" tabindex="0" aria-label="${esc(eTip)}"><title>${esc(eTip)}</title>`
            + `<rect x="${eRectX.toFixed(1)}" y="${(eY - fs + 1).toFixed(1)}" width="${eW.toFixed(1)}" height="${(fs + 4).toFixed(1)}" rx="5" fill="rgba(16,14,12,0.88)" stroke="rgba(96,165,250,0.55)" stroke-width="1"/>`
            + `<text x="${(eX - 2).toFixed(1)}" y="${eY.toFixed(1)}" text-anchor="end" fill="#93C5FD" font-size="${fs - 1}" font-weight="600" font-family="var(--font-mono)">${esc(eTxt)}</text></g>`;
          placedBoxes.push({ x0: eRectX - 2, y0: eY - fs - 1, x1: eX + 4, y1: eY + 6 });
        }
      }
      const dotBoxes = placedPts.map(p => ({ x0: p.px - 9, y0: p.py - 9, x1: p.px + 9, y1: p.py + 9, slug: p.arm.slug }));
      const boxesOverlap = (a, b) => !(a.x1 <= b.x0 || a.x0 >= b.x1 || a.y1 <= b.y0 || a.y0 >= b.y1);
      const labelOrder = [...placedPts].sort((a, b) => ((a.isPinned ? 0 : 1) - (b.isPinned ? 0 : 1)) || ((a.isFrontier ? 0 : 1) - (b.isFrontier ? 0 : 1)) || a.kl - b.kl);
      const maxLen = narrow ? 16 : 22;
      const labelHtmlParts = [];
      for (const p of labelOrder) {
        if (!p.inStrict) continue;
        const isFrontier = p.isFrontier;
        const isPinned = p.isPinned;
        if (hasPins) {
          if (!isPinned) continue;
        } else {
          if (!isFrontier && (narrow || placedPts.length > 10)) continue;
        }
        const cx = p.px, cy = p.py;
        const txt = paretoShortLabel(p.arm, maxLen);
        const estW = Math.max(30, txt.length * fs * 0.62 + 8);
        const estH = fs + 3;
        const candidates = isPinned ? [
          { lx: cx + 12, ly: cy + 4,  anchor: "start" },
          { lx: cx - 12, ly: cy + 4,  anchor: "end" },
          { lx: cx,      ly: cy - 15, anchor: "middle" },
          { lx: cx,      ly: cy + 23, anchor: "middle" },
          { lx: cx + 12, ly: cy - 14, anchor: "start" },
          { lx: cx - 12, ly: cy - 14, anchor: "end" },
          { lx: cx + 12, ly: cy + 22, anchor: "start" },
          { lx: cx - 12, ly: cy + 22, anchor: "end" },
          { lx: cx,      ly: cy + 38, anchor: "middle" },
          { lx: cx,      ly: cy - 30, anchor: "middle" },
          { lx: cx + 12, ly: cy + 38, anchor: "start" },
          { lx: cx - 12, ly: cy + 38, anchor: "end" },
          { lx: cx,      ly: cy + 54, anchor: "middle" },
          { lx: cx + 12, ly: cy + 54, anchor: "start" },
          { lx: cx - 12, ly: cy + 54, anchor: "end" },
          { lx: cx,      ly: cy + 70, anchor: "middle" },
        ] : [
          { lx: cx + 11, ly: cy + 4,  anchor: "start" },
          { lx: cx - 11, ly: cy + 4,  anchor: "end" },
          { lx: cx + 11, ly: cy - 11, anchor: "start" },
          { lx: cx - 11, ly: cy - 11, anchor: "end" },
          { lx: cx + 11, ly: cy + 19, anchor: "start" },
          { lx: cx - 11, ly: cy + 19, anchor: "end" },
          { lx: cx,      ly: cy - 14, anchor: "middle" },
          { lx: cx,      ly: cy + 22, anchor: "middle" },
        ];
        const pinnedDotBoxes = dotBoxes.filter(db => db.slug !== p.arm.slug && pinSet.has(db.slug));
        let chosen = null;
        for (const c of candidates) {
          let x0, x1;
          if (c.anchor === "start") { x0 = c.lx; x1 = c.lx + estW; }
          else if (c.anchor === "end") { x0 = c.lx - estW; x1 = c.lx; }
          else { x0 = c.lx - estW / 2; x1 = c.lx + estW / 2; }
          const y0 = c.ly - estH + 3, y1 = c.ly + 3;
          if (x0 < padL + 4 || x1 > W - padR - 4 || y0 < padT + 2 || y1 > H - padB - 4) continue;
          const box = { x0: x0 - 3, y0: y0 - 2, x1: x1 + 3, y1: y1 + 2 };
          if (placedBoxes.some(pb => boxesOverlap(box, pb))) continue;
          if (isPinned ? pinnedDotBoxes.some(db => boxesOverlap(box, db)) : dotBoxes.some(db => db.slug !== p.arm.slug && boxesOverlap(box, db))) continue;
          chosen = { ...c, box };
          break;
        }
        if (!chosen && isPinned) {
          for (const dyOff of [24, 40, 56, 72, 88, -18, -34, 104]) {
            const ly = Math.max(padT + fs + 2, Math.min(H - padB - 4, cy + dyOff));
            const anchor = (cx + 12 + estW <= W - padR - 4) ? "start" : ((cx - 12 - estW >= padL + 4) ? "end" : "middle");
            const lx = anchor === "start" ? cx + 12 : (anchor === "end" ? cx - 12 : Math.max(padL + 4 + estW / 2, Math.min(W - padR - 4 - estW / 2, cx)));
            const x0 = anchor === "start" ? lx : (anchor === "end" ? lx - estW : lx - estW / 2);
            const box = { x0: x0 - 3, y0: ly - estH + 1, x1: x0 + estW + 3, y1: ly + 5 };
            if (!placedBoxes.some(pb => boxesOverlap(box, pb))) {
              chosen = { lx, ly, anchor, box };
              break;
            }
          }
        }
        if (chosen) {
          placedBoxes.push(chosen.box);
          const fill = isPinned ? "#FFC24A" : (isFrontier ? "#FFF6E3" : "#A39A8C");
          const fw = isPinned ? "700" : (isFrontier ? "600" : "400");
          const halo = isPinned ? ' paint-order="stroke" stroke="#13100D" stroke-width="3.5" stroke-linejoin="round"' : "";
          if (isPinned && Math.hypot(chosen.lx - cx, (chosen.ly - 4) - cy) > 20) {
            const txEnd = chosen.anchor === "start" ? chosen.lx - 3 : (chosen.anchor === "end" ? chosen.lx + 3 : chosen.lx);
            const tyEnd = chosen.ly - 4;
            labelHtmlParts.push(
              `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${txEnd.toFixed(1)}" y2="${tyEnd.toFixed(1)}" stroke="rgba(255,194,74,0.55)" stroke-width="1" stroke-dasharray="2,2" pointer-events="none"/>`
            );
          }
          labelHtmlParts.push(
            `<text class="${isPinned ? "p-lbl-pinned" : "p-lbl"}" x="${chosen.lx.toFixed(1)}" y="${chosen.ly.toFixed(1)}" text-anchor="${chosen.anchor}" fill="${fill}" font-size="${fs}" font-weight="${fw}" font-family="var(--font-display)" pointer-events="none"${halo}>${esc(txt)}</text>`
          );
        }
      }

      const tethers = "";
      const placedBySlug = new Map(placedPts.map(p => [p.arm.slug, p]));
      const pinnedLineCoords = pinnedRaw.map(p => {
        const pl = placedBySlug.get(p.arm.slug);
        return pl ? `${pl.px.toFixed(1)},${pl.py.toFixed(1)}` : `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`;
      });
      const pinnedPath = pinnedRaw.length > 1
        ? `<polyline class="p-pin-line" fill="none" stroke="#FFC24A" stroke-width="2.4" stroke-dasharray="6,4" stroke-opacity="0.95" pointer-events="none" points="${pinnedLineCoords.join(" ")}"/>`
        : "";
      const dotOrder = [...placedPts].sort((a, b) => ((a.isPinned ? 2 : (a.isFrontier ? 1 : 0)) - (b.isPinned ? 2 : (b.isFrontier ? 1 : 0))));
      const pinRings = dotOrder.filter(p => p.isPinned).map(p =>
        `<circle class="p-pin-ring" data-pin-ring="${esc(p.arm.slug)}" cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="${narrow ? "9.5" : "11.0"}"></circle>`
      ).join("");
      const dots = dotOrder.map(p => {
        paretoTipData.set(p.arm.slug, { arm: p.arm, fid: p.fid, kl: p.kl, isFrontier: p.isFrontier, overlapCount: p.overlapCount });
        const col = hwOn ? modelColor(p.arm.family_key) : providerColor(p.arm.provider);
        const isFrontier = p.isFrontier;
        const isPinned = p.isPinned;
        const cls = `p-dot${isPinned ? " pinned" : (hasPins ? " dimmed" : "")}`;
        const tip = `${hwOn ? (p.arm.family_display + " · ") : ""}${p.arm.display_label} (${p.arm.provider})${isPinned ? " · pinned" : ""}${isFrontier ? " · frontier" : ""} · ${fmtFid(p.fid)} · KL ${fmtNum(p.kl, 5)} · ${memSummary(p.arm)} / ${isNum(p.arm.bpw_for_plot) ? Number(p.arm.bpw_for_plot).toFixed(2) : "-"} bpw`;
        return `<circle class="${cls}" data-slug="${esc(p.arm.slug)}" data-family="${esc(p.arm.family_key)}" cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="${p.r}" fill="${col}" fill-opacity="${isPinned ? "1.0" : (hasPins ? "0.28" : (isFrontier ? "0.98" : "0.82"))}" stroke="${isPinned ? "#FFF6E3" : (isFrontier ? "#FFF6E3" : "#181410")}" stroke-width="${isPinned ? 2.2 : (isFrontier ? 1.8 : 1.5)}" tabindex="0" role="button" aria-label="${esc(tip)}"></circle>`;
      }).join("");

      const xLbl = state.xMetric === "vram"
        ? "GPU VRAM (GiB), smaller is better"
        : (state.xMetric === "total"
          ? "Total footprint: GPU VRAM + System RAM (GiB), smaller is better"
          : (state.xMetric === "total_bpw"
            ? "Total BPW (incl. host table), lower is smaller"
            : "GPU BPW (excl. host table), lower is smaller"));
      const yLbl = state.qualityMode === "nkl"
        ? (state.yMetric === "kl" ? "NKL % (KL / teacher entropy, lower is better)" : "Entropy-Norm. Fidelity % (higher is better)")
        : (state.qualityMode === "excl_rm"
          ? (state.yMetric === "kl" ? "Macro KL excl. RealMark (9d, lower is better)" : "Fidelity % excl. RealMark (9d, higher is better)")
          : (state.yMetric === "kl" ? "Macro KL (lower is better)" : "Fidelity % (higher is better)"));
      // Matched Hardware-Capacity Shading Bands:
      // Exact same tier colors & 128K-context max-weight cutoffs as the grouped lists below.
      let hwBandsSvg = "";
      let hwBandLabelsSvg = "";
      const visibleBandTiers = [];
      if (!isBpwAxis) {
        const bandKind = state.xMetric === "total" ? "unified" : "gpu";
        const kv128 = !hwOn ? kv128GibForFamily(state.model) : null;
        const bandTiers = HW_PRESETS
          .filter(p => p.kind === bandKind && isNum(p.budgetGib))
          .map(p => ({
            tier: p,
            cutX: kv128 !== null ? Math.max(0, p.budgetGib - kv128) : p.budgetGib,
          }))
          .filter(b => b.cutX > 0.05)
          .sort((a, b) => a.cutX - b.cutX);
        let prevCut = 0;
        const usedBandLblBoxes = [];
        for (const b of bandTiers) {
          const x0Val = Math.max(minX, prevCut);
          const x1Val = Math.min(maxX, b.cutX);
          prevCut = b.cutX;
          if (x1Val <= x0Val + 1e-6) continue;
          const bx0 = sx(x0Val);
          const bx1 = sx(x1Val);
          const bw = Math.max(0, bx1 - bx0);
          if (bw < 2) continue;
          visibleBandTiers.push(b);
          hwBandsSvg += `<rect class="p-hw-band" data-hw-band="${esc(b.tier.slug)}" x="${bx0.toFixed(1)}" y="${padT}" width="${bw.toFixed(1)}" height="${plotH}" fill="${b.tier.color}" fill-opacity="0.085" pointer-events="none"/>`;
          if (b.cutX >= minX && b.cutX <= maxX) {
            const cxLine = sx(b.cutX);
            hwBandsSvg += `<line class="p-hw-band-line" data-hw-band-line="${esc(b.tier.slug)}" x1="${cxLine.toFixed(1)}" y1="${padT}" x2="${cxLine.toFixed(1)}" y2="${H - padB}" stroke="${b.tier.color}" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="3,3" pointer-events="none"/>`;
          }
          const lblTxt = narrow ? b.tier.shortLabel : (b.tier.kind === "unified" ? b.tier.shortLabel : `${b.tier.totalGib} GB`);
          const lblW = lblTxt.length * (fs - 2) * 0.65 + 10;
          if (bw >= Math.max(24, lblW * 0.72)) {
            const lx = Math.max(padL + 2 + lblW / 2, Math.min(W - padR - 2 - lblW / 2, (bx0 + bx1) / 2));
            const ly = padT - 8;
            const box = { x0: lx - lblW / 2 - 2, y0: ly - fs + 1, x1: lx + lblW / 2 + 2, y1: ly + 4 };
            const clashes = usedBandLblBoxes.some(u => !(box.x1 <= u.x0 || box.x0 >= u.x1 || box.y1 <= u.y0 || box.y0 >= u.y1));
            if (!clashes) {
              usedBandLblBoxes.push(box);
              const tipBand = `${b.tier.label}: weights <= ${b.cutX.toFixed(1)} GiB${kv128 !== null ? " (fits 128K BF16 KV after real reserve)" : " (usable budget)"}. Click to jump to tier list.`;
              hwBandLabelsSvg += `<g class="p-band-lbl-g" data-band-jump="${esc(b.tier.slug)}" role="button" tabindex="0" aria-label="${esc(tipBand)}"><title>${esc(tipBand)}</title>`
                + `<rect x="${(lx - lblW / 2).toFixed(1)}" y="${(ly - fs + 2).toFixed(1)}" width="${lblW.toFixed(1)}" height="${(fs + 2).toFixed(1)}" rx="4" fill="rgba(16,14,12,0.88)" stroke="${b.tier.color}" stroke-opacity="0.65" stroke-width="0.9"/>`
                + `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" fill="${b.tier.color}" font-size="${fs - 2}" font-weight="700" font-family="var(--font-mono)">${esc(lblTxt)}</text></g>`;
            }
          }
        }
      }

      svg.innerHTML = `
        <defs><clipPath id="pareto-plot-clip"><rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}"/></clipPath></defs>
        <g class="layer-hw-bands" clip-path="url(#pareto-plot-clip)" pointer-events="none">${hwBandsSvg}</g>
        <g class="layer-grid" pointer-events="none">${grid}</g>
        <g class="layer-plot" clip-path="url(#pareto-plot-clip)">
          <g class="layer-refs" pointer-events="none">${refLinesSvg}</g>
          <g class="layer-hull" pointer-events="none">${hullPath}${pinnedPath}${topkOnlyBanner}${tethers}</g>
          <g class="layer-dots">${pinRings}${dots}</g>
          <g class="layer-labels" pointer-events="none">${labelHtmlParts.join("")}</g>
          ${refEdgeSvg}
        </g>
        <g class="layer-band-labels">${hwBandLabelsSvg}</g>
        <text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#A39A8C" font-size="${fs}" pointer-events="none">${xLbl}</text>
        <text x="${narrow ? 11 : 14}" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" fill="#A39A8C" font-size="${fs}" pointer-events="none" transform="rotate(-90 ${narrow ? 11 : 14} ${(padT + plotH / 2).toFixed(1)})">${yLbl}</text>`;
      svg.querySelectorAll(".p-dot").forEach(bindParetoDot);
      svg.querySelectorAll("[data-band-jump]").forEach(el => {
        const go = () => {
          const sl = el.dataset.bandJump;
          if (!isHardwareMode() && state.layoutMode !== "grouped") setLayoutMode("grouped");
          jumpToTierSection(sl);
        };
        el.addEventListener("click", go);
        el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
      });
      svg.querySelectorAll('[data-ref-action="show-all"]').forEach(el => {
        el.addEventListener("click", () => setScopeMode("all"));
        el.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setScopeMode("all"); }
        });
      });

      const hwFamsPlotted = hwOn ? Array.from(new Set(rows.map(a => a.family_key))) : [];
      const topLeg = `<span class="leg-item"><span class="leg-ref-top"></span>${esc(topRef.label)} (${state.yMetric === "kl" ? "KL=0" : "100%"})</span>`;
      if (hwOn) {
        const hwCapLeg = hwCapX !== null
          ? `<span class="leg-item"><span class="leg-hw-cap"></span>Weight cap (&lt;= ${hwCapX.toFixed(1)} GiB)</span>`
          : "";
        const famCounts = new Map();
        rows.forEach(a => famCounts.set(a.family_key, (famCounts.get(a.family_key) || 0) + 1));
        const famLegItems = hwFamsPlotted.sort((a, b) => (famCounts.get(b) - famCounts.get(a))).map(fk => {
          const meta = modelMetaByKey(fk);
          const nm = (meta && (meta.short_name || meta.display_name)) || fk;
          const cnt = famCounts.get(fk) || 0;
          return `<span class="leg-item leg-clickable" data-leg-fam="${esc(fk)}" role="button" tabindex="0" title="Click to toggle ${esc(nm)} filter"><span class="leg-dot" style="background:${modelColor(fk)}"></span>${esc(nm)} (${cnt})</span>`;
        }).join("");
        leg.innerHTML = topLeg + hwCapLeg
          + (hasPins ? `<span class="leg-item"><span class="leg-pin-line"></span>Pinned (${pinnedRaw.length})</span>` : "")
          + famLegItems;
        leg.querySelectorAll("[data-leg-fam]").forEach(el => {
          el.addEventListener("click", () => toggleHwModelFamily(el.dataset.legFam));
          el.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggleHwModelFamily(el.dataset.legFam); }
          });
        });
      } else {
        const vertLeg = (vertRef && vertRefX !== null)
          ? `<span class="leg-item"><span class="leg-ref-vert"></span>${esc(vertRef.label)} (${esc(vertRefValFmt)})</span>`
          : "";
        const makerLeg = !makersNamed() ? "" : [...state.makers].map(m => [m, rows.filter(a => a.provider === m).length]).filter(([, n]) => n)
          .map(([m, n]) => `<span class="leg-item" data-leg-maker="${esc(m)}"><span class="leg-dot" style="background:${providerColor(m)}"></span>${esc(m)} (${n})</span>`).join("");
        const bandLeg = visibleBandTiers.length
          ? visibleBandTiers.slice(0, 6).map(b => `<span class="leg-item" data-leg-band="${esc(b.tier.slug)}" title="${esc(b.tier.label)} (&le; ${b.cutX.toFixed(1)} GiB weights for 128K ctx)"><span class="leg-band" style="--tc:${b.tier.color}"></span>${esc(b.tier.shortLabel)} (&le;${b.cutX.toFixed(0)}G)</span>`).join("")
          : "";
        leg.innerHTML = makerLeg
          + `<span class="leg-item"><span class="leg-line"></span>Frontier</span>`
          + topLeg
          + vertLeg
          + bandLeg
          + (hasPins ? `<span class="leg-item"><span class="leg-pin-line"></span>Pinned (${pinnedRaw.length})</span>` : "");
      }
      syncPinUi();
      syncParetoZoomUi();
    }

    function initParetoZoomPan() {
      const wrap = document.getElementById("pareto-wrap");
      const svg = document.getElementById("pareto-svg");
      const btnIn = document.getElementById("pareto-zoom-in");
      const btnOut = document.getElementById("pareto-zoom-out");
      const btnReset = document.getElementById("pareto-zoom-reset");
      if (btnIn) btnIn.addEventListener("click", () => applyParetoZoom(PARETO_BTN_STEP, paretoGeom ? paretoGeom.btnFx : 0.5, paretoGeom ? paretoGeom.btnFy : 0.5));
      if (btnOut) btnOut.addEventListener("click", () => applyParetoZoom(1 / PARETO_BTN_STEP, paretoGeom ? paretoGeom.btnFx : 0.5, paretoGeom ? paretoGeom.btnFy : 0.5));
      if (btnReset) btnReset.addEventListener("click", () => resetParetoZoom(true));
      if (wrap) {
        wrap.addEventListener("wheel", (e) => {
          if (!(e.metaKey || e.ctrlKey)) return;
          if (!paretoGeom) return;
          e.preventDefault();
          hidePTip();
          const rect = svg.getBoundingClientRect();
          if (!rect.width || !rect.height) return;
          const svgX = ((e.clientX - rect.left) / rect.width) * paretoGeom.W;
          const svgY = ((e.clientY - rect.top) / rect.height) * paretoGeom.H;
          const fx = Math.max(0, Math.min(1, (svgX - paretoGeom.padL) / paretoGeom.plotW));
          const fy = Math.max(0, Math.min(1, (svgY - paretoGeom.padT) / paretoGeom.plotH));
          let dy = e.deltaY;
          if (e.deltaMode === 1) dy *= 20;
          else if (e.deltaMode === 2) dy *= 240;
          if (!Number.isFinite(dy) || dy === 0) return;
          const clampedDy = Math.max(-240, Math.min(240, dy));
          const factor = Math.exp(-clampedDy * 0.004);
          applyParetoZoom(factor, fx, fy);
        }, { passive: false });
      }
      if (svg) {
        svg.addEventListener("dblclick", (e) => {
          if (!isParetoZoomed()) return;
          if (e.target && e.target.closest && e.target.closest(".p-dot")) return;
          resetParetoZoom(true);
        });
        let dragState = null;
        let pinchState = null;
        const clientToPlotFrac = (clientX, clientY) => {
          const rect = svg.getBoundingClientRect();
          if (!rect.width || !rect.height || !paretoGeom) return { fx: 0.5, fy: 0.5 };
          const svgX = ((clientX - rect.left) / rect.width) * paretoGeom.W;
          const svgY = ((clientY - rect.top) / rect.height) * paretoGeom.H;
          return {
            fx: Math.max(0, Math.min(1, (svgX - paretoGeom.padL) / paretoGeom.plotW)),
            fy: Math.max(0, Math.min(1, (svgY - paretoGeom.padT) / paretoGeom.plotH)),
          };
        };
        svg.addEventListener("touchstart", (e) => {
          if (e.touches.length === 2 && paretoGeom) {
            e.preventDefault();
            hidePTip();
            dragState = null;
            svg.classList.remove("is-panning");
            const t0 = e.touches[0], t1 = e.touches[1];
            const dist0 = Math.max(12, Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY));
            const mid = clientToPlotFrac((t0.clientX + t1.clientX) / 2, (t0.clientY + t1.clientY) / 2);
            const z0 = paretoZoom ? { ...paretoZoom } : { u0: 0, u1: 1, v0: 0, v1: 1 };
            const oldSpan = z0.u1 - z0.u0;
            const uAnchor = z0.u0 + mid.fx * oldSpan;
            const vAnchor = paretoGeom.yMetric === "kl" ? (z0.v0 + mid.fy * oldSpan) : (z0.v1 - mid.fy * oldSpan);
            pinchState = { dist0, oldSpan, uAnchor, vAnchor };
            paretoDidDrag = true;
          }
        }, { passive: false });
        svg.addEventListener("touchmove", (e) => {
          if (!pinchState || e.touches.length !== 2 || !paretoGeom) return;
          e.preventDefault();
          const t0 = e.touches[0], t1 = e.touches[1];
          const dist = Math.max(12, Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY));
          const scale = dist / pinchState.dist0;
          const newSpan = Math.max(PARETO_MIN_SPAN, Math.min(1, pinchState.oldSpan / scale));
          if (newSpan >= 0.995) {
            paretoZoom = null;
            renderPareto();
            return;
          }
          const mid = clientToPlotFrac((t0.clientX + t1.clientX) / 2, (t0.clientY + t1.clientY) / 2);
          const u0 = Math.max(0, Math.min(1 - newSpan, pinchState.uAnchor - mid.fx * newSpan));
          let v0, v1;
          if (paretoGeom.yMetric === "kl") {
            v0 = Math.max(0, Math.min(1 - newSpan, pinchState.vAnchor - mid.fy * newSpan));
            v1 = v0 + newSpan;
          } else {
            v1 = Math.max(newSpan, Math.min(1, pinchState.vAnchor + mid.fy * newSpan));
            v0 = v1 - newSpan;
          }
          paretoZoom = { u0, u1: u0 + newSpan, v0, v1 };
          renderPareto();
        }, { passive: false });
        const endPinch = (e) => {
          if (!pinchState) return;
          if (e.touches && e.touches.length >= 2) return;
          pinchState = null;
          setTimeout(() => { paretoDidDrag = false; }, 80);
        };
        svg.addEventListener("touchend", endPinch);
        svg.addEventListener("touchcancel", endPinch);

        svg.addEventListener("pointerdown", (e) => {
          if (pinchState || !e.isPrimary || e.button !== 0 || !isParetoZoomed() || !paretoGeom) return;
          paretoDidDrag = false;
          dragState = { id: e.pointerId, x0: e.clientX, y0: e.clientY, z0: { ...paretoZoom }, moved: false };
        });
        window.addEventListener("pointermove", (e) => {
          if (pinchState || !dragState || e.pointerId !== dragState.id || !paretoGeom) return;
          const dx = e.clientX - dragState.x0;
          const dy = e.clientY - dragState.y0;
          if (!dragState.moved) {
            if (Math.hypot(dx, dy) < 4) return;
            dragState.moved = true;
            paretoDidDrag = true;
            hidePTip();
            svg.classList.add("is-panning");
          }
          const rect = svg.getBoundingClientRect();
          if (!rect.width || !rect.height) return;
          const dSvgX = (dx / rect.width) * paretoGeom.W;
          const dSvgY = (dy / rect.height) * paretoGeom.H;
          const span = dragState.z0.u1 - dragState.z0.u0;
          const du = -(dSvgX / paretoGeom.plotW) * span;
          const dv = (paretoGeom.yMetric === "kl" ? -1 : 1) * (dSvgY / paretoGeom.plotH) * span;
          const u0 = Math.max(0, Math.min(1 - span, dragState.z0.u0 + du));
          const v0 = Math.max(0, Math.min(1 - span, dragState.z0.v0 + dv));
          paretoZoom = { u0, u1: u0 + span, v0, v1: v0 + span };
          renderPareto();
        });
        const endDrag = (e) => {
          if (!dragState || e.pointerId !== dragState.id) return;
          const wasMoved = dragState.moved;
          dragState = null;
          svg.classList.remove("is-panning");
          if (wasMoved) setTimeout(() => { paretoDidDrag = false; }, 0);
        };
        window.addEventListener("pointerup", endDrag);
        window.addEventListener("pointercancel", endDrag);
      }
    }

    /* ---------- Paired compare receipts ---------- */
    function verdictCls(v) {
      const u = String(v || "").toUpperCase();
      if (u === "PASS") return "verdict-pass";
      if (u === "REJECT" || u === "FAIL") return "verdict-fail";
      return "verdict-neu";
    }
    function deltaCls(v, band = 0) {
      if (!isNum(v)) return "delta-neu";
      const n = Number(v);
      return n < -band ? "delta-good" : (n > band ? "delta-bad" : "delta-neu");
    }
    function renderReceipts() {
      const sec = document.getElementById("receipts");
      const grid = document.getElementById("receipt-grid");
      const rc = validReceipts();
      if (!rc.length) { sec.hidden = true; grid.innerHTML = ""; return; }
      sec.hidden = false;
      rc.sort((x, y) => (x.d.family_key === state.model ? 0 : 1) - (y.d.family_key === state.model ? 0 : 1));
      grid.innerHTML = rc.map(({ d, cand, base }, i) => {
        const ci = Array.isArray(d.ci95_rel_pct) && d.ci95_rel_pct.length === 2 ? d.ci95_rel_pct : null;
        const ciTxt = ci ? `95% CI [${fmtSignedPct(ci[0])}, ${fmtSignedPct(ci[1])}]` : "95% CI N/A";
        const boot = isNum(d.bootstrap_resamples) ? `${Number(d.bootstrap_resamples).toLocaleString()} boot` : "";
        return `
          <article class="receipt ${d.family_key === state.model ? "current" : ""}">
            <div class="receipt-head">
              <div style="min-width:0">
                <div class="receipt-fam">${esc(d.family_display || cand.family_display || "")} · ${d.slice === "fast" ? "fast_core" : "full_release"} slice</div>
                <div class="receipt-title">${esc(cand.display_label || cand.arm)}<span class="vs">vs</span>${esc(base.display_label || base.arm)}</div>
              </div>
              <span class="verdict ${verdictCls(d.verdict)}">${esc(d.verdict || "INCONCLUSIVE")}</span>
            </div>
            <div class="receipt-delta">
              <span class="big ${deltaCls(d.delta_rel_pct)}">${isNum(d.delta_rel_pct) ? fmtSignedPct(d.delta_rel_pct) : "N/A"}</span>
              <span class="cell-sub">macro KL · ${esc(ciTxt)}</span>
            </div>
            ${ci ? ciBarHtml(ci[0], ci[1], d.delta_rel_pct) : ""}
            <dl class="receipt-stats">
              <div><dt data-tip="domains_sig_won">Domains sig. won</dt><dd>${isNum(d.domains_sig_won) ? d.domains_sig_won : "-"} / ${isNum(d.domains_total) ? d.domains_total : "-"}</dd></div>
              <div><dt data-tip="row_win_rate">Row win rate</dt><dd>${isNum(d.row_win_rate_pct) ? Number(d.row_win_rate_pct).toFixed(1) + "%" : "-"}</dd></div>
              <div><dt data-tip="benchmax_did">Benchmax DiD</dt><dd>${isNum(d.benchmax_did_rel_pp) ? fmtSigned(d.benchmax_did_rel_pp) + " pp" : "-"} <span class="${bmClass(d.benchmax_status)}">${esc(d.benchmax_status || "N/A")}</span></dd></div>
              <div><dt data-tip="paired_receipt">Paired rows</dt><dd>${isNum(d.rows) ? Number(d.rows).toLocaleString() : "-"}${boot ? " · " + boot : ""}</dd></div>
            </dl>
            <div class="receipt-foot">
              <span>Negative delta = candidate is closer to the teacher.</span>
              <div class="receipt-actions">
                <a class="x-share x-quiet" href="${esc(xIntentUrl(receiptShareText(d, cand, base), shareBaseUrl() + quantHash(cand.slug, "compare", base.slug)))}" target="_blank" rel="noopener noreferrer" title="Share this paired comparison on X" aria-label="Share this paired comparison on X">${xBtnInner("Share")}</a>
                <button class="btn" type="button" data-receipt="${i}">Open side-by-side</button>
              </div>
            </div>
          </article>`;
      }).join("");
      grid.querySelectorAll("[data-receipt]").forEach(btn => {
        btn.addEventListener("click", () => {
          const r = rc[Number(btn.dataset.receipt)];
          if (!r) return;
          if (state.model !== r.cand.family_key) selectModel(r.cand.family_key);
          openDrawer(r.cand.slug, "compare", r.base.slug);
        });
      });
    }

    /* ---------- Detail drawer ---------- */
    function findArm(slug) { return (RAW.arms || []).find(a => a.slug === slug) || null; }
    function openDrawer(slug, tab = null, compareSlug = null) {
      const arm = findArm(slug);
      if (!arm) return;
      const drawer = document.getElementById("detail-drawer");
      if (!drawer.classList.contains("open")) lastFocusedEl = document.activeElement;
      if (!isHardwareMode() && arm.family_key !== state.model) {
        state.model = arm.family_key;
        state.format = "ALL"; state.makers = null; state.showAll = false;
        renderAll();
      }
      state.activeSlug = slug;
      if (tab) state.drawerTab = tab;
      const peers = familyArms(arm.family_key).filter(a => a.slug !== slug);
      let peer = compareSlug && peers.find(p => p.slug === compareSlug);
      if (!peer) {
        const rc = validReceipts().find(r => r.cand.slug === slug || r.base.slug === slug);
        if (rc) peer = peers.find(p => p.slug === (rc.cand.slug === slug ? rc.base.slug : rc.cand.slug));
      }
      if (!peer && peers.length) peer = [...peers].sort(compareRank)[0];
      state.compareSlug = peer ? peer.slug : null;
      syncDrawerHash();
      renderDrawer();
      document.getElementById("backdrop").classList.add("open");
      drawer.classList.add("open");
      drawer.removeAttribute("inert");
      drawer.setAttribute("aria-hidden", "false");
      document.getElementById("drawer-close").focus();
    }
    function openSubmitModal() {
      lastFocusedEl = document.activeElement;
      const modal = document.getElementById("submit-modal");
      document.getElementById("backdrop").classList.add("open");
      modal.classList.add("open");
      modal.removeAttribute("inert");
      modal.setAttribute("aria-hidden", "false");
      document.getElementById("submit-modal-close").focus();
    }
    let fbTopic = "Metric / Methodology";
    function fbContextUrl() {
      const h = window.location.hash || (state.model ? `#model=${encodeURIComponent(state.model)}` : "");
      return shareBaseUrl() + h;
    }
    function fbBuildPayload() {
      const sum = (document.getElementById("fb-summary").value || "").trim();
      const notes = (document.getElementById("fb-notes").value || "").trim();
      const title = `[Feedback][${fbTopic}] ${sum || "QuantMark feedback"}`;
      const body = [
        `**Category:** ${fbTopic}`,
        `**Page:** ${fbContextUrl()}`,
        `**Viewport:** ${window.innerWidth}x${window.innerHeight}`,
        "",
        notes || "(Add your feedback details here)",
      ].join("\n");
      const href = `https://github.com/kindlingai/quantmark/issues/new?labels=feedback&title=${encodeURIComponent(title)}&body=${encodeURIComponent(body)}`;
      return { title, body, href };
    }
    let fbOpenedAt = 0;
    function fbIsBot() {
      const hp = document.getElementById("fb-website");
      return Boolean(hp && String(hp.value || "").trim().length > 0);
    }
    function syncFeedbackUi() {
      const p = fbBuildPayload();
      document.getElementById("fb-ctx").textContent = `Context attached: ${fbContextUrl()}`;
      document.getElementById("fb-submit").href = fbIsBot() ? "#feedback-received" : p.href;
    }
    function openFeedbackModal() {
      lastFocusedEl = document.activeElement;
      fbOpenedAt = Date.now();
      const hp = document.getElementById("fb-website");
      if (hp) hp.value = "";
      const msg = document.getElementById("fb-msg");
      if (msg) { msg.textContent = ""; msg.classList.remove("show"); }
      syncFeedbackUi();
      const modal = document.getElementById("feedback-modal");
      document.getElementById("backdrop").classList.add("open");
      modal.classList.add("open");
      modal.removeAttribute("inert");
      modal.setAttribute("aria-hidden", "false");
      if (!IS_TOUCH) document.getElementById("fb-summary").focus();
    }
    function overlayOpen() {
      return document.getElementById("detail-drawer").classList.contains("open")
        || document.getElementById("submit-modal").classList.contains("open")
        || document.getElementById("feedback-modal").classList.contains("open");
    }
    function closeOverlays() {
      hideGTip();
      document.getElementById("backdrop").classList.remove("open");
      const drawer = document.getElementById("detail-drawer");
      drawer.classList.remove("open");
      drawer.setAttribute("aria-hidden", "true");
      drawer.setAttribute("inert", "");
      ["submit-modal", "feedback-modal"].forEach(id => {
        const m = document.getElementById(id);
        if (!m) return;
        m.classList.remove("open");
        m.setAttribute("aria-hidden", "true");
        m.setAttribute("inert", "");
      });
      state.activeSlug = null;
      if (window.location.hash && window.location.hash.startsWith("#quant=")) {
        syncBrowseUrl();
      }
      if (lastFocusedEl && typeof lastFocusedEl.focus === "function" && document.contains(lastFocusedEl)) {
        try { lastFocusedEl.focus(); } catch (_) {}
      }
      lastFocusedEl = null;
    }
    function setDrawerTab(tab, focus) {
      hideGTip();
      state.drawerTab = tab;
      syncDrawerHash();
      renderDrawer();
      if (focus) {
        const b = document.getElementById(`dtab-${tab}`);
        if (b) b.focus();
      }
    }
    function renderDrawer() {
      const arm = findArm(state.activeSlug);
      if (!arm) return;
      const s = primarySlice(arm);
      document.getElementById("d-title").textContent = arm.display_label || arm.arm;
      const dhf = document.getElementById("d-hf-link");
      if (dhf) {
        const hfUrl = arm.hf_direct_url || arm.hf_repo_url || "";
        if (hfUrl) {
          dhf.href = hfUrl;
          dhf.hidden = false;
          dhf.title = `Open ${arm.hf_repo || "quant"} on Hugging Face`;
          dhf.setAttribute("aria-label", `Open ${arm.display_label || arm.arm} on Hugging Face`);
        } else {
          dhf.hidden = true;
        }
      }
      const dx = document.getElementById("d-share-x");
      if (dx) {
        dx.href = xIntentUrl(armShareText(arm), shareBaseUrl() + quantHash(arm.slug, "domains"));
        dx.innerHTML = xBtnInner("Share");
        dx.title = `Share ${arm.display_label || arm.arm} scorecard on X`;
        dx.setAttribute("aria-label", `Share ${arm.display_label || arm.arm} scorecard on X`);
      }
      document.getElementById("d-sub").innerHTML = `
        <span>${esc(arm.family_display)}</span>
        <span>·</span>
        <span>${esc(arm.provider)}</span>
        <span class="${fmtBadgeClass(arm.format_label)}" data-tip="${fmtTipKey(arm.format_label)}">${esc(arm.format_label)}</span>
        ${baseBadgeHtml(arm)}
        ${actQuantBadgeHtml(arm)}
        ${qatBadgeHtml(arm)}
        ${tierHtml(arm, true)}
        ${frontierBadgeHtml(arm, true)}
        ${scoringModeBadgeHtml(arm)}
        ${pinBadgeHtml(arm)}
        ${footprintScopeBadgeHtml(arm)}`;

      const top1Val = (arm.top1_pct && (arm.top1_pct.full_release ?? arm.top1_pct.full_standard ?? arm.top1_pct.fast_core)) ?? null;
      const actBpw = activeBpwVal(arm);
      const sizeSub = actBpw !== null ? ` / ${actBpw.toFixed(2)} ${state.sizeMode === "total" ? "total" : "GPU"} bpw` : "";
      const st = s ? (s.benchmax_status || "N/A") : "N/A";
      const box = (lbl, val, tipKey, sub, extra) => `<div class="kpi-box"><div class="kpi-lbl"${tipKey ? ` data-tip="${esc(tipKey)}" tabindex="0"` : ""}${extra ? ` data-tip-extra="${esc(extra)}"` : ""}>${lbl}</div><div class="kpi-val">${val}</div>${sub ? `<div class="kpi-sub">${sub}</div>` : ""}</div>`;
      const dm = memOf(arm);
      const dSize = sizeVal(arm);
      const dOffKind = isNvmeStreamedOffload(arm) ? "NVMe" : "RAM";
      const dMemSub = (dm.ram > 0 && dm.vram !== null)
        ? esc(state.sizeMode === "total" ? `${dm.vram.toFixed(1)} VRAM + ${dm.ram.toFixed(1)} ${dOffKind} (${offloadShort(dm.note)})` : `+${dm.ram.toFixed(1)} GiB ${dOffKind} (${offloadShort(dm.note)})`)
        : "";
      const dCvarVal = s && isNum(s.cvar5_kl) ? fmtKl(s.cvar5_kl) : (isNulledLegacyCvar(s) ? "Excluded" : "-");
      const dCvarSub = isNulledLegacyCvar(s) ? "legacy row-avg" : "";
      document.getElementById("d-kpis").innerHTML = [
        box("Fidelity", s ? fmtFid(s.fidelity_pct) : "-", "fidelity"),
        box("Macro KL", s ? fmtNum(s.macro_all_kl, 5) : "-", "macro_kl"),
        box(state.sizeMode === "total" ? "Total / Total BPW" : "GPU VRAM / GPU BPW", dSize !== null ? dSize.toFixed(1) + " GiB" + sizeSub : "-", state.sizeMode === "total" ? "total_gib" : "vram_bpw", dMemSub, memTitle(arm)),
        box("Top-1 Match", isNum(top1Val) ? Number(top1Val).toFixed(2) + "%" : "-", "top1_match"),
        box("Tail CVaR-5%", dCvarVal, "cvar5", dCvarSub),
        box("32K KL", s && isNum(s.long_32k_kl) ? fmtKl(s.long_32k_kl) : "-", "long_32k"),
        box("L2 Proc", arm.proc && isNum(arm.proc.fidelity_pct) ? fmtFid(arm.proc.fidelity_pct) : "-", "l2_proc"),
        box("Benchmax", `<span class="${bmClass(st)}">${esc(st)}</span>${s && isNum(s.benchmax_did_pct) ? ` ${fmtSignedPct(s.benchmax_did_pct, 1)}` : (s && isNum(s.benchmax_ratio) ? ` ${Number(s.benchmax_ratio).toFixed(2)}×` : "")}`, "benchmax", s && isNum(s.benchmax_did_pct) && isNum(s.benchmax_ratio) ? `DiD · raw ${Number(s.benchmax_ratio).toFixed(2)}×` : ""),
      ].join("");

      document.querySelectorAll(".dtab").forEach(b => {
        const on = b.dataset.dtab === state.drawerTab;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", String(on));
        b.setAttribute("tabindex", on ? "0" : "-1");
      });
      const body = document.getElementById("d-body");
      body.setAttribute("aria-labelledby", `dtab-${state.drawerTab}`);
      body.scrollTop = 0;

      if (state.drawerTab === "domains") renderDrawerDomains(body, arm, s);
      else if (state.drawerTab === "recipes") renderDrawerRecipes(body, arm);
      else if (state.drawerTab === "reliability") renderDrawerReliability(body, arm, s);
      else if (state.drawerTab === "compare") renderDrawerCompare(body, arm, s);
      else if (state.drawerTab === "card") renderDrawerCard(body, arm);
      else renderDrawerAppendix(body, arm, s);
      if (arm.is_qat === true) {
        body.insertAdjacentHTML("afterbegin", qatDrawerNoticeHtml(arm));
      }
    }
    function renderDrawerRecipes(body, arm) {
      const repoUrl = arm.hf_repo_url || "";
      const directUrl = arm.hf_direct_url || repoUrl;
      const directLbl = arm.hf_direct_label || arm.hf_repo || "Open Quant Files";
      const hasDistinctDirect = Boolean(directUrl && repoUrl && directUrl !== repoUrl);
      const revTxt = arm.revision ? `@${arm.revision.slice(0, 12)}` : "main";
      const dlCmd = arm.hf_repo ? `hf download ${arm.hf_repo}${arm.revision ? ` --revision ${arm.revision}` : ""}` : "";
      const recipes = (Array.isArray(arm.recipes) ? arm.recipes : []).filter(r => !r.is_alternative);

      const downloadCard = repoUrl
        ? `<div class="download-card">
            <div class="download-card-head">
              <div class="download-repo-name">${esc(arm.hf_repo)} <span style="color:var(--muted);font-weight:400;">(${esc(revTxt)})</span></div>
            </div>
            <div class="download-links">
              <a class="btn btn-primary" href="${esc(directUrl)}" target="_blank" rel="noopener noreferrer">${hasDistinctDirect ? `Open Exact Quant (${esc(directLbl)})` : "Open Quant on Hugging Face"} &#8599;</a>
              ${hasDistinctDirect ? `<a class="btn" href="${esc(repoUrl)}" target="_blank" rel="noopener noreferrer">Repo Root &#8599;</a>` : ""}
            </div>
            ${dlCmd ? `<div class="code-box">${esc(dlCmd)}<button class="copy-btn" type="button" data-copy="${esc(dlCmd)}">Copy</button></div>` : ""}
          </div>`
        : `<p class="note">No Hugging Face repository recorded for this arm.</p>`;

      const recipesHtml = recipes.length
        ? `<div class="recipe-list">${recipes.map(r => {
            const tessCls = r.is_tessera ? " is-tessera" : "";
            const badgeCls = r.is_tessera ? " tessera" : "";
            return `
              <div class="recipe-card${tessCls}">
                <div class="recipe-head">
                  <div class="recipe-title-row">
                    <span class="recipe-badge${badgeCls}">${esc(r.engine || "Recipe")}</span>
                    <span class="recipe-title">${esc(r.title || "")}</span>
                  </div>
                  ${r.hardware ? `<span class="recipe-hw">${esc(r.hardware)}</span>` : ""}
                </div>
                ${r.summary ? `<p class="recipe-summary">${esc(r.summary)}</p>` : ""}
                ${r.cmd ? `<div class="code-box">${esc(r.cmd)}<button class="copy-btn" type="button" data-copy="${esc(r.cmd)}">Copy</button></div>` : ""}
                ${r.url ? `<div class="recipe-foot"><a class="recipe-ext" href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${r.cmd ? "Open verified recipe &amp; setup docs" : "Open the author's page"} &#8599;</a></div>` : ""}
              </div>`;
          }).join("")}</div>`
        : `<p class="note">No serving recipes listed yet for this format.</p>`;

      body.innerHTML = `
        <div class="sub-h">Download This Quant</div>
        ${downloadCard}
        <div class="sub-h">Top Serving Recipes (${recipes.length})</div>
        ${recipesHtml}`;
      wireCopyButtons(body);
    }
    function domBarWidth(fid) {
      return Math.max(4, Math.min(100, ((Number(fid ?? 0) - 65) / 35) * 100));
    }
    function domRowsHtml(byDomain, keys, lastCol) {
      return keys.map(d => {
        const info = byDomain[d];
        return `
          <div class="dom-row">
            <div class="dom-lbl" data-tip="${esc(domTipKey(d))}" tabindex="0">${esc(info.label || DOMAIN_LABELS[d] || d)}<div class="dom-sub">KL ${fmtKl(info.mean_kl)}</div></div>
            <div class="dom-bar-track"><div class="dom-bar-fill" style="width:${domBarWidth(info.fidelity_pct).toFixed(1)}%;background:${domColor(info.mean_kl)}"></div></div>
            <div class="dom-fid">${fmtFid(info.fidelity_pct)}</div>
            <div class="dom-kl">${fmtNum(info.mean_kl, 5)}</div>
            ${lastCol(info)}
          </div>`;
      }).join("");
    }
    function gapCol(info) {
      const g = info.gap_rel_pct;
      const flagged = info.flagged === true;
      return `<div class="dom-gap ${flagged ? "gap-flag" : ""}" data-tip="priv_vs_pub"${flagged ? ' data-tip-extra="Flagged: private-vault KL exceeded public KL beyond the Benchmax threshold on this domain."' : ""}>${isNum(g) ? fmtSignedPct(g, 1) : "-"}${flagged ? " &#9873;" : ""}</div>`;
    }
    function drawerTipBanner() {
      return `<div class="drawer-tip-hint"><span class="q-pill" aria-hidden="true">?</span><span>${IS_TOUCH ? "Tap" : "Hover"} any term or <strong style="color:var(--paper)">?</strong> badge to see what it measures and how to read it.</span></div>`;
    }
    function renderDrawerDomains(body, arm, s) {
      if (!s || !s.by_domain) {
        body.innerHTML = `<div class="empty-state">No per-domain breakdown available.</div>`;
        return;
      }
      const core = DOMAIN_ORDER.slice(0, CORE_COUNT).filter(d => s.by_domain[d]);
      const canary = DOMAIN_ORDER.slice(CORE_COUNT).filter(d => s.by_domain[d]);
      const head = `<div class="dom-row dom-head"><div>Domain</div><div></div><div><span data-tip="fidelity">Fidelity</span></div><div class="dom-kl"><span data-tip="macro_kl">KL</span></div><div><span data-tip="priv_vs_pub">Priv vs pub</span></div></div>`;
      const wf = s.worst_domain_floor;
      const worst = wf && wf.label
        ? `<p class="note">Weakest domain: <strong>${esc(wf.label)}</strong> at ${fmtFid(wf.fidelity_pct)} (KL ${fmtNum(wf.mean_kl, 5)}${isNum(wf.floor_ratio) ? `, ${Number(wf.floor_ratio).toFixed(2)}× the macro KL` : ""}).</p>`
        : "";
      const eKl = exclRmKl(s);
      const eFid = exclRmFid(s);
      const qStripBits = [
        `<span data-tip="macro_kl">Macro KL (10): <strong>${fmtNum(s.macro_all_kl, 5)}</strong> (${fmtFid(s.fidelity_pct)})</span>`,
        ...(eKl !== null ? [`<span data-tip="excl_realmark">Excl. RealMark (9): <strong>${fmtNum(eKl, 5)}</strong> (${fmtFid(eFid)})</span>`] : []),
        ...(isNum(s.nkl) ? [`<span data-tip="nkl_control">NKL: <strong>${(Number(s.nkl) * 100).toFixed(2)}%</strong></span>`] : []),
        ...(isNum(s.realmark_share_pct) ? [`<span>RealMark share: <strong>${Number(s.realmark_share_pct).toFixed(1)}%</strong></span>`] : []),
      ];
      body.innerHTML = `
        ${drawerTipBanner()}
        <div class="quality-strip">${qStripBits.join(" · ")}</div>
        <div class="sub-h" data-tip="core_domains" tabindex="0">Core Domains (${core.length}) · Macro KL ${fmtNum(s.macro_core_kl, 5)}</div>
        ${head}${domRowsHtml(s.by_domain, core, gapCol)}
        ${canary.length ? `
          <div class="sub-h" data-tip="canary_domains" tabindex="0">Held-Out Canary Domains (${canary.length}) · Macro KL ${fmtNum(s.macro_canary_kl, 5)}</div>
          ${head}${domRowsHtml(s.by_domain, canary, gapCol)}` : ""}
        ${worst}
        <p class="note">Fidelity % = 100 &times; exp(-KL). Higher fidelity and lower KL mean the quantized output distribution matches the native-precision teacher more closely on that domain. "Priv vs pub" is the relative KL gap between the offline private vault and the public prompts (Benchmax).</p>`;
    }
    function kv(k, v, sub, tipKey, extra) {
      return `<div class="kv-item"><div class="kv-k"${tipKey ? ` data-tip="${esc(tipKey)}" tabindex="0"` : ""}${extra ? ` data-tip-extra="${esc(extra)}"` : ""}>${k}</div><div class="kv-v">${v}</div>${sub ? `<div class="kv-s">${sub}</div>` : ""}</div>`;
    }
    function renderDrawerReliability(body, arm, s) {
      if (!s) {
        body.innerHTML = `<div class="empty-state">No scored slice available for this quant.</div>`;
        return;
      }
      const legacyCvar = s.cvar5_method && s.cvar5_method !== "global_token_tail_fp64";
      const nulledLegacyCvar = isNulledLegacyCvar(s);
      const cvarValTxt = isNum(s.cvar5_kl) ? fmtNum(s.cvar5_kl, 4) : (nulledLegacyCvar ? "Excluded" : "-");
      const cvarSubTxt = nulledLegacyCvar
        ? "excluded (legacy row-avg, awaiting global re-emit)"
        : (legacyCvar ? "legacy row-tail, no raw arrays" : "mean KL of the worst 5% of tokens");
      const tail = `
        ${drawerTipBanner()}
        <div class="sub-h" data-tip="cvar5" tabindex="0">Tail Risk</div>
        <div class="kv-grid kv-3">
          ${kv("CVaR-5% tail KL", cvarValTxt, cvarSubTxt, "cvar5")}
          ${kv("Cliff@1 rate", isNum(s.cliff_rate_1) ? fmtPct3(s.cliff_rate_1) : "-", "tokens above 1 nat", "cliff1")}
          ${kv("Cliff@2 rate", isNum(s.cliff_rate_2) ? fmtPct3(s.cliff_rate_2) : "-", "tokens above 2 nats", "cliff2")}
          ${kv("Clean run (1-nat)", isNum(s.expected_clean_run) ? Number(s.expected_clean_run).toLocaleString(undefined, { maximumFractionDigits: 0 }) + " tok" : "-", "expected tokens between cliffs", "clean_run")}
          ${kv("FlipRegret", isNum(s.flip_regret) ? fmtNum(s.flip_regret, 5) : "-", null, "flip_regret")}
          ${kv("Hard flips (p&gt;0.5)", isNum(s.hard_flip_05) ? fmtPct3(s.hard_flip_05) : "-", null, "hard_flips")}
        </div>`;

      const pb = s.by_pos_bucket || {};
      const bVals = POS_BUCKETS.map(([k, l]) => ({ k, l, v: pb[k] && isNum(pb[k].mean_kl) ? Number(pb[k].mean_kl) : null, tok: pb[k] ? pb[k].scored_tokens : null }));
      const bMax = Math.max(0, ...bVals.map(b => b.v ?? 0));
      const posChart = bVals.some(b => b.v !== null) ? `
        <div class="pos-chart" role="img" aria-label="${esc("Mean KL by context position: " + bVals.map(b => `${b.l} ${b.v === null ? "n/a" : fmtKl(b.v)}`).join(", "))}">
          ${bVals.map(b => `
            <div class="pos-col" data-tip="pos_buckets" data-tip-extra="Position ${esc(b.l)}: mean KL ${b.v === null ? "n/a" : fmtNum(b.v, 5)} over ${fmtTokensCompact(b.tok)} tokens.">
              <div class="pos-val">${b.v === null ? "-" : fmtKl(b.v)}</div>
              <div class="pos-bar-wrap"><div class="pos-bar" style="height:${b.v === null || bMax <= 0 ? 0 : Math.max(4, (b.v / bMax) * 100).toFixed(1)}%"></div></div>
              <div class="pos-lbl">${esc(b.l)}</div>
              <div class="pos-tok">${fmtTokensCompact(b.tok)} tok</div>
            </div>`).join("")}
        </div>` : "";
      const dec = posDecayPct(s);
      const betaTxt = isNum(s.beta_ctx) ? `${(Number(s.beta_ctx) * 100).toFixed(2)}% (${esc(s.beta_ctx_status || "UNGRADED")})` : "-";
      const long = `
        <div class="sub-h" data-tip="pos_buckets" tabindex="0">Long Context · Position Decay</div>
        ${posChart}
        <div class="kv-grid kv-3">
          ${kv("32K slice KL", isNum(s.long_32k_kl) ? fmtNum(s.long_32k_kl, 5) : "-", null, "long_32k")}
          ${kv("8K+ vs 0-512", dec === null ? "-" : fmtSignedPct(dec, 1), "relative change in mean KL", "pos_decay")}
          ${kv("&beta;_ctx drift", betaTxt, null, "beta_ctx")}
        </div>`;

      const p = arm.proc;
      let l2;
      if (p && isNum(p.macro_all_kl)) {
        const top1p = arm.top1_pct && isNum(arm.top1_pct.procedural) ? Number(arm.top1_pct.procedural).toFixed(2) + "%" : "-";
        const pd = p.by_domain || {};
        const pKeys = DOMAIN_ORDER.filter(d => pd[d]);
        l2 = `
          <div class="sub-h" data-tip="l2_proc" tabindex="0">Layer-2 Procedural Verification</div>
          <div class="vs-bars">
            <div class="vs-row"><div>Primary corpus</div><div class="dom-bar-track"><div class="dom-bar-fill" style="width:${domBarWidth(s.fidelity_pct).toFixed(1)}%;background:${domColor(s.macro_all_kl)}"></div></div><div class="dom-fid">${fmtFid(s.fidelity_pct)}</div></div>
            <div class="vs-row"><div>L2 procedural</div><div class="dom-bar-track"><div class="dom-bar-fill" style="width:${domBarWidth(p.fidelity_pct).toFixed(1)}%;background:${domColor(p.macro_all_kl)}"></div></div><div class="dom-fid">${fmtFid(p.fidelity_pct)}</div></div>
          </div>
          <div class="kv-grid kv-3">
            ${kv("Procedural macro KL", fmtNum(p.macro_all_kl, 5), null, "l2_proc")}
            ${kv("Rows / tokens", `${isNum(p.rows) ? Number(p.rows).toLocaleString() : "-"} / ${fmtTokensCompact(p.scored_tokens)}`)}
            ${kv("Top-1 match (procedural)", top1p, null, "top1_match")}
          </div>
          ${pKeys.length ? `<div class="dom-row dom-head"><div>Suite domain</div><div></div><div><span data-tip="fidelity">Fidelity</span></div><div class="dom-kl"><span data-tip="macro_kl">KL</span></div><div>Rows</div></div>
            ${domRowsHtml(pd, pKeys, info => `<div class="dom-gap">${isNum(info.rows) ? info.rows : "-"}</div>`)}` : ""}`;
      } else {
        l2 = `<div class="sub-h" data-tip="l2_proc" tabindex="0">Layer-2 Procedural Verification</div><p class="note">Layer-2 procedural verification has not been run for this quant yet.</p>`;
      }

      const st = s.benchmax_status || "N/A";
      const flagged = Array.isArray(s.benchmax_flagged) ? s.benchmax_flagged : [];
      const flaggedTxt = flagged.length
        ? flagged.map(f => esc(typeof f === "string" ? (DOMAIN_LABELS[f] || f) : (f.label || f.domain || JSON.stringify(f)))).join(", ")
        : "None";
      const hasDid = isNum(s.benchmax_did_pct);
      const ancName = s.benchmax_anchor_label || s.benchmax_anchor || "";
      const didSub = hasDid
        ? `${s.benchmax_is_anchor ? "anchor cross-check vs " : "vs "}${ancName}${isNum(s.benchmax_did_p) ? ` (p=${Number(s.benchmax_did_p).toFixed(3)})` : ""}`
        : "single-arm Welch + Holm fallback";
      const bm = `
        <div class="sub-h" data-tip="benchmax" tabindex="0">Benchmax Overfitting Check</div>
        <div class="kv-grid kv-3">
          ${kv("Status", `<span class="bm-pill ${bmClass(st)}">${esc(st)}</span>`, hasDid ? "family-normalized paired DiD" : "single-arm Welch + Holm", "benchmax")}
          ${kv("Family DiD", hasDid ? fmtSignedPct(s.benchmax_did_pct, 2) : "-", didSub, "benchmax_did")}
          ${kv("Raw priv / pub KL", isNum(s.benchmax_ratio) ? Number(s.benchmax_ratio).toFixed(4) + "×" : "-", isNum(s.benchmax_gap_pct) ? `raw gap ${fmtSignedPct(s.benchmax_gap_pct, 2)}` : "unadjusted raw ratio", "benchmax_ratio")}
        </div>
        ${kv("Flagged domains", flaggedTxt, null, "priv_vs_pub")}`;

      const isF = isParetoActive(arm, s);
      const dvRaw = activeDeltaBpw(arm, s);
      const refRaw = activeRefBpw(arm, s);
      const curBpw = activeBpwVal(arm);
      const qLbl = qualityModeLbl();
      const parScopeLbl = `${state.sizeMode === "total" ? "Total footprint (Total GiB / Total BPW)" : "GPU VRAM (GPU VRAM / GPU BPW)"} · ${qLbl}`;
      let dTxt = "-", dSub = `No ${state.sizeMode === "total" ? "Total" : "GPU VRAM"} frontier reference at this ${qLbl}.`;
      if (dvRaw !== null && refRaw !== null) {
        dTxt = `${fmtSigned(dvRaw, 3)} bpw`;
        dSub = `${isF ? "The rest of the frontier" : "The frontier"} needs ${refRaw.toFixed(3)} ${state.sizeMode === "total" ? "total" : "GPU"} bpw at this ${qLbl}; this quant uses ${curBpw !== null ? curBpw.toFixed(3) : "-"} bpw.`
          + (dvRaw > 0 ? ` It saves ${dvRaw.toFixed(3)} bpw at equal ${qLbl}.` : (dvRaw < 0 ? ` It uses ${Math.abs(dvRaw).toFixed(3)} more bpw at equal ${qLbl}.` : ""));
      }
      const par = `
        <div class="sub-h" data-tip="pareto" tabindex="0">Pareto Position · ${esc(parScopeLbl)}</div>
        <div class="kv-grid" data-drawer-pareto-scope="${esc(state.sizeMode)}" data-drawer-pareto-qmode="${esc(state.qualityMode)}">
          ${kv("Frontier", isF ? `<span class="frontier-badge" data-tip="pareto" data-pareto-scope="${esc(state.sizeMode)}" data-pareto-qmode="${esc(state.qualityMode)}">&#9670; On frontier</span>` : "Not on frontier", isF ? `No other quant of this model is both smaller (${state.sizeMode === "total" ? "Total" : "GPU VRAM"}) and better on ${qLbl}.` : `At least one other quant is both smaller (${state.sizeMode === "total" ? "Total" : "GPU VRAM"}) and better on ${qLbl}.`, "pareto")}
          ${kv(`BPW-equivalent gap (${state.sizeMode === "total" ? "Total" : "VRAM"})`, dTxt, dSub, "bpw_eq_gap")}
        </div>`;

      body.innerHTML = tail + long + l2 + bm + par;
    }
    function renderDrawerCard(body, arm) {
      if (!arm.card_path) {
        body.innerHTML = `<div class="empty-state">No @2x PNG card generated for this entry.</div>`;
        return;
      }
      const fname = `${arm.slug}.png`;
      const cardShareHref = xIntentUrl(armShareText(arm), shareBaseUrl() + quantHash(arm.slug, "card"));
      body.innerHTML = `
        <div class="card-preview-bar">
          <span style="font-size:13px;color:var(--muted);">Shareable @2x Retina QuantMark Result Card</span>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <a class="x-share" href="${esc(cardShareHref)}" target="_blank" rel="noopener noreferrer" title="Share scorecard on X (download the @2x PNG to attach)" aria-label="Share scorecard on X">${xBtnInner("Share on X")}</a>
            <a class="btn" href="${esc(arm.card_path)}" target="_blank" rel="noopener">Open PNG</a>
            <a class="btn btn-primary" href="${esc(arm.card_path)}" download="${esc(fname)}">Download PNG</a>
          </div>
        </div>
        <div class="card-preview-frame">
          <img src="${esc(arm.card_path)}" alt="QuantMark Result Card for ${esc(arm.display_label || arm.arm)}">
        </div>`;
    }
    function invertRelPct(v) {
      if (!isNum(v)) return null;
      const d = 1 + Number(v) / 100;
      return d > 0 ? (100 / d) - 100 : null;
    }
    function renderDrawerCompare(body, arm, s) {
      const peers = familyArms(arm.family_key).filter(a => a.slug !== arm.slug);
      if (!peers.length || !s) {
        body.innerHTML = `<div class="empty-state">Add at least two quants for ${esc(arm.family_display)} to compare side by side.</div>`;
        return;
      }
      const peer = peers.find(p => p.slug === state.compareSlug) || peers[0];
      state.compareSlug = peer.slug;
      const ps = primarySlice(peer);

      const armMode = arm.scoring_mode || "exact_full_vocab";
      const peerMode = peer.scoring_mode || "exact_full_vocab";
      const incomparable = armMode !== peerMode;

      const klDeltaPct = (!incomparable && ps && Number(ps.macro_all_kl) > 0)
        ? ((Number(s.macro_all_kl) - Number(ps.macro_all_kl)) / Number(ps.macro_all_kl)) * 100
        : null;
      const sizeDelta = (isNum(sizeVal(arm)) && isNum(sizeVal(peer))) ? (sizeVal(arm) - sizeVal(peer)) : null;
      const bpwDelta = (activeBpwVal(arm) !== null && activeBpwVal(peer) !== null) ? (activeBpwVal(arm) - activeBpwVal(peer)) : null;

      const forwardDiff = !incomparable ? (RAW.paired_diffs || []).find(d =>
        d.candidate_slug === arm.slug && d.baseline_slug === peer.slug && receiptMatchesEndpoints(d, arm, peer)
      ) : null;
      const reverseDiff = (!incomparable && !forwardDiff) ? (RAW.paired_diffs || []).find(d =>
        d.candidate_slug === peer.slug && d.baseline_slug === arm.slug && receiptMatchesEndpoints(d, peer, arm)
      ) : null;
      const rcpt = forwardDiff || reverseDiff;
      const rcptDom = {};
      if (rcpt && Array.isArray(rcpt.by_domain)) rcpt.by_domain.forEach(x => { if (x && x.domain) rcptDom[x.domain] = x; });

      let wins = 0, total = 0;
      const domRows = DOMAIN_ORDER.filter(d => s.by_domain && s.by_domain[d] && ps && ps.by_domain && ps.by_domain[d]).map(d => {
        const aD = s.by_domain[d], bD = ps.by_domain[d];
        const baseVal = Number(bD.mean_kl);
        const candVal = Number(aD.mean_kl);
        total += 1;
        const label = esc(aD.label || DOMAIN_LABELS[d] || d) + (DOMAIN_ORDER.indexOf(d) >= CORE_COUNT ? ' <span class="cell-sub">held-out</span>' : "");
        if (incomparable) {
          return `<tr><td data-tip="${esc(domTipKey(d))}">${label}</td><td>${fmtNum(aD.mean_kl, 5)}</td><td>${fmtNum(bD.mean_kl, 5)}</td><td class="delta-neu">Incomparable</td>${rcpt ? "<td></td>" : ""}</tr>`;
        }
        const pct = baseVal > 0 ? ((candVal - baseVal) / baseVal) * 100 : null;
        if (candVal < baseVal) wins += 1;
        const cls = pct === null ? "delta-neu" : (pct < -0.5 ? "delta-good" : (pct > 0.5 ? "delta-bad" : "delta-neu"));
        let ciCell = "";
        if (rcpt) {
          const x = rcptDom[d];
          let ci = null, sig = x ? x.sig : null;
          if (x && forwardDiff) ci = Array.isArray(x.ci95_rel_pct) && x.ci95_rel_pct.length === 2 ? x.ci95_rel_pct : null;
          if (x && reverseDiff) {
            ci = invertRelPctCi(x.ci95_rel_pct_raw || x.ci95_rel_pct);
            sig = sig === "win" ? "loss" : (sig === "loss" ? "win" : sig);
          }
          const sigCls = sig === "win" ? "sig-win" : (sig === "loss" ? "sig-loss" : "sig-tie");
          const sigTxt = sig === "win" ? "better" : (sig === "loss" ? "worse" : (sig ? "n.s." : ""));
          ciCell = `<td class="${sigCls}">${ci ? `[${fmtSignedPct(ci[0], 1)}, ${fmtSignedPct(ci[1], 1)}]` : "-"}${sigTxt ? ` ${sigTxt}` : ""}</td>`;
        }
        return `<tr><td data-tip="${esc(domTipKey(d))}">${label}</td><td>${fmtNum(aD.mean_kl, 5)}</td><td>${fmtNum(bD.mean_kl, 5)}</td><td class="${cls}">${pct === null ? "N/A" : fmtSignedPct(pct)}</td>${ciCell}</tr>`;
      }).join("");

      let ciBanner = "";
      if (incomparable) {
        ciBanner = `
          <div class="kv-item" style="margin-bottom:12px;border-color:rgba(245,158,11,0.45);" data-compare-incomparable="true">
            <div class="kv-k" style="color:var(--warn);">Incomparable Scoring Cohorts</div>
            <div class="kv-v">${esc(arm.display_label)} (${esc(armMode)}) vs ${esc(peer.display_label)} (${esc(peerMode)}). A Top-K lower bound cannot establish lower KL than exact full-vocabulary scoring; direct win claims are suppressed.</div>
          </div>`;
      } else if (forwardDiff) {
        const ciArr = forwardDiff.ci95_rel_pct;
        const hasCi = Array.isArray(ciArr) && ciArr.length === 2;
        const ciTxt = hasCi ? `95% CI [${fmtSignedPct(ciArr[0])}, ${fmtSignedPct(ciArr[1])}]` : "95% CI N/A";
        const bootTxt = forwardDiff.bootstrap_resamples ? ` · boot ${Number(forwardDiff.bootstrap_resamples).toLocaleString()}` : "";
        const did = isNum(forwardDiff.benchmax_did_rel_pp) ? ` ${fmtSigned(forwardDiff.benchmax_did_rel_pp)} pp` : "";
        ciBanner = `
          <div class="receipt-banner">
            <div class="kv-item" data-compare-orientation="forward" data-compare-verdict="${esc(forwardDiff.verdict)}">
              <div class="kv-k" data-tip="paired_receipt" tabindex="0">Verified Paired Bootstrap Receipt (${esc(forwardDiff.verdict)})</div>
              <div class="kv-v">${ciTxt}${bootTxt} · <span class="tip-hit" data-tip="benchmax_did">Benchmax DiD${did}</span>: <span class="${bmClass(forwardDiff.benchmax_status)}">${esc(forwardDiff.benchmax_status)}</span> · ${forwardDiff.rows} paired rows</div>
              ${forwardDiff.verdict_reason ? `<div class="kv-s">${esc(forwardDiff.verdict_reason)}</div>` : ""}
            </div>
            ${hasCi ? ciBarHtml(ciArr[0], ciArr[1], forwardDiff.delta_rel_pct) : ""}
          </div>`;
      } else if (reverseDiff) {
        const invCi = invertRelPctCi(reverseDiff.ci95_rel_pct_raw || reverseDiff.ci95_rel_pct);
        let revVerdict = "INCONCLUSIVE (INVERTED)";
        if (invCi && invCi[0] > 0) revVerdict = "REJECT";
        else if (invCi && invCi[1] < 0) revVerdict = "NO DIRECT RECEIPT (INVERTED)";
        const ciTxt = invCi ? `95% CI [${fmtSignedPct(invCi[0])}, ${fmtSignedPct(invCi[1])}]` : "95% CI N/A";
        const bootTxt = reverseDiff.bootstrap_resamples ? ` · boot ${Number(reverseDiff.bootstrap_resamples).toLocaleString()}` : "";
        ciBanner = `
          <div class="receipt-banner">
            <div class="kv-item" data-compare-orientation="inverted" data-compare-verdict="${esc(revVerdict)}">
              <div class="kv-k" data-tip="paired_receipt" tabindex="0">Paired Bootstrap Receipt - Inverted (${esc(revVerdict)})</div>
              <div class="kv-v">${ciTxt}${bootTxt} · Inverted from ${esc(reverseDiff.candidate_arm)} vs ${esc(reverseDiff.baseline_arm)} · ${reverseDiff.rows} paired rows</div>
            </div>
            ${invCi ? ciBarHtml(invCi[0], invCi[1], invertRelPct(reverseDiff.delta_rel_pct)) : ""}
          </div>`;
      }

      const cmpFootnote = incomparable
        ? `Direct KL delta and win claims are suppressed because ${esc(arm.display_label)} (${esc(armMode)}) and ${esc(peer.display_label)} (${esc(peerMode)}) use incomparable scoring modes.`
        : `Negative KL Delta means ${esc(arm.display_label)} is closer to the teacher than ${esc(peer.display_label)}.${rcpt ? " The CI column is the paired bootstrap 95% CI per domain from the receipt." : ""}`;

      const pp = primarySlice(peer);
      const top1 = a => { const t = a.top1_pct && (a.top1_pct.full_release ?? a.top1_pct.full_standard ?? a.top1_pct.fast_core); return isNum(t) ? Number(t).toFixed(2) + "%" : "-"; };
      const diag = [
        ["Fidelity", "fidelity", x => fmtFid(x.s && x.s.fidelity_pct)],
        ["Tail CVaR-5% KL", "cvar5", x => x.s && isNum(x.s.cvar5_kl) ? fmtKl(x.s.cvar5_kl) : "-"],
        ["32K long-context KL", "long_32k", x => x.s && isNum(x.s.long_32k_kl) ? fmtKl(x.s.long_32k_kl) : "-"],
        ["L2 procedural fidelity", "l2_proc", x => x.a.proc && isNum(x.a.proc.fidelity_pct) ? fmtFid(x.a.proc.fidelity_pct) : "-"],
        ["Benchmax DiD / raw", "benchmax", x => x.s && isNum(x.s.benchmax_did_pct) ? `${fmtSignedPct(x.s.benchmax_did_pct, 2)} <span class="${bmClass(x.s.benchmax_status)}">${esc(x.s.benchmax_status || "")}</span>${isNum(x.s.benchmax_ratio) ? ` (${Number(x.s.benchmax_ratio).toFixed(2)}×)` : ""}` : (x.s && isNum(x.s.benchmax_ratio) ? `${Number(x.s.benchmax_ratio).toFixed(2)}× <span class="${bmClass(x.s.benchmax_status)}">${esc(x.s.benchmax_status || "")}</span>` : `<span class="bm-na">${esc((x.s && x.s.benchmax_status) || "N/A")}</span>`)],
        ["Top-1 match", "top1_match", x => top1(x.a)],
      ];
      const A = { a: arm, s }, B = { a: peer, s: pp };

      const cmpShareHref = xIntentUrl(
        compareShareText(arm, peer, s, pp, klDeltaPct, wins, total, incomparable, rcpt, forwardDiff, reverseDiff),
        shareBaseUrl() + quantHash(arm.slug, "compare", peer.slug)
      );
      body.innerHTML = `
        ${drawerTipBanner()}
        <div class="cmp-picker">
          <label for="cmp-select" style="font-size:12.5px;color:var(--muted);">Compare against:</label>
          <select class="filter-select" id="cmp-select">
            ${[...peers].sort(compareRank).map(p => `<option value="${esc(p.slug)}" ${p.slug === peer.slug ? "selected" : ""}>${esc(p.display_label || p.arm)} (${esc(p.provider)} · ${esc(memSummary(p))})</option>`).join("")}
          </select>
          <a class="x-share x-quiet" href="${esc(cmpShareHref)}" target="_blank" rel="noopener noreferrer" title="Share this comparison on X" aria-label="Share this comparison on X">${xBtnInner("Share comparison")}</a>
        </div>
        ${ciBanner}
        <div class="cmp-summary">
          <div class="kpi-box">
            <div class="kpi-lbl" data-tip="macro_kl_delta" tabindex="0">Macro KL Delta</div>
            <div class="kpi-val ${!incomparable && klDeltaPct !== null ? deltaCls(klDeltaPct) : ""}">${incomparable ? "Incomparable" : (klDeltaPct !== null ? fmtSignedPct(klDeltaPct) : "N/A")}</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-lbl" data-tip="domains_10" tabindex="0">Domains Better</div>
            <div class="kpi-val">${incomparable ? "Incomparable" : `${wins} / ${total}`}</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-lbl" data-tip="${state.sizeMode === "total" ? "total_gib" : "vram_bpw"}" tabindex="0">${state.sizeMode === "total" ? "Total Delta" : "VRAM Delta"}</div>
            <div class="kpi-val">${sizeDelta !== null ? (sizeDelta >= 0 ? "+" : "") + sizeDelta.toFixed(1) + " GiB" : "-"}</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-lbl" data-tip="${state.sizeMode === "total" ? "total_bpw" : "gpu_bpw"}" tabindex="0">${state.sizeMode === "total" ? "Total BPW Delta" : "GPU BPW Delta"}</div>
            <div class="kpi-val">${bpwDelta !== null ? fmtSigned(bpwDelta, 2) + " bpw" : "-"}</div>
          </div>
        </div>
        <div style="overflow-x:auto;">
          <table class="cmp-table">
            <thead>
              <tr>
                <th>Domain</th>
                <th>${esc(arm.display_label)}</th>
                <th>${esc(peer.display_label)}</th>
                <th data-tip="macro_kl_delta">KL Delta</th>
                ${rcpt && !incomparable ? '<th data-tip="paired_ci">Paired 95% CI</th>' : (rcpt ? "<th></th>" : "")}
              </tr>
            </thead>
            <tbody>${domRows}</tbody>
          </table>
        </div>
        <p class="note">${cmpFootnote}</p>
        <div class="sub-h">Reliability diagnostics</div>
        <div style="overflow-x:auto;">
          <table class="cmp-table">
            <thead><tr><th>Metric</th><th>${esc(arm.display_label)}</th><th>${esc(peer.display_label)}</th></tr></thead>
            <tbody>${diag.map(([lbl, tk, f]) => `<tr><td data-tip="${tk}">${lbl}</td><td>${f(A)}</td><td>${f(B)}</td></tr>`).join("")}</tbody>
          </table>
        </div>`;

      document.getElementById("cmp-select").addEventListener("change", (e) => {
        state.compareSlug = e.target.value;
        syncDrawerHash();
        renderDrawer();
      });
    }
    function renderDrawerAppendix(body, arm, s) {
      const pos = (s && s.by_pos_bucket) || {};
      const posHtml = ["0_512", "512_2048", "2048_8192", "8192_plus"].filter(k => pos[k]).map(k => `
        <div class="kv-item">
          <div class="kv-k" data-tip="pos_buckets" tabindex="0">Position ${k.replace("_", "-").replace("plus", "+")}</div>
          <div class="kv-v">KL ${fmtNum(pos[k].mean_kl, 5)} (${Number(pos[k].scored_tokens || 0).toLocaleString()} tok)</div>
        </div>`).join("");

      const repoDisplay = arm.hf_repo ? (arm.revision ? `${arm.hf_repo}@${arm.revision}` : `${arm.hf_repo} (Unpinned)`) : "-";
      const repoHtml = arm.hf_repo_url
        ? `<a href="${esc(arm.hf_repo_url)}" target="_blank" rel="noopener noreferrer">${esc(repoDisplay)} &#8599;</a>`
        : esc(repoDisplay);
      const manifestHtml = (arm.manifest && arm.hf_direct_url)
        ? `<a href="${esc(arm.hf_direct_url)}" target="_blank" rel="noopener noreferrer">${esc(arm.manifest)} &#8599;</a>`
        : esc(arm.manifest || "-");
      const cardLink = arm.card_path
        ? `<a href="${esc(arm.card_path)}" target="_blank" rel="noopener">Open @2x PNG Summary Card</a>`
        : "Not generated";

      const betaCtxHtml = (s && s.beta_ctx != null)
        ? `${(Number(s.beta_ctx) * 100).toFixed(2)}% (${esc(s.beta_ctx_status || "UNGRADED")})`
        : "-";
      const cvar5Html = (s && s.cvar5_kl != null)
        ? `${fmtNum(s.cvar5_kl, 4)}${(s.cvar5_method && s.cvar5_method !== "global_token_tail_fp64") ? " (legacy row-tail, no raw arrays)" : ""}`
        : (isNulledLegacyCvar(s) ? "excluded (legacy row-avg, awaiting global re-emit)" : "-");
      const pleBits = [];
      if (arm.ple_container) pleBits.push(arm.ple_container);
      else if (arm.ple_mode) pleBits.push(arm.ple_mode);
      if (arm.ple_precision) pleBits.push(arm.ple_precision);
      const pleHtml = pleBits.length
        ? `<div class="kv-item"><div class="kv-k" data-tip="ple_prec" tabindex="0">PLE Container / Precision</div><div class="kv-v">${esc(pleBits.join(" / "))}</div></div>`
        : "";
      const covHtml = arm.coverage_note
        ? `<div class="kv-item"><div class="kv-k" data-tip="domains_10" tabindex="0">Coverage Disclosure</div><div class="kv-v" style="color:var(--warn);">${esc(arm.coverage_note)}</div></div>`
        : "";
      const teacherPrecDisp = (arm.teacher_source_checkpoint_dtype && arm.teacher_compute_dtype && arm.teacher_source_checkpoint_dtype.toLowerCase() !== arm.teacher_compute_dtype.toLowerCase())
        ? `${arm.teacher_source_checkpoint_dtype.toUpperCase()} checkpoint (${arm.teacher_compute_dtype.toUpperCase()} compute)`
        : (arm.teacher_dtype ? arm.teacher_dtype.toUpperCase() : "-");

      const scoringModeLabel = (arm.scoring_mode || "exact_full_vocab") === "exact_full_vocab"
        ? `exact_full_vocab (${arm.domains_count || 0}/10 domains)`
        : `${arm.kl_mode || "topk"} (lower bound · ${arm.domains_count || 0}/10 domains)`;

      const scopes = arm.footprint_scopes || {};
      let scopeHtml = "";
      if (scopes.decoder_only || scopes.full_with_engram || arm.footprint_scope === "decoder_only") {
        const dec = scopes.decoder_only;
        const fullEng = scopes.full_with_engram;
        const bits = [];
        if (dec) bits.push(`Decoder-only: ${dec.disk_size_gib != null ? Number(dec.disk_size_gib).toFixed(2) + " GiB" : "-"} (${dec.effective_bpw != null ? Number(dec.effective_bpw).toFixed(3) + " bpw" : "-"})`);
        if (fullEng) bits.push(`Full w/ Engram: ${fullEng.disk_size_gib != null ? Number(fullEng.disk_size_gib).toFixed(2) + " GiB" : "-"} (${fullEng.effective_bpw != null ? Number(fullEng.effective_bpw).toFixed(3) + " bpw" : "-"})`);
        scopeHtml = `<div class="kv-item"><div class="kv-k" data-tip="footprint_scope" tabindex="0">Footprint Scope (${esc(arm.footprint_scope || "decoder_only")})</div><div class="kv-v">${esc(bits.join(" | ") || "Decoder-only")}</div></div>`;
      }

      const am = memOf(arm);
      const memHtml = am.vram !== null
        ? `<div class="kv-item"><div class="kv-k" data-tip="mem_footprint" tabindex="0">Memory Footprint</div><div class="kv-v">${esc(am.ram > 0
            ? (isNvmeStreamedOffload(arm)
                ? `${am.vram.toFixed(3)} GiB GPU VRAM + ${am.ram.toFixed(3)} GiB NVMe-streamed Engram (does not consume GPU VRAM or unified RAM) = ${am.total.toFixed(3)} GiB total storage`
                : `${am.vram.toFixed(3)} GiB GPU VRAM + ${am.ram.toFixed(3)} GiB System RAM offload (${am.note}) = ${am.total.toFixed(3)} GiB total`)
            : (am.recorded ? `${am.vram.toFixed(3)} GiB GPU VRAM (no System RAM offload)` : `${am.vram.toFixed(2)} GiB on-disk size (no VRAM / RAM split recorded)`))}</div></div>`
        : "";
      const bpwConsHtml = arm.bpw_consistency === "mismatch"
        ? `<div class="kv-item"><div class="kv-k" data-tip="bpw_consistency" tabindex="0">BPW Consistency Warning</div><div class="kv-v" style="color:var(--warn);">Supplied ${esc(arm.effective_bpw)} vs computed ${esc(arm.bpw_computed)} (diff ${esc(arm.bpw_abs_diff)})</div></div>`
        : "";

      const fastMacroVal = (arm.fast && arm.fast.macro_all_kl != null) ? fmtNum(arm.fast.macro_all_kl, 5) : "-";
      const fastWeightedVal = (s && s.fast_core_kl != null) ? fmtNum(s.fast_core_kl, 5) : "-";

      body.innerHTML = `
        ${drawerTipBanner()}
        <div class="sub-h">Long-Context &amp; Reliability Diagnostics</div>
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-k" data-tip="long_32k" tabindex="0">Long-Context (long_32k KL)</div><div class="kv-v">${s && s.long_32k_kl != null ? fmtNum(s.long_32k_kl, 5) : "-"}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="fast_weighted" tabindex="0">Fast Core Slice (Weighted Token Mean)</div><div class="kv-v">${fastWeightedVal}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="fast_macro" tabindex="0">Fast Core Macro KL (10-Domain)</div><div class="kv-v">${fastMacroVal}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="clean_run" tabindex="0">Clean Run (1-nat)</div><div class="kv-v">${s && s.expected_clean_run != null ? Number(s.expected_clean_run).toFixed(0) + " tok" : "-"}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="cliff1" tabindex="0">Cliff@1 Rate</div><div class="kv-v">${s && s.cliff_rate_1 != null ? (Number(s.cliff_rate_1) * 100).toFixed(3) + "%" : "-"}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="cvar5" tabindex="0">CVaR5 Tail KL</div><div class="kv-v">${cvar5Html}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="flip_regret" tabindex="0">FlipRegret</div><div class="kv-v">${s && s.flip_regret != null ? fmtNum(s.flip_regret, 5) : "-"}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="nkl_control" tabindex="0">NKL / ControlKL</div><div class="kv-v">${s && s.nkl != null ? (Number(s.nkl) * 100).toFixed(2) + "%" : "-"} / ${s && s.control_kl != null ? fmtNum(s.control_kl, 5) : "-"}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="beta_ctx" tabindex="0">&beta;_ctx Drift</div><div class="kv-v">${betaCtxHtml}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="benchmax" tabindex="0">Benchmax Verification</div><div class="kv-v"><span class="${bmClass(s ? s.benchmax_status : "N/A")}">${esc(s ? s.benchmax_status : "N/A")}</span>${s && isNum(s.benchmax_did_pct) ? " (DiD " + esc(fmtSignedPct(s.benchmax_did_pct, 2)) + (s.benchmax_anchor_label ? " vs " + esc(s.benchmax_anchor_label) : "") + (s.benchmax_ratio != null ? ", raw " + esc(s.benchmax_ratio) + "x" : "") + ")" : (s && s.benchmax_ratio != null ? " (ratio " + esc(s.benchmax_ratio) + "x)" : "")}</div></div>
        </div>

        ${posHtml ? `<div class="sub-h" data-tip="pos_buckets" tabindex="0">Context Position Scaling</div><div class="kv-grid">${posHtml}</div>` : ""}

        <div class="sub-h">Provenance &amp; Receipt</div>
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-k" data-tip="hf_pin" tabindex="0">HuggingFace Repo / Commit</div><div class="kv-v">${repoHtml}</div></div>
          <div class="kv-item"><div class="kv-k">File / Manifest</div><div class="kv-v">${manifestHtml}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="routed_bpw" tabindex="0">GPU BPW (excl. host table) / Total / Routed</div><div class="kv-v">${gpuBpwVal(arm) !== null ? gpuBpwVal(arm).toFixed(3) : "-"} GPU / ${totalBpwVal(arm) !== null ? totalBpwVal(arm).toFixed(3) : "-"} total / ${arm.routed_bpw != null ? Number(arm.routed_bpw).toFixed(3) : "-"} routed</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="scoring_mode" tabindex="0">Scoring Mode</div><div class="kv-v">${esc(scoringModeLabel)}</div></div>
          ${arm.tail_bound_method ? `<div class="kv-item"><div class="kv-k" data-tip="scoring_mode" tabindex="0">Top-K Tail Bound</div><div class="kv-v">${esc(arm.tail_bound_method)}</div></div>` : ""}
          ${(arm.topk_coverage_rate != null || arm.topk_mass_coverage != null) ? `<div class="kv-item"><div class="kv-k" data-tip="scoring_mode" tabindex="0">Top-K Overlap Coverage</div><div class="kv-v">${arm.topk_coverage_rate != null ? (Number(arm.topk_coverage_rate) * 100).toFixed(1) + "% slots" : "-"}${arm.topk_mass_coverage != null ? " · " + (Number(arm.topk_mass_coverage) * 100).toFixed(1) + "% teacher mass" : ""}</div></div>` : ""}
          <div class="kv-item"><div class="kv-k" data-tip="corpus_sha" tabindex="0">Corpus Pack SHA256</div><div class="kv-v">${esc(arm.pack_sha256 ? arm.pack_sha256.slice(0, 16) : "-")}</div></div>
          ${arm.corpus_tokens_sha256 ? `<div class="kv-item"><div class="kv-k" data-tip="corpus_sha" tabindex="0">Corpus Tokens SHA256</div><div class="kv-v">${esc(arm.corpus_tokens_sha256.slice(0, 16))}${arm.pack_sha_note ? ` <span style="color:var(--muted);font-weight:400" title="${esc(arm.pack_sha_note)}">(verified identical tokens)</span>` : ""}</div></div>` : ""}
          <div class="kv-item"><div class="kv-k" data-tip="l2_proc" tabindex="0">Procedural Pack SHA256</div><div class="kv-v">${esc(arm.procedural_pack_sha256 ? arm.procedural_pack_sha256.slice(0, 16) : "-")}</div></div>
          <div class="kv-item"><div class="kv-k">Hardware / Eval Backend</div><div class="kv-v">${esc(arm.hardware || "-")} · ${esc(arm.eval_backend || "-")}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="act_quant_w4a4" tabindex="0">Activation Quant</div><div class="kv-v">${esc(arm.activation_quant || "W*A16 (BF16 acts)")}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="qat_disclosure" tabindex="0">Weight Lineage</div><div class="kv-v">${arm.is_qat === true ? "QAT (retrained - non-comparable to PTQ KL)" : "PTQ (unmodified base weights)"}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="teacher_prec" tabindex="0">Teacher Precision</div><div class="kv-v">${esc(teacherPrecDisp)}</div></div>
          <div class="kv-item"><div class="kv-k" data-tip="corpus_sha" tabindex="0">Artifact / Manifest SHA256</div><div class="kv-v">${esc(arm.file_sha256 ? arm.file_sha256.slice(0, 16) : "-")}${arm.file_sha256 && arm.file_sha256_scope ? ` <span style="color:var(--muted);font-weight:400">(${esc(arm.file_sha256_scope)})</span>` : ""}</div></div>
          <div class="kv-item"><div class="kv-k">Shareable Card</div><div class="kv-v">${cardLink}</div></div>
          ${pleHtml}
          ${covHtml}
          ${memHtml}
          ${scopeHtml}
          ${bpwConsHtml}
        </div>

        ${arm.repro_cmd ? `<div class="sub-h">OpenAI-API Public Teacher-Pack Scoring Command</div>
        <div class="code-box">${esc(arm.repro_cmd)}<button class="copy-btn" type="button" data-copy="${esc(arm.repro_cmd)}">Copy</button></div>` : ""}
        ${arm.seal_receipt_cmd ? `<div class="sub-h">Seal Precomputed Receipt Command (Does Not Run Inference)</div>
        <p style="margin:0 0 8px;color:var(--muted);font-size:12px;">Packages an existing local <code>scores/summary.json</code> into a signed community submission JSON without running model inference.</p>
        <div class="code-box">${esc(arm.seal_receipt_cmd)}<button class="copy-btn" type="button" data-copy="${esc(arm.seal_receipt_cmd)}">Copy</button></div>` : ""}`;
      wireCopyButtons(body);
    }
    function wireCopyButtons(root) {
      root.querySelectorAll("[data-copy]").forEach(btn => {
        btn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(btn.dataset.copy);
            const old = btn.textContent;
            btn.textContent = "Copied";
            setTimeout(() => { btn.textContent = old; }, 1200);
          } catch (_) {}
        });
      });
    }

    /* ---------- Educational glossary hover tooltips ---------- */
    let gTipTarget = null;
    let gTipShowTimer = null;
    let gTipHideTimer = null;
    function hideGTip() {
      clearTimeout(gTipShowTimer);
      clearTimeout(gTipHideTimer);
      const tip = document.getElementById("g-tip");
      const wasOpen = Boolean(gTipTarget || (tip && !tip.hidden));
      gTipTarget = null;
      if (tip) {
        tip.classList.remove("show");
        tip.hidden = true;
      }
      return wasOpen;
    }
    function positionGTip(el, tip) {
      const r = el.getBoundingClientRect();
      const pad = 10;
      const gap = 8;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const tw = tip.offsetWidth;
      const th = tip.offsetHeight;
      let left = r.left + (r.width - tw) / 2;
      left = Math.max(pad, Math.min(vw - tw - pad, left));
      let top = r.top - th - gap;
      if (top < pad) {
        top = r.bottom + gap;
        if (top + th > vh - pad) top = Math.max(pad, vh - th - pad);
      }
      tip.style.left = `${Math.round(left)}px`;
      tip.style.top = `${Math.round(top)}px`;
    }
    function showGTip(el) {
      const key = el && el.getAttribute ? el.getAttribute("data-tip") : null;
      const info = key ? GLOSSARY[key] : null;
      const tip = document.getElementById("g-tip");
      if (!info || !tip) return;
      const extra = el.getAttribute("data-tip-extra");
      const extraHtml = extra ? `<div class="g-tip-h"><strong>This entry:</strong> ${esc(extra)}</div>` : "";
      const howHtml = info.h ? `<div class="g-tip-h"><strong>How to read:</strong> ${esc(info.h)}</div>` : "";
      tip.innerHTML = `<div class="g-tip-t">${esc(info.t)}</div><div class="g-tip-b">${esc(info.b)}</div>${howHtml}${extraHtml}`;
      tip.hidden = false;
      positionGTip(el, tip);
      requestAnimationFrame(() => {
        if (gTipTarget === el) tip.classList.add("show");
      });
    }
    function initGlossaryTips() {
      const scheduleShow = (el, immediate) => {
        if (!el || !GLOSSARY[el.getAttribute("data-tip")]) return;
        clearTimeout(gTipHideTimer);
        clearTimeout(gTipShowTimer);
        gTipTarget = el;
        if (immediate) { showGTip(el); return; }
        gTipShowTimer = setTimeout(() => {
          if (gTipTarget === el && document.contains(el)) showGTip(el);
        }, 90);
      };
      const scheduleHide = (el) => {
        clearTimeout(gTipShowTimer);
        gTipHideTimer = setTimeout(() => {
          if (!el || gTipTarget === el) hideGTip();
        }, 55);
      };
      document.addEventListener("mouseover", (e) => {
        const el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
        if (el) {
          if (el !== gTipTarget) scheduleShow(el, false);
        } else if (gTipTarget) {
          scheduleHide(gTipTarget);
        }
      });
      document.addEventListener("mouseout", (e) => {
        if (!gTipTarget) return;
        const rel = e.relatedTarget && e.relatedTarget.closest ? e.relatedTarget.closest("[data-tip]") : null;
        if (rel === gTipTarget) return;
        if (!rel) scheduleHide(gTipTarget);
      });
      document.addEventListener("focusin", (e) => {
        const el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
        if (el) scheduleShow(el, true);
      });
      document.addEventListener("focusout", () => {
        hideGTip();
      });
      document.addEventListener("scroll", () => {
        if (gTipTarget) hideGTip();
      }, true);
      window.addEventListener("resize", () => {
        if (gTipTarget) hideGTip();
      });
    }

    /* ---------- Render + wiring ---------- */
    function renderAll() {
      renderHeroKpis();
      renderPrimaryChooser();
      renderModelPicker();
      renderHwPresets();
      renderFilterDropdowns();
      renderScopeBar();
      renderTable();
      renderPareto();
      renderReceipts();
      renderFeatureStats();
    }
    const RECENT_STEP = 25;
    function fmtAdded(iso) {
      const d = new Date(iso);
      if (!iso || isNaN(d)) return "-";
      const mins = Math.max(0, Math.floor((Date.now() - d) / 60000));
      if (mins < 60) return `${mins}m ago`;
      if (mins < 1440) return `${Math.floor(mins / 60)}h ago`;
      return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
    }
    function recentName(a) {
      // The row shows model and format separately, so drop them from the front of the label.
      let name = a.display_label || a.arm;
      for (const word of [a.family_short, a.format_label]) {
        if (word && name.toLowerCase().startsWith(`${word} `.toLowerCase())) name = name.slice(word.length + 1);
      }
      return name;
    }
    function renderRecentFeed() {
      const list = document.getElementById("recent-list");
      const count = document.getElementById("recent-count");
      const arms = [...(RAW.arms || [])].sort((a, b) =>
        String(b.added_at_utc || "").localeCompare(String(a.added_at_utc || "")) || a.slug.localeCompare(b.slug));
      let shown = 0;
      const more = document.createElement("div");
      more.style.height = "1px";
      list.replaceChildren(more);
      const addRows = () => {
        more.insertAdjacentHTML("beforebegin", arms.slice(shown, shown + RECENT_STEP).map(a => {
          const label = a.display_label || a.arm;
          const fid = (a.full || a.fast || {}).fidelity_pct;
          const added = a.added_at_utc ? `Added ${new Date(a.added_at_utc).toLocaleString()}` : "";
          return `<button class="recent-row" type="button" data-slug="${esc(a.slug)}" title="${esc(`${label} (${a.family_short}) ${added}`)}">
            <span class="recent-when">${esc(fmtAdded(a.added_at_utc))}</span>
            <span class="recent-name">${esc(recentName(a))} <span>${esc(a.family_short)}</span></span>
            <span class="${fmtBadgeClass(a.format_label)}">${esc(a.format_label)}</span>
            <span class="recent-fid">${fmtFid(fid)}</span>
          </button>`;
        }).join(""));
        shown = Math.min(shown + RECENT_STEP, arms.length);
        count.textContent = `${shown} of ${arms.length}`;
        if (shown >= arms.length) { watcher.disconnect(); more.remove(); }
      };
      const watcher = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) addRows(); }, { root: list });
      addRows();
      if (shown < arms.length) watcher.observe(more);
      list.addEventListener("click", (e) => {
        const row = e.target.closest("[data-slug]");
        if (row) openDrawer(row.dataset.slug, "domains");
      });
    }
    function scrollToEl(id) {
      const el = document.getElementById(id);
      if (el) el.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
    }
    function setRankMode(mode) {
      state.rankMode = mode === "kl" ? "kl" : "qmscore";
      if (state.sortKey === "qm" || state.sortKey === "kl") {
        state.sortKey = "kl";
        state.sortDir = "asc";
      }
      setSegActive("#rank-mode-group [data-rankmode]", "rankmode", state.rankMode);
      syncBrowseUrl();
      renderTable();
      renderPareto();
    }
    function setLayoutMode(mode) {
      state.layoutMode = mode === "flat" ? "flat" : "grouped";
      setSegActive("#layout-group [data-layout]", "layout", state.layoutMode);
      syncBrowseUrl();
      renderTable();
    }
    function wireStaticControls() {
      const refresh = () => { renderTable(); renderPareto(); };
      const mHalfEl = document.getElementById("chooser-model");
      const hHalfEl = document.getElementById("chooser-hardware");
      if (mHalfEl) mHalfEl.addEventListener("click", (e) => { if (e.target.closest("#model-combo")) return; if (isHardwareMode()) setBrowseMode("model"); });
      if (hHalfEl) hHalfEl.addEventListener("click", () => { if (!isHardwareMode()) setBrowseMode("hardware"); });
      const mfBtn = document.getElementById("mobile-filters-btn");
      const cShell = document.getElementById("controls-shell");
      if (mfBtn && cShell) {
        mfBtn.addEventListener("click", () => {
          const open = cShell.classList.toggle("filters-open");
          mfBtn.setAttribute("aria-expanded", String(open));
        });
      }
      const mfReset = document.getElementById("mobile-filters-reset");
      if (mfReset) {
        mfReset.addEventListener("click", () => {
          state.format = "ALL";
          state.makers = null;
          state.tier = "ALL";
          state.hwPreset = "any";
          state.qualityMode = "macro";
          state.rankMode = "qmscore";
          state.layoutMode = "grouped";
          state.customVram = null;
          state.customRam = null;
          if (!isHardwareMode()) {
            state.sizeMode = "vram";
            state.xMetric = "vram";
            state.unified = false;
          } else {
            const p = presetById(state.hwBrowsePreset);
            const uni = p && p.kind === "unified";
            state.unified = uni;
            state.sizeMode = uni ? "total" : "vram";
            state.xMetric = state.sizeMode;
            state.hwModelsSelected.clear();
          }
          const fSel = document.getElementById("format-select");
          const vIn = document.getElementById("rig-vram-input");
          const rIn = document.getElementById("rig-ram-input");
          if (fSel) fSel.value = "ALL";
          if (vIn) vIn.value = "";
          if (rIn) rIn.value = "";
          setSegActive("#tier-group [data-tier]", "tier", "ALL");
          setSegActive("#size-group [data-size]", "size", state.sizeMode);
          setSegActive("[data-xmetric]", "xmetric", state.xMetric);
          setSegActive("#quality-group [data-qmode]", "qmode", "macro");
          paretoZoom = null;
          syncBrowseUrl();
          syncRigUi();
          renderAll();
          if (state.activeSlug) renderDrawer();
        });
      }
      document.getElementById("search-input").addEventListener("input", (e) => { state.search = e.target.value; refresh(); });
      document.getElementById("format-select").addEventListener("change", (e) => { state.format = e.target.value; refresh(); });
      document.querySelectorAll("#tier-group [data-tier]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.tier = btn.dataset.tier;
          setSegActive("#tier-group [data-tier]", "tier", state.tier);
          refresh();
        });
      });
      document.querySelectorAll("#scope-group [data-scope]").forEach(btn => {
        btn.addEventListener("click", () => setScopeMode(btn.dataset.scope));
      });
      document.querySelectorAll("#rank-mode-group [data-rankmode]").forEach(btn => {
        btn.addEventListener("click", () => setRankMode(btn.dataset.rankmode));
      });
      document.querySelectorAll("#layout-group [data-layout]").forEach(btn => {
        btn.addEventListener("click", () => setLayoutMode(btn.dataset.layout));
      });
      document.querySelectorAll("#view-group [data-view]").forEach(btn => {
        btn.addEventListener("click", () => setView(btn.dataset.view));
      });
      document.querySelectorAll("[data-xmetric]").forEach(btn => {
        btn.addEventListener("click", () => {
          const nextX = btn.dataset.xmetric;
          const targetMode = (nextX === "total" || nextX === "total_bpw") ? "total" : "vram";
          if (targetMode !== state.sizeMode) {
            setSizeMode(targetMode, nextX);
            return;
          }
          state.xMetric = nextX;
          setSegActive("[data-xmetric]", "xmetric", state.xMetric);
          paretoZoom = null;
          renderPareto();
        });
      });
      document.querySelectorAll("#quality-group [data-qmode]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.qualityMode = btn.dataset.qmode;
          setSegActive("#quality-group [data-qmode]", "qmode", state.qualityMode);
          paretoZoom = null;
          renderHeroKpis();
          renderFeatureStats();
          renderModelPicker();
          renderTable();
          renderPareto();
          if (state.activeSlug) renderDrawer();
        });
      });
      document.getElementById("approx-check").addEventListener("change", (e) => {
        state.approx = e.target.checked;
        paretoZoom = null;
        syncBrowseUrl();
        refreshShareLinks();
        renderPareto();
      });
      document.querySelectorAll("[data-ymetric]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.yMetric = btn.dataset.ymetric;
          setSegActive("[data-ymetric]", "ymetric", state.yMetric);
          paretoZoom = null;
          renderPareto();
        });
      });
      const toggleSort = (k) => {
        const rigNow = rigSpec();
        const qmRigActive = state.rankMode === "qmscore" && Boolean(rigNow && rigNow.budgetGib !== null);
        const effKey = (state.sortKey === "kl" && qmRigActive) ? "qm" : state.sortKey;
        if (k === "kl" && qmRigActive && state.sortKey === "kl") {
          setRankMode("kl");
          return;
        }
        if (effKey === k) {
          state.sortKey = k;
          state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        } else {
          state.sortKey = k;
          state.sortDir = "asc";
        }
        renderTable();
      };
      document.querySelectorAll("thead th.sortable").forEach(th => {
        const btn = th.querySelector(".th-btn");
        if (btn) btn.addEventListener("click", () => toggleSort(th.dataset.sort));
      });
      document.getElementById("mobile-sort").addEventListener("change", (e) => {
        state.sortKey = e.target.value;
        state.sortDir = "asc";
        renderTable();
      });
      document.getElementById("mobile-sort-dir").addEventListener("click", () => {
        state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        renderTable();
      });

      const tabs = [...document.querySelectorAll(".dtab")];
      tabs.forEach((btn, i) => {
        btn.addEventListener("click", () => setDrawerTab(btn.dataset.dtab, false));
        btn.addEventListener("keydown", (e) => {
          let j = null;
          if (e.key === "ArrowRight") j = (i + 1) % tabs.length;
          else if (e.key === "ArrowLeft") j = (i - 1 + tabs.length) % tabs.length;
          else if (e.key === "Home") j = 0;
          else if (e.key === "End") j = tabs.length - 1;
          if (j === null) return;
          e.preventDefault();
          setDrawerTab(tabs[j].dataset.dtab, true);
        });
      });
      document.getElementById("drawer-close").addEventListener("click", closeOverlays);
      document.getElementById("backdrop").addEventListener("click", closeOverlays);
      document.getElementById("submit-modal-btn").addEventListener("click", openSubmitModal);
      document.getElementById("submit-modal-close").addEventListener("click", closeOverlays);
      document.getElementById("feedback-btn").addEventListener("click", openFeedbackModal);
      document.getElementById("footer-feedback-btn").addEventListener("click", openFeedbackModal);
      document.getElementById("fb-close").addEventListener("click", closeOverlays);
      document.getElementById("fb-topics").addEventListener("click", (e) => {
        const b = e.target.closest(".fb-topic");
        if (!b) return;
        fbTopic = b.dataset.topic;
        document.querySelectorAll("#fb-topics .fb-topic").forEach(x => {
          const on = x === b;
          x.classList.toggle("active", on);
          x.setAttribute("aria-pressed", String(on));
        });
        syncFeedbackUi();
      });
      document.getElementById("fb-summary").addEventListener("input", syncFeedbackUi);
      document.getElementById("fb-notes").addEventListener("input", syncFeedbackUi);
      document.getElementById("fb-website").addEventListener("input", syncFeedbackUi);
      document.getElementById("fb-submit").addEventListener("click", (e) => {
        if (fbIsBot()) {
          e.preventDefault();
          const msg = document.getElementById("fb-msg");
          if (msg) { msg.textContent = "Thanks! Feedback received."; msg.classList.add("show"); }
          return;
        }
        if (Date.now() - fbOpenedAt < 1000) {
          e.preventDefault();
          const msg = document.getElementById("fb-msg");
          if (msg) { msg.textContent = "Please take a second to review your note, then click Open GitHub Issue again."; msg.classList.add("show"); }
        }
      });
      document.getElementById("fb-copy").addEventListener("click", async () => {
        const p = fbBuildPayload();
        const txt = `${p.title}\n\n${p.body}`;
        const b = document.getElementById("fb-copy");
        const orig = b.textContent;
        try { await navigator.clipboard.writeText(txt); } catch (_) {}
        b.textContent = "Copied";
        setTimeout(() => { b.textContent = orig; }, 1400);
      });

      document.addEventListener("click", (e) => {
        const sg = e.target.closest("[data-sort-goto]");
        if (sg) {
          e.preventDefault();
          state.sortKey = sg.dataset.sortGoto;
          state.sortDir = "asc";
          if (state.view === "pareto") setView("split");
          renderTable();
          scrollToEl("leaderboard");
          return;
        }
        const g = e.target.closest("[data-goto]");
        if (g) {
          e.preventDefault();
          if (g.dataset.goto === "frontier") {
            if (state.view === "table") setView("split");
            scrollToEl("pareto-panel");
          } else if (g.dataset.goto === "receipts") {
            scrollToEl(document.getElementById("receipts").hidden ? "m-compare" : "receipts");
          }
        }
      });

      initParetoTip();
      initParetoZoomPan();
      const pinClearBtn = document.getElementById("pareto-pin-clear");
      if (pinClearBtn) pinClearBtn.addEventListener("click", clearModelPins);
      initGlossaryTips();
      wireRigInputs();

      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          if (hideGTip()) return;
          if (pTipSlug) { hidePTip(); return; }
          if (comboOpen()) { closeCombo(true); return; }
          if (makersOpen()) { toggleMakers(false, true); return; }
          if (overlayOpen()) closeOverlays();
          return;
        }
        if (e.key === "Tab") {
          const modal = document.getElementById("submit-modal");
          const drawer = document.getElementById("detail-drawer");
          const activeOverlay = modal && modal.classList.contains("open")
            ? modal
            : (drawer && drawer.classList.contains("open") ? drawer : null);
          if (!activeOverlay) return;
          const focusables = [...activeOverlay.querySelectorAll(
            'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )].filter(el => el.offsetParent !== null);
          if (!focusables.length) return;
          const first = focusables[0], last = focusables[focusables.length - 1];
          if (e.shiftKey) {
            if (document.activeElement === first || !activeOverlay.contains(document.activeElement)) {
              e.preventDefault();
              last.focus();
            }
          } else {
            if (document.activeElement === last || !activeOverlay.contains(document.activeElement)) {
              e.preventDefault();
              first.focus();
            }
          }
        }
      });
      wireCopyButtons(document);

      if (typeof ResizeObserver === "function") {
        let raf = 0;
        const ro = new ResizeObserver(() => {
          if (!RAW || state.view === "table") return;
          const wrap = document.getElementById("pareto-wrap");
          const W = Math.round(Math.max(280, Math.min(960, wrap.clientWidth || 960)));
          if (W === lastParetoW) return;
          cancelAnimationFrame(raf);
          raf = requestAnimationFrame(() => renderPareto());
        });
        ro.observe(document.getElementById("pareto-wrap"));
      }
    }
    function hashParam(name) {
      const raw = (window.location.hash || "").replace(/^#/, "");
      if (!raw) return null;
      const parts = raw.split("&");
      for (let i = 0; i < parts.length; i++) {
        const eq = parts[i].indexOf("=");
        if (eq > 0 && parts[i].slice(0, eq) === name) {
          return decodeURIComponent(parts[i].slice(eq + 1));
        }
      }
      return null;
    }
    function urlParam(name) {
      const hv = hashParam(name);
      if (hv !== null) return hv;
      try {
        const sp = new URLSearchParams(window.location.search || "");
        return sp.has(name) ? sp.get(name) : null;
      } catch (_) {
        return null;
      }
    }
    async function boot() {
      wireStaticControls();
      wireCombo();
      wireMakers();
      window.addEventListener("hashchange", () => {
        /* A link pasted into this tab only changes the hash, so load it. A jump link (#methodology) must not drop the view from the URL. */
        if (["model", "quant", "hardware", "hw", "makers"].some(k => hashParam(k) !== null)) window.location.reload();
        else if (state.activeSlug) syncDrawerHash();
        else syncBrowseUrl();
      });
      try {
        const res = await fetch("./data/leaderboard.json", { cache: "no-store" });
        RAW = await res.json();
        const models = RAW.models || [];
        const firstActive = models.find(m => m.arms_count > 0) || models[0];
        state.model = firstActive ? firstActive.key : null;
        const hm = hashParam("model") || new URLSearchParams(window.location.search).get("model");
        if (hm && models.some(m => m.key === hm)) state.model = hm;
        const hq = hashParam("quant");
        const hTab = hashParam("tab");
        const hVs = hashParam("vs");
        const validTabs = ["domains", "recipes", "reliability", "compare", "card", "appendix"];
        const openTab = validTabs.includes(hTab) ? hTab : (hVs ? "compare" : "domains");
        const found = hq ? (RAW.arms || []).find(a => a.slug === hq) : null;
        if (found) state.model = found.family_key;
        const hwRaw = urlParam("hardware") || urlParam("hw");
        const modeRaw = urlParam("mode");
        const ramRaw = urlParam("ram");
        const scopeRaw = urlParam("scope");
        const rankRaw = urlParam("rank");
        const layoutRaw = urlParam("layout");
        if (rankRaw === "kl") state.rankMode = "kl";
        else if (rankRaw === "qmscore") state.rankMode = "qmscore";
        if (layoutRaw === "flat") state.layoutMode = "flat";
        if (!found && (hwRaw || modeRaw === "hardware")) {
          state.browseMode = "hardware";
          const parsed = parseHardwareParam(hwRaw);
          if (parsed && parsed.presetId) {
            state.hwBrowsePreset = parsed.presetId;
            state.customVram = null;
            const p = presetById(parsed.presetId);
            state.unified = Boolean(p && p.kind === "unified");
          } else if (parsed && parsed.customGb !== null) {
            state.customVram = parsed.customGb;
            state.unified = Boolean(parsed.unified);
            const vIn = document.getElementById("rig-vram-input");
            if (vIn) vIn.value = String(parsed.customGb);
          } else {
            state.hwBrowsePreset = "1x32";
            state.unified = false;
          }
          if (ramRaw !== null && Number.isFinite(Number(ramRaw)) && Number(ramRaw) >= 0) {
            state.customRam = Number(ramRaw);
            const rIn = document.getElementById("rig-ram-input");
            if (rIn) rIn.value = String(state.customRam);
          }
          const rigBoot = rigSpec();
          if (rigBoot) {
            state.sizeMode = rigBoot.unified ? "total" : "vram";
            state.xMetric = state.sizeMode;
            setSegActive("#size-group [data-size]", "size", state.sizeMode);
            setSegActive("[data-xmetric]", "xmetric", state.xMetric);
          }
        }
        state.approx = urlParam("approx") === "1";
        if (scopeRaw === "all") state.scopeMode = "all";
        else if (scopeRaw === "sweet") state.scopeMode = "sweet";
        const scBoot = modelScopeCounts();
        if (scBoot.all > 0 && scBoot.sweet === 0) state.scopeMode = "all";
        if (found && !inSweetSpot(found, modelMetaByKey(found.family_key))) state.scopeMode = "all";
        const known = new Map(poolMakers().map(m => [m.toLowerCase(), m]));
        const linked = (urlParam("makers") || "").split(",").map(m => known.get(m.trim().toLowerCase())).filter(Boolean);
        if (linked.length) state.makers = new Set(linked);
        renderAll();
        renderRecentFeed();
        if (found) openDrawer(found.slug, openTab, hVs || null);
      } catch (err) {
        document.getElementById("table-body").innerHTML =
          `<tr><td colspan="11"><div class="empty-state"><h3>Failed to load leaderboard data</h3><div>${esc(err)}</div></div></td></tr>`;
      }
    }
    boot();
  </script>
</body>
</html>
"""


def build_index_html(public: bool = False) -> str:
    """Return the Kindling AI QuantMark v1.0 Leaderboard HTML matching BusinessMark's design system."""
    private_banner = (
        ""
        if public
        else """  <div class="priv-banner" role="alert">
    <div class="wrap priv-row">
      <span class="priv-pill">LOCAL PREVIEW</span>
      <span>DO NOT PUBLISH - Preview build containing unverified / internal arms.</span>
    </div>
  </div>
"""
    )
    page_title = (
        "QuantMark Leaderboard · Kindling AI"
        if public
        else "QuantMark Leaderboard (Preview) · Kindling AI"
    )
    footer_credit = (
        "Kindling AI · QuantMark Open Quantization Benchmark (Apache-2.0 License)"
        if public
        else "Kindling AI · QuantMark v1.0 Preview Build (DO NOT PUBLISH)"
    )

    return (
        _INDEX_HTML_TEMPLATE
        .replace("__PRIVATE_BANNER__", private_banner)
        .replace("__PAGE_TITLE__", page_title)
        .replace("__FOOTER_CREDIT__", footer_credit)
    )


_ABOUT_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__ABOUT_TITLE__</title>
  <meta name="description" content="Why we built QuantMark: an open and reproducible, apples-to-apples quantization benchmark with a turnkey held-out Benchmax alarm bell for the open-source community.">
  <meta name="theme-color" content="#0A0908">
  <link rel="icon" type="image/svg+xml" href="./assets/favicon.svg">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet">
<!-- Analytics Tracking Code -->
<script>
(function(w,d,s,u,t){w['AnalyticsObject']=t;w[t]=w[t]||function(){
(w[t].q=w[t].q||[]).push(arguments)};w[t].l=1*new Date();
var f=d.getElementsByTagName(s)[0],j=d.createElement(s);
j.async=1;j.src=u;f.parentNode.insertBefore(j,f);
})(window,document,'script','https://analytics.adaptdigitalsolutions.com/tracker.js','ac');
ac('init', 'AC-AFC80809');
ac('trackPageview');
</script>
  <style>
    :root {
      --canvas: #0A0908;
      --surface-0: #100E0C;
      --surface-1: #161310;
      --surface-2: #1E1A15;
      --surface-3: #27221B;
      --line: #29231C;
      --line-strong: #3C342B;
      --line-ignited: rgba(255, 107, 26, 0.55);
      --white-hot: #FFF8F0;
      --paper: #EAE2D7;
      --muted: #A39A8C;
      --dim: #736B60;
      --ember: #FF6B1A;
      --amber: #FFC24A;
      --gold: #EAB531;
      --good: #6EE7A0;
      --good-bg: rgba(110, 231, 160, 0.10);
      --warn: #FFC24A;
      --warn-bg: rgba(255, 194, 74, 0.11);
      --bad: #F87171;
      --bad-bg: rgba(248, 113, 113, 0.12);
      --ink: #120F0B;
      --font-display: 'Space Grotesk', system-ui, -apple-system, sans-serif;
      --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
      --radius: 14px;
      --radius-sm: 10px;
      --max-w: 1120px;
    }
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      color: var(--paper);
      font-family: var(--font-display);
      font-size: 15.5px;
      line-height: 1.6;
      background:
        radial-gradient(960px 440px at 82% -60px, rgba(255, 107, 26, 0.12), transparent 62%),
        radial-gradient(640px 360px at 10% 10%, rgba(255, 194, 74, 0.05), transparent 60%),
        var(--canvas);
      min-height: 100vh;
    }
    a { color: var(--amber); text-decoration: none; }
    a:hover { text-decoration: underline; }
    code {
      font-family: var(--font-mono);
      font-size: 0.88em;
      background: var(--surface-3);
      border: 1px solid var(--line);
      padding: 1px 6px;
      border-radius: 6px;
      color: var(--white-hot);
    }
    .wrap { max-width: var(--max-w); margin: 0 auto; padding: 0 22px; }
    .priv-banner {
      background: linear-gradient(90deg, #7C1D13, #B91C1C);
      color: #FFF8F0;
      border-bottom: 1px solid rgba(255, 194, 74, 0.45);
      font-size: 13px;
    }
    .priv-row { display: flex; align-items: center; gap: 10px; padding: 8px 0; flex-wrap: wrap; }
    .priv-pill {
      font-family: var(--font-mono); font-size: 11px; font-weight: 700;
      padding: 2px 8px; border-radius: 999px; background: rgba(10, 9, 8, 0.4);
      border: 1px solid rgba(255, 194, 74, 0.55); letter-spacing: 0.06em;
    }

    /* Header (matches QuantMark leaderboard) */
    .site-header {
      position: sticky; top: 0; z-index: 40;
      background: rgba(10, 9, 8, 0.88);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--line);
    }
    .header-row {
      display: flex; align-items: center; justify-content: space-between;
      gap: 16px; min-height: 60px; flex-wrap: wrap; padding: 8px 0;
    }
    .brand { display: inline-flex; align-items: center; gap: 12px; color: var(--white-hot); text-decoration: none; }
    .brand:hover { text-decoration: none; }
    .brand img { height: 28px; width: auto; display: block; }
    .brand-sep { width: 1px; height: 20px; background: var(--line-strong); }
    .brand-sub { font-size: 15px; font-weight: 600; color: var(--paper); letter-spacing: -0.01em; }
    .brand-beta {
      display: inline-flex; align-items: center;
      font-family: var(--font-mono); font-size: 10px; font-weight: 700;
      letter-spacing: 0.09em; text-transform: uppercase; line-height: 1;
      color: var(--amber); background: rgba(255, 107, 26, 0.16);
      border: 1px solid rgba(255, 155, 66, 0.45);
      padding: 3px 6px; border-radius: 999px;
      flex-shrink: 0; white-space: nowrap;
    }
    .nav { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; font-size: 13.5px; }
    .nav a { color: var(--muted); font-weight: 500; text-decoration: none; }
    .nav a:hover, .nav a.active { color: var(--white-hot); text-decoration: none; }
    .nav a.active { color: var(--amber); font-weight: 600; }
    .nav .nav-ext { font-size: 12.5px; color: var(--dim); }
    .nav .nav-ext:hover { color: var(--paper); }
    .nav .nav-cta {
      border: 1px solid var(--line-ignited); background: rgba(255, 107, 26, 0.14); color: var(--amber);
      padding: 6px 12px; border-radius: 8px; font-weight: 600;
    }
    .nav .nav-cta:hover { background: var(--ember); color: var(--ink); border-color: var(--ember); }

    /* Hero */
    .about-hero { padding: 42px 0 28px; border-bottom: 1px solid var(--line); }
    .kicker {
      display: inline-flex; align-items: center; gap: 8px;
      font-family: var(--font-mono); font-size: 11.5px; font-weight: 600;
      letter-spacing: 0.08em; text-transform: uppercase;
      color: var(--amber); background: rgba(255, 107, 26, 0.10);
      border: 1px solid rgba(255, 107, 26, 0.34);
      padding: 4px 11px; border-radius: 999px;
    }
    .kicker-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ember); }
    .about-hero h1 {
      margin: 14px 0 12px;
      font-size: clamp(30px, 4.4vw, 46px);
      line-height: 1.08;
      letter-spacing: -0.03em;
      color: var(--white-hot);
      max-width: 18ch;
    }
    .about-hero h1 .ember { color: var(--ember); }
    .about-lede {
      margin: 0;
      font-size: 17px;
      color: var(--muted);
      max-width: 66ch;
      line-height: 1.62;
    }

    /* Story section */
    .story-section { padding: 34px 0 28px; }
    .story-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.85fr);
      gap: 24px;
      align-items: start;
    }
    .story-card {
      background: var(--surface-1);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 26px 28px;
    }
    .sec-kicker {
      font-family: var(--font-mono); font-size: 11px; font-weight: 700;
      letter-spacing: 0.09em; text-transform: uppercase; color: var(--amber);
      margin-bottom: 8px;
    }
    .story-card h2 {
      margin: 0 0 14px; font-size: 24px; line-height: 1.2; letter-spacing: -0.02em; color: var(--white-hot);
    }
    .story-card p { margin: 0 0 15px; color: var(--paper); font-size: 15.5px; line-height: 1.72; }
    .story-card p:last-child { margin-bottom: 0; }
    .story-sig {
      margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--line);
      font-size: 13.5px; color: var(--muted);
      display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    }
    .story-sig strong { color: var(--white-hot); }

    /* Side highlight: Problems solved */
    .principles-card {
      background: linear-gradient(180deg, rgba(255, 107, 26, 0.08), var(--surface-1) 46%);
      border: 1px solid var(--line-strong);
      border-radius: var(--radius);
      padding: 22px 22px;
    }
    .principles-card h3 { margin: 0 0 12px; font-size: 16px; color: var(--white-hot); }
    .p-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 12px; }
    .p-list li {
      padding: 10px 12px; border-radius: var(--radius-sm);
      background: rgba(16, 14, 12, 0.72); border: 1px solid var(--line);
      font-size: 13.5px; color: var(--muted); line-height: 1.5;
    }
    .p-list strong { display: block; color: var(--white-hot); font-size: 13.5px; margin-bottom: 2px; }

    /* Featured Benchmax Alarm Callout */
    .alarm-card {
      margin: 8px 0 30px;
      padding: 24px 26px;
      border-radius: var(--radius);
      background:
        radial-gradient(620px 240px at 96% 0%, rgba(255, 107, 26, 0.16), transparent 65%),
        var(--surface-1);
      border: 1px solid var(--line-ignited);
      box-shadow: 0 18px 46px rgba(0, 0, 0, 0.36);
    }
    .alarm-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 10px; }
    .alarm-badge {
      display: inline-flex; align-items: center; gap: 7px;
      font-family: var(--font-mono); font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
      text-transform: uppercase; color: var(--good); background: var(--good-bg);
      border: 1px solid rgba(110, 231, 160, 0.35); padding: 4px 10px; border-radius: 999px;
    }
    .alarm-card h2 { margin: 6px 0 10px; font-size: 22px; color: var(--white-hot); letter-spacing: -0.02em; }
    .alarm-card p { margin: 0 0 12px; color: var(--paper); font-size: 15px; max-width: 82ch; line-height: 1.66; }
    .alarm-steps {
      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 16px;
    }
    .alarm-step {
      background: rgba(16, 14, 12, 0.78); border: 1px solid var(--line); border-radius: var(--radius-sm);
      padding: 13px 14px; font-size: 13.5px; color: var(--muted);
    }
    .alarm-step-k { font-family: var(--font-mono); font-size: 11px; font-weight: 700; color: var(--amber); margin-bottom: 4px; }
    .alarm-step strong { color: var(--white-hot); }

    /* Feature Grid */
    .feat-sec { padding: 8px 0 38px; }
    .feat-sec-head { margin-bottom: 18px; }
    .feat-sec-head h2 { margin: 4px 0 6px; font-size: 24px; color: var(--white-hot); letter-spacing: -0.02em; }
    .feat-sec-head p { margin: 0; color: var(--muted); font-size: 14.5px; max-width: 72ch; }
    .feat-grid {
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px;
    }
    .feat-card {
      background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 18px 20px; display: flex; flex-direction: column; gap: 6px;
    }
    .feat-k { font-family: var(--font-mono); font-size: 11px; font-weight: 700; letter-spacing: 0.07em; color: var(--amber); text-transform: uppercase; }
    .feat-card h3 { margin: 0; font-size: 16.5px; color: var(--white-hot); }
    .feat-card p { margin: 0; font-size: 14px; color: var(--muted); line-height: 1.58; }

    /* CTA Bar */
    .cta-box {
      margin: 0 0 42px; padding: 22px 24px;
      background: var(--surface-2); border: 1px solid var(--line-strong); border-radius: var(--radius);
      display: flex; align-items: center; justify-content: space-between; gap: 18px; flex-wrap: wrap;
    }
    .cta-box h2 { margin: 0 0 4px; font-size: 19px; color: var(--white-hot); }
    .cta-box p { margin: 0; font-size: 14px; color: var(--muted); max-width: 58ch; }
    .cta-actions { display: flex; gap: 10px; flex-wrap: wrap; }
    .btn {
      display: inline-flex; align-items: center; gap: 6px; padding: 9px 15px; border-radius: 9px;
      border: 1px solid var(--line-strong); background: var(--surface-3); color: var(--paper);
      font-family: var(--font-display); font-size: 13.5px; font-weight: 600; text-decoration: none;
    }
    .btn:hover { border-color: var(--amber); color: var(--white-hot); text-decoration: none; }
    .btn-primary { background: var(--ember); border-color: var(--ember); color: var(--ink); }
    .btn-primary:hover { background: var(--amber); border-color: var(--amber); color: var(--ink); }

    /* Footer */
    .site-footer { border-top: 1px solid var(--line); padding: 20px 0 32px; color: var(--muted); font-size: 13px; }
    .footer-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
    .footer-links { display: flex; flex-wrap: wrap; gap: 16px; }
    .footer-links a { color: var(--muted); text-decoration: none; }
    .footer-links a:hover { color: var(--amber); }

    @media (max-width: 860px) {
      .story-grid, .feat-grid, .alarm-steps { grid-template-columns: 1fr; }
    }
    @media (max-width: 600px) {
      .wrap { padding: 0 14px; }
      .story-card, .alarm-card { padding: 20px 18px; }
      .about-hero { padding: 28px 0 22px; }
    }
  </style>
</head>
<body>
__PRIVATE_BANNER__
  <header class="site-header">
    <div class="wrap header-row">
      <a class="brand" href="./index.html">
        <img src="./assets/kindling-lockup-on-dark.svg" alt="Kindling AI" height="28">
        <span class="brand-sep"></span>
        <span class="brand-sub">QuantMark</span>
        <span class="brand-beta" title="QuantMark is in beta; metrics and UI are actively evolving">BETA</span>
      </a>
      <nav class="nav" aria-label="Primary">
        <a href="./index.html#leaderboard">Leaderboard</a>
        <a href="./index.html#pareto-panel">Frontier</a>
        <a href="./index.html#methodology">Methodology</a>
        <a href="./about.html" class="active" aria-current="page">About</a>
        <a class="nav-ext" href="https://kindlingai.github.io/businessmark/" target="_blank" rel="noopener">BusinessMark</a>
        <a class="nav-ext" href="https://github.com/kindlingai/realmark" target="_blank" rel="noopener">RealMark</a>
        <a class="nav-cta" href="https://github.com/kindlingai/quantmark" target="_blank" rel="noopener">GitHub<span class="nav-cta-extra"> Repo</span></a>
      </nav>
    </div>
  </header>

  <main class="wrap">
    <section class="about-hero">
      <div class="kicker"><span class="kicker-dot"></span> About QuantMark · Open Quantization Benchmark</div>
      <h1>Why we built <span class="ember">QuantMark.</span></h1>
      <p class="about-lede">
        QuantMark is an open, apples-to-apples benchmark for measuring how closely any quantized model matches its
        unmodified native-precision teacher, built so the open-source community can test, compare, and understand quants
        without guesswork.
      </p>
    </section>

    <section class="story-section" aria-labelledby="story-title">
      <div class="story-grid">
        <article class="story-card">
          <div class="sec-kicker">The Story</div>
          <h2 id="story-title">Started as a way to check our own quants. Turned into an open platform.</h2>
          <p>
            To understand how our own quants actually compared to everyone else's, we had to measure all of them.
            Once we started doing that seriously, we realized that measuring quants cleanly is a lot harder than it
            looks. There are so many different ways people run evaluations, and so many different corpora used to score
            them, that comparing two published charts rarely tells you what is actually going on.
          </p>
          <p>
            On top of that, it is remarkably easy to accidentally calibrate or train a quant on the same data you later
            use to measure it. When that happens, the quant looks great on paper even if it falls apart on real prompts.
            And across the ecosystem, a lot of published numbers either look unrealistic or disagree so sharply with
            each other that it is hard for anyone to know what is what.
          </p>
          <p>
            So I built an open, reproducible, rigorous measurement suite to do true apples-to-apples comparisons against
            the exact same unmodified teacher. Somewhere along the way, I found it was genuinely fun to study all the
            quants being built across the community, measure them side by side, and see where each method shines or
            breaks.
          </p>
          <p>
            That is why I created QuantMark: to give the open-source community an open platform where anyone can measure
            their quants fairly, inspect what happens across domains and long context, and understand them better.
          </p>
          <div class="story-sig">
            <span><strong>Chuck</strong> · Kindling AI / Adapt AI Systems</span>
            <span>Open-source · Apache-2.0</span>
          </div>
        </article>

        <aside class="principles-card" aria-label="Core measurement principles">
          <div class="sec-kicker">Why existing numbers clash</div>
          <h3>Three traps QuantMark removes</h3>
          <ul class="p-list">
            <li>
              <strong>Different datasets, different stories</strong>
              WikiText-only perplexity hides regressions in coding, tool calling, multilingual text, and 32K context.
            </li>
            <li>
              <strong>Accidental calibration overlap</strong>
              If a quantizer's calibration mix overlaps the eval corpus, scores look artificially strong until real use.
            </li>
            <li>
              <strong>Unpinned or mismatched baselines</strong>
              Every quant of a model on QuantMark is measured against the exact same frozen teacher pack and pinned to its Hugging Face commit SHA.
            </li>
          </ul>
        </aside>
      </div>
    </section>

    <section class="alarm-card" aria-labelledby="benchmax-alarm-title">
      <div class="alarm-head">
        <div>
          <div class="sec-kicker">Anti-Gaming Architecture</div>
          <h2 id="benchmax-alarm-title">Turnkey Held-Out Corpus &amp; Benchmax Alarm Bell</h2>
        </div>
        <span class="alarm-badge">OK / WATCH / ALARM</span>
      </div>
      <p>
        Any public benchmark eventually faces the temptation to optimize for the test set. QuantMark ships with a
        turnkey workflow for building a private, offline held-out corpus that sits alongside the public evaluation pack
        and acts as an automatic alarm bell. If anyone ever tries to benchmax a quant on QuantMark's public prompts
        (intentionally or by accidental data overlap), the held-out split catches the divergence immediately so nobody
        can game the leaderboard.
      </p>
      <div class="alarm-steps">
        <div class="alarm-step">
          <div class="alarm-step-k">01 · TURNKEY PRIVATE VAULT</div>
          <strong>Built offline from the same pipeline.</strong> Generate and lock a held-out corpus with one turnkey
          workflow so private prompts match the exact domain structure of the public pack without ever leaking online.
        </div>
        <div class="alarm-step">
          <div class="alarm-step-k">02 · FAMILY-NORMALIZED DiD</div>
          <strong>Anchor-normalized private vs. public check.</strong> Every verified quant is compared against its
          model family's clean PTQ / non-QAT reference anchor (selected by safety, then neutrality tier
          <code>Q8_0</code>/<code>FP8</code> &gt; neutral standard &gt; vendor, then lowest Macro KL) via
          slice-stratified IVW log-ratio DiD with
          Holm correction so intrinsic doc difficulty cancels out and only genuine overfitting flags
          <code>WATCH</code> or <code>ALARM</code>.
        </div>
        <div class="alarm-step">
          <div class="alarm-step-k">03 · DIFFERENCE-IN-DIFFERENCES</div>
          <strong>Verified even on head-to-heads.</strong> Paired receipts run a Benchmax DiD check to confirm that a
          quant's win over a rival holds equally on unseen private text, not just public prompts.
        </div>
      </div>
    </section>

    <section class="feat-sec" aria-labelledby="features-title">
      <div class="feat-sec-head">
        <div class="sec-kicker">What QuantMark Measures</div>
        <h2 id="features-title">Built for deep inspection, not a single mystery number</h2>
        <p>Every score on the leaderboard opens into a full deepdive teardown with hover definitions for every technical metric.</p>
      </div>
      <div class="feat-grid">
        <article class="feat-card">
          <div class="feat-k">01 · Exact Full-Vocab KL</div>
          <h3>Token-for-token FP64 fidelity</h3>
          <p>
            Computes exact full-vocabulary KL divergence in FP64 against the unmodified native-precision teacher (BF16,
            or native FP8/FP4 where released natively). Converts cleanly to <code>Fidelity % = 100 * exp(-KL)</code> and
            visual tier bands (S / A / B / C / D).
          </p>
        </article>
        <article class="feat-card">
          <div class="feat-k">02 · 10 Domains</div>
          <h3>6 core workloads + 4 held-out canaries</h3>
          <p>
            Unweighted Macro KL across Agentic, Code, Multilingual, Prose, RealMark sessions, and Reasoning, paired with
            4 harder held-out canary domains (Legal, Literary, Scientific, Syslogs) that catch narrow calibration blind
            spots.
          </p>
        </article>
        <article class="feat-card">
          <div class="feat-k">03 · Tail Risk</div>
          <h3>CVaR-5%, Cliffs, Clean Run &amp; FlipRegret</h3>
          <p>
            Mean KL hides rare catastrophic tokens that break JSON, code syntax, or math. QuantMark tracks the worst 5%
            of tokens (CVaR-5%), Cliff@1 and Cliff@2 rates, expected Clean Run length between cliffs, FlipRegret, and
            Hard Flips where the teacher was &gt;50% confident.
          </p>
        </article>
        <article class="feat-card">
          <div class="feat-k">04 · Long Context</div>
          <h3>32K long-context &amp; position decay</h3>
          <p>
            Measures a dedicated 32K long-context slice plus position buckets (<code>0-512</code>, <code>512-2K</code>,
            <code>2K-8K</code>, <code>8K+</code>) and <code>beta_ctx</code> drift so you can see whether fidelity stays
            flat or degrades deep in the context window.
          </p>
        </article>
        <article class="feat-card">
          <div class="feat-k">05 · Layer-2 Procedural</div>
          <h3>Fresh seed-deterministic verification</h3>
          <p>
            Offline procedural generators synthesize brand-new agentic tool calls, code diffs, JSON/SQL queries, math
            and logic problems, and long-context needles from a deterministic seed so nothing can be memorized.
          </p>
        </article>
        <article class="feat-card">
          <div class="feat-k">06 · Hardware &amp; Pareto</div>
          <h3>Real VRAM + RAM footprints &amp; frontier picks</h3>
          <p>
            Separates GPU VRAM from System RAM offload (PLE / Engram tables), reports both Effective BPW and MoE Routed
            BPW, plots the size-vs-quality Pareto frontier, and filters by real machine presets from 8 GB GPUs to
            multi-node unified-memory rigs.
          </p>
        </article>
        <article class="feat-card">
          <div class="feat-k">07 · Paired Receipts</div>
          <h3>Side-by-side bootstrap 95% CIs</h3>
          <p>
            Compare any two quants of the same model row-for-row with paired bootstrap confidence intervals, per-domain
            win counts, and shareable deep links plus @2x Retina PNG scorecards.
          </p>
        </article>
        <article class="feat-card">
          <div class="feat-k">08 · Open Community Packs</div>
          <h3>Measure locally without a 400B teacher</h3>
          <p>
            Precomputed public teacher packs on Hugging Face let anyone score a locally served quant in minutes, verify
            exact Hugging Face commit SHA provenance, and open a PR to join the leaderboard.
          </p>
        </article>
      </div>
    </section>

    <section class="cta-box" aria-label="Explore QuantMark">
      <div>
        <h2>Explore the numbers or benchmark your own quant.</h2>
        <p>Browse all verified models on the leaderboard, inspect the open-source CLI on GitHub, or pull a public teacher pack to score locally.</p>
      </div>
      <div class="cta-actions">
        <a class="btn btn-primary" href="./index.html">Open Leaderboard</a>
        <a class="btn" href="https://huggingface.co/datasets/kindlingai/quantmark-teacher-packs" target="_blank" rel="noopener">Public Teacher Packs</a>
        <a class="btn" href="https://github.com/kindlingai/quantmark" target="_blank" rel="noopener">GitHub Repo</a>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <div class="wrap footer-row">
      <span>__FOOTER_CREDIT__</span>
      <div class="footer-links">
        <a href="./index.html">Leaderboard</a>
        <a href="./about.html">About</a>
        <a href="https://github.com/kindlingai/quantmark" target="_blank" rel="noopener">kindlingai/quantmark</a>
        <a href="https://github.com/kindlingai/businessmark" target="_blank" rel="noopener">kindlingai/businessmark</a>
        <a href="https://github.com/kindlingai/realmark" target="_blank" rel="noopener">kindlingai/realmark</a>
        <a href="https://huggingface.co/kindlingai" target="_blank" rel="noopener">Hugging Face</a>
      </div>
    </div>
  </footer>
</body>
</html>
"""


def build_about_html(public: bool = False) -> str:
    """Return the Kindling AI QuantMark About page HTML matching the leaderboard design system."""
    private_banner = (
        ""
        if public
        else """  <div class="priv-banner" role="alert">
    <div class="wrap priv-row">
      <span class="priv-pill">LOCAL PREVIEW</span>
      <span>DO NOT PUBLISH - Preview build containing unverified / internal arms.</span>
    </div>
  </div>
"""
    )
    about_title = (
        "About QuantMark · Kindling AI"
        if public
        else "About QuantMark (Preview) · Kindling AI"
    )
    footer_credit = (
        "Kindling AI · QuantMark Open Quantization Benchmark (Apache-2.0 License)"
        if public
        else "Kindling AI · QuantMark v1.0 Preview Build (DO NOT PUBLISH)"
    )
    return (
        _ABOUT_HTML_TEMPLATE
        .replace("__PRIVATE_BANNER__", private_banner)
        .replace("__ABOUT_TITLE__", about_title)
        .replace("__FOOTER_CREDIT__", footer_credit)
    )


def copy_brand_assets(out_dir: Path, assets_src: Path = DEFAULT_ASSETS_SRC, *, public: bool = False) -> None:
    """Copy Kindling AI brand SVGs (favicon + lockup), falling back to embedded SVGs, and scrub-audit them."""
    dst = out_dir / "assets"
    dst.mkdir(parents=True, exist_ok=True)
    for fname, fallback_svg in (
        ("favicon.svg", KINDLING_FAVICON_SVG),
        ("kindling-lockup-on-dark.svg", KINDLING_LOCKUP_ON_DARK_SVG),
    ):
        src_file = assets_src / fname
        if src_file.is_file():
            svg_txt = src_file.read_text(encoding="utf-8")
        else:
            svg_txt = fallback_svg
        rc.assert_clean(svg_txt, public=public, where=f"assets/{fname}")
        (dst / fname).write_text(svg_txt, encoding="utf-8")
    # 1200x630 social preview card referenced by the og:image / twitter:image meta tags.
    og_src = assets_src / "og" / "quantmark.png"
    if og_src.is_file():
        shutil.copyfile(og_src, dst / "og-quantmark.png")


# Canonical per-family footprint / VRAM-split / BPW denominator registry.
# Enforced fail-closed by `validate_leaderboard_invariants()` so no family can mix
# GPU-only vs host-offload-bundled VRAM or inconsistent BPW denominators.
FAMILY_FOOTPRINT_SPECS: dict[str, dict[str, Any]] = {
    "ds41": {
        "has_host_offload_table": True,
        "host_table_name": "Engram",
        "decoder_params": 551_915_293_840,
        "total_params": 748_494_643_824,
        "host_table_gib_bounds": (40.0, 420.0),
        "bpw_mode": "decoder_only",
    },
    "qwen4": {
        "has_host_offload_table": True,
        "host_table_name": "PLE",
        "decoder_params": 35_038_065_792,
        "total_params": 56_823_261_843,
        "host_table_gib_bounds": (5.0, 42.0),
        "bpw_mode": "decoder_only",
    },
    "gemma4-26b": {
        "has_host_offload_table": False,
        "decoder_params": 25_232_100_000,
        "total_params": 25_232_100_000,
        "host_table_gib_bounds": (0.0, 0.0),
        "bpw_mode": "total",
    },
    "gemma4-31b": {
        "has_host_offload_table": False,
        "decoder_params": 30_695_500_000,
        "total_params": 30_695_500_000,
        "host_table_gib_bounds": (0.0, 0.0),
        "bpw_mode": "total",
    },
    "mistral5-nano": {
        "has_host_offload_table": False,
        "decoder_params": 95_192_439_007,
        "total_params": 95_192_439_007,
        "host_table_gib_bounds": (0.0, 0.0),
        "bpw_mode": "total",
    },
    "glm53": {
        "has_host_offload_table": False,
        "decoder_params": 320_759_404_382,
        "total_params": 320_759_404_382,
        "host_table_gib_bounds": (0.0, 0.0),
        "bpw_mode": "total",
    },
    "glm54": {
        "has_host_offload_table": False,
        "decoder_params": 743_377_032_194,
        "total_params": 743_377_032_194,
        "host_table_gib_bounds": (0.0, 0.0),
        "bpw_mode": "total",
    },
    "qwen38": {
        "has_host_offload_table": False,
        "decoder_params": 27_432_406_528,
        "total_params": 27_432_406_528,
        "host_table_gib_bounds": (0.0, 0.0),
        "bpw_mode": "total",
    },
    "muse-glimmer-30b": {
        "has_host_offload_table": False,
        "decoder_params": 27_854_794_240,
        "total_params": 27_854_794_240,
        "host_table_gib_bounds": (0.0, 0.0),
        "bpw_mode": "total",
    },
}

_TIER_Q4_RE = re.compile(r"(?:^|[-_.\s])(?:ud-)?(?:i?q4|mxfp4|nvfp4|int4|k4)(?:[-_.\s]|$)", re.I)
_TIER_Q3_RE = re.compile(r"(?:^|[-_.\s])(?:ud-)?(?:i?q3|k3)(?:[-_.\s]|$)", re.I)
_TIER_Q2_RE = re.compile(r"(?:^|[-_.\s])(?:ud-)?(?:i?q2|k2)(?:[-_.\s]|$)", re.I)
_TIER_Q1_RE = re.compile(r"(?:^|[-_.\s])(?:ud-)?(?:i?q1|k1p5)(?:[-_.\s]|$)", re.I)


def _is_external_community_submission(arm_obj: dict[str, Any]) -> bool:
    """Return True for external `submissions/` PR JSON entries (as distinct from local `results_dir` receipts)."""
    if arm_obj.get("fast_verification"):
        return True
    if arm_obj.get("trust_tier") != "community":
        return False
    blk_p = arm_obj.get("full") or arm_obj.get("fast")
    if isinstance(blk_p, dict) and (
        str(blk_p.get("benchmax_mode") or "").strip().lower() == "community"
        or str(blk_p.get("benchmax_status") or "").strip().upper() == "COMMUNITY"
    ):
        return True
    return "fast_scorecard_sha256" not in arm_obj and "full_scorecard_sha256" not in arm_obj


def _is_populated_leaderboard_dir(out_dir: Path) -> bool:
    """Return True if out_dir already contains generated leaderboard artifacts."""
    if not out_dir.is_dir():
        return False
    if (out_dir / "data" / "leaderboard.json").is_file():
        return True
    cards_dir = out_dir / "cards"
    if cards_dir.is_dir() and any(cards_dir.glob("*.png")):
        return True
    api_models = out_dir / "api" / "v1" / "models"
    if api_models.is_dir() and any(api_models.glob("*.json")):
        return True
    models_dir = out_dir / "models"
    if models_dir.is_dir() and any(
        child.is_dir() and (child / "index.html").is_file() for child in models_dir.iterdir()
    ):
        return True
    return False


def _has_existing_local_results_artifacts(out_dir: Path) -> bool:
    """Return True if out_dir already holds local/verified leaderboard arms or rendered PNG cards."""
    if not out_dir.is_dir():
        return False
    cards_dir = out_dir / "cards"
    if cards_dir.is_dir() and any(cards_dir.glob("*.png")):
        return True
    lb_json = out_dir / "data" / "leaderboard.json"
    if lb_json.is_file():
        try:
            existing = json.loads(lb_json.read_text(encoding="utf-8"))
        except Exception:
            return True
        if not isinstance(existing, dict):
            return True
        if existing.get("paired_diffs"):
            return True
        for a in existing.get("arms") or []:
            if isinstance(a, dict) and not _is_external_community_submission(a):
                return True
    return False


def validate_leaderboard_invariants(
    payload: dict[str, Any],
    *,
    require_pinned_shas: bool = True,
) -> list[str]:
    """Fail-closed Footprint / VRAM-Split / Single-Denominator BPW / SHA-Pin / Dedupe invariant validator.

    Returns a list of violation strings (empty list = PASS).
    """
    errs: list[str] = []
    arms = payload.get("arms") or []
    if not arms:
        errs.append("Leaderboard payload contains 0 active arms")
        return errs

    # P3: Fail closed on case-only provider display collisions (e.g. 'NVIDIA' vs 'nvidia')
    prov_by_low: dict[str, set[str]] = {}
    for a in arms:
        if not isinstance(a, dict):
            continue
        p = str(a.get("provider") or "").strip()
        if p:
            prov_by_low.setdefault(p.lower(), set()).add(p)
    for low_p, variants in sorted(prov_by_low.items()):
        if len(variants) > 1:
            errs.append(
                f"Case-colliding provider display names for {low_p!r}: {sorted(variants)} "
                f"(canonicalize in _normalize_provider)"
            )
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for a in arms:
        if not isinstance(a, dict):
            continue
        fam = str(a.get("family_key") or "").strip().lower()
        by_fam.setdefault(fam, []).append(a)

    gib8 = 8.0 * float(1024**3)
    for fam, fam_arms in sorted(by_fam.items()):
        spec = FAMILY_FOOTPRINT_SPECS.get(fam)
        verified_fam_arms = [a for a in fam_arms if a.get("trust_tier") == "verified"]
        superseding_fam_arms = [
            a for a in fam_arms if a.get("trust_tier") == "verified" or a.get("scoring_mode") == "exact_full_vocab"
        ]
        local_fam_arms = [a for a in fam_arms if not _is_external_community_submission(a)]

        # P1-9: All verified arms in a family carrying corpus_tokens_sha256 must share one identical hash
        fam_tok_shas = {
            str(a.get("corpus_tokens_sha256") or "")
            for a in verified_fam_arms
            if a.get("corpus_tokens_sha256")
        }
        if len(fam_tok_shas) > 1:
            errs.append(
                f"[{fam}] Divergent corpus_tokens_sha256 across verified arms: {sorted(s[:12] for s in fam_tok_shas)}"
            )

        # Check cross-arm split agreement even for families not yet in spec
        has_pos_ram = [a.get("arm") for a in fam_arms if float(a.get("ram_offload_gib") or 0.0) > 0.01]
        has_zero_ram = [a.get("arm") for a in fam_arms if float(a.get("ram_offload_gib") or 0.0) <= 0.01]
        if has_pos_ram and has_zero_ram:
            errs.append(
                f"[{fam}] Mixed host-RAM offload split across arms: "
                f"{len(has_pos_ram)} arm(s) split ram_offload_gib>0 while {has_zero_ram[:5]} report 0.0"
            )

        for a in fam_arms:
            arm = str(a.get("arm") or a.get("slug") or "?")
            vram = a.get("gpu_vram_gib")
            ram = a.get("ram_offload_gib")
            tot = a.get("total_footprint_gib")
            bpw = a.get("effective_bpw")
            split_rec = a.get("vram_split_recorded")
            is_comm = a.get("trust_tier") == "community"

            # P0-8 Part A: Hard 40-char HF commit SHA pinning gate (enforced whenever provenance fields exist)
            if require_pinned_shas and ("revision" in a or "is_pinned" in a):
                rev = str(a.get("revision") or "")
                if not re.fullmatch(r"[0-9a-f]{40}", rev) or a.get("is_pinned") is not True:
                    errs.append(
                        f"[{fam}:{arm}] Unpinned or short commit SHA blocked: "
                        f"revision={rev!r}, is_pinned={a.get('is_pinned')!r} (40-char hex SHA required)"
                    )

            # P0-8 Part B: Community submissions superseded by an identical-repo Verified arm must be deduplicated
            if is_comm:
                sup = _verified_supersedes_community(a, superseding_fam_arms)
                if sup is not None:
                    errs.append(
                        f"[{fam}:{arm}] Superseded community submission duplicates verified arm "
                        f"{sup.get('slug') or sup.get('arm')!r} ({a.get('hf_repo')}@{a.get('revision')})"
                    )

            if vram is None or ram is None or tot is None:
                errs.append(f"[{fam}:{arm}] Missing structured footprint fields (gpu={vram}, ram={ram}, tot={tot})")
                continue
            vram_f, ram_f, tot_f = float(vram), float(ram), float(tot)
            if abs((vram_f + ram_f) - tot_f) > 0.1:
                errs.append(
                    f"[{fam}:{arm}] Footprint sum mismatch: gpu({vram_f:.3f}) + ram({ram_f:.3f}) "
                    f"= {vram_f + ram_f:.3f} != total({tot_f:.3f}) (>0.1 GiB)"
                )

            if mtp_err := vs.mtp_excluded_error(str(fam), a.get("mtp_excluded_gib")):
                errs.append(f"[{fam}:{arm}] {mtp_err}")

            # P0-2: Disk size parity across all verified arms in a family
            disk_g = a.get("disk_size_gib")
            if not is_comm and disk_g is not None:
                disk_f = float(disk_g)
                mtp_raw = a.get("mtp_excluded_gib")
                vis_raw = a.get("visual_excluded_gib")
                ovh_raw = a.get("container_overhead_gib")
                mtp_ok = mtp_raw is None or vs._number(mtp_raw, 0.0, vs.MAX_MTP_EXCLUDED_GIB)
                vis_ok = vis_raw is None or vs._number(vis_raw, 0.0, vs.MAX_VISUAL_EXCLUDED_GIB)
                ovh_ok = ovh_raw is None or vs._number(ovh_raw, 0.0, vs.MAX_CONTAINER_OVERHEAD_GIB)
                mtp_cap = vs.mtp_excluded_limit_gib(str(fam))
                aux_cap = vs.aux_excluded_limit_gib(str(fam))
                if not (mtp_ok and vis_ok and ovh_ok):
                    errs.append(
                        f"[{fam}:{arm}] Invalid excluded auxiliary weight size: "
                        f"mtp_excluded_gib={mtp_raw!r}, visual_excluded_gib={vis_raw!r}, "
                        f"container_overhead_gib={ovh_raw!r}"
                    )
                else:
                    mtp_excl = float(mtp_raw) if mtp_raw is not None else 0.0
                    vis_excl = float(vis_raw) if vis_raw is not None else 0.0
                    ovh_excl = float(ovh_raw) if ovh_raw is not None else 0.0
                    excl_aux = mtp_excl + vis_excl + ovh_excl
                    excl_aux_r = round(round(mtp_excl, 3) + round(vis_excl, 3) + round(ovh_excl, 3), 3)
                    if round(mtp_excl, 3) > mtp_cap or excl_aux_r > aux_cap:
                        errs.append(
                            f"[{fam}:{arm}] Invalid excluded auxiliary weight size: "
                            f"mtp_excluded_gib={mtp_excl:.3f}, visual_excluded_gib={vis_excl:.3f}, "
                            f"container_overhead_gib={ovh_excl:.3f}"
                        )
                    elif abs((tot_f + excl_aux) - disk_f) >= 1.0:
                        errs.append(
                            f"[{fam}:{arm}] Asymmetric disk_size_gib vs total_footprint_gib: "
                            f"disk_size_gib={disk_f:.3f} vs total_footprint_gib={tot_f:.3f} "
                            f"(excl_aux={excl_aux:.3f}, diff={abs((tot_f + excl_aux) - disk_f):.3f} >= 1.0 GiB; "
                            f"footprint_scope={a.get('footprint_scope')!r})"
                        )

            # P0-3 / B2: Teacher-consistency gate on recorded per-arm max teacher entropy diff.
            # Enforce whenever present (including fast_core-only / public_receipts local arms),
            # and require presence on every non-submission multi-arm family entry.
            te_diff = a.get("teacher_entropy_max_diff")
            if te_diff is not None:
                if isinstance(te_diff, bool) or not isinstance(te_diff, (int, float)) or not math.isfinite(float(te_diff)):
                    errs.append(
                        f"[{fam}:{arm}] Non-finite or invalid teacher_entropy_max_diff={te_diff!r}"
                    )
                elif float(te_diff) >= TEACHER_ENTROPY_TOL:
                    errs.append(
                        f"[{fam}:{arm}] Teacher entropy divergence gate failed: "
                        f"teacher_entropy_max_diff={float(te_diff):.6f} >= {TEACHER_ENTROPY_TOL:g}"
                    )
            elif not _is_external_community_submission(a) and len(
                [x for x in local_fam_arms if x.get("full") is not None or x.get("fast") is not None]
            ) >= 2 and (a.get("full") is not None or a.get("fast") is not None):
                errs.append(
                    f"[{fam}:{arm}] Missing teacher_entropy_max_diff on verified multi-arm family"
                )

            if spec is None:
                continue

            if spec["has_host_offload_table"]:
                if not is_comm and str(a.get("footprint_scope") or "").strip().lower() == "decoder_only":
                    errs.append(
                        f"[{fam}:{arm}] Host-offload family ({spec.get('host_table_name')}) cannot publish "
                        f"footprint_scope='decoder_only' on verified arms; unify disk_size_gib to full footprint"
                    )
                lo_ram, hi_ram = spec["host_table_gib_bounds"]
                if split_rec is not True:
                    errs.append(
                        f"[{fam}:{arm}] Host-offload family ({spec.get('host_table_name')}) requires "
                        f"vram_split_recorded=True (got {split_rec!r})"
                    )
                if not (lo_ram <= ram_f <= hi_ram):
                    errs.append(
                        f"[{fam}:{arm}] Host-offload {spec.get('host_table_name')} ram_offload_gib={ram_f:.3f} "
                        f"outside canonical bounds [{lo_ram}, {hi_ram}] GiB"
                    )
                if is_comm and ram_f <= 0.01 and vram_f > (spec["decoder_params"] * 12.0 / gib8):
                    errs.append(
                        f"[{fam}:{arm}] Community gpu_vram_gib={vram_f:.2f} GiB appears to bundle host table"
                    )
            else:
                if ram_f > 0.01:
                    errs.append(
                        f"[{fam}:{arm}] Non-offload family unexpectedly has ram_offload_gib={ram_f:.3f} GiB"
                    )

            if bpw is not None:
                bpw_f = float(bpw)
                if spec["bpw_mode"] == "decoder_only":
                    exp_bpw = vram_f * gib8 / float(spec["decoder_params"])
                else:
                    exp_bpw = tot_f * gib8 / float(spec["total_params"])
                if abs(bpw_f - exp_bpw) > 0.05:
                    errs.append(
                        f"[{fam}:{arm}] Single-denominator BPW mismatch: effective_bpw={bpw_f:.3f} "
                        f"vs canonical {spec['bpw_mode']} formula={exp_bpw:.3f} (diff={bpw_f - exp_bpw:+.3f} > 0.05)"
                    )

            tot_bpw = a.get("total_bpw")
            if tot_bpw is not None:
                exp_tot_bpw = tot_f * gib8 / float(spec["total_params"])
                if abs(float(tot_bpw) - exp_tot_bpw) > 0.05:
                    errs.append(
                        f"[{fam}:{arm}] Total BPW mismatch: total_bpw={float(tot_bpw):.3f} "
                        f"vs canonical total formula={exp_tot_bpw:.3f} (diff={float(tot_bpw) - exp_tot_bpw:+.3f} > 0.05)"
                    )

            if bpw is not None:
                bpw_f = float(bpw)

                # Quant-tier physical sanity check (unless explicitly audited override)
                if not a.get("bpw_sanity_override_reason"):
                    large_model = float(spec["decoder_params"]) >= 100_000_000_000
                    # Strip '-k4d' dense suffix so bit272-k4d isn't misclassified as a K4 tier
                    arm_clean = re.sub(r"-k\d+d\b", "", arm, flags=re.I)
                    if _TIER_Q4_RE.search(arm_clean) and "k4p5" not in arm_clean.lower() and "q4-k-routed" not in arm_clean.lower():
                        hi_q4 = 5.2 if large_model else 6.2
                        if not (3.0 <= bpw_f <= hi_q4):
                            errs.append(
                                f"[{fam}:{arm}] Q4/k4 physical sanity violation: effective_bpw={bpw_f:.3f} "
                                f"outside [3.0, {hi_q4}]"
                            )
                    elif _TIER_Q3_RE.search(arm_clean):
                        hi_q3 = 4.4 if large_model else 4.9
                        if not (2.0 <= bpw_f <= hi_q3):
                            errs.append(
                                f"[{fam}:{arm}] Q3/k3 physical sanity violation: effective_bpw={bpw_f:.3f} "
                                f"outside [2.0, {hi_q3}]"
                            )
                    elif _TIER_Q2_RE.search(arm_clean):
                        hi_q2 = 3.5 if large_model else 4.0
                        if not (1.5 <= bpw_f <= hi_q2):
                            errs.append(
                                f"[{fam}:{arm}] Q2/k2 physical sanity violation: effective_bpw={bpw_f:.3f} "
                                f"outside [1.5, {hi_q2}]"
                            )
                    elif _TIER_Q1_RE.search(arm_clean):
                        hi_q1 = 2.5 if large_model else 2.8
                        if not (1.0 <= bpw_f <= hi_q1):
                            errs.append(
                                f"[{fam}:{arm}] Q1/k1.5 physical sanity violation: effective_bpw={bpw_f:.3f} "
                                f"outside [1.0, {hi_q1}]"
                            )

            # Schema v2 kindlingai/recipes URL & CLI guard (blocks dead legacy v1 4-segment paths)
            valid_v2_models = set(_KINDLING_RECIPE_MODELS_V2.values())
            for r in a.get("recipes") or []:
                if not isinstance(r, dict):
                    continue
                rurl = str(r.get("url") or "").strip()
                rcmd = str(r.get("cmd") or "").strip()
                if rurl.startswith(_KINDLING_RECIPE_URL_PREFIX):
                    tail = rurl[len(_KINDLING_RECIPE_URL_PREFIX):].strip("/")
                    if "/" in tail:
                        errs.append(
                            f"[{fam}:{arm}] Legacy v1 multi-segment kindlingai/recipes URL blocked: {rurl}"
                        )
                    elif tail not in valid_v2_models:
                        errs.append(
                            f"[{fam}:{arm}] Unknown Schema v2 kindlingai/recipes model slug {tail!r}: {rurl}"
                        )
                if _LEGACY_V1_RECIPE_CMD_RE.search(rcmd):
                    errs.append(
                        f"[{fam}:{arm}] Legacy v1 @kindlingai/recipe CLI alias blocked: {rcmd}"
                    )

        # P0-2: Forbid mixing decoder_only and full disk scopes across verified arms in any family
        verified_fam_arms = [a for a in fam_arms if a.get("trust_tier") != "community"]
        dec_only_arms = [
            str(a.get("arm") or a.get("slug"))
            for a in verified_fam_arms
            if str(a.get("footprint_scope") or "").strip().lower() == "decoder_only"
        ]
        non_dec_arms = [
            str(a.get("arm") or a.get("slug"))
            for a in verified_fam_arms
            if str(a.get("footprint_scope") or "").strip().lower() != "decoder_only"
        ]
        if dec_only_arms and non_dec_arms:
            errs.append(
                f"[{fam}] Mixed footprint_scope across verified arms: "
                f"{dec_only_arms[:5]} use 'decoder_only' while {len(non_dec_arms)} arm(s) use full scope"
            )

        # P0-4: Forbid legacy non-global CVaR-5% values and forbid mixing CVaR-5% definitions in a family
        for sk in ("full", "fast"):
            methods_seen: dict[str, list[str]] = {}
            for a in verified_fam_arms:
                arm = str(a.get("arm") or a.get("slug") or "?")
                blk = a.get(sk)
                if not isinstance(blk, dict) or blk.get("cvar5_kl") is None:
                    continue
                meth = str(blk.get("cvar5_method") or "").strip()
                low_m = meth.lower()
                if low_m and ("legacy" in low_m or low_m.startswith("row_")):
                    errs.append(
                        f"[{fam}:{arm}] Legacy non-global CVaR-5% published in {sk} "
                        f"(cvar5_kl={blk['cvar5_kl']}, cvar5_method={meth!r}); "
                        f"re-emit global CVaR-5% or set cvar5_kl=None"
                    )
                methods_seen.setdefault(meth or "unspecified", []).append(arm)
            if len(methods_seen) > 1:
                summary_str = ", ".join(f"{m}({len(xs)})" for m, xs in sorted(methods_seen.items()))
                errs.append(f"[{fam}] Mixed CVaR-5% definitions in {sk}: {summary_str}")

    return errs


def assert_leaderboard_invariants(payload: dict[str, Any]) -> None:
    """Raise ValueError if any footprint / VRAM-split / BPW invariant fails."""
    errs = validate_leaderboard_invariants(payload)
    if errs:
        raise ValueError(
            f"LEADERBOARD INVARIANT VALIDATION FAILED ({len(errs)} violation(s)):\n"
            + "\n".join(f"  - {e}" for e in errs[:40])
        )


def verify_site_ui_layout(
    site_dir: Path,
    *,
    viewports: tuple[tuple[int, int], ...] = ((390, 844), (1440, 900)),
) -> list[str]:
    """Headless Chromium / Playwright check for horizontal overflow & top-bar header overlap."""
    import functools
    import http.server
    import socketserver
    import threading
    from playwright.sync_api import sync_playwright

    site_dir = Path(site_dir).resolve()
    if not (site_dir / "index.html").is_file():
        return [f"Missing {site_dir / 'index.html'}"]

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

    errs: list[str] = []
    srv = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(_QuietHandler, directory=str(site_dir)))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                for vw, vh in viewports:
                    page = browser.new_page(viewport={"width": vw, "height": vh})
                    try:
                        page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle", timeout=20000)
                        res = page.evaluate("""() => {
                            const vw = window.innerWidth;
                            const sw = document.documentElement.scrollWidth;
                            const header = document.querySelector('.site-header .header-row');
                            const items = [];
                            if (header) {
                                const sels = ['.brand img', '.brand-sub', '.nav a', '.nav button'];
                                for (const s of sels) {
                                    for (const el of header.querySelectorAll(s)) {
                                        const cs = getComputedStyle(el);
                                        if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue;
                                        const r = el.getBoundingClientRect();
                                        if (r.width <= 0 || r.height <= 0) continue;
                                        const label = el.id || el.className || el.tagName;
                                        items.push({
                                            label: `${s}(${label})`,
                                            left: +r.left.toFixed(1),
                                            right: +r.right.toFixed(1),
                                            top: +r.top.toFixed(1),
                                            bottom: +r.bottom.toFixed(1),
                                            w: +r.width.toFixed(1),
                                            h: +r.height.toFixed(1),
                                        });
                                    }
                                }
                            }
                            return { vw, sw, items };
                        }""")
                        if res["sw"] > res["vw"]:
                            errs.append(
                                f"UI[{vw}x{vh}]: horizontal overflow scrollWidth={res['sw']} > innerWidth={res['vw']}"
                            )
                        items = res["items"]
                        if len(items) < 4:
                            errs.append(f"UI[{vw}x{vh}]: expected >=4 visible header elements, found {len(items)}")
                        for it in items:
                            if it["left"] < -0.5 or it["right"] > res["vw"] + 0.5:
                                errs.append(
                                    f"UI[{vw}x{vh}]: header element clipped outside viewport: {it['label']} "
                                    f"[{it['left']}, {it['right']}] vs [0, {res['vw']}]"
                                )
                        for i in range(len(items)):
                            for j in range(i + 1, len(items)):
                                a, b = items[i], items[j]
                                ox = min(a["right"], b["right"]) - max(a["left"], b["left"])
                                oy = min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])
                                if ox > 0.5 and oy > 0.5:
                                    errs.append(
                                        f"UI[{vw}x{vh}]: header overlap ({ox:.1f}x{oy:.1f}px) between "
                                        f"{a['label']}[{a['left']}..{a['right']}] and {b['label']}[{b['left']}..{b['right']}]"
                                    )
                    finally:
                        page.close()
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()
    return errs


def build_leaderboard(
    results_dir: Path,
    out_dir: Path,
    public: bool = False,
    skip_cards: bool = False,
    assets_src: Path = DEFAULT_ASSETS_SRC,
    exclude_pattern: str | None = None,
    submissions_dir: Path | None = None,
    allow_bpw_mismatch: bool = False,
    validate_invariants: bool = False,
    quarantine_divergent_teachers: bool = False,
    quarantine_slugs: set[str] | list[str] | None = None,
    teacher_entropy_tol: float = TEACHER_ENTROPY_TOL,
    allow_empty: bool = False,
    require_results_dir: bool = False,
) -> dict[str, Any]:
    """Auto-discover arms + community submissions + diffs, compute Pareto frontier, render cards, build JSON + HTML."""
    has_results_dir = results_dir.is_dir()
    if submissions_dir is not None and not submissions_dir.is_dir():
        raise FileNotFoundError(f"Submissions directory does not exist: {submissions_dir}")
    has_explicit_subs_dir = submissions_dir is not None and submissions_dir.is_dir()
    out_has_local_arms = _has_existing_local_results_artifacts(out_dir)
    if require_results_dir and not has_results_dir:
        raise FileNotFoundError(
            f"Explicitly requested results directory does not exist: {results_dir}"
        )
    if not has_results_dir and out_has_local_arms:
        raise FileNotFoundError(
            f"Results directory does not exist: {results_dir}; refusing to overwrite populated "
            f"output directory {out_dir} containing local/verified arms or cards with submissions alone"
        )
    if not has_results_dir and not has_explicit_subs_dir:
        raise FileNotFoundError(
            f"Results directory does not exist: {results_dir} "
            f"(pass --results-dir pointing to an existing QuantMark results/receipts directory)"
        )

    extra_excl = re.compile(exclude_pattern, re.IGNORECASE) if exclude_pattern else None
    arm_dirs = rc.discover_arm_dirs(results_dir) if has_results_dir else []
    arm_records: list[dict[str, Any]] = []
    included_dirs: list[tuple[Path, dict[str, Any]]] = []
    seen_slugs: set[str] = set()
    skipped_private = 0

    for adir in arm_dirs:
        summary_raw = json.loads((adir / "scores" / "summary.json").read_text(encoding="utf-8"))
        if not isinstance(summary_raw, dict):
            raise ValueError(f"Expected JSON object in {adir / 'scores' / 'summary.json'}")
        run_meta = rc._load_json_opt(adir / "run_meta.json") or {}
        if not isinstance(run_meta, dict):
            raise ValueError(f"Expected JSON object in {adir / 'run_meta.json'}")
        merged_meta = dict(summary_raw.get("metadata") or {})
        merged_meta.update({k: v for k, v in run_meta.items() if v is not None})
        arm_name_hint = str(merged_meta.get("arm") or adir.name)
        hf_hint = str(merged_meta.get("model_id_or_path") or merged_meta.get("hf_repo") or "")
        vis_sources = [
            run_meta.get("visibility"),
            summary_raw.get("visibility"),
            (summary_raw.get("metadata") or {}).get("visibility")
            if isinstance(summary_raw.get("metadata"), dict)
            else None,
        ]
        vis_norm = [str(v).strip().lower() for v in vis_sources if v is not None and str(v).strip()]
        if any(v in ("private", "internal", "hidden") for v in vis_norm):
            merged_vis = "private"
        else:
            merged_vis = next((v for v in vis_sources if v is not None and str(v).strip()), None)
        if public and (
            rc.is_private_arm(
                adir.name,
                str(merged_meta.get("format") or ""),
                visibility=merged_vis,
                extra_exclude=extra_excl,
                hf_repo=hf_hint,
            )
            or rc.is_private_arm(
                arm_name_hint,
                str(merged_meta.get("format") or ""),
                visibility=merged_vis,
                extra_exclude=extra_excl,
                hf_repo=hf_hint,
            )
        ):
            skipped_private += 1
            continue
        rec = load_arm_record(adir, public=public, allow_bpw_mismatch=allow_bpw_mismatch)
        if rec["slug"] in seen_slugs:
            raise ValueError(f"Duplicate arm slug {rec['slug']!r} discovered under {results_dir}")
        arm_records.append(rec)
        seen_slugs.add(rec["slug"])
        included_dirs.append((adir, rec))

    # Optionally ingest validated community PR submissions (`submissions/<model>/<provider>/<quant>.json`)
    sub_root = submissions_dir if submissions_dir is not None else (results_dir / "submissions")
    superseded_community = 0
    if sub_root.is_dir():
        verifications = load_fast_verifications(results_dir / "verifications")
        submitted: list[tuple[Path, dict[str, Any]]] = []
        for sp in sorted(sub_root.rglob("*.json")):
            srec = load_community_submission(
                sp, public=public, allow_bpw_mismatch=allow_bpw_mismatch, verifications=verifications
            )
            if srec is None:
                skipped_private += 1
                continue
            submitted.append((sp, srec))
        # Load every submission first, so an exact community run also replaces the older top-K row.
        superseding_arms = [
            a
            for a in arm_records + [srec for _, srec in submitted]
            if a.get("trust_tier") == "verified" or a.get("scoring_mode") == "exact_full_vocab"
        ]
        for sp, srec in submitted:
            sup = _verified_supersedes_community(srec, superseding_arms)
            if sup is not None:
                superseded_community += 1
                continue
            if srec["slug"] in seen_slugs:
                raise ValueError(
                    f"Duplicate arm slug {srec['slug']!r} in community submission {sp} (collides with existing entry)"
                )
            arm_records.append(srec)
            seen_slugs.add(srec["slug"])

    # P0-3: Hard fail-closed teacher-consistency gate across every verified arm in a model family
    quarantined_arms, teacher_errs = check_family_teacher_consistency(
        included_dirs,
        arm_records,
        max_tol=teacher_entropy_tol,
        quarantine_divergent=quarantine_divergent_teachers,
        quarantine_slugs=quarantine_slugs,
    )
    if teacher_errs:
        raise ValueError(
            f"TEACHER CONSISTENCY GATE FAILED ({len(teacher_errs)} violation(s); "
            f"re-score against canonical teacher or pass --quarantine-divergent-teachers):\n"
            + "\n".join(f"  - {e}" for e in teacher_errs[:40])
        )

    # Fail closed BEFORE any out_dir writes or stale PNG/JSON/HTML cleanup if 0 active records
    # (or 0 local results arms against a populated target containing local/verified arms or cards).
    out_is_populated = _is_populated_leaderboard_dir(out_dir)
    if not arm_records:
        if out_is_populated or not allow_empty:
            detail = (
                f"results_dir={results_dir}"
                + (f", submissions_dir={submissions_dir}" if submissions_dir is not None else "")
                + (f", skipped_private={skipped_private}" if skipped_private else "")
                + (f", quarantined={len(quarantined_arms)}" if quarantined_arms else "")
            )
            if out_is_populated:
                raise ValueError(
                    f"Refusing to overwrite populated output directory {out_dir} with 0 active arms ({detail})"
                )
            raise ValueError(
                f"Refusing to build empty leaderboard: 0 active arms discovered ({detail})"
            )
    elif out_has_local_arms and not included_dirs:
        detail = (
            f"results_dir={results_dir}"
            + (f", submissions_dir={submissions_dir}" if submissions_dir is not None else "")
            + (f", skipped_private={skipped_private}" if skipped_private else "")
            + (f", quarantined={len(quarantined_arms)}" if quarantined_arms else "")
        )
        raise ValueError(
            f"Refusing to overwrite populated output directory {out_dir} containing local/verified arms "
            f"or cards when 0 local results arms were discovered ({detail})"
        )

    def _sort_key(r: dict[str, Any]) -> tuple[int, float, str]:
        grp = _rank_group_for_arm(r)
        blk = r["full"] if r["full"] else r["fast"]
        kl_v = float(blk["macro_all_kl"]) if blk else 99.0
        return (grp, kl_v, r["arm"])

    arm_records.sort(key=_sort_key)

    for sk in ("full", "fast", "proc"):
        annotate_pareto_frontier(arm_records, slice_key=sk)

    family_anchors = annotate_family_benchmax_did(included_dirs, arm_records)

    paired_diffs, included_compares = load_paired_diffs(results_dir, arm_records, public=public)

    data_dir = out_dir / "data"
    cards_dir = out_dir / "cards"

    # Build and validate payload invariants BEFORE creating/modifying/cleaning out_dir!
    annotate_repo_links_and_recipes(arm_records)
    build_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if PUBLISHED_BOARD.is_file():
        published = json.loads(PUBLISHED_BOARD.read_text(encoding="utf-8"))
        stamp_added_dates(arm_records, {a["slug"]: a for a in published.get("arms") or []}, build_time)
    models_index = build_models_index(
        arm_records,
        family_anchors=family_anchors,
        quarantined_arms=quarantined_arms,
    )

    rendered_pngs: set[str] = set()
    if skip_cards:
        # Inspect existing verified-clean active PNG cards read-only before validation/cleanup
        if cards_dir.is_dir():
            for adir, rec in included_dirs:
                png_path = cards_dir / f"{adir.name}.png"
                if png_path.is_file() and not rc.verify_clean_png_bytes(png_path.read_bytes()):
                    rec["card_path"] = f"./cards/{png_path.name}"
                    rendered_pngs.add(png_path.name)
            for cp, drec in included_compares:
                png_path = cards_dir / f"diff-{cp.stem}.png"
                if png_path.is_file() and not rc.verify_clean_png_bytes(png_path.read_bytes()):
                    drec["card_path"] = f"./cards/{png_path.name}"
                    rendered_pngs.add(png_path.name)

    payload = {
        "schema_version": "quantmark-leaderboard-v1.0",
        "generated_at_utc": build_time,
        "public_mode": public,
        "arms_count": len(arm_records),
        "quarantined_arms_count": len(quarantined_arms),
        "paired_diffs_count": len(paired_diffs),
        "models": models_index,
        "arms": arm_records,
        "quarantined_arms": quarantined_arms,
        "paired_diffs": paired_diffs,
    }
    if validate_invariants:
        assert_leaderboard_invariants(payload)

    has_allowed_public_fitq = any(rc.is_allowed_public_fitq_repo(a.get("hf_repo")) for a in arm_records)
    html_text = saa.enhance_index_html(build_index_html(public=public), payload, public=public)
    rc.assert_clean(html_text, public=public, where="index.html", allow_public_fitq=has_allowed_public_fitq)

    about_text = saa.enhance_about_html(build_about_html(public=public), payload, public=public)
    rc.assert_clean(about_text, public=public, where="about.html", allow_public_fitq=has_allowed_public_fitq)

    if skip_cards:
        json_text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        rc.assert_clean(
            json_text,
            public=public,
            where="data/leaderboard.json",
            allow_public_fitq=has_allowed_public_fitq,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    # Prepare & render ALL cards BEFORE publishing JSON so JSON can never point at missing/stale PNGs
    if not skip_cards:
        jobs = []
        arm_job_targets: list[tuple[dict[str, Any], Path]] = []
        diff_job_targets: list[tuple[dict[str, Any], Path]] = []
        for adir, rec in included_dirs:
            png_path = cards_dir / f"{adir.name}.png"
            bm_ov = rec.get("full") or rec.get("fast")
            job, _, _ = rc.prepare_arm_job(
                adir,
                png_path,
                prefer_slice="auto",
                public=public,
                strict_bpw=not allow_bpw_mismatch,
                benchmax_override=bm_ov if isinstance(bm_ov, dict) else None,
            )
            jobs.append(job)
            arm_job_targets.append((rec, png_path))
        for cp, drec in included_compares:
            png_path = cards_dir / f"diff-{cp.stem}.png"
            job, _, _ = rc.prepare_compare_job(
                cp,
                png_path,
                public=public,
                baseline_arm_override=drec["baseline_arm"],
                candidate_arm_override=drec["candidate_arm"],
                family_override=drec["family_key"],
            )
            jobs.append(job)
            diff_job_targets.append((drec, png_path))
        if jobs:
            rc.render_jobs_to_png(jobs, strip_meta=True)
        for rec, png_path in arm_job_targets:
            if not png_path.is_file():
                raise RuntimeError(f"Expected rendered card PNG missing: {png_path}")
            png_errs = rc.verify_clean_png_bytes(png_path.read_bytes())
            if png_errs:
                raise ValueError(f"Rendered card PNG hygiene check failed for {png_path}: {'; '.join(png_errs)}")
            rec["card_path"] = f"./cards/{png_path.name}"
            rendered_pngs.add(png_path.name)
        for drec, png_path in diff_job_targets:
            if not png_path.is_file():
                raise RuntimeError(f"Expected rendered H2H card PNG missing: {png_path}")
            png_errs = rc.verify_clean_png_bytes(png_path.read_bytes())
            if png_errs:
                raise ValueError(f"Rendered H2H PNG hygiene check failed for {png_path}: {'; '.join(png_errs)}")
            drec["card_path"] = f"./cards/{png_path.name}"
            rendered_pngs.add(png_path.name)
        json_text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        rc.assert_clean(
            json_text,
            public=public,
            where="data/leaderboard.json",
            allow_public_fitq=has_allowed_public_fitq,
        )

    # Remove any stale PNGs in cards_dir that were NOT rendered/preserved in this validated build
    for stale in cards_dir.glob("*.png"):
        if stale.name not in rendered_pngs:
            stale.unlink()

    (data_dir / "leaderboard.json").write_text(json_text, encoding="utf-8")
    (out_dir / "index.html").write_text(html_text, encoding="utf-8")
    (out_dir / "about.html").write_text(about_text, encoding="utf-8")

    copy_brand_assets(out_dir, assets_src=assets_src, public=public)
    saa.generate_seo_and_agent_artifacts(
        payload,
        out_dir,
        public=public,
        allow_public_fitq=has_allowed_public_fitq,
    )

    print(
        f"QuantMark v1.0 leaderboard built ({'PUBLIC' if public else 'PRIVATE PREVIEW'}): "
        f"{len(arm_records)} arm(s), {len(paired_diffs)} paired diff(s) "
        f"(skipped {skipped_private} private, superseded {superseded_community} community) -> {out_dir}"
    )
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=f"QuantMark results directory to scan (default: {DEFAULT_RESULTS_DIR})",
    )
    ap.add_argument("--submissions-dir", type=Path, default=None, help="Optional community PR submissions directory")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output leaderboard directory")
    ap.add_argument("--assets-src", type=Path, default=DEFAULT_ASSETS_SRC, help="Unused legacy flag kept for CLI compatibility")
    ap.add_argument("--public", action="store_true", help="Export scrubbed public-release leaderboard (excludes private arms)")
    ap.add_argument("--exclude-pattern", default=None, help="Optional regex to exclude matching arms in --public mode")
    ap.add_argument("--skip-cards", action="store_true", help="Skip re-rendering PNG cards (refresh JSON/HTML only)")
    ap.add_argument(
        "--allow-bpw-mismatch",
        action="store_true",
        help="Allow >0.01 bpw mismatch between supplied effective_bpw and 8*active_weight_bytes/total_params (flag instead of fail-closed)",
    )
    ap.add_argument(
        "--no-validate-invariants",
        action="store_true",
        help="Disable fail-closed footprint/VRAM-split/BPW invariant validator (only for synthetic test fixtures)",
    )
    ap.add_argument(
        "--quarantine-divergent-teachers",
        action="store_true",
        help="Quarantine verified arms with max |row_teacher_entropy - canonical| >= 1e-3 with a disclosure banner instead of aborting the build",
    )
    args = ap.parse_args()
    results_dir_explicit = args.results_dir is not None
    results_dir = args.results_dir if results_dir_explicit else DEFAULT_RESULTS_DIR

    try:
        build_leaderboard(
            results_dir=results_dir,
            out_dir=args.out_dir,
            public=args.public,
            skip_cards=args.skip_cards,
            assets_src=args.assets_src,
            exclude_pattern=args.exclude_pattern,
            submissions_dir=args.submissions_dir,
            allow_bpw_mismatch=args.allow_bpw_mismatch,
            validate_invariants=(args.public and not args.no_validate_invariants),
            quarantine_divergent_teachers=args.quarantine_divergent_teachers,
            require_results_dir=results_dir_explicit,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Render RealMark/BusinessMark-sister QuantMark v1.0 result & paired H2H cards (.png).

Matches Kindling's dark ember/amber macOS terminal PNG aesthetic:
#13100d canvas, traffic lights, header `<Model · Quant Arm · Format/PLE>`,
amber pill badge `QuantMark`, `QuantMark Fast`, or `QuantMark H2H`, framed
monospace TUI box, dual-readout Macro KL + Fidelity % + Clean Run + Effective BPW,
cross-family NKL + Worst-Domain Floor + 5 Use-Case Readiness pills, 10-domain
Core+Canary table, honest Braille plots, and zero eval-harness VRAM/Runtime noise.

CLI:
    python3 quant/kl_eval/render_card.py <arm_dir> --out <card.png> [--public]
    python3 quant/kl_eval/render_card.py --compare-card <compare.json> --out <h2h.png> [--public]
    python3 quant/kl_eval/render_card.py --all [--results-dir results] [--out-dir results/hub-leaderboard/cards] [--public]
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import statistics
import struct
import textwrap
import zlib
from pathlib import Path
from typing import Any

# Kindling RealMark/BusinessMark-sister true-color ANSI palette
BG_RGB = "48;2;28;25;23"
CREAM = "38;2;230;224;214"
MUTED = "38;2;146;137;123"
ORANGE = "38;2;255;112;25"
AMBER = "38;2;234;181;49"
WARNING = "38;2;239;106;80"
GOOD = "38;2;110;231;160"
WHITE = "38;2;255;255;255"

ANSI_RE = re.compile(r"\x1b\[([0-9;]*)m")
PNG_SIG = b"\x89PNG\r\n\x1a\n"
PNG_CHUNKS_OK = {
    b"IHDR", b"PLTE", b"IDAT", b"IEND",
    b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"pHYs", b"sBIT", b"bKGD",
}

BOX_INNER = 92  # interior chars between │ and │ (total box width = 94)

CORE_DOMAINS = [
    "agentic",
    "code",
    "multilingual",
    "prose",
    "realmark_sessions",
    "reasoning",
]

CANARY_DOMAINS = [
    "canary_legal",
    "canary_literary",
    "canary_scientific",
    "canary_syslogs",
]

DOMAIN_ORDER = CORE_DOMAINS + CANARY_DOMAINS

DOMAIN_LABELS = {
    "agentic": "Agentic",
    "code": "Code",
    "multilingual": "Multilingual",
    "prose": "Prose",
    "realmark_sessions": "RealMark Sess.",
    "reasoning": "Reasoning",
    "canary_legal": "Legal",
    "canary_literary": "Literary",
    "canary_scientific": "Scientific",
    "canary_syslogs": "Syslogs",
}

FAMILY_DISPLAY = {
    "qwen4": "Qwen4-35B-A3B",
    "qwen4-35b-a3b": "Qwen4-35B-A3B",
    "ds41": "DeepSeek-V4.1-Flash-1214",
    "ds4.1": "DeepSeek-V4.1-Flash-1214",
    "deepseek-v4.1-flash": "DeepSeek-V4.1-Flash-1214",
    "deepseek-v4.1-flash-1214": "DeepSeek-V4.1-Flash-1214",
    "glm53": "GLM-5.3-Flash",
    "glm-5.3-flash": "GLM-5.3-Flash",
    "glm-5.3": "GLM-5.3",
    "glm54": "GLM-5.4",
    "glm-5.4": "GLM-5.4",
    "glm5.4": "GLM-5.4",
    "glm_5.4": "GLM-5.4",
    "glm-5.4-bf16": "GLM-5.4",
    "qwen38": "Qwen3.8-27B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma4": "Gemma-4-26B-A4B",
    "gemma4-26b": "Gemma-4-26B-A4B",
    "gemma4_26b": "Gemma-4-26B-A4B",
    "gemma-4-26b-a4b": "Gemma-4-26B-A4B",
    "gemma-4-26b-a4b-it": "Gemma-4-26B-A4B",
    "gemma4-31b": "Gemma-4-31B",
    "gemma4_31b": "Gemma-4-31B",
    "gemma-4-31b": "Gemma-4-31B",
    "gemma-4-31b-it": "Gemma-4-31B",
    "gemma-4-31b-dense": "Gemma-4-31B",
    "mistral5-nano": "Mistral-5-Nano-95B",
    "mistral5_nano": "Mistral-5-Nano-95B",
    "mistral-5-nano": "Mistral-5-Nano-95B",
    "mistral-5-nano-95b": "Mistral-5-Nano-95B",
    "nemochonk-nano": "Mistral-5-Nano-95B",
    "mistral5-flash": "Mistral-5-Flash-422B",
    "mistral5_flash": "Mistral-5-Flash-422B",
    "mistral-5-flash": "Mistral-5-Flash-422B",
    "mistral-5-flash-422b": "Mistral-5-Flash-422B",
    "nemochonk-flash": "Mistral-5-Flash-422B",
    "nemochonk_flash": "Mistral-5-Flash-422B",
    "muse-glimmer-30b": "Muse-Glimmer-1.5-30B",
    "muse_glimmer_30b": "Muse-Glimmer-1.5-30B",
    "muse-glimmer-1.5-30b": "Muse-Glimmer-1.5-30B",
    "muse-glimmer": "Muse-Glimmer-1.5-30B",
    "muse_glimmer": "Muse-Glimmer-1.5-30B",
    "ling-3.3-flash": "Ling-3.3-flash",
    "ling_3.3_flash": "Ling-3.3-flash",
    "ling3.3-flash": "Ling-3.3-flash",
    "ling33": "Ling-3.3-flash",
    "ling3.3": "Ling-3.3-flash",
    "ling33-flash": "Ling-3.3-flash",
    "ling-33-flash": "Ling-3.3-flash",
    "ling33f": "Ling-3.3-flash",
    "hy41f": "Hy4.1-flash",
    "hy4.1-flash": "Hy4.1-flash",
    "hy41-flash": "Hy4.1-flash",
    "hy4_1_flash": "Hy4.1-flash",
    "hy4.1_flash": "Hy4.1-flash",
    "cascade3-30b": "Nemotron-Cascade-3-30B-A3B",
    "cascade3_30b": "Nemotron-Cascade-3-30B-A3B",
    "cascade-3-30b": "Nemotron-Cascade-3-30B-A3B",
    "nemotron-cascade-3-30b": "Nemotron-Cascade-3-30B-A3B",
    "nemotron-labs-cascade-3-30b-a3b": "Nemotron-Cascade-3-30B-A3B",
}

SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

# Always scrub machine paths, internal host IPs, emails, secret-like tokens, underscore internal hosts, and em/en dashes
class _TokenMatch:
    __slots__ = ("_val",)

    def __init__(self, val: str) -> None:
        self._val = val

    def group(self, idx: int = 0) -> str:
        if idx == 0:
            return self._val
        raise IndexError(idx)


class _HashedTokenMatcher:
    """SHA-256 prefix token matcher providing a `.search()` API without embedding restricted terms."""

    def __init__(
        self,
        *,
        exact_hashes: frozenset[str] = frozenset(),
        substr_hashes: dict[int, frozenset[str]] | None = None,
        extra_re: re.Pattern[str] | None = None,
    ) -> None:
        self._exact_hashes = exact_hashes
        self._substr_hashes = substr_hashes or {}
        self._extra_re = extra_re

    @staticmethod
    def _h(s: str) -> str:
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    def search(self, text: str) -> Any:
        if not text:
            return None
        if self._extra_re is not None:
            m = self._extra_re.search(text)
            if m is not None:
                return m
        low = text.lower()
        seen: set[str] = set()
        if self._exact_hashes:
            for tok in re.findall(r"[a-z0-9_]+", low):
                if tok not in seen:
                    seen.add(tok)
                    if self._h(tok) in self._exact_hashes:
                        return _TokenMatch(tok)
            for tok in re.findall(r"[a-z0-9]+", low):
                if tok not in seen:
                    seen.add(tok)
                    if self._h(tok) in self._exact_hashes:
                        return _TokenMatch(tok)
            for tok in re.findall(r"[a-z0-9%]+(?:[-_][a-z0-9]+)+", low):
                if tok not in seen:
                    seen.add(tok)
                    if self._h(tok) in self._exact_hashes:
                        return _TokenMatch(tok)
        if self._substr_hashes:
            min_len = min(self._substr_hashes)
            spans = set(re.findall(r"[a-z0-9_%-]+", low))
            for span in spans:
                slen = len(span)
                if slen < min_len:
                    continue
                for length, hset in self._substr_hashes.items():
                    if slen < length:
                        continue
                    for idx in range(slen - length + 1):
                        sub = span[idx : idx + length]
                        if self._h(sub) in hset:
                            return _TokenMatch(sub)
        return None


_ALWAYS_GENERIC_RE = re.compile(
    r"(/home/[a-zA-Z0-9_.-]+"
    r"|/Users/[a-zA-Z0-9_.-]+"
    r"|/(?:root|mnt|srv|var|opt|tmp)/[a-zA-Z0-9_.-]+"
    r"|[A-Za-z]:\\Users\\[a-zA-Z0-9_.-]+"
    r"|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"
    r"|\b192\.168\.\d{1,3}\.\d{1,3}\b"
    r"|\b10\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
    r"|\b172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
    r"|ts\.net"
    r"|(?:https?|ssh|tcp|udp|ws|wss)://[A-Za-z0-9@._-]*_[A-Za-z0-9_.:-]+"
    r"|\b[A-Za-z0-9-]+_[A-Za-z0-9_-]+\.(?:local|internal|lan|corp|home|tailnet|example|test|invalid)\b"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|AKIA[0-9A-Z]{16}"
    r"|\bsk-[A-Za-z0-9_-]{20,}"
    r"|\bghp_[A-Za-z0-9]{30,}"
    r"|\bhf_[A-Za-z0-9]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|Bearer\s+[A-Za-z0-9._\-]{20,}"
    r"|[\u2014\u2013])",
    re.IGNORECASE,
)

ALWAYS_FORBIDDEN_RE = _HashedTokenMatcher(
    exact_hashes=frozenset({'062d77e810f83f50', '12ef4bc86a88193a', '17f19d2197f3a4d5', '50c8d524b7106bc6', '5f2d108f32bc09a4', '64861a60a06cb0dc'}),
    substr_hashes={8: frozenset({'062d77e810f83f50', '50c8d524b7106bc6'}), 10: frozenset({'64861a60a06cb0dc'}), 12: frozenset({'12ef4bc86a88193a'}), 13: frozenset({'17f19d2197f3a4d5', '5f2d108f32bc09a4'})},
    extra_re=_ALWAYS_GENERIC_RE,
)
PUBLIC_FORBIDDEN_NO_FITQ_RE = _HashedTokenMatcher(
    exact_hashes=frozenset({'07064fce9800a844', '5fd3096cda3dcba7', '66c5c0d56b7eba77', '68aa68491fcfcd27', '6fcba5d96a4fadfd', '70bd19b2cbf58290', '750a8829e25944ef', '89581f17e55a7f5e', 'a339f5833c0794eb', 'aaeca3e8cd36a550', 'add92b9cde2bdbf3', 'ce910228ceb3e92c', 'cfe6a6676d638dfd', 'e00811bb53630e3b'}),
    substr_hashes={3: frozenset({'1290609a5d86c7df'}), 4: frozenset({'a783634a841de656'}), 5: frozenset({'49f715e10b7e9df6', '682b89c38a29891c', '6fee0d2ebe430824', 'c83e17fd1ff1395b', 'e008883cd12a9b50'}), 6: frozenset({'0114cd06b703112f', '5bc36861d0b356b2', '6d03a5e0e5284d1c', 'e26ac04e54865a46'}), 7: frozenset({'ebf49668fbeae8c9'}), 8: frozenset({'4299956a711a3236'}), 9: frozenset({'fd212197f6e1203a'}), 10: frozenset({'7f871cbf905f6e0c', '97dec99a6fb59e15', 'ef8c58fb10c17183'}), 11: frozenset({'005c77f81c579df0', '0ad4a72bb4b0c56d', '4ac40bffc69e2b3b', 'a519d1d54da5a657'})},
    extra_re=re.compile(r"\bc\d{3}\b", re.IGNORECASE),
)
PUBLIC_FORBIDDEN_RE = _HashedTokenMatcher(
    exact_hashes=frozenset({'07064fce9800a844', '5fd3096cda3dcba7', '66c5c0d56b7eba77', '68aa68491fcfcd27', '6b1af2018c379ac7', '6fcba5d96a4fadfd', '70bd19b2cbf58290', '750a8829e25944ef', '89581f17e55a7f5e', 'a339f5833c0794eb', 'aaeca3e8cd36a550', 'add92b9cde2bdbf3', 'bf90a1733ef80470', 'ce910228ceb3e92c', 'cfe6a6676d638dfd', 'ddd6087a40ac1ff8', 'e00811bb53630e3b', 'f64d47dfab9d1f5e'}),
    substr_hashes={3: frozenset({'1290609a5d86c7df'}), 4: frozenset({'a783634a841de656'}), 5: frozenset({'49f715e10b7e9df6', '682b89c38a29891c', '6fee0d2ebe430824', 'c83e17fd1ff1395b', 'e008883cd12a9b50'}), 6: frozenset({'0114cd06b703112f', '5bc36861d0b356b2', '6d03a5e0e5284d1c', 'e26ac04e54865a46'}), 7: frozenset({'ebf49668fbeae8c9'}), 8: frozenset({'4299956a711a3236'}), 9: frozenset({'fd212197f6e1203a'}), 10: frozenset({'7f871cbf905f6e0c', '97dec99a6fb59e15', 'ef8c58fb10c17183'}), 11: frozenset({'005c77f81c579df0', '0ad4a72bb4b0c56d', '4ac40bffc69e2b3b', 'a519d1d54da5a657'})},
    extra_re=re.compile(r"\bc\d{3}\b", re.IGNORECASE),
)
_INTERNAL_PRIVATE_ARM_RE = _HashedTokenMatcher(
    substr_hashes={3: frozenset({'1290609a5d86c7df'}), 4: frozenset({'5fd3096cda3dcba7', 'a783634a841de656', 'cfe6a6676d638dfd'}), 5: frozenset({'49f715e10b7e9df6', '682b89c38a29891c', '6fee0d2ebe430824'}), 6: frozenset({'5bc36861d0b356b2', '6d03a5e0e5284d1c', 'e26ac04e54865a46'}), 7: frozenset({'ebf49668fbeae8c9'}), 10: frozenset({'ef8c58fb10c17183'}), 11: frozenset({'005c77f81c579df0', '4ac40bffc69e2b3b'})},
)
FITQ_ARM_RE = _HashedTokenMatcher(
    substr_hashes={3: frozenset({'f64d47dfab9d1f5e'}), 4: frozenset({'6b1af2018c379ac7'})},
)
PRIVATE_ARM_RE = _HashedTokenMatcher(
    substr_hashes={3: frozenset({'1290609a5d86c7df', 'f64d47dfab9d1f5e'}), 4: frozenset({'5fd3096cda3dcba7', '6b1af2018c379ac7', 'a783634a841de656', 'cfe6a6676d638dfd'}), 5: frozenset({'49f715e10b7e9df6', '682b89c38a29891c', '6fee0d2ebe430824'}), 6: frozenset({'5bc36861d0b356b2', '6d03a5e0e5284d1c', 'e26ac04e54865a46'}), 7: frozenset({'ebf49668fbeae8c9'}), 10: frozenset({'ef8c58fb10c17183'}), 11: frozenset({'005c77f81c579df0', '4ac40bffc69e2b3b'})},
)

PUBLIC_THIRD_PARTY_FITQ_REPOS: frozenset[str] = frozenset(
    {
        "morrowmake/qwen4-35b-a3b-fitq-5.00bpw-morrowmake",
        "morrowmake/qwen4-35b-a3b-fitq-3.20bpw-morrowmake",
        "morrowmake/qwen4-35b-a3b-fitq2-1.75bpw",
        "morrowmake/qwen4-35b-a3b-fitq2-2.75bpw",
        "morrowmake/qwen4-35b-a3b-fitq2-3.75bpw",
        "radbrad86/qwen4-35b-a3b-fitq-3.50bpw-alphacentauri",
        "launch80/qwen4-35b-a3b-fitq",
        "aktor-lab/qwen4-35b-a3b-fitq-4.00bpw",
        "peasantsmith/qwen4-35b-a3b-fitq",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitqp-k2-mc",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitqp-k3-mc",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitqp-k4-mc",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitq2-4bpw",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitq2-k3.5",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitq2-3bpw",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitq2-k3-cal-v5",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitq2-1.5bpw",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitq2-k1.25",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitq2-0.75bpw",
        "wrldsuksgo2mars/qwen4-35b-a3b-fitq2-k0.5",
        "wrldsuksgo2mars/glm-5.3-flash-fitq2-4bpw-auto",
        "adrienbrault/deepseek-v4.1-flash-1214-fitq-3.0bpw",
        "mountains11/glm-5.3-fitq-3bpw",
        "wrldsuksgo2mars/glm-5.3-flash-fitqp-k4-mc",
        "wrldsuksgo2mars/glm-5.3-flash-fitq2-4bpw-cal-v5",
        "wrldsuksgo2mars/glm-5.3-flash-fitq2-4bpw-auto",
        "wrldsuksgo2mars/muse-glimmer-1.5-30b-fitq2-k6",
        "oxil-engine/nemochonk-nano-95b-a7b-oxil-q2.5-fitq-mtp",
        "bobclawblaw/qwen4-35b-a3b-fitq2-4bpw",
        "bobclawblaw/qwen4-35b-a3b-fitq2-3bpw-mixed",
        "bobclawblaw/qwen4-35b-a3b-fitq2-3bpw-ios",
        "abliter8-ai/mistral5-nemochonk-nano-fitq2-3.15bpw",
        "abliter8-ai/mistral5-nemochonk-nano-fitq2-1.9bpw",
        "bobmaster/muse-glimmer-1.5-30b-fitq-3.80bpw-16gb",
        "pora1245/muse-glimmer-1.5-30b-fitq-lightning",
        "morrowmake/deepseek-v4.1-flash-1214-fitq2-2.60bpw",
        "0xwhitemage/qwen4-35b-a3b-kearuga-fitq2-5.7bpw",
        "wrldsuksgo2mars/glm-5.4-fitq2-k3",
        "wrldsuksgo2mars/glm-5.4-fitq2-k4",
        "wrldsuksgo2mars/glm-5.4-fitq2-3.25bpw",
        "wrldsuksgo2mars/glm-5.4-fitq2-2bpw",
        "wrldsuksgo2mars/nemochonk-flash-422b-a24b-preview-fitq2-2.75bpw",
        "wrldsuksgo2mars/nemochonk-flash-422b-a24b-preview-fitq2-3.4bpw-no-zeros",
        "wrldsuksgo2mars/ling-3.3-flash-fitq2-2bpw",
        "wrldsuksgo2mars/ling-3.3-flash-fitq2-4bpw",
        "wrldsuksgo2mars/hy4.1-flash-fitq2-4bpw-cal-v5",
        "wrldsuksgo2mars/nemochonk-nano-95b-a7b-preview-fitq2-2.8bpw-auto",
    }
)
_HF_OWNER_REPO_RE = re.compile(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$")
_CATALOG_FITQ_CACHE: frozenset[str] | None = None

_LEGACY_SCRATCH_ARM_RE = re.compile(r"(?:baseline|-base\b)", re.IGNORECASE)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"


def _normalize_hf_repo_id(hf_repo: str | None) -> str:
    raw = str(hf_repo or "").strip()
    if "@" in raw:
        raw = raw.split("@", 1)[0].strip()
    return raw.lower()


def _load_catalog_third_party_fitq_repos() -> frozenset[str]:
    global _CATALOG_FITQ_CACHE
    if _CATALOG_FITQ_CACHE is not None:
        return _CATALOG_FITQ_CACHE
    found: set[str] = set()
    cat_path = DEFAULT_RESULTS_DIR / "quantmark_top10x20_catalog.json"
    try:
        if cat_path.is_file():
            data = json.loads(cat_path.read_text(encoding="utf-8"))
            for m in data.get("models") or []:
                for q in (m.get("quants") or m.get("repos") or m.get("verified_repos") or []):
                    if not isinstance(q, dict):
                        continue
                    repo = _normalize_hf_repo_id(q.get("hf_repo") or q.get("repo") or q.get("id"))
                    fmt = str(q.get("format") or "")
                    if not repo or not _HF_OWNER_REPO_RE.match(repo):
                        continue
                    owner = repo.split("/", 1)[0]
                    if owner.startswith("kindling"):
                        continue
                    if FITQ_ARM_RE.search(f"{repo} {fmt}"):
                        found.add(repo)
    except Exception:
        pass
    _CATALOG_FITQ_CACHE = frozenset(found)
    return _CATALOG_FITQ_CACHE


def is_allowed_public_fitq_repo(hf_repo: str | None) -> bool:
    """Return True iff `hf_repo` is an explicitly verified public third-party HF FITQ/FITQ2/FTQ repo."""
    repo = _normalize_hf_repo_id(hf_repo)
    if not repo or not _HF_OWNER_REPO_RE.match(repo):
        return False
    owner = repo.split("/", 1)[0]
    if owner.startswith("kindling"):
        return False
    return repo in PUBLIC_THIRD_PARTY_FITQ_REPOS or repo in _load_catalog_third_party_fitq_repos()


is_whitelisted_public_fitq_repo = is_allowed_public_fitq_repo


def sup(n: int) -> str:
    return str(n).translate(SUPERSCRIPTS)


def safe_text(s: str) -> str:
    s = str(s).replace("—", "-").replace("–", "-")
    return "".join(c if c >= " " and c != "\x7f" else " " for c in s)


def fidelity_from_kl(kl: float | None) -> float | None:
    if kl is None:
        return None
    if isinstance(kl, bool):
        raise ValueError(f"KL must be numeric, got bool: {kl!r}")
    fv = float(kl)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"KL must be finite and >= 0, got {kl!r}")
    return 100.0 * math.exp(-fv)


def readiness_tier_from_kl(kl: float) -> str:
    if kl <= 0.05:
        return "GOOD"
    if kl <= 0.10:
        return "AMBER"
    return "WARNING"


def benchmax_ansi_color(status: str | None) -> str:
    """Map canonical Benchmax status to ANSI color code (ALARM/FLAG red, WATCH amber, OK green, BASE gold)."""
    st = str(status or "N/A").strip().upper()
    if st == "OK":
        return GOOD
    if st in ("WATCH", "BASE"):
        return AMBER
    if st in ("ALARM", "FLAG", "FAIL", "ALERT"):
        return WARNING
    return MUTED


def _matches_extra_exclude(extra_exclude: Any, blob: str) -> bool:
    if extra_exclude is None:
        return False
    if isinstance(extra_exclude, re.Pattern):
        return bool(extra_exclude.search(blob))
    if isinstance(extra_exclude, str):
        return bool(extra_exclude and re.search(extra_exclude, blob, re.IGNORECASE))
    for pat in extra_exclude:
        if isinstance(pat, re.Pattern):
            if pat.search(blob):
                return True
        elif pat and re.search(str(pat), blob, re.IGNORECASE):
            return True
    return False


def is_private_arm(
    arm_name: str,
    fmt: str = "",
    visibility: str | None = None,
    extra_exclude: re.Pattern[str] | str | tuple[str, ...] | list[str] | None = None,
    hf_repo: str = "",
) -> bool:
    """Gate public inclusion on `run_meta.visibility` while enforcing hard internal R&D bans.

    Community providers (Unsloth, AtomicChat, ISTA GSQ-RCO, Bartowski, NVFP4, EXL3,
    DwarfStar, EXLR8) pass when `visibility` is not private/hidden/internal. Public
    third-party HuggingFace FITQ/FITQ2/FTQ repos pass ONLY when `hf_repo` matches the verified
    third-party allowlist (`is_allowed_public_fitq_repo`). Internal unpublished R&D terms and
    any local/unreleased FITQ experiments are always excluded regardless of `visibility`.
    """
    vis = str(visibility).strip().lower() if visibility is not None else ""
    if vis in ("private", "internal", "hidden"):
        return True
    blob = f"{arm_name} {fmt} {hf_repo}"
    if _matches_extra_exclude(extra_exclude, blob):
        return True
    if _INTERNAL_PRIVATE_ARM_RE.search(blob):
        return True
    if FITQ_ARM_RE.search(blob) and not is_allowed_public_fitq_repo(hf_repo):
        return True
    if vis != "public" and _LEGACY_SCRATCH_ARM_RE.search(blob):
        return True
    return False


_PUBLIC_MANIFEST_REF_RE = re.compile(r"exlr8-manifest-[a-z0-9-]+\.json", re.IGNORECASE)
_ALLOWED_PUBLIC_MANIFEST_HASHES = frozenset({"5679a1e068941bfb", "315b9daf529e21ae", "7ccd39b5dbb2452c"})


def _strip_allowed_public_manifest_refs(text: str) -> str:
    return _PUBLIC_MANIFEST_REF_RE.sub(
        lambda m: "" if hashlib.sha256(m.group(0).lower().encode("utf-8")).hexdigest()[:16] in _ALLOWED_PUBLIC_MANIFEST_HASHES else m.group(0),
        text,
    )


def assert_clean(
    text: str,
    public: bool = False,
    where: str = "card",
    allow_public_fitq: bool = False,
) -> None:
    plain = _strip_allowed_public_manifest_refs(ANSI_RE.sub("", text))
    m = ALWAYS_FORBIDDEN_RE.search(plain)
    if m:
        raise ValueError(f"Hygiene scrub violation in {where}: matched {m.group(0)!r}")
    if public:
        pat = PUBLIC_FORBIDDEN_NO_FITQ_RE if allow_public_fitq else PUBLIC_FORBIDDEN_RE
        m2 = pat.search(plain)
        if m2:
            raise ValueError(f"Public scrub violation in {where}: matched {m2.group(0)!r}")


def strip_png_bytes(data: bytes) -> bytes:
    if not data.startswith(PNG_SIG):
        raise ValueError("Not a PNG image")
    out = bytearray(PNG_SIG)
    pos = len(PNG_SIG)
    seen_ihdr = False
    seen_iend = False
    while pos + 12 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos : pos + 8])
        end_pos = pos + 12 + length
        if end_pos > len(data):
            raise ValueError(f"Truncated PNG chunk {kind!r} at offset {pos}")
        body = data[pos + 8 : pos + 8 + length]
        pos = end_pos
        if not seen_ihdr:
            if kind != b"IHDR":
                raise ValueError(f"PNG must start with IHDR, got {kind!r}")
            seen_ihdr = True
        if kind in PNG_CHUNKS_OK:
            crc = zlib.crc32(kind + body) & 0xFFFFFFFF
            out.extend(struct.pack(">I", length) + kind + body + struct.pack(">I", crc))
        if kind == b"IEND":
            seen_iend = True
            break  # Strictly drop ALL trailing bytes or rogue chunks after IEND
    if not seen_ihdr or not seen_iend:
        raise ValueError("Malformed PNG: missing IHDR or IEND chunk")
    return bytes(out)


def verify_clean_png_bytes(data: bytes) -> list[str]:
    """Verify PNG structure: valid signature, CRCs, allowlisted chunks only, IHDR first, IEND last, zero trailing bytes."""
    errs: list[str] = []
    if not data.startswith(PNG_SIG):
        return ["Invalid PNG signature"]
    pos = len(PNG_SIG)
    idx = 0
    seen_iend = False
    while pos < len(data):
        if seen_iend:
            errs.append(f"Trailing bytes after IEND ({len(data) - pos} B)")
            break
        if pos + 12 > len(data):
            errs.append(f"Truncated PNG chunk header at offset {pos}")
            break
        length, kind = struct.unpack(">I4s", data[pos : pos + 8])
        end_pos = pos + 12 + length
        if end_pos > len(data):
            errs.append(f"Truncated PNG chunk {kind!r} at offset {pos}")
            break
        body = data[pos + 8 : pos + 8 + length]
        got_crc = struct.unpack(">I", data[pos + 8 + length : end_pos])[0]
        exp_crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        if got_crc != exp_crc:
            errs.append(f"CRC mismatch on chunk {kind!r}")
        if idx == 0 and kind != b"IHDR":
            errs.append(f"First chunk must be IHDR, got {kind!r}")
        if kind not in PNG_CHUNKS_OK:
            errs.append(f"Disallowed ancillary PNG chunk {kind!r}")
        if kind == b"IEND":
            seen_iend = True
        pos = end_pos
        idx += 1
    if not seen_iend:
        errs.append("Missing IEND chunk")
    return errs


def clean_family_display(raw_family: str, teacher_id: str = "") -> str:
    key = (raw_family or "").strip().lower()
    if teacher_id:
        tlow = teacher_id.lower()
        if ("gemma-4" in tlow or "gemma4" in tlow) and "31b" in tlow:
            return "Gemma-4-31B"
        if ("gemma-4" in tlow or "gemma4" in tlow) and "26b" in tlow:
            return "Gemma-4-26B-A4B"
    if key in FAMILY_DISPLAY:
        return FAMILY_DISPLAY[key]
    if teacher_id:
        base = teacher_id.split("@")[0].split("/")[-1]
        if base:
            return safe_text(base)
    return safe_text(raw_family or "Model")


def clean_hardware_display(hw: str) -> str:
    s = (hw or "").strip()
    low = s.lower()
    if low in ("teacher-identity", "teacher_identity", "n/a (teacher identity)"):
        return "N/A (Teacher Identity)"
    if low in ("rtx5090-32g", "rtx5090", "rtx-5090"):
        return "RTX 5090 32GB"
    if "pro-6000" in low or "rtx6000" in low or "96g" in low:
        return "RTX PRO 6000 96GB"
    if "spark" in low:
        return "DGX Spark"
    return safe_text(s) if s else ""


def _fmt_tokens_short(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _fmt_clean_run(tok: float | None) -> str | None:
    if tok is None or not math.isfinite(float(tok)) or float(tok) <= 0:
        return None
    v = float(tok)
    if v >= 10_000:
        return f"{v / 1000.0:.1f}Kt"
    if v >= 1_000:
        return f"{v:,.0f}t"
    return f"{v:.0f}t"


def _axis_fmt_kl(v: float) -> str:
    if abs(v) < 1e-9:
        return "0.00"
    if v >= 0.1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _load_json_opt(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _opt_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _req_finite_nonneg(v: Any, field: str, where: str) -> float:
    if v is None or isinstance(v, bool):
        raise ValueError(f"Missing or invalid {field} in {where}: {v!r}")
    try:
        fv = float(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric {field} in {where}: {v!r}") from exc
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"{field} must be finite and >= 0 in {where}, got {v!r}")
    return fv


def _opt_positive_strict(v: Any, field: str, where: str) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError(f"{field} must be numeric in {where}, got bool: {v!r}")
    try:
        fv = float(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric {field} in {where}: {v!r}") from exc
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{field} must be finite and > 0 in {where}, got {v!r}")
    return fv


def _opt_unit_rate_strict(v: Any, field: str, where: str) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError(f"{field} must be numeric in {where}, got bool: {v!r}")
    try:
        fv = float(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric {field} in {where}: {v!r}") from exc
    if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
        raise ValueError(f"{field} must be in [0, 1] in {where}, got {v!r}")
    return fv


def validate_bpw_consistency(
    eff_bpw: float | None,
    active_weight_bytes: float | None,
    total_params: float | None,
    *,
    where: str = "",
    tol: float = 0.01,
    strict: bool = True,
) -> tuple[str, float | None, float | None]:
    """Check supplied `effective_bpw` against `8 * active_weight_bytes / total_params`.

    Returns `(status, computed_bpw, abs_delta)` where status is one of
    `'consistent'`, `'mismatch'`, `'derived'`, or `'unchecked'`.
    Raises ValueError on mismatch (> tol) when `strict=True`.
    """
    if active_weight_bytes is not None and total_params is not None and active_weight_bytes > 0 and total_params > 0:
        calc_bpw = (8.0 * float(active_weight_bytes)) / float(total_params)
        if eff_bpw is None:
            return "derived", calc_bpw, 0.0
        delta = abs(float(eff_bpw) - calc_bpw)
        if delta > tol:
            if strict:
                raise ValueError(
                    f"Contradictory effective_bpw in {where or 'arm'}: supplied={eff_bpw:.4f} vs "
                    f"8*active_weight_bytes/total_params={calc_bpw:.4f} (abs diff {delta:.4f} > {tol})"
                )
            return "mismatch", calc_bpw, delta
        return "consistent", calc_bpw, delta
    return ("unchecked" if eff_bpw is not None else "missing"), None, None


def extract_footprint_scopes(meta: dict[str, Any], where: str = "") -> tuple[str, dict[str, dict[str, float | None]]]:
    """Extract footprint scope ('full' vs 'decoder_only') and optional dual-scope breakdown (e.g. DS4.1 w/ Engram)."""
    raw_scope = str(meta.get("footprint_scope") or "").strip().lower()
    scopes_in = meta.get("footprint_scopes")
    scopes: dict[str, dict[str, float | None]] = {}
    if isinstance(scopes_in, dict):
        for sk in ("decoder_only", "full_with_engram"):
            entry = scopes_in.get(sk)
            if isinstance(entry, dict):
                gib = _opt_positive_strict(entry.get("disk_size_gib"), f"footprint_scopes.{sk}.disk_size_gib", where)
                bpw = _opt_positive_strict(entry.get("effective_bpw"), f"footprint_scopes.{sk}.effective_bpw", where)
                if gib is not None or bpw is not None:
                    scopes[sk] = {"disk_size_gib": gib, "effective_bpw": bpw}

    full_eng_gib = _opt_positive_strict(meta.get("full_with_engram_gib"), "full_with_engram_gib", where)
    full_eng_bpw = _opt_positive_strict(meta.get("full_with_engram_bpw"), "full_with_engram_bpw", where)
    dec_gib = _opt_positive_strict(meta.get("decoder_only_gib"), "decoder_only_gib", where)
    dec_bpw = _opt_positive_strict(meta.get("decoder_only_bpw"), "decoder_only_bpw", where)
    engram_bytes = _opt_positive_strict(meta.get("engram_bytes"), "engram_bytes", where)
    engram_params = _opt_positive_strict(meta.get("engram_params"), "engram_params", where)
    awb = _opt_positive_strict(meta.get("active_weight_bytes"), "active_weight_bytes", where)
    tp = _opt_positive_strict(meta.get("total_params"), "total_params", where)

    if "decoder_only" not in scopes and (dec_gib is not None or dec_bpw is not None or raw_scope == "decoder_only"):
        base_gib = dec_gib if dec_gib is not None else _opt_positive_strict(meta.get("disk_size_gib"), "disk_size_gib", where)
        base_bpw = dec_bpw if dec_bpw is not None else _opt_positive_strict(meta.get("effective_bpw"), "effective_bpw", where)
        if base_gib is not None or base_bpw is not None:
            scopes["decoder_only"] = {"disk_size_gib": base_gib, "effective_bpw": base_bpw}

    if "full_with_engram" not in scopes:
        if full_eng_gib is not None or full_eng_bpw is not None:
            scopes["full_with_engram"] = {"disk_size_gib": full_eng_gib, "effective_bpw": full_eng_bpw}
        elif engram_bytes is not None and awb is not None:
            tot_bytes = awb + engram_bytes
            tot_gib = tot_bytes / float(2**30)
            tot_bpw = (8.0 * tot_bytes / (tp + engram_params)) if (tp is not None and engram_params is not None) else None
            scopes["full_with_engram"] = {"disk_size_gib": tot_gib, "effective_bpw": tot_bpw}

    if not raw_scope:
        raw_scope = "decoder_only" if ("full_with_engram" in scopes) else "full"
    return raw_scope, scopes


def extract_pack_hashes(
    summary: dict[str, Any],
    meta: dict[str, Any],
    detail_json: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Return `(pack_sha256, fast_pack_sha256, procedural_pack_sha256)` checking nested bindings."""
    pdb = summary.get("packed_dir_binding") if isinstance(summary.get("packed_dir_binding"), dict) else {}
    fcb = summary.get("fast_core_binding") if isinstance(summary.get("fast_core_binding"), dict) else {}
    prb = summary.get("procedural_binding") if isinstance(summary.get("procedural_binding"), dict) else {}
    full_blk = summary.get("full_release") if isinstance(summary.get("full_release"), dict) else {}
    fast_blk = summary.get("fast_core") if isinstance(summary.get("fast_core"), dict) else {}
    proc_blk = summary.get("procedural") if isinstance(summary.get("procedural"), dict) else {}

    pack_sha = str(
        summary.get("pack_sha256")
        or pdb.get("pack_sha256")
        or full_blk.get("pack_sha256")
        or fcb.get("pack_sha256")
        or fast_blk.get("pack_sha256")
        or (detail_json or {}).get("pack_sha256")
        or meta.get("pack_sha256")
        or ""
    ).strip()
    fast_sha = str(
        fcb.get("pack_sha256")
        or fast_blk.get("pack_sha256")
        or ""
    ).strip()
    proc_sha = str(
        prb.get("pack_sha256")
        or proc_blk.get("pack_sha256")
        or ""
    ).strip()
    return pack_sha, fast_sha, proc_sha


def _extract_beta_ctx_scalar(raw: Any) -> tuple[float | None, str | None]:
    """Extract normalized fractional `(beta_ctx_ratio, status)` from v1.0 dict or float."""
    if raw is None:
        return None, None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        fv = float(raw)
        return (fv if math.isfinite(fv) else None), None
    if isinstance(raw, dict):
        ratio = _opt_float(raw.get("ratio"))
        if ratio is None:
            rp = _opt_float(raw.get("ratio_pct"))
            if rp is not None:
                ratio = rp / 100.0
        if ratio is None:
            ratio = _opt_float(raw.get("doubling_slope"))
        status = str(raw.get("status")).upper() if raw.get("status") else None
        return ratio, status
    return None, None


def _format_beta_ctx(val: float | None, status: str | None = None) -> str | None:
    if val is None or not math.isfinite(val):
        return None
    # Contract ratio is ALWAYS a fractional drift (e.g. -0.0037 -> -0.37%, 3.0 -> +300.00%)
    pct = val * 100.0
    base = f"{pct:+.2f}%"
    if status:
        return f"{base} ({status})"
    return f"{base} (UNGRADED)"


def _parse_teacher_short(meta: dict[str, Any]) -> str | None:
    repo = str(meta.get("teacher_repo") or "").strip()
    rev = str(meta.get("teacher_revision") or "").strip()
    src_dtype = str(meta.get("teacher_source_checkpoint_dtype") or "").strip().upper()
    comp_dtype = str(meta.get("teacher_compute_dtype") or meta.get("teacher_dtype") or "").strip().upper()
    if not repo:
        tid = str(meta.get("teacher_id") or "").strip()
        if "@" in tid:
            repo, rev_part = tid.split("@", 1)
            if not rev:
                rev = rev_part.strip()
        else:
            repo = tid
    if not repo:
        return None
    if not src_dtype:
        fam_hint = str(meta.get("family") or "").strip().lower()
        repo_l = repo.lower()
        if fam_hint == "ds41" or "deepseek-v4.1-flash" in repo_l:
            src_dtype = "FP8/FP4"
        elif fam_hint == "mistral5-nano" or "nemochonk-nano" in repo_l:
            src_dtype = "FP8/MXFP4"
        elif fam_hint == "mistral5-flash" or "nemochonk-flash" in repo_l:
            src_dtype = "BF16/MXFP4"
        elif fam_hint == "ling-3.3-flash" or "ling-3.3-flash" in repo_l:
            src_dtype = "FP8"
    short = repo.split("/")[-1]
    parts = [safe_text(short)]
    if src_dtype and comp_dtype and src_dtype != comp_dtype:
        parts.append(f"{safe_text(src_dtype)} ({safe_text(comp_dtype)} compute)")
    elif src_dtype:
        parts.append(safe_text(src_dtype))
    elif comp_dtype:
        parts.append(safe_text(comp_dtype))
    if rev:
        parts.append(f"@{safe_text(rev[:8])}")
    return " ".join(parts)


def find_matching_compare(
    arm_dir: Path,
    arm_name: str,
    macro_kl: float | None,
) -> tuple[str, dict[str, Any]] | None:
    """Find a compare_*.json in arm_dir.parent whose candidate matches this arm.

    Prefers explicit v1.0 `candidate_meta.arm` matching; falls back to exact KL matching for v0.
    """
    parent = arm_dir.parent
    if not parent.is_dir():
        return None
    fallback: tuple[str, dict[str, Any]] | None = None
    for cp in sorted(parent.glob("compare_*.json")):
        try:
            cd = json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            continue
        cmeta = cd.get("candidate_meta") or {}
        if isinstance(cmeta, dict) and cmeta.get("arm"):
            if str(cmeta["arm"]).strip() in (arm_name, arm_dir.name):
                return cp.stem, cd
            continue
        if macro_kl is not None and fallback is None:
            cand_kl = (cd.get("macro_all") or {}).get("cand_macro_kl")
            if cand_kl is not None and abs(float(cand_kl) - float(macro_kl)) < 1e-9:
                fallback = (cp.stem, cd)
    return fallback


def compute_worst_domain_floor(
    domain_rows: list[dict[str, Any]],
    macro_all_kl: float,
    raw_floor: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Normalize v1.0 `worst_domain_floor` or derive it cleanly from `domain_rows`.

    Always computes the true ratio `floor_ratio = worst_domain_kl / macro_all_kl`
    and keeps `spread_vs_macro = worst_domain_kl - macro_all_kl` as the nat difference.
    """
    if isinstance(raw_floor, dict) and raw_floor.get("mean_kl") is not None:
        dom = str(raw_floor.get("domain") or "")
        mkl = _req_finite_nonneg(raw_floor["mean_kl"], "worst_domain_floor.mean_kl", "floor")
        fid = _opt_float(raw_floor.get("fidelity_pct"))
        if fid is None:
            fid = fidelity_from_kl(mkl)
        ratio = (mkl / macro_all_kl) if macro_all_kl > 1e-12 else None
        spread_diff = mkl - macro_all_kl
        return {
            "domain": dom,
            "label": DOMAIN_LABELS.get(dom, dom.replace("canary_", "").replace("_", " ").title() or "Worst"),
            "mean_kl": mkl,
            "fidelity_pct": fid,
            "floor_ratio": ratio,
            "spread_vs_macro": spread_diff,
        }
    if not domain_rows:
        return None
    worst = max(domain_rows, key=lambda r: (r["mean_kl"], r["domain"]))
    mkl = float(worst["mean_kl"])
    return {
        "domain": worst["domain"],
        "label": worst["label"],
        "mean_kl": mkl,
        "fidelity_pct": fidelity_from_kl(mkl),
        "floor_ratio": (mkl / macro_all_kl) if macro_all_kl > 1e-12 else None,
        "spread_vs_macro": mkl - macro_all_kl,
    }


def compute_use_case_pills(
    by_dom: dict[str, Any],
    by_slice: dict[str, Any],
    by_pos: dict[str, Any],
    raw_pills: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build 5 compact Use-Case Readiness pills: CODE, AGENT, LONG, REASON, PROSE.

    Uses v1.0 `use_case_pills` entries when provided and falls back cleanly to worst-constituent
    max-KL from `by_domain`/`by_slice`/`by_pos_bucket` so v0 summaries light up automatically.
    """
    raw = raw_pills if isinstance(raw_pills, dict) else {}

    def _from_raw(key: str) -> dict[str, Any] | None:
        entry = raw.get(key)
        if not isinstance(entry, dict):
            return None
        mkl = _opt_float(entry.get("mean_kl"))
        fid = _opt_float(entry.get("fidelity_pct"))
        if mkl is None and fid is None:
            return None
        if fid is None and mkl is not None:
            fid = fidelity_from_kl(mkl)
        tier = str(entry.get("tier") or "").upper()
        if tier not in ("GOOD", "AMBER", "WARNING"):
            tier = readiness_tier_from_kl(mkl if mkl is not None else 0.0)
        return {"key": key, "mean_kl": mkl, "fidelity_pct": fid, "tier": tier}

    def _worst_kl(vals: list[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return max(clean) if clean else None

    def _dom_kl(d: str) -> float | None:
        info = by_dom.get(d)
        return _opt_float(info.get("mean_kl")) if isinstance(info, dict) else None

    def _slice_kl(s: str) -> float | None:
        info = by_slice.get(s)
        return _opt_float(info.get("mean_kl")) if isinstance(info, dict) else None

    def _pos_kl(p: str) -> float | None:
        info = by_pos.get(p)
        return _opt_float(info.get("mean_kl")) if isinstance(info, dict) else None

    fallback_kls = {
        "CODE": _dom_kl("code"),
        "AGENT": _worst_kl([_dom_kl("agentic"), _dom_kl("realmark_sessions")]),
        "LONG": _worst_kl([_slice_kl("long_32k"), _pos_kl("8192_plus")]),
        "REASON": _dom_kl("reasoning"),
        "PROSE": _dom_kl("prose"),
    }

    pills: list[dict[str, Any]] = []
    for key in ("CODE", "AGENT", "LONG", "REASON", "PROSE"):
        item = _from_raw(key)
        if item is None:
            mkl = fallback_kls.get(key)
            if mkl is not None:
                item = {
                    "key": key,
                    "mean_kl": mkl,
                    "fidelity_pct": fidelity_from_kl(mkl),
                    "tier": readiness_tier_from_kl(mkl),
                }
        if item is not None:
            pills.append(item)

    # If a synthetic v1.0 summary omits PROSE but provides OOD_ML, include OOD_ML as the 5th pill
    if len(pills) < 5 and "OOD_ML" in raw and not any(p["key"] == "PROSE" for p in pills):
        ood = _from_raw("OOD_ML")
        if ood is not None:
            pills.append(ood)

    return pills


def infer_compare_slice(cd: dict[str, Any]) -> str | None:
    """Infer canonical compare slice ('fast' or 'full'), returning None on contradiction or unknown slice."""
    raw_slice = cd.get("slice")
    explicit: str | None = None
    if raw_slice is not None and str(raw_slice).strip():
        s = str(raw_slice).strip().lower()
        if s in ("fast", "fast_core"):
            explicit = "fast"
        elif s in ("full", "full_release"):
            explicit = "full"
        else:
            return None

    by_slice = cd.get("by_slice")
    inferred: str | None = None
    if isinstance(by_slice, dict) and by_slice:
        keys = {str(k).strip().lower() for k in by_slice.keys() if str(k).strip()}
        if keys == {"fast_core"}:
            inferred = "fast"
        elif keys & {"full_standard", "long_32k", "full_extension", "extended_core", "full_release"}:
            inferred = "full"
        else:
            return None

    if explicit is not None and inferred is not None and explicit != inferred:
        return None
    return explicit or inferred or "full"


def _resolve_arm_visibility_from_files(
    arm_dir: Path,
    summary: dict[str, Any],
    run_meta: dict[str, Any],
) -> tuple[bool, str | None, str]:
    """Evaluate unified 3-source visibility (run_meta, summary, summary.metadata) + arm/repo privacy rules."""
    meta = dict(summary.get("metadata") or {})
    meta.update({k: v for k, v in run_meta.items() if v is not None})
    arm_name = str(meta.get("arm") or arm_dir.name)
    fmt_raw = str(meta.get("format") or "quant")
    vis_sources = [
        run_meta.get("visibility"),
        summary.get("visibility"),
        (summary.get("metadata") or {}).get("visibility") if isinstance(summary.get("metadata"), dict) else None,
    ]
    vis_norm = [str(v).strip().lower() for v in vis_sources if v is not None and str(v).strip()]
    if any(v in ("private", "internal", "hidden") for v in vis_norm):
        raw_visibility: str | None = "private"
        visibility = "private"
    else:
        raw_visibility = next((v for v in vis_sources if v is not None and str(v).strip()), None)
        visibility = str(raw_visibility or "public").strip().lower()
    hf_repo_val = str(meta.get("model_id_or_path") or meta.get("hf_repo") or "")
    is_priv = (
        is_private_arm(arm_name, fmt_raw, visibility=raw_visibility, hf_repo=hf_repo_val)
        or is_private_arm(arm_dir.name, fmt_raw, visibility=raw_visibility, hf_repo=hf_repo_val)
    )
    return is_priv, raw_visibility, visibility


def _find_live_arm_dir(
    arm_dir: Path,
    compare_path: Path | None,
    target_label: str,
) -> Path | None:
    """Locate a live sibling arm directory matching target_label by directory name or recorded arm name."""
    if not target_label:
        return None
    target_norm = target_label.strip().lower()
    self_resolved = arm_dir.resolve()
    roots: list[Path] = []
    if compare_path is not None and compare_path.is_file():
        roots.append(compare_path.parent)
    if arm_dir.parent not in roots:
        roots.append(arm_dir.parent)

    seen_roots: set[Path] = set()
    candidates: list[Path] = []
    for root in roots:
        try:
            rr = root.resolve()
        except OSError:
            continue
        if rr in seen_roots or not rr.is_dir():
            continue
        seen_roots.add(rr)
        for child in sorted(rr.iterdir()):
            if not child.is_dir():
                continue
            try:
                if child.resolve() == self_resolved:
                    continue
            except OSError:
                continue
            if (child / "scores" / "summary.json").is_file():
                candidates.append(child)

    for cand in candidates:
        if cand.name == target_label or cand.name.lower() == target_norm:
            return cand
    for cand in candidates:
        rm = _load_json_opt(cand / "run_meta.json") or {}
        sm = _load_json_opt(cand / "scores" / "summary.json") or {}
        smeta = sm.get("metadata") if isinstance(sm.get("metadata"), dict) else {}
        for nm in (rm.get("arm"), smeta.get("arm")):
            if nm and str(nm).strip().lower() == target_norm:
                return cand
    return None


def load_arm_metrics(
    arm_dir: Path,
    prefer_slice: str = "auto",
    compare_path: Path | None = None,
    public: bool = False,
    strict_bpw: bool = True,
    benchmax_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and normalize all QuantMark v0/v1.0 metrics from a completed arm directory."""
    scores_dir = arm_dir / "scores"
    summary_path = scores_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing required scores/summary.json in {arm_dir}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_meta = _load_json_opt(arm_dir / "run_meta.json") or {}
    meta = dict(summary.get("metadata") or {})
    meta.update({k: v for k, v in run_meta.items() if v is not None})

    arm_name = str(meta.get("arm") or arm_dir.name)
    fmt_raw = str(meta.get("format") or "quant")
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
    hf_repo_val = str(meta.get("model_id_or_path") or meta.get("hf_repo") or "")

    # Unified public visibility enforcement (including summary-only private/hidden/internal arms)
    if public and (
        is_private_arm(arm_name, fmt_raw, visibility=raw_visibility, hf_repo=hf_repo_val)
        or is_private_arm(arm_dir.name, fmt_raw, visibility=raw_visibility, hf_repo=hf_repo_val)
    ):
        raise ValueError(f"Public card render refused for private/hidden arm: {arm_name!r}")

    has_full = isinstance(summary.get("full_release"), dict) and bool(summary["full_release"].get("by_domain"))
    has_fast = isinstance(summary.get("fast_core"), dict) and bool(summary["fast_core"].get("by_domain"))
    has_proc = isinstance(summary.get("procedural"), dict) and bool(summary["procedural"].get("by_domain"))

    if prefer_slice == "fast_core":
        if not has_fast:
            raise ValueError(f"Requested slice 'fast_core' not found in {summary_path}")
        active_key = "fast_core"
        is_fast = True
    elif prefer_slice == "full_release":
        if not has_full:
            raise ValueError(f"Requested slice 'full_release' not found in {summary_path}")
        active_key = "full_release"
        is_fast = False
    elif has_full:
        active_key = "full_release"
        is_fast = False
    elif has_fast:
        active_key = "fast_core"
        is_fast = True
    else:
        raise ValueError(f"No full_release or fast_core block found in {summary_path}")

    active = summary[active_key]
    full_blk = summary.get("full_release") or {}
    fast_blk = summary.get("fast_core") or {}
    proc_blk = summary.get("procedural") or {}

    family_raw = str(meta.get("family") or arm_name.split("-")[0])
    teacher_hint = str(meta.get("teacher_repo") or meta.get("teacher_id") or "")
    family_disp = clean_family_display(family_raw, teacher_hint)
    ple_mode = str(meta.get("ple_mode") or "")
    hw_raw = str(meta.get("hardware") or "")
    hw_disp = clean_hardware_display(hw_raw)

    where_arm = f"arm({arm_name})"
    # Footprint / BPW (strict positivity + consistency check against 8 * active_weight_bytes / total_params)
    eff_bpw = _opt_positive_strict(meta.get("effective_bpw"), "effective_bpw", where_arm)
    eff_bpw_wo = _opt_positive_strict(meta.get("effective_bpw_weights_only"), "effective_bpw_weights_only", where_arm)
    routed_bpw = _opt_positive_strict(meta.get("routed_bpw"), "routed_bpw", where_arm)
    disk_size_gib = _opt_positive_strict(meta.get("disk_size_gib"), "disk_size_gib", where_arm)
    awb = _opt_positive_strict(meta.get("active_weight_bytes"), "active_weight_bytes", where_arm)
    tp = _opt_positive_strict(meta.get("total_params"), "total_params", where_arm)
    if disk_size_gib is None and awb is not None:
        disk_size_gib = awb / float(2**30)

    bpw_status, bpw_computed, bpw_mismatch_delta = validate_bpw_consistency(
        eff_bpw,
        awb,
        tp,
        where=where_arm,
        strict=strict_bpw,
    )
    if eff_bpw is None and bpw_computed is not None:
        eff_bpw = bpw_computed

    footprint_scope, footprint_scopes = extract_footprint_scopes(meta, where=where_arm)

    # Benchmax alarm (prefer family-normalized DiD override from build_leaderboard when provided)
    bm = dict(active.get("benchmax_alarm") or {})
    bm_status = str(bm.get("status") or "N/A").upper()
    bm_ratio = _opt_float(bm.get("private_to_public_ratio"))
    bm_gap_pct = _opt_float(bm.get("gap_rel_pct"))
    if bm_gap_pct is None:
        bm_gap_pct = _opt_float(bm.get("did_rel_pp"))
    bm_ci95 = bm.get("ci95_rel_pct") or bm.get("ci95_did_rel_pp")
    bm_flagged = list(bm.get("flagged_domains") or [])
    bm_by_dom = dict(bm.get("by_domain_gap") or {})
    bm_did_pct: float | None = None
    bm_did_ci95: list[float] | None = None
    bm_anchor: str | None = None
    bm_mode: str = "single_arm"
    bm_is_anchor: bool = False
    if isinstance(benchmax_override, dict):
        if benchmax_override.get("benchmax_status"):
            bm_status = str(benchmax_override["benchmax_status"]).upper()
        if benchmax_override.get("benchmax_ratio") is not None:
            bm_ratio = _opt_float(benchmax_override.get("benchmax_ratio"))
        if benchmax_override.get("benchmax_gap_pct") is not None:
            bm_gap_pct = _opt_float(benchmax_override.get("benchmax_gap_pct"))
        if "benchmax_flagged" in benchmax_override and isinstance(benchmax_override["benchmax_flagged"], list):
            bm_flagged = list(benchmax_override["benchmax_flagged"])
        bm_did_pct = _opt_float(benchmax_override.get("benchmax_did_pct"))
        raw_dci = benchmax_override.get("benchmax_did_ci95_pct")
        if isinstance(raw_dci, list) and len(raw_dci) == 2:
            c0, c1 = _opt_float(raw_dci[0]), _opt_float(raw_dci[1])
            if c0 is not None and c1 is not None:
                bm_did_ci95 = [c0, c1]
        bm_anchor = str(benchmax_override.get("benchmax_anchor_label") or benchmax_override.get("benchmax_anchor") or "").strip() or None
        bm_mode = str(benchmax_override.get("benchmax_mode") or bm_mode)
        bm_is_anchor = bool(benchmax_override.get("benchmax_is_anchor", False))

    # Row-level distribution + pack_sha256 strictly for active_key (never substitute full_release for missing fast_core)
    detail_json = _load_json_opt(scores_dir / f"{active_key}.json")

    pack_sha, fast_pack_sha, proc_pack_sha = extract_pack_hashes(summary, meta, detail_json)

    rows_detail: list[dict[str, Any]] = []
    dom_row_kls: dict[str, list[float]] = {}
    if detail_json and detail_json.get("row_kl"):
        r_kls = detail_json.get("row_kl") or []
        n_rows_det = len(r_kls)
        raw_ids = detail_json.get("row_ids")
        r_ids = raw_ids if (isinstance(raw_ids, list) and len(raw_ids) == n_rows_det) else [f"row:{i}" for i in range(n_rows_det)]
        raw_doms = detail_json.get("row_domains")
        r_doms = raw_doms if (isinstance(raw_doms, list) and len(raw_doms) == n_rows_det) else ["unknown"] * n_rows_det
        # Fail-closed (C02): NEVER fabricate "public" tiers when row_tiers is missing or misaligned
        raw_tiers = detail_json.get("row_tiers")
        r_tiers = raw_tiers if (isinstance(raw_tiers, list) and len(raw_tiers) == n_rows_det) else ["unknown"] * n_rows_det
        raw_toks = detail_json.get("row_tokens")
        r_toks = raw_toks if (isinstance(raw_toks, list) and len(raw_toks) == n_rows_det) else [0] * n_rows_det
        raw_slices = detail_json.get("row_slices")
        r_slices = raw_slices if (isinstance(raw_slices, list) and len(raw_slices) == n_rows_det) else [active_key] * n_rows_det
        for i in range(len(r_kls)):
            kl_v = float(r_kls[i])
            if not math.isfinite(kl_v) or kl_v < 0.0:
                continue
            dom_k = str(r_doms[i])
            dom_row_kls.setdefault(dom_k, []).append(kl_v)
            rows_detail.append(
                {
                    "row_id": str(r_ids[i]),
                    "domain": dom_k,
                    "tier": str(r_tiers[i]),
                    "slice": str(r_slices[i]),
                    "tokens": int(r_toks[i]),
                    "kl": kl_v,
                }
            )

    sorted_row_kls = sorted(r["kl"] for r in rows_detail)
    row_p50 = _quantile(sorted_row_kls, 0.50) if sorted_row_kls else None
    row_p95 = _quantile(sorted_row_kls, 0.95) if sorted_row_kls else None
    row_p99 = _quantile(sorted_row_kls, 0.99) if sorted_row_kls else None
    row_max = sorted_row_kls[-1] if sorted_row_kls else None

    # Build 10-domain rows (6 Core + 4 Canary) with fail-closed KL validation
    by_dom = dict(active.get("by_domain") or {})
    ordered_doms = [d for d in DOMAIN_ORDER if d in by_dom] + [
        d for d in sorted(by_dom) if d not in DOMAIN_ORDER
    ]
    domain_rows: list[dict[str, Any]] = []
    for d in ordered_doms:
        info = by_dom[d]
        if not isinstance(info, dict):
            raise ValueError(f"by_domain[{d!r}] must be a dict in {where_arm}")
        gap_info = bm_by_dom.get(d) or {}
        rkls = dom_row_kls.get(d) or []
        sd_kl = statistics.stdev(rkls) if len(rkls) >= 2 else 0.0
        mkl = _req_finite_nonneg(info.get("mean_kl"), f"by_domain[{d}].mean_kl", where_arm)
        domain_rows.append(
            {
                "domain": d,
                "label": DOMAIN_LABELS.get(d, d.replace("canary_", "").replace("_", " ").title()),
                "is_canary": bool(info.get("is_canary", d.startswith("canary_"))),
                "tier_lbl": "Canary" if bool(info.get("is_canary", d.startswith("canary_"))) else "Core",
                "mean_kl": mkl,
                "fidelity_pct": fidelity_from_kl(mkl),
                "sd_kl": sd_kl,
                "public_mean": _opt_float(gap_info.get("public_mean")),
                "private_mean": _opt_float(gap_info.get("private_mean")),
                "gap_rel_pct": _opt_float(gap_info.get("gap_rel_pct")),
                "flagged": (d in bm_flagged) if isinstance(benchmax_override, dict) else bool(gap_info.get("flagged", False)),
                "rows": int(info.get("rows", 0)),
                "tokens": int(info.get("scored_tokens", 0)),
                "footnotes": [],
            }
        )

    # Numbered footnotes: ZERO orphaned superscripts AND ZERO private-vault row diagnostics in public mode!
    dom_map = {r["domain"]: r for r in domain_rows}
    footnotes: list[str] = []
    note_idx = 0

    for d in bm_flagged:
        if d in dom_map and note_idx < 4:
            note_idx += 1
            dom_map[d]["footnotes"].append(note_idx)
            gi = bm_by_dom.get(d) or {}
            footnotes.append(
                f"BENCHMAX {bm_status} {dom_map[d]['label']}: priv {gi.get('private_mean', 0):.5f} vs "
                f"pub {gi.get('public_mean', 0):.5f} ({gi.get('gap_rel_pct', 0):+.1f}%)."
            )

    eligible_tail_rows = (
        [r for r in rows_detail if str(r.get("tier") or "").strip().lower() == "public"]
        if public
        else rows_detail
    )
    nonzero_tail_rows = [r for r in eligible_tail_rows if float(r["kl"]) > 0.0]
    tail_rows = sorted(nonzero_tail_rows, key=lambda r: (-r["kl"], r["row_id"]))
    for tr in tail_rows:
        if note_idx >= 4:
            break
        d = tr["domain"]
        if d not in dom_map or len(dom_map[d]["footnotes"]) >= 2:
            continue
        note_idx += 1
        dom_map[d]["footnotes"].append(note_idx)
        dlbl = DOMAIN_LABELS.get(d, d)
        tier_short = "pub" if public else ("priv" if "priv" in tr["tier"] else "pub")
        pct_tag = (
            "p99 tail"
            if (row_p99 is not None and tr["kl"] >= row_p99)
            else ("p95 tail" if (row_p95 is not None and tr["kl"] >= row_p95) else "top tail")
        )
        footnotes.append(
            f"{tr['row_id']} ({dlbl}, {tier_short}, {tr['tokens']:,} tok) - KL {tr['kl']:.5f} ({pct_tag})."
        )

    nonzero_domains = [r for r in domain_rows if float(r["mean_kl"]) > 0.0]
    if not eligible_tail_rows and nonzero_domains and note_idx == 0:
        for wd in sorted(nonzero_domains, key=lambda r: -r["mean_kl"])[:3]:
            note_idx += 1
            wd["footnotes"].append(note_idx)
            footnotes.append(
                f"Highest-KL domain: {wd['label']} ({wd['tier_lbl']}) mean KL {wd['mean_kl']:.5f} "
                f"across {wd['rows']} rows ({wd['tokens']:,} tok)."
            )

    # Unnumbered tail summary + legend lines (avoids orphaned footnote numbers)
    tail_summary_lines: list[str] = []
    tok_q = active.get("token_quantiles")
    if isinstance(tok_q, dict) and tok_q.get("p99") is not None:
        parts_q = []
        for k, lbl in (("p50", "med"), ("p95", "p95"), ("p99", "p99"), ("p999", "p99.9"), ("max", "max")):
            qv = _opt_float(tok_q.get(k))
            if qv is not None:
                parts_q.append(f"{lbl} {qv:.4f}" if qv >= 1.0 else f"{lbl} {qv:.5f}")
        if parts_q:
            tail_summary_lines.append(
                f"Token KL tail ({_fmt_tokens_short(int(active.get('scored_tokens', 0)))} tok): "
                + " · ".join(parts_q)
                + "."
            )
    elif row_p50 is not None and row_p95 is not None and row_p99 is not None and row_max is not None:
        tail_summary_lines.append(
            f"Row KL tail ({len(sorted_row_kls)}r, {_fmt_tokens_short(int(active.get('scored_tokens', 0)))} tok): "
            f"med {row_p50:.5f} · p95 {row_p95:.5f} · p99 {row_p99:.5f} · max {row_max:.5f}."
        )
    tail_summary_lines.append(
        "Gap % = (priv-pub)/pub (positive = private harder); Readiness green <=0.05, amber <=0.10, red >0.10 nats."
    )

    # Strictly 4 continuous position buckets for right-hand plot (never mix 32K or Proc onto pos axis)
    pos_b = dict(active.get("by_pos_bucket") or {})
    by_slice = dict(active.get("by_slice") or {})
    pos_series: list[tuple[str, float]] = []
    for key, lbl in (
        ("0_512", "0-512"),
        ("512_2048", "512-2K"),
        ("2048_8192", "2K-8K"),
        ("8192_plus", "8K+"),
    ):
        if key in pos_b and pos_b[key].get("mean_kl") is not None:
            pos_series.append((lbl, float(pos_b[key]["mean_kl"])))

    # v1.0 derived & optional zero-GPU/aux metrics (fail-closed on missing/inconsistent macro or fidelity)
    macro_all_kl = _req_finite_nonneg(active.get("macro_all_kl"), f"{active_key}.macro_all_kl", where_arm)
    if domain_rows:
        exp_macro = sum(r["mean_kl"] for r in domain_rows) / len(domain_rows)
        macro_tol = max(1e-5, 1e-4 * exp_macro)
        if (macro_all_kl == 0.0 and exp_macro > 0.0) or abs(macro_all_kl - exp_macro) > macro_tol:
            raise ValueError(
                f"Inconsistent {active_key}.macro_all_kl={macro_all_kl:.6f} vs domain mean {exp_macro:.6f} in {where_arm}"
            )
    if active.get("macro_core_kl") is not None:
        macro_core_kl = _req_finite_nonneg(active.get("macro_core_kl"), f"{active_key}.macro_core_kl", where_arm)
    else:
        core_vals = [r["mean_kl"] for r in domain_rows if not r["is_canary"]]
        macro_core_kl = (sum(core_vals) / len(core_vals)) if core_vals else macro_all_kl
    if active.get("macro_canary_kl") is not None:
        macro_canary_kl = _req_finite_nonneg(active.get("macro_canary_kl"), f"{active_key}.macro_canary_kl", where_arm)
    else:
        can_vals = [r["mean_kl"] for r in domain_rows if r["is_canary"]]
        macro_canary_kl = (sum(can_vals) / len(can_vals)) if can_vals else 0.0
    weighted_mean_kl = (
        _req_finite_nonneg(active.get("weighted_mean_kl"), f"{active_key}.weighted_mean_kl", where_arm)
        if active.get("weighted_mean_kl") is not None
        else macro_all_kl
    )

    expected_fid = fidelity_from_kl(macro_all_kl)
    raw_fid = active.get("fidelity_pct")
    if raw_fid is not None:
        if isinstance(raw_fid, bool):
            raise ValueError(f"Invalid boolean fidelity_pct in {where_arm}")
        fid_val = float(raw_fid)
        if not math.isfinite(fid_val) or not (0.0 <= fid_val <= 100.0):
            raise ValueError(f"fidelity_pct out of [0, 100] in {where_arm}: {raw_fid!r}")
        if expected_fid is not None and (
            abs(fid_val - expected_fid) > 0.02
            or (fid_val >= 100.0 and macro_all_kl > 0.0)
        ):
            raise ValueError(
                f"Contradictory fidelity_pct={fid_val:.4f}% vs 100*exp(-{macro_all_kl:.6f})={expected_fid:.4f}% in {where_arm}"
            )
        fid_pct = fid_val
    else:
        fid_pct = expected_fid

    cliff_rate_1 = _opt_float(active.get("cliff_rate_1"))
    cliff_rate_2 = _opt_float(active.get("cliff_rate_2"))
    tail_kl_1 = _opt_float(active.get("tail_kl_1"))
    cvar5_kl = _opt_float(active.get("cvar5_kl"))
    cvar5_method = str(active.get("cvar5_method") or "")
    coverage_note = str(active.get("coverage_note") or meta.get("coverage_note") or "")
    fast_core_rows = active.get("fast_core_rows") if active.get("fast_core_rows") is not None else meta.get("fast_core_rows")
    fast_core_expected_rows = (
        active.get("fast_core_expected_rows")
        if active.get("fast_core_expected_rows") is not None
        else meta.get("fast_core_expected_rows")
    )
    expected_clean_run = _opt_float(active.get("expected_clean_run"))
    if expected_clean_run is None and cliff_rate_1 is not None and cliff_rate_1 > 0:
        expected_clean_run = 1.0 / cliff_rate_1
    expected_clean_run_2 = _opt_float(active.get("expected_clean_run_2"))
    if expected_clean_run_2 is None and cliff_rate_2 is not None and cliff_rate_2 > 0:
        expected_clean_run_2 = 1.0 / cliff_rate_2

    control_kl = _opt_float(active.get("control_kl"))
    beta_ctx_val, beta_ctx_status = _extract_beta_ctx_scalar(active.get("beta_ctx"))
    teacher_entropy = _opt_float(active.get("teacher_entropy"))
    nkl = _opt_float(active.get("nkl"))
    if nkl is None and teacher_entropy is not None and teacher_entropy > 1e-9:
        nkl = macro_all_kl / teacher_entropy

    flip_regret = _opt_float(active.get("flip_regret"))
    hard_flip_05 = _opt_float(active.get("hard_flip_05"))
    kl_irrev = _opt_float(active.get("kl_irrev"))
    beta_star = _opt_float(active.get("beta_star"))
    calib_trap_kl = _opt_float(active.get("calib_trap_kl"))
    calib_trap_ratio = _opt_float(active.get("calib_trap_ratio"))

    worst_floor = compute_worst_domain_floor(
        domain_rows, macro_all_kl, active.get("worst_domain_floor")
    )
    use_case_pills = compute_use_case_pills(
        by_dom, by_slice, pos_b, active.get("use_case_pills")
    )

    # Top-1 match (prefer v1.0 active block scalar, fallback run_meta dict; compute combined L2 procedural Top-1)
    top1: dict[str, float] = {}
    for tk, tv in (meta.get("top1_match_rate") or {}).items():
        if tv is not None:
            top1[tk] = _opt_unit_rate_strict(tv, f"top1_match_rate.{tk}", where_arm)  # type: ignore[assignment]
    if active.get("top1_match_rate") is not None:
        t1_active = _opt_unit_rate_strict(active.get("top1_match_rate"), f"{active_key}.top1_match_rate", where_arm)
        if t1_active is not None:
            top1[active_key] = t1_active
    # Combined L2 procedural Top-1: prefer procedural.top1_match_rate, else token-weighted proc_fast + proc_long
    t1_proc = _opt_unit_rate_strict(proc_blk.get("top1_match_rate"), "procedural.top1_match_rate", where_arm) if has_proc else None
    if t1_proc is None and top1.get("proc_fast") is not None and top1.get("proc_long") is not None:
        p_sl = proc_blk.get("by_slice") if isinstance(proc_blk, dict) else None
        n_pf = int(((p_sl or {}).get("fast_core") or {}).get("scored_tokens") or 0)
        n_pl = int(((p_sl or {}).get("long_32k") or {}).get("scored_tokens") or 0)
        if n_pf > 0 and n_pl > 0:
            t1_proc = (top1["proc_fast"] * n_pf + top1["proc_long"] * n_pl) / float(n_pf + n_pl)
    if t1_proc is not None:
        top1["procedural"] = t1_proc

    # Optional paired compare match (strictly bound by candidate orientation, digest/KL parity, and public visibility)
    cmp_info = None
    if compare_path and compare_path.is_file():
        cd = json.loads(compare_path.read_text(encoding="utf-8"))
        if isinstance(cd, dict):
            cmp_info = (compare_path.stem, cd)
    elif not public and not is_fast:
        cmp_info = find_matching_compare(arm_dir, arm_name, active.get("macro_all_kl"))

    paired_note = None
    if cmp_info:
        cname, cd = cmp_info
        bmeta = cd.get("baseline_meta") if isinstance(cd.get("baseline_meta"), dict) else {}
        cmeta = cd.get("candidate_meta") if isinstance(cd.get("candidate_meta"), dict) else {}
        base_lbl = str(bmeta.get("arm") or "").strip()
        cand_lbl = str(cmeta.get("arm") or "").strip()
        if not base_lbl:
            if "_vs_" in cname:
                left = re.sub(r"^compare_", "", cname.split("_vs_", 1)[0])
                base_lbl = left.replace("_", "-")
            else:
                base_lbl = cname
        b_hf = str(bmeta.get("model_id_or_path") or bmeta.get("hf_repo") or "")
        c_hf = str(cmeta.get("model_id_or_path") or cmeta.get("hf_repo") or "")
        rcpt_vis = cd.get("visibility")
        b_vis = bmeta.get("visibility") or rcpt_vis
        c_vis = cmeta.get("visibility") or rcpt_vis
        cmp_priv = (
            str(rcpt_vis or "").strip().lower() in ("private", "internal", "hidden")
            or is_private_arm(base_lbl, str(bmeta.get("format") or ""), visibility=b_vis, hf_repo=b_hf)
            or (bool(cand_lbl) and is_private_arm(cand_lbl, str(cmeta.get("format") or ""), visibility=c_vis, hf_repo=c_hf))
            or (is_private_arm(cname) and not (is_allowed_public_fitq_repo(b_hf) or is_allowed_public_fitq_repo(c_hf)))
            or bool(_INTERNAL_PRIVATE_ARM_RE.search(cname))
        )
        # Orientation, slice, & binding check (C03 / R2-C02 / R3-C02..C04): this arm MUST be the candidate (never baseline),
        # slice must match consistently without contradiction, and BOTH live endpoints must be bound & public-eligible.
        self_ids = {arm_name, arm_dir.name}
        orientation_ok = (base_lbl not in self_ids) and (not cand_lbl or cand_lbl in self_ids)
        cmp_slice_key = infer_compare_slice(cd)
        expected_slice_key = "fast" if is_fast else "full"
        slice_ok = cmp_slice_key == expected_slice_key
        ma = cd.get("macro_all") if isinstance(cd.get("macro_all"), dict) else {}
        cand_sha = str(
            cd.get("candidate_score_sha256")
            or cmeta.get("score_sha256")
            or cmeta.get("scorecard_sha256")
            or ""
        ).strip()
        detail_sha = str((detail_json or {}).get("scorecard_sha256") or "").strip()
        sha_ok = (not cand_sha) or (bool(detail_sha) and cand_sha == detail_sha)
        cand_kl_cmp = _opt_float(ma.get("cand_macro_kl"))
        kl_ok = cand_kl_cmp is None or abs(cand_kl_cmp - macro_all_kl) <= max(1e-5, 1e-4 * max(macro_all_kl, 1.0))

        # Resolve live baseline endpoint: suppress note if baseline is missing, private (in any of 3 sources),
        # missing the active slice detail/SHA, or mismatched in macro KL.
        base_dir = _find_live_arm_dir(arm_dir, compare_path, base_lbl)
        base_ok = True
        if base_dir is None:
            if public:
                base_ok = False
        else:
            base_summary = _load_json_opt(base_dir / "scores" / "summary.json")
            base_run_meta = _load_json_opt(base_dir / "run_meta.json") or {}
            if not isinstance(base_summary, dict):
                base_ok = False
            else:
                base_is_priv, _, _ = _resolve_arm_visibility_from_files(base_dir, base_summary, base_run_meta)
                if public and base_is_priv:
                    base_ok = False
                base_blk = base_summary.get(active_key)
                if not isinstance(base_blk, dict) or not base_blk.get("by_domain"):
                    base_ok = False
                else:
                    base_sha = str(
                        cd.get("baseline_score_sha256")
                        or bmeta.get("score_sha256")
                        or bmeta.get("scorecard_sha256")
                        or ""
                    ).strip()
                    base_detail = _load_json_opt(base_dir / "scores" / f"{active_key}.json")
                    base_detail_sha = str((base_detail or {}).get("scorecard_sha256") or "").strip()
                    if base_sha and (not base_detail_sha or base_sha != base_detail_sha):
                        base_ok = False
                    base_kl_cmp = _opt_float(ma.get("base_macro_kl"))
                    base_live_kl = _opt_float(base_blk.get("macro_all_kl"))
                    if base_live_kl is None or (
                        base_kl_cmp is not None
                        and abs(base_kl_cmp - base_live_kl) > max(1e-5, 1e-4 * max(base_live_kl, 1.0))
                    ):
                        base_ok = False

        if orientation_ok and slice_ok and sha_ok and kl_ok and base_ok and not (public and cmp_priv):
            verdict = cd.get("verdict")
            drel = _opt_float(ma.get("delta_rel_pct"))
            raw_ci = ma.get("ci95_rel_pct")
            ci_str = "95% CI N/A"
            if isinstance(raw_ci, list) and len(raw_ci) == 2:
                c0, c1 = _opt_float(raw_ci[0]), _opt_float(raw_ci[1])
                if c0 is not None and c1 is not None:
                    ci_str = f"95% CI [{c0:+.2f}%, {c1:+.2f}%]"
            regs = len(cd.get("regressions") or [])
            if verdict and drel is not None:
                paired_note = (
                    f"Paired diff vs {base_lbl}: {drel:+.2f}% macro KL "
                    f"({ci_str}, {regs} reg, {verdict})."
                )

    # Honest suite suffix for header (uses actual scored tokens rather than hardcoded 1.25M)
    scored_tok = int(active.get("scored_tokens") or 0)
    if is_fast:
        suite_suffix = f"Fast ({_fmt_tokens_short(scored_tok)} tok)"
        if has_proc:
            suite_suffix += " + Proc"
    else:
        has_32k = "long_32k" in by_slice
        parts = [f"Full ({_fmt_tokens_short(scored_tok)} tok)"]
        if has_32k:
            parts.append("32K")
        if has_proc:
            parts.append("Proc")
        suite_suffix = " + ".join(parts)

    allow_public_fitq = is_allowed_public_fitq_repo(hf_repo_val)

    return {
        "arm": arm_name,
        "hf_repo": hf_repo_val,
        "allow_public_fitq": allow_public_fitq,
        "family_raw": family_raw,
        "family_display": family_disp,
        "format": fmt_raw,
        "ple_mode": ple_mode,
        "hardware_raw": hw_raw,
        "hardware_display": hw_disp,
        "visibility": visibility,
        "is_fast": is_fast,
        "active_key": active_key,
        "suite_suffix": suite_suffix,
        "macro_all_kl": macro_all_kl,
        "macro_core_kl": macro_core_kl,
        "macro_canary_kl": macro_canary_kl,
        "weighted_mean_kl": weighted_mean_kl,
        "fidelity_pct": fid_pct,
        "effective_bpw": eff_bpw,
        "effective_bpw_weights_only": eff_bpw_wo,
        "routed_bpw": routed_bpw,
        "disk_size_gib": disk_size_gib,
        "bpw_consistency": bpw_status,
        "bpw_computed_from_bytes": bpw_computed,
        "bpw_mismatch_delta": bpw_mismatch_delta,
        "footprint_scope": footprint_scope,
        "footprint_scopes": footprint_scopes,
        "teacher_short": _parse_teacher_short(meta),
        "pack_sha256": pack_sha,
        "fast_pack_sha256": fast_pack_sha,
        "procedural_pack_sha256": proc_pack_sha,
        "kl_dtype": str(meta.get("kl_dtype") or ""),
        "kl_mode": str(meta.get("kl_mode") or ""),
        "cliff_rate_1": cliff_rate_1,
        "cliff_rate_2": cliff_rate_2,
        "tail_kl_1": tail_kl_1,
        "cvar5_kl": cvar5_kl,
        "cvar5_method": cvar5_method,
        "coverage_note": coverage_note,
        "fast_core_rows": int(fast_core_rows) if isinstance(fast_core_rows, (int, float)) and not isinstance(fast_core_rows, bool) else None,
        "fast_core_expected_rows": int(fast_core_expected_rows) if isinstance(fast_core_expected_rows, (int, float)) and not isinstance(fast_core_expected_rows, bool) else None,
        "expected_clean_run": expected_clean_run,
        "expected_clean_run_2": expected_clean_run_2,
        "control_kl": control_kl,
        "beta_ctx": beta_ctx_val,
        "beta_ctx_status": beta_ctx_status,
        "teacher_entropy": teacher_entropy,
        "nkl": nkl,
        "flip_regret": flip_regret,
        "hard_flip_05": hard_flip_05,
        "kl_irrev": kl_irrev,
        "beta_star": beta_star,
        "calib_trap_kl": calib_trap_kl,
        "calib_trap_ratio": calib_trap_ratio,
        "worst_domain_floor": worst_floor,
        "use_case_pills": use_case_pills,
        "rows": int(active.get("rows", 0)),
        "scored_tokens": scored_tok,
        "domain_rows": domain_rows,
        "pos_series": pos_series,
        "by_slice": by_slice,
        "fast_macro_kl": _opt_float(fast_blk.get("macro_all_kl")),
        "full_macro_kl": _opt_float(full_blk.get("macro_all_kl")),
        "proc_macro_kl": _opt_float(proc_blk.get("macro_all_kl")) if has_proc else None,
        "proc_rows": int(proc_blk.get("rows", 0)) if has_proc else 0,
        "proc_tokens": int(proc_blk.get("scored_tokens", 0)) if has_proc else 0,
        "bm_status": bm_status,
        "bm_ratio": bm_ratio,
        "bm_gap_pct": bm_gap_pct,
        "bm_ci95": bm_ci95,
        "bm_flagged": bm_flagged,
        "bm_did_pct": bm_did_pct,
        "bm_did_ci95": bm_did_ci95,
        "bm_anchor": bm_anchor,
        "bm_mode": bm_mode,
        "bm_is_anchor": bm_is_anchor,
        "top1": top1,
        "paired_note": paired_note,
        "footnotes": footnotes,
        "tail_summary_lines": tail_summary_lines,
        "row_p95": row_p95,
        "row_p99": row_p99,
        "public": public,
    }


def make_braille_plot(
    points: list[tuple[int, float]],
    width: int = 34,
    height: int = 6,
    errors: dict[int, float] | None = None,
    marks_x: set[int] | None = None,
    y_range: tuple[float, float] | None = None,
    tick_indices: list[int] | None = None,
    label_fn=lambda i: str(i),
    connect: bool = True,
    bars: bool = False,
) -> dict[str, Any]:
    """Draw a RealMark/BusinessMark-sister Braille dot-matrix plot (line curve or discrete bars)."""
    pts = sorted((int(x), float(y)) for x, y in points if y is not None and math.isfinite(y))
    if not pts:
        return {"lines": [], "baseline": "", "labels": "", "y_min": 0.0, "y_max": 0.1, "has_data": False}

    errs = {int(k): max(0.0, float(v)) for k, v in (errors or {}).items() if v is not None and math.isfinite(v)}
    xmin, xmax = pts[0][0], pts[-1][0]
    if xmin == xmax:
        xmin, xmax = 1, max(2, xmin + 1)

    if y_range is not None:
        ymin, ymax = y_range
    else:
        hi = max(y + errs.get(x, 0.0) for x, y in pts)
        top = max(hi * 1.12, 0.02)
        if top <= 0.10:
            step = 0.02
        elif top <= 0.25:
            step = 0.05
        else:
            step = 0.10
        ymax = math.ceil(top / step) * step
        ymin = 0.0

    px_w = width * 2
    px_h = height * 4
    pixels: set[tuple[int, int]] = set()

    def to_px(x_val: int, y_val: float) -> tuple[int, int]:
        px = round((x_val - xmin) / (xmax - xmin) * (px_w - 1)) if xmax != xmin else px_w // 2
        py = round((ymax - y_val) / (ymax - ymin) * px_h) if ymax != ymin else px_h // 2
        return max(0, min(px_w - 1, px)), max(0, min(px_h, py))

    prev = None
    y_zero_px = to_px(xmin, ymin)[1]
    for x_val, y_val in pts:
        cur = to_px(x_val, y_val)
        pixels.add(cur)
        if cur[0] + 1 < px_w:
            pixels.add((cur[0] + 1, cur[1]))
        if bars:
            for py in range(cur[1], y_zero_px + 1):
                pixels.add((cur[0], py))
                if cur[0] + 1 < px_w:
                    pixels.add((cur[0] + 1, py))
        sd = errs.get(x_val, 0.0)
        if sd > 0:
            y_top = to_px(x_val, min(ymax, y_val + sd))[1]
            y_bot = to_px(x_val, max(ymin, y_val - sd))[1]
            for py in range(min(y_top, y_bot), max(y_top, y_bot) + 1):
                pixels.add((cur[0], py))
            for cap_y in (y_top, y_bot):
                for cx in range(max(0, cur[0] - 1), min(px_w, cur[0] + 2)):
                    pixels.add((cx, cap_y))
        if connect and prev is not None:
            dx = cur[0] - prev[0]
            dy = cur[1] - prev[1]
            steps = max(abs(dx), abs(dy))
            for s in range(steps + 1):
                f = s / steps if steps else 0.0
                pixels.add((round(prev[0] + dx * f), round(prev[1] + dy * f)))
        prev = cur

    bits = ((1, 8), (2, 16), (4, 32), (64, 128))
    grid_rows: list[list[str]] = []
    for row in range(height + 1):
        row_chars = []
        for col in range(width):
            mask = 0
            for dy in range(4):
                for dx in range(2):
                    if (col * 2 + dx, row * 4 + dy) in pixels:
                        mask |= bits[dy][dx]
            row_chars.append(chr(0x2800 + mask) if mask else " ")
        grid_rows.append(row_chars)

    if marks_x:
        for x_val in sorted(marks_x):
            px, _ = to_px(x_val, ymin)
            col = min(width - 1, px // 2)
            placed = False
            for r in (0, 1, height - 1, height // 2):
                if 0 <= r < height and grid_rows[r][col] == " ":
                    grid_rows[r][col] = "x"
                    placed = True
                    break
            if not placed:
                grid_rows[0][col] = "x"

    lines = ["".join(r) for r in grid_rows[:-1]]
    baseline_raw = "".join(grid_rows[-1])
    baseline = "".join(ch if ch != " " else "─" for ch in baseline_raw)

    lbl_buf = [" "] * width
    ticks = tick_indices if tick_indices is not None else [xmin, (xmin + xmax) // 2, xmax]
    for tv in ticks:
        if xmin <= tv <= xmax:
            px, _ = to_px(tv, ymin)
            txt = label_fn(tv)[:width]
            off = max(0, min(width - len(txt), px // 2 - len(txt) // 2))
            lbl_buf[off : off + len(txt)] = list(txt)

    return {
        "lines": lines,
        "baseline": baseline,
        "labels": "".join(lbl_buf),
        "y_min": ymin,
        "y_max": ymax,
        "has_data": True,
    }


def format_chart_block(plot: dict[str, Any], title: str, unit: str, block_width: int) -> list[str]:
    hdr = f"{title} · Y: {unit}"
    if not plot["has_data"]:
        return [hdr[:block_width].ljust(block_width), "No measured data.".ljust(block_width)]
    top = _axis_fmt_kl(plot["y_max"])
    mid = _axis_fmt_kl((plot["y_min"] + plot["y_max"]) / 2.0)
    bot = _axis_fmt_kl(plot["y_min"])
    gutter = max(len(top), len(mid), len(bot))
    out = [hdr[:block_width].ljust(block_width)]
    n_lines = len(plot["lines"])
    for i, ln in enumerate(plot["lines"]):
        tk = top if i == 0 else (mid if i == n_lines // 2 else "")
        row = tk.rjust(gutter) + " │" + ln
        out.append(row.ljust(block_width))
    out.append((bot.rjust(gutter) + " └" + plot["baseline"]).ljust(block_width))
    out.append((" " * (gutter + 2) + plot["labels"]).ljust(block_width))
    return out


def _middle_truncate(text: str, budget: int, keep_tail: int = 16) -> str:
    """Truncate long labels in the middle so trailing variant suffixes (e.g. K3, K4, IQ2-XXS) are preserved."""
    s = safe_text(text)
    if len(s) <= budget:
        return s
    if budget <= 6:
        return s[:budget]
    tail_len = min(keep_tail, max(6, (budget - 3) // 2))
    head_len = max(3, budget - 3 - tail_len)
    return s[:head_len].rstrip() + "..." + s[-tail_len:].lstrip()


def _wrap_box_lines(text: str, width: int, indent: str = "  ") -> list[str]:
    """Wrap text strictly inside `width` accounting for `subsequent_indent` so zero characters are clipped."""
    clean = safe_text(text)
    if not clean:
        return [""]
    wrapped = textwrap.wrap(
        clean,
        width=width,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )
    out: list[str] = []
    for ln in wrapped:
        if len(ln) <= width:
            out.append(ln)
        else:
            # Fallback hard-split only for unbreakable tokens exceeding width (never drop trailing chars)
            out.extend(textwrap.wrap(ln, width=width, subsequent_indent=indent, break_long_words=True, break_on_hyphens=True))
    return out


def build_card_ansi(m: dict[str, Any], color: bool = True) -> str:
    """Build the framed RealMark/BusinessMark-sister QuantMark v1.0 TUI card + footnotes."""
    W = BOX_INNER
    pad_l = 2
    content_w = W - pad_l * 2  # 88 chars

    border_pre = f"\x1b[0;{BG_RGB};{WHITE}m" if color else ""
    rst = "\x1b[0m" if color else ""

    def paint(code: str, text: str) -> str:
        if not color:
            return text
        return f"\x1b[0;{BG_RGB};{code}m{text}"

    def box_row(raw_styled: str, visible_len: int) -> str:
        rem = max(0, W - pad_l - visible_len)
        left_pad = paint(CREAM, " " * pad_l)
        right_pad = paint(CREAM, " " * rem)
        return f"{border_pre}│{left_pad}{raw_styled}{right_pad}{border_pre}│{rst}"

    def plain_box_line(text: str, code: str = AMBER) -> str:
        t = safe_text(text)[:content_w]
        return box_row(paint(code, t), len(t))

    lines: list[str] = []
    lines.append(f"{border_pre}╭{'─' * W}╮{rst}")

    # 1. Header line (bold cream) - preserve both suite suffix AND trailing variant suffix (K3/K4/etc.)
    suffix = m["suite_suffix"]
    arm_str = str(m["arm"])
    fam_disp = str(m["family_display"])
    fam_raw = str(m["family_raw"])
    if arm_str.lower().startswith(fam_disp.lower().split("-")[0]):
        hdr_txt = f"QuantMark Results · {arm_str} · {suffix}"
    else:
        hdr_txt = f"QuantMark Results · {fam_disp} · {arm_str} · {suffix}"
    if len(hdr_txt) > content_w:
        prefix_tight = "QuantMark Results · "
        tail_tight = f" · {suffix}"
        budget = max(16, content_w - len(prefix_tight) - len(tail_tight))
        if arm_str.lower().startswith(fam_disp.lower().split("-")[0]) or arm_str.lower().startswith(fam_raw.lower()):
            mid_txt = arm_str
        else:
            mid_txt = f"{fam_raw} · {arm_str}"
        mid_txt = _middle_truncate(mid_txt, budget, keep_tail=18)
        hdr_txt = f"{prefix_tight}{mid_txt}{tail_tight}"
    hdr_txt = safe_text(hdr_txt)[:content_w]
    lines.append(box_row(paint("1;" + CREAM, hdr_txt), len(hdr_txt)))

    # 2. Dual-readout Headline Line 1: Macro KL + Fidelity % + Clean Run + Effective BPW + Benchmax
    bm_st = m["bm_status"]
    bm_col = benchmax_ansi_color(bm_st)
    fid_val = m.get("fidelity_pct")
    fid_str = f"{fid_val:.1f}%" if fid_val is not None else "-"
    cr_str = _fmt_clean_run(m.get("expected_clean_run"))
    bpw_str = None
    if m.get("effective_bpw") is not None:
        bpw_str = f"{m['effective_bpw']:.2f} eff. bpw"
    elif m.get("routed_bpw") is not None:
        bpw_str = f"{m['routed_bpw']:.2f} routed bpw"

    def _assemble_hl(short_labels: bool = False) -> tuple[str, int]:
        segs: list[tuple[str, str]] = [
            (AMBER, "Macro KL: "),
            ("1;" + AMBER, f"{m['macro_all_kl']:.5f}"),
            (AMBER, " · Fidelity "),
            ("1;" + CREAM, fid_str),
        ]
        if cr_str:
            segs.append((AMBER, " · " + ("Run " if short_labels else "Clean Run ")))
            segs.append(("1;" + CREAM, cr_str))
        if bpw_str:
            b_disp = bpw_str.replace(" routed bpw", "r bpw").replace(" eff. bpw", " bpw") if short_labels else bpw_str
            segs.append((AMBER, " · "))
            segs.append(("1;" + CREAM, b_disp))
        segs.append((AMBER, " · " + ("BM: " if short_labels else "Benchmax: ")))
        segs.append(("1;" + bm_col, bm_st))
        styled = "".join(paint(c, t) for c, t in segs)
        vlen = sum(len(t) for _, t in segs)
        return styled, vlen

    hl_styled, hl_len = _assemble_hl(short_labels=False)
    if hl_len > content_w:
        hl_styled, hl_len = _assemble_hl(short_labels=True)
    lines.append(box_row(hl_styled, hl_len))

    # 2b. Headline Line 2: Core / Canary / Worst-Domain Floor / Cross-Family NKL
    floor = m.get("worst_domain_floor")
    nkl_v = m.get("nkl")
    sub_segs: list[tuple[str, str]] = [
        (MUTED, f"Core {m['macro_core_kl']:.5f} · Canary {m['macro_canary_kl']:.5f}"),
    ]
    if floor:
        ratio_v = floor.get("floor_ratio")
        ratio_s = f", {ratio_v:.2f}x" if ratio_v is not None else ""
        fl_txt = f"{floor['fidelity_pct']:.1f}% ({floor['label']} {floor['mean_kl']:.5f}{ratio_s})"
        sub_segs.append((MUTED, " · Floor "))
        fl_col = GOOD if floor["mean_kl"] <= 0.05 else (AMBER if floor["mean_kl"] <= 0.10 else WARNING)
        sub_segs.append((fl_col, fl_txt))
    if nkl_v is not None:
        sub_segs.append((MUTED, " · NKL "))
        sub_segs.append((CREAM, f"{nkl_v * 100.0:.1f}%"))
    sub_len = sum(len(t) for _, t in sub_segs)
    if sub_len > content_w and floor:
        # Compact domain name in floor if line exceeds 88 chars while preserving floor_ratio
        ratio_v = floor.get("floor_ratio")
        ratio_s = f" {ratio_v:.2f}x" if ratio_v is not None else ""
        short_fl = f"{floor['fidelity_pct']:.1f}% ({floor['label'][:9]} {floor['mean_kl']:.4f}{ratio_s})"
        sub_segs = [
            (MUTED, f"Core {m['macro_core_kl']:.5f} · Canary {m['macro_canary_kl']:.5f} · Floor "),
            (GOOD if floor["mean_kl"] <= 0.05 else (AMBER if floor["mean_kl"] <= 0.10 else WARNING), short_fl),
        ]
        if nkl_v is not None:
            sub_segs.extend([(MUTED, " · NKL "), (CREAM, f"{nkl_v * 100.0:.1f}%")])
        sub_len = sum(len(t) for _, t in sub_segs)
    lines.append(box_row("".join(paint(c, t) for c, t in sub_segs), sub_len))

    # 2c. 5 Compact Use-Case Readiness Pills (CODE, AGENT, LONG, REASON, PROSE)
    pills = m.get("use_case_pills") or []
    if pills:
        pill_segs: list[tuple[str, str]] = [(MUTED, "Readiness: ")]
        tier_cols = {"GOOD": GOOD, "AMBER": AMBER, "WARNING": WARNING}
        for idx_p, p in enumerate(pills[:5]):
            if idx_p > 0:
                pill_segs.append((MUTED, " · "))
            pcol = tier_cols.get(p["tier"], AMBER)
            pfid = f"{p['fidelity_pct']:.1f}%" if p.get("fidelity_pct") is not None else "-"
            pill_segs.append(("1;" + pcol, f"{p['key']} {pfid}"))
        plen = sum(len(t) for _, t in pill_segs)
        lines.append(box_row("".join(paint(c, t) for c, t in pill_segs), plen))

    lines.append(plain_box_line("", CREAM))

    # 3. Compact 10-Domain Table (Core 1-6 + Canary 7-10) with Dual Readout (Mean KL + Fid %)
    # Widths: 14 + 2 + 6 + 2 + 10 + 2 + 6 + 2 + 8 + 2 + 8 + 2 + 7 + 2 + 4 + 2 + 9 = 88
    tbl_hdr = (
        f"{'Domain':<14}  {'Tier':<6}  {'Mean KL':>10}  {'Fid %':>6}  {'Public':>8}  "
        f"{'Private':>8}  {'Gap %':>7}  {'Rows':>4}  {'Tokens':>9}"
    )
    lines.append(plain_box_line(tbl_hdr, MUTED))

    for row in m["domain_rows"]:
        fn_marks = "".join(sup(n) for n in row["footnotes"][:2])
        c_dom = f"{row['label']:<14}"[:14]
        c_tier = f"{row['tier_lbl']:<6}"
        kl_cell = f"{row['mean_kl']:.5f}{fn_marks}".rjust(10)
        c_fid = f"{row['fidelity_pct']:.1f}%".rjust(6) if row.get("fidelity_pct") is not None else "-".rjust(6)
        c_pub = f"{row['public_mean']:.5f}".rjust(8) if row["public_mean"] is not None else "-".rjust(8)
        c_priv = f"{row['private_mean']:.5f}".rjust(8) if row["private_mean"] is not None else "-".rjust(8)
        c_gap = f"{row['gap_rel_pct']:+.1f}%".rjust(7) if row["gap_rel_pct"] is not None else "-".rjust(7)
        c_rows = f"{row['rows']:>4d}"
        c_tok = f"{row['tokens']:>9,d}"

        tier_col = MUTED if row["is_canary"] else AMBER
        gap_col = WARNING if row["flagged"] else (AMBER if row["gap_rel_pct"] is not None else MUTED)
        fid_col = GOOD if row["mean_kl"] <= 0.05 else (AMBER if row["mean_kl"] <= 0.10 else WARNING)
        styled = (
            paint(AMBER, c_dom + "  ")
            + paint(tier_col, c_tier)
            + paint(AMBER, "  ")
            + paint("1;" + (WARNING if row["flagged"] else AMBER), kl_cell)
            + paint(AMBER, "  ")
            + paint(fid_col, c_fid)
            + paint(AMBER, f"  {c_pub}  {c_priv}  ")
            + paint(gap_col, c_gap)
            + paint(AMBER, f"  {c_rows}  {c_tok}")
        )
        vis_len = 14 + 2 + 6 + 2 + len(kl_cell) + 2 + 6 + 2 + 8 + 2 + 8 + 2 + 7 + 2 + 4 + 2 + 9
        lines.append(box_row(styled, vis_len))

    lines.append(plain_box_line("", CREAM))

    # 4. Two Side-by-Side Honest Amber Braille Plots (left_w=43, gap=2, right_w=43 => 88)
    # Left: discrete vertical bars per domain (no continuous line across unordered domains, no unlabeled error bars).
    # Right: strictly continuous position buckets (0-512 -> 512-2K -> 2K-8K -> 8K+) with all 4 labeled.
    left_w = 43
    right_w = 43
    gap = 2

    dom_pts = [(i, r["mean_kl"]) for i, r in enumerate(m["domain_rows"], 1)]
    nonzero_dom_idx = [
        i for i in range(1, len(m["domain_rows"]) + 1)
        if float(m["domain_rows"][i - 1]["mean_kl"]) > 0.0
    ]
    sorted_dom_idx = sorted(
        nonzero_dom_idx,
        key=lambda i: -m["domain_rows"][i - 1]["mean_kl"],
    )
    dom_marks = set(sorted_dom_idx[:2])
    for i, r in enumerate(m["domain_rows"], 1):
        if r["flagged"]:
            dom_marks.add(i)

    n_dom = len(dom_pts)
    dom_ticks = [1, 6, 7, n_dom] if n_dom >= 10 else [1, max(1, n_dom // 2), n_dom]
    dom_tick_map = {
        1: "C1",
        6: "C6",
        7: "K1",
        n_dom: f"K{max(1, n_dom - 6)}" if n_dom > 6 else f"D{n_dom}",
    }

    p_left = make_braille_plot(
        dom_pts,
        width=35,
        height=6,
        marks_x=dom_marks,
        tick_indices=dom_ticks,
        label_fn=lambda i: dom_tick_map.get(i, str(i)),
        connect=False,
        bars=True,
    )

    pos_series = m["pos_series"]
    pos_pts = [(i, val) for i, (_, val) in enumerate(pos_series, 1)]
    pos_lbls = {i: lbl for i, (lbl, _) in enumerate(pos_series, 1)}
    pos_ticks = list(range(1, len(pos_pts) + 1))

    p_right = make_braille_plot(
        pos_pts,
        width=35,
        height=6,
        tick_indices=pos_ticks,
        label_fn=lambda i: pos_lbls.get(i, str(i)),
        connect=True,
        bars=False,
    )

    b_left = format_chart_block(p_left, "Domain KL (C1-6, K1-4)", "nats, x=hi" if dom_marks else "nats", left_w)
    b_right = format_chart_block(p_right, "KL by context position", "nats", right_w)

    def style_chart_row(chunk: str, is_title: bool, is_xlabels: bool) -> str:
        if not color:
            return chunk
        if is_title:
            return paint(MUTED, chunk)
        if is_xlabels:
            return paint(WARNING, chunk)
        m_ax = re.search(r"([│└])", chunk)
        if not m_ax:
            return paint(ORANGE, chunk)
        idx = m_ax.start()
        prefix = chunk[:idx]
        ax_char = chunk[idx]
        rest = chunk[idx + 1 :]
        out = paint(WARNING, prefix) + paint(AMBER, ax_char)
        if ax_char == "└":
            buf = []
            cur_c = None
            for ch in rest:
                c = ORANGE if 0x2800 <= ord(ch) <= 0x28FF else AMBER
                if c != cur_c:
                    if buf:
                        out += paint(cur_c, "".join(buf))
                        buf.clear()
                    cur_c = c
                buf.append(ch)
            if buf:
                out += paint(cur_c, "".join(buf))
            return out
        buf = []
        cur_c = None
        for ch in rest:
            c = WARNING if ch == "x" else ORANGE
            if c != cur_c:
                if buf:
                    out += paint(cur_c, "".join(buf))
                    buf.clear()
                cur_c = c
            buf.append(ch)
        if buf:
            out += paint(cur_c, "".join(buf))
        return out

    n_rows = max(len(b_left), len(b_right))
    for i in range(n_rows):
        lc = b_left[i] if i < len(b_left) else " " * left_w
        rc_str = b_right[i] if i < len(b_right) else " " * right_w
        is_title = i == 0
        is_xlabels = i == n_rows - 1
        styled = (
            style_chart_row(lc, is_title, is_xlabels)
            + paint(CREAM, " " * gap)
            + style_chart_row(rc_str, is_title, is_xlabels)
        )
        lines.append(box_row(styled, len(lc) + gap + len(rc_str)))

    lines.append(plain_box_line("", CREAM))

    # 5. Diagnostics Summary Block (NO eval-harness Peak VRAM or Runtime)
    slice_parts = []
    by_sl = m["by_slice"]
    if "fast_core" in by_sl:
        slice_parts.append(f"fast {by_sl['fast_core']['mean_kl']:.5f}")
    if "full_extension" in by_sl:
        slice_parts.append(f"ext {by_sl['full_extension']['mean_kl']:.5f}")
    if "long_32k" in by_sl:
        slice_parts.append(f"32k {by_sl['long_32k']['mean_kl']:.5f}")
    if m["proc_macro_kl"] is not None:
        slice_parts.append(f"L2 proc {m['proc_macro_kl']:.5f}")

    diag_lines: list[tuple[str, str]] = []
    if slice_parts:
        row_note = f" ({m['rows']}+{m['proc_rows']}r, {_fmt_tokens_short(m['scored_tokens'])} scored tok)" if m["proc_rows"] else f" ({m['rows']}r, {_fmt_tokens_short(m['scored_tokens'])} scored tok)"
        diag_lines.append((AMBER, "Slices: " + " · ".join(slice_parts) + row_note + "."))

    # Benchmax Alarm line (colored by status)
    if m.get("bm_did_pct") is not None:
        ci_txt = ""
        if m.get("bm_did_ci95") and len(m["bm_did_ci95"]) == 2:
            ci_txt = f" · 95% CI [{m['bm_did_ci95'][0]:+.1f}%, {m['bm_did_ci95'][1]:+.1f}%]"
        raw_txt = f" · raw {m['bm_ratio']:.3f}x" if m.get("bm_ratio") is not None else ""
        anc_prefix = "xcheck " if m.get("bm_is_anchor") else "vs "
        anc_txt = f" {anc_prefix}{m['bm_anchor']}" if m.get("bm_anchor") else ""
        bm_line = (
            f"Benchmax DiD: {m['bm_status']} ({m['bm_did_pct']:+.2f}%{anc_txt}"
            f"{ci_txt}{raw_txt} · {len(m['bm_flagged'])} flagged)."
        )
    elif m["bm_ratio"] is not None and m["bm_gap_pct"] is not None:
        ci_txt = ""
        if m["bm_ci95"] and len(m["bm_ci95"]) == 2:
            ci_txt = f" · 95% CI [{m['bm_ci95'][0]:+.1f}%, {m['bm_ci95'][1]:+.1f}%]"
        bm_line = (
            f"Benchmax Alarm: {m['bm_status']} (priv/pub {m['bm_ratio']:.3f}x · "
            f"gap {m['bm_gap_pct']:+.2f}%{ci_txt} · {len(m['bm_flagged'])} flagged)."
        )
    else:
        bm_line = f"Benchmax Alarm: {m['bm_status']}."
    diag_lines.append((bm_col if bm_st in ("ALARM", "FLAG", "FAIL", "ALERT", "WATCH") else AMBER, bm_line))

    # v1.0 Zero-GPU Tail, Control, Context & Logit Signals (lights up when present)
    v1_parts: list[str] = []
    if m.get("cliff_rate_1") is not None:
        cr1 = _fmt_clean_run(m.get("expected_clean_run"))
        cr_part = f" ({cr1} clean)" if cr1 else ""
        v1_parts.append(f"Cliff@1 {m['cliff_rate_1'] * 100.0:.2f}%{cr_part}")
    if m.get("cliff_rate_2") is not None:
        cr2 = _fmt_clean_run(m.get("expected_clean_run_2"))
        cr2_part = f" ({cr2})" if cr2 else ""
        v1_parts.append(f"Cliff@2 {m['cliff_rate_2'] * 100.0:.3f}%{cr2_part}")
    if m.get("tail_kl_1") is not None:
        v1_parts.append(f"TailKL@1 {m['tail_kl_1']:.5f}")
    if m.get("cvar5_kl") is not None:
        c5_meth = str(m.get("cvar5_method") or "")
        c5_tag = " (legacy row-tail)" if (c5_meth and c5_meth != "global_token_tail_fp64") else ""
        v1_parts.append(f"CVaR5 {m['cvar5_kl']:.4f}{c5_tag}")
    if m.get("control_kl") is not None:
        v1_parts.append(f"ControlKL {m['control_kl']:.5f}")
    bctx_s = _format_beta_ctx(m.get("beta_ctx"), m.get("beta_ctx_status"))
    if bctx_s:
        v1_parts.append(f"beta_ctx {bctx_s}")
    if m.get("flip_regret") is not None:
        v1_parts.append(f"FlipRegret {m['flip_regret']:.4f}")
    if m.get("hard_flip_05") is not None:
        v1_parts.append(f"HardFlip {m['hard_flip_05'] * 100.0:.2f}%")
    if m.get("kl_irrev") is not None:
        bs_s = f" (b*={m['beta_star']:.2f})" if m.get("beta_star") is not None else ""
        v1_parts.append(f"KL_irrev {m['kl_irrev']:.5f}{bs_s}")
    if m.get("calib_trap_ratio") is not None:
        v1_parts.append(f"TrapRatio {m['calib_trap_ratio']:.2f}x")
    if v1_parts:
        diag_lines.append((CREAM, "v1.0 Signals: " + " · ".join(v1_parts) + "."))

    # Top-1 match (only report active/distinct slices, skip duplicated copy-paste values)
    t1 = m["top1"]
    t1_parts = []
    if t1.get(m["active_key"]) is not None:
        t1_parts.append(f"{m['active_key']} {t1[m['active_key']] * 100.0:.1f}%")
    elif t1.get("full_standard") is not None:
        t1_parts.append(f"std {t1['full_standard'] * 100.0:.1f}%")
    elif t1.get("fast_core") is not None:
        t1_parts.append(f"fast {t1['fast_core'] * 100.0:.1f}%")
    if t1.get("long_32k") is not None and m["active_key"] != "fast_core":
        t1_parts.append(f"32k {t1['long_32k'] * 100.0:.1f}%")
    if t1.get("procedural") is not None:
        t1_parts.append(f"proc {t1['procedural'] * 100.0:.1f}%")
    elif t1.get("proc_fast") is not None:
        t1_parts.append(f"proc_fast {t1['proc_fast'] * 100.0:.1f}%")
    if t1_parts:
        diag_lines.append((AMBER, "Top-1 match: " + " · ".join(t1_parts) + "."))

    # Footprint + Provenance Receipt line (with optional dual-scope disclosure & BPW mismatch warning)
    fp_parts: list[str] = []
    scope_tag = " [decoder-only]" if m.get("footprint_scope") == "decoder_only" else ""
    if m.get("effective_bpw") is not None:
        sz_s = f" ({m['disk_size_gib']:.2f} GiB)" if m.get("disk_size_gib") is not None else ""
        fp_parts.append(f"{m['effective_bpw']:.2f} eff. bpw{sz_s}{scope_tag}")
    elif m.get("routed_bpw") is not None:
        sz_s = f" ({m['disk_size_gib']:.2f} GiB)" if m.get("disk_size_gib") is not None else ""
        fp_parts.append(f"{m['routed_bpw']:.2f} routed bpw{sz_s}{scope_tag}")
    elif m.get("disk_size_gib") is not None:
        fp_parts.append(f"{m['disk_size_gib']:.2f} GiB disk{scope_tag}")
    fscopes = m.get("footprint_scopes") or {}
    if isinstance(fscopes.get("full_with_engram"), dict):
        fwe = fscopes["full_with_engram"]
        eng_bits = []
        if fwe.get("disk_size_gib") is not None:
            eng_bits.append(f"{fwe['disk_size_gib']:.2f} GiB")
        if fwe.get("effective_bpw") is not None:
            eng_bits.append(f"{fwe['effective_bpw']:.2f} bpw")
        if eng_bits:
            fp_parts.append(f"Full w/ Engram: {' / '.join(eng_bits)}")
    if m.get("bpw_consistency") == "mismatch" and m.get("bpw_computed_from_bytes") is not None:
        fp_parts.append(f"BPW CHECK MISMATCH (8*bytes/params={m['bpw_computed_from_bytes']:.2f})")
    if m.get("teacher_short"):
        fp_parts.append(f"Teacher: {m['teacher_short']}")
    if m.get("pack_sha256"):
        fp_parts.append(f"Pack: {m['pack_sha256'][:12]}")
    if m.get("kl_dtype"):
        fp_parts.append(m["kl_dtype"].upper())
    if fp_parts:
        diag_lines.append((MUTED, "Footprint & Receipt: " + " · ".join(fp_parts) + "."))

    if m.get("coverage_note"):
        diag_lines.append((AMBER, f"Coverage Note: {m['coverage_note']}"))

    if m.get("paired_note"):
        diag_lines.append((AMBER, m["paired_note"]))

    for col_code, dline in diag_lines:
        for wrapped in _wrap_box_lines(dline, content_w, indent="  "):
            lines.append(plain_box_line(wrapped, col_code))

    lines.append(f"{border_pre}╰{'─' * W}╯{rst}")

    # 6. Numbered Footnotes + Unnumbered Tail Summary / Legend below the box
    fn_width = W + 2
    for idx, note in enumerate(m["footnotes"], 1):
        head = f" {sup(idx)} "
        wrapped = textwrap.wrap(safe_text(note), width=fn_width - len(head))
        for j, wline in enumerate(wrapped):
            full_line = (head if j == 0 else " " * len(head)) + wline
            lines.append(f"\x1b[{MUTED}m{full_line}{rst}" if color else full_line)

    for sline in m.get("tail_summary_lines") or []:
        head = " · "
        wrapped = textwrap.wrap(safe_text(sline), width=fn_width - len(head))
        for j, wline in enumerate(wrapped):
            full_line = (head if j == 0 else " " * len(head)) + wline
            lines.append(f"\x1b[{MUTED}m{full_line}{rst}" if color else full_line)

    result = "\n".join(lines)
    assert_clean(
        result,
        public=m["public"],
        where=f"card({m['arm']})",
        allow_public_fitq=bool(m.get("allow_public_fitq")),
    )
    return result


# ---------------------------------------------------------------------------
# Paired Head-to-Head Diff PNG Card (`--compare-card`)
# ---------------------------------------------------------------------------

def load_compare_metrics(
    compare_path: Path,
    public: bool = False,
    baseline_arm_override: str | None = None,
    candidate_arm_override: str | None = None,
    family_override: str | None = None,
) -> dict[str, Any]:
    """Load and normalize a `compare_kl.py` JSON receipt for H2H card rendering."""
    if not compare_path.is_file():
        raise FileNotFoundError(f"Missing compare receipt: {compare_path}")
    d = json.loads(compare_path.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise ValueError(f"Expected JSON object in compare receipt {compare_path}")

    bmeta = dict(d.get("baseline_meta") or {})
    cmeta = dict(d.get("candidate_meta") or {})

    stem_body = re.sub(r"^compare_", "", compare_path.stem)
    if "_vs_" in stem_body:
        left_s, right_s = stem_body.split("_vs_", 1)
    else:
        left_s, right_s = stem_body, "candidate"

    base_arm = str(baseline_arm_override or bmeta.get("arm") or left_s.replace("_", "-"))
    cand_arm = str(candidate_arm_override or cmeta.get("arm") or right_s.replace("_", "-"))

    teacher_hint = str(cmeta.get("teacher_repo") or bmeta.get("teacher_repo") or "")
    fam_raw = str(family_override or stem_body.split("_")[0] or "")
    fam_disp = clean_family_display(fam_raw, teacher_hint)

    where_cmp = f"compare({compare_path.stem})"
    base_hf = str(bmeta.get("model_id_or_path") or bmeta.get("hf_repo") or "")
    cand_hf = str(cmeta.get("model_id_or_path") or cmeta.get("hf_repo") or "")
    rcpt_vis = d.get("visibility")
    rcpt_priv = str(rcpt_vis or "").strip().lower() in ("private", "internal", "hidden")
    base_priv = is_private_arm(base_arm, str(bmeta.get("format") or ""), visibility=bmeta.get("visibility") or rcpt_vis, hf_repo=base_hf)
    cand_priv = is_private_arm(cand_arm, str(cmeta.get("format") or ""), visibility=cmeta.get("visibility") or rcpt_vis, hf_repo=cand_hf)
    allow_public_fitq = (
        not rcpt_priv
        and not base_priv
        and not cand_priv
        and (is_allowed_public_fitq_repo(base_hf) or is_allowed_public_fitq_repo(cand_hf))
    )
    if public and (
        rcpt_priv
        or base_priv
        or cand_priv
        or (is_private_arm(compare_path.stem) and not allow_public_fitq)
        or bool(_INTERNAL_PRIVATE_ARM_RE.search(compare_path.stem))
    ):
        raise ValueError(
            f"Public scrub violation / private arm refused in compare_card({compare_path.stem}): "
            f"{cand_arm!r} vs {base_arm!r}"
        )

    ma = dict(d.get("macro_all") or {})
    mc = dict(d.get("macro_core") or {})
    mk = dict(d.get("macro_canary") or {})
    ov = dict(d.get("overall_paired_rows") or {})
    bm = dict(d.get("benchmax_alarm") or {})
    pdiag = dict(d.get("paired_diagnostics") or {})

    base_kl = _req_finite_nonneg(ma.get("base_macro_kl"), "macro_all.base_macro_kl", where_cmp)
    cand_kl = _req_finite_nonneg(ma.get("cand_macro_kl"), "macro_all.cand_macro_kl", where_cmp)
    drel_raw = ma.get("delta_rel_pct")
    if drel_raw is None or isinstance(drel_raw, bool) or not math.isfinite(float(drel_raw)):
        raise ValueError(f"Missing or non-finite macro_all.delta_rel_pct in {where_cmp}: {drel_raw!r}")
    drel = float(drel_raw)

    raw_ci95 = ma.get("ci95_rel_pct")
    ci95: list[float] | None = None
    if raw_ci95 is not None:
        if not isinstance(raw_ci95, list) or len(raw_ci95) != 2:
            raise ValueError(f"Invalid macro_all.ci95_rel_pct in {where_cmp}: {raw_ci95!r}")
        c0, c1 = float(raw_ci95[0]), float(raw_ci95[1])
        if not (math.isfinite(c0) and math.isfinite(c1)) or c0 > c1:
            raise ValueError(f"Invalid bounds in macro_all.ci95_rel_pct in {where_cmp}: {raw_ci95!r}")
        ci95 = [c0, c1]

    by_dom_raw = dict(d.get("by_domain") or {})
    ordered_doms = [k for k in DOMAIN_ORDER if k in by_dom_raw] + [
        k for k in sorted(by_dom_raw) if k not in DOMAIN_ORDER
    ]
    domain_rows: list[dict[str, Any]] = []
    pt_wins = 0
    sig_wins = 0
    sig_losses = 0
    for dom in ordered_doms:
        di = by_dom_raw[dom]
        dm_base = _req_finite_nonneg(di.get("base_mean"), f"by_domain[{dom}].base_mean", where_cmp)
        dm_cand = _req_finite_nonneg(di.get("cand_mean"), f"by_domain[{dom}].cand_mean", where_cmp)
        dm_rel = float(di.get("delta_rel_pct", 0.0))
        if not math.isfinite(dm_rel):
            raise ValueError(f"Non-finite by_domain[{dom}].delta_rel_pct in {where_cmp}")
        dm_ci = di.get("ci95_rel_pct")
        if dm_rel < 0.0:
            pt_wins += 1
        sig = "tie"
        ci_pair: list[float] | None = None
        if isinstance(dm_ci, list) and len(dm_ci) == 2:
            lo_u, hi_u = float(dm_ci[0]), float(dm_ci[1])
            if not (math.isfinite(lo_u) and math.isfinite(hi_u)) or lo_u > hi_u:
                raise ValueError(f"Invalid by_domain[{dom}].ci95_rel_pct in {where_cmp}: {dm_ci!r}")
            ci_pair = [lo_u, hi_u]
            # Evaluate significance strictly on UNROUNDED CI bounds; missing CI is NEVER a significant win/loss
            if hi_u < 0.0:
                sig = "win"
                sig_wins += 1
            elif lo_u > 0.0:
                sig = "loss"
                sig_losses += 1
        domain_rows.append(
            {
                "domain": dom,
                "label": DOMAIN_LABELS.get(dom, dom.replace("canary_", "").replace("_", " ").title()),
                "is_canary": bool(di.get("is_canary", dom.startswith("canary_"))),
                "base_mean": dm_base,
                "cand_mean": dm_cand,
                "delta_rel_pct": dm_rel,
                "ci95_rel_pct": ci_pair,
                "win_rate_pct": float(di.get("win_rate", 0.0)) * 100.0,
                "sig": sig,
            }
        )

    by_slice: list[tuple[str, float]] = []
    for sk in ("fast_core", "full_extension", "long_32k"):
        si = (d.get("by_slice") or {}).get(sk)
        if isinstance(si, dict) and si.get("delta_rel_pct") is not None:
            short_k = {"fast_core": "fast", "full_extension": "ext", "long_32k": "32k"}[sk]
            by_slice.append((short_k, float(si["delta_rel_pct"])))

    by_pos: list[tuple[str, float]] = []
    for pk, plbl in (("0_512", "0-512"), ("512_2048", "512-2K"), ("2048_8192", "2K-8K"), ("8192_plus", "8K+")):
        pi = (d.get("by_pos_bucket") or {}).get(pk)
        if isinstance(pi, dict) and pi.get("delta_rel_pct") is not None:
            by_pos.append((plbl, float(pi["delta_rel_pct"])))

    by_tier = {}
    for tk, ti in (d.get("by_tier") or {}).items():
        if isinstance(ti, dict) and ti.get("delta_rel_pct") is not None:
            by_tier[tk] = float(ti["delta_rel_pct"])

    bm_status = str(bm.get("status") or "N/A").upper()
    bm_did_pp = _opt_float(bm.get("did_rel_pp"))
    bm_reason = safe_text(str(bm.get("reason") or ""))

    raw_n_boot = d.get("bootstrap_resamples")
    if raw_n_boot is None:
        raw_n_boot = d.get("n_bootstrap")
    if raw_n_boot is None:
        raw_n_boot = d.get("bootstrap")
    n_boot = int(raw_n_boot) if (raw_n_boot is not None and not isinstance(raw_n_boot, bool) and int(raw_n_boot) > 0) else None

    return {
        "id": compare_path.stem,
        "family_display": fam_disp,
        "baseline_arm": base_arm,
        "candidate_arm": cand_arm,
        "allow_public_fitq": allow_public_fitq,
        "base_bpw": _opt_positive_strict(bmeta.get("effective_bpw") or bmeta.get("routed_bpw"), "baseline_meta.bpw", where_cmp),
        "cand_bpw": _opt_positive_strict(cmeta.get("effective_bpw") or cmeta.get("routed_bpw"), "candidate_meta.bpw", where_cmp),
        "verdict": str(d.get("verdict") or "UNKNOWN").upper(),
        "verdict_reason": safe_text(str(d.get("verdict_reason") or "")),
        "base_macro_kl": base_kl,
        "cand_macro_kl": cand_kl,
        "base_fidelity_pct": fidelity_from_kl(base_kl),
        "cand_fidelity_pct": fidelity_from_kl(cand_kl),
        "delta_rel_pct": drel,
        "ci95_rel_pct": ci95,
        "core_delta_rel_pct": _opt_float(mc.get("delta_rel_pct")),
        "canary_delta_rel_pct": _opt_float(mk.get("delta_rel_pct")),
        "domain_rows": domain_rows,
        "pt_wins": pt_wins,
        "sig_wins": sig_wins,
        "sig_losses": sig_losses,
        "domains_total": len(domain_rows),
        "regressions_count": len(d.get("regressions") or []),
        "rows": int(ov.get("n_rows", 0)),
        "wins": int(ov.get("wins", 0)),
        "losses": int(ov.get("losses", 0)),
        "win_rate_pct": float(ov.get("win_rate", 0.0)) * 100.0,
        "scored_tokens": int(ov.get("scored_tokens", 0)),
        "n_boot": n_boot,
        "pack_sha256": str(d.get("pack_sha256") or ""),
        "bm_status": bm_status,
        "bm_did_rel_pp": bm_did_pp,
        "bm_reason": bm_reason,
        "by_slice": by_slice,
        "by_pos": by_pos,
        "by_tier": by_tier,
        "paired_diagnostics": pdiag,
        "public": public,
    }


def _diverging_bar(delta_pct: float, half_w: int = 10, max_pct: float = 30.0, sig: str = "win") -> tuple[str, str]:
    """Return (plain_bar_2*half_w+1, color_side: 'win'|'loss'|'tie')."""
    mag = min(abs(delta_pct), max_pct)
    filled = int(round((mag / max_pct) * half_w))
    if abs(delta_pct) > 0.25 and filled == 0:
        filled = 1
    ch = "█" if sig in ("win", "loss") else "▒"
    overflow = abs(delta_pct) > max_pct
    if delta_pct < 0:
        left_bar = ch * filled
        if overflow and filled >= 1:
            left_bar = "◄" + ch * (filled - 1)
        left = left_bar.rjust(half_w)
        right = " " * half_w
        side = "win" if sig == "win" else "tie"
    elif delta_pct > 0:
        right_bar = ch * filled
        if overflow and filled >= 1:
            right_bar = ch * (filled - 1) + "►"
        left = " " * half_w
        right = right_bar.ljust(half_w)
        side = "loss" if sig == "loss" else "tie"
    else:
        left = " " * half_w
        right = " " * half_w
        side = "tie"
    return f"{left}│{right}", side


def build_compare_card_ansi(cm: dict[str, Any], color: bool = True) -> str:
    """Build a RealMark-sister Paired Head-to-Head Diff TUI card."""
    W = BOX_INNER
    pad_l = 2
    content_w = W - pad_l * 2  # 88 chars

    border_pre = f"\x1b[0;{BG_RGB};{WHITE}m" if color else ""
    rst = "\x1b[0m" if color else ""

    def paint(code: str, text: str) -> str:
        if not color:
            return text
        return f"\x1b[0;{BG_RGB};{code}m{text}"

    def box_row(raw_styled: str, visible_len: int) -> str:
        rem = max(0, W - pad_l - visible_len)
        left_pad = paint(CREAM, " " * pad_l)
        right_pad = paint(CREAM, " " * rem)
        return f"{border_pre}│{left_pad}{raw_styled}{right_pad}{border_pre}│{rst}"

    def plain_box_line(text: str, code: str = AMBER) -> str:
        t = safe_text(text)[:content_w]
        return box_row(paint(code, t), len(t))

    lines: list[str] = []
    lines.append(f"{border_pre}╭{'─' * W}╮{rst}")

    # 1. Header (preserve both candidate & baseline variant suffixes)
    hdr = f"QuantMark Paired H2H · {cm['family_display']} · {cm['candidate_arm']} vs {cm['baseline_arm']}"
    if len(hdr) > content_w:
        prefix = "QuantMark H2H · "
        rem_b = max(20, content_w - len(prefix) - 4)
        half = rem_b // 2
        c_short = _middle_truncate(str(cm["candidate_arm"]), half, keep_tail=14)
        b_short = _middle_truncate(str(cm["baseline_arm"]), rem_b - len(c_short), keep_tail=14)
        hdr = f"{prefix}{c_short} vs {b_short}"
    hdr = safe_text(hdr)[:content_w]
    lines.append(box_row(paint("1;" + CREAM, hdr), len(hdr)))

    # 2. Hero line 1: Delta + CI + Verdict
    drel = cm["delta_rel_pct"]
    ci_raw = cm.get("ci95_rel_pct")
    v_str = cm["verdict"]
    v_col = GOOD if v_str == "PASS" else (WARNING if v_str in ("REJECT", "FAIL") else AMBER)
    d_col = GOOD if drel < 0 else (WARNING if drel > 0 else CREAM)
    if ci_raw is not None:
        ci0, ci1 = ci_raw
        ci_full_str = f"95% CI [{ci0:+.2f}%, {ci1:+.2f}%]"
        ci_compact_str = f"CI [{ci0:+.1f}%,{ci1:+.1f}%]"
    else:
        ci_full_str = "95% CI N/A"
        ci_compact_str = "CI N/A"
    hl1_segs = [
        (AMBER, "Macro KL: "),
        ("1;" + d_col, f"{drel:+.2f}%"),
        (AMBER, f" ({cm['base_macro_kl']:.5f} -> {cm['cand_macro_kl']:.5f}, {ci_full_str}) · "),
        ("1;" + v_col, v_str),
    ]
    hl1_len = sum(len(t) for _, t in hl1_segs)
    if hl1_len > content_w:
        hl1_segs = [
            (AMBER, "Macro KL: "),
            ("1;" + d_col, f"{drel:+.2f}%"),
            (AMBER, f" ({cm['base_macro_kl']:.4f}->{cm['cand_macro_kl']:.4f}, {ci_compact_str}) · "),
            ("1;" + v_col, v_str),
        ]
        hl1_len = sum(len(t) for _, t in hl1_segs)
    lines.append(box_row("".join(paint(c, t) for c, t in hl1_segs), hl1_len))

    # 3. Hero line 2: Fidelity + Sig domains won + Regressions + Benchmax DiD
    bfid = cm.get("base_fidelity_pct") or 0.0
    cfid = cm.get("cand_fidelity_pct") or 0.0
    fid_pp = cfid - bfid
    bm_st = cm["bm_status"]
    bm_col = benchmax_ansi_color(bm_st)
    bm_pp = f" ({cm['bm_did_rel_pp']:+.2f}%)" if cm.get("bm_did_rel_pp") is not None else ""
    hl2_segs = [
        (MUTED, f"Fidelity {bfid:.1f}%->{cfid:.1f}% ({fid_pp:+.2f}pp) · "),
        (GOOD if cm["sig_wins"] > cm["sig_losses"] else AMBER, f"{cm['sig_wins']}/{cm['domains_total']} sig. won"),
        (MUTED, f" ({cm['pt_wins']} pt) · "),
        (GOOD if cm["regressions_count"] == 0 else WARNING, f"{cm['regressions_count']} reg"),
        (MUTED, " · BM DiD: "),
        ("1;" + bm_col, f"{bm_st}{bm_pp}"),
    ]
    hl2_len = sum(len(t) for _, t in hl2_segs)
    lines.append(box_row("".join(paint(c, t) for c, t in hl2_segs), hl2_len))

    # 4. Optional Hero line 3: BPW + v1.0 paired_diagnostics (cliff_rate_1, control_kl, beta_ctx)
    aux_parts: list[str] = []
    if cm.get("base_bpw") is not None and cm.get("cand_bpw") is not None:
        aux_parts.append(f"BPW {cm['base_bpw']:.2f}->{cm['cand_bpw']:.2f}")
    pdiag = cm.get("paired_diagnostics") or {}
    if isinstance(pdiag.get("cliff_rate_1"), dict) and pdiag["cliff_rate_1"].get("delta_rel_pct") is not None:
        c1_d = float(pdiag["cliff_rate_1"]["delta_rel_pct"])
        aux_parts.append(f"Cliff@1 {c1_d:+.1f}%")
    if isinstance(pdiag.get("control_kl"), dict) and pdiag["control_kl"].get("delta_rel_pct") is not None:
        ck_d = float(pdiag["control_kl"]["delta_rel_pct"])
        aux_parts.append(f"ControlKL {ck_d:+.1f}%")
    bctx_v, bctx_st = _extract_beta_ctx_scalar(pdiag.get("beta_ctx"))
    bctx_s = _format_beta_ctx(bctx_v, bctx_st)
    if bctx_s:
        aux_parts.append(f"beta_ctx {bctx_s}")
    if isinstance(pdiag.get("tail_kl_1"), dict) and pdiag["tail_kl_1"].get("delta_rel_pct") is not None:
        aux_parts.append(f"TailKL@1 {float(pdiag['tail_kl_1']['delta_rel_pct']):+.1f}%")
    if aux_parts:
        for wrapped in _wrap_box_lines("Paired v1.0: " + " · ".join(aux_parts), content_w, indent="  "):
            lines.append(plain_box_line(wrapped, CREAM))

    lines.append(plain_box_line("", CREAM))

    # 5. 10-Domain Diverging Bar Table
    # Widths: 14 + 1 + 7 + 1 + 7 + 1 + 7 + 1 + 17 + 1 + 5 + 1 + 21 = 83 <= 88
    tbl_hdr = (
        f"{'Domain':<14} {'Base':>7} {'Cand':>7} {'Delta%':>7} "
        f"{'95% CI (%)':>17} {'Win%':>5} {'<-Better │ Worse->':^21}"
    )
    lines.append(plain_box_line(tbl_hdr, MUTED))

    for row in cm["domain_rows"]:
        c_dom = f"{row['label']:<14}"[:14]
        c_base = f"{row['base_mean']:.5f}"
        c_cand = f"{row['cand_mean']:.5f}"
        c_drel = f"{row['delta_rel_pct']:+.1f}%".rjust(7)
        if row["ci95_rel_pct"]:
            c_ci = f"[{row['ci95_rel_pct'][0]:+.1f}, {row['ci95_rel_pct'][1]:+.1f}]".rjust(17)
        else:
            c_ci = "-".rjust(17)
        c_win = f"{row['win_rate_pct']:4.0f}%"
        bar_str, bar_side = _diverging_bar(row["delta_rel_pct"], half_w=10, max_pct=30.0, sig=row["sig"])
        d_col_r = GOOD if row["sig"] == "win" else (WARNING if row["sig"] == "loss" else MUTED)
        bar_col = GOOD if bar_side == "win" else (WARNING if bar_side == "loss" else MUTED)
        dom_col = MUTED if row["is_canary"] else AMBER

        left_bar, right_bar = bar_str.split("│", 1)
        styled = (
            paint(dom_col, c_dom + " ")
            + paint(MUTED, c_base + " ")
            + paint(CREAM, c_cand + " ")
            + paint("1;" + d_col_r, c_drel)
            + paint(MUTED, " " + c_ci + " ")
            + paint(AMBER, c_win + " ")
            + paint(bar_col, left_bar)
            + paint(MUTED, "│")
            + paint(bar_col, right_bar)
        )
        vis_len = 14 + 1 + 7 + 1 + 7 + 1 + 7 + 1 + 17 + 1 + 5 + 1 + len(bar_str)
        lines.append(box_row(styled, vis_len))

    lines.append(plain_box_line("", CREAM))

    # 6. Bottom Summary: Slices, Position Buckets, Tiers, Receipt, Verdict Reason
    bottom_lines: list[tuple[str, str]] = []
    if cm["by_slice"]:
        sl_txt = " · ".join(f"{k} {v:+.2f}%" for k, v in cm["by_slice"])
        pos_txt = " · ".join(f"{k} {v:+.2f}%" for k, v in cm["by_pos"]) if cm["by_pos"] else ""
        if pos_txt:
            bottom_lines.append((AMBER, f"Slices: {sl_txt}  |  Pos: {pos_txt}"))
        else:
            bottom_lines.append((AMBER, f"Slices: {sl_txt}"))

    tier_parts = []
    if "public" in cm["by_tier"]:
        tier_parts.append(f"public {cm['by_tier']['public']:+.2f}%")
    if "private_vault" in cm["by_tier"]:
        tier_parts.append(f"private {cm['by_tier']['private_vault']:+.2f}%")
    if tier_parts:
        bm_txt = f"Benchmax DiD (macro): {bm_st}{bm_pp}"
        bottom_lines.append((AMBER, f"Tiers (tok): {' · '.join(tier_parts)}  |  {bm_txt}"))

    rcpt_parts = [
        f"{cm['rows']} paired rows ({cm['wins']}W/{cm['losses']}L, {cm['win_rate_pct']:.1f}%)",
        f"{_fmt_tokens_short(cm['scored_tokens'])} tok",
    ]
    if cm.get("n_boot") is not None:
        rcpt_parts.append(f"boot {cm['n_boot']:,}")
    if cm["pack_sha256"]:
        rcpt_parts.append(f"pack {cm['pack_sha256'][:12]}")
    bottom_lines.append((MUTED, "Receipt: " + " · ".join(rcpt_parts) + "."))

    if cm["verdict_reason"]:
        bottom_lines.append((CREAM, f"Verdict: {cm['verdict_reason']}"))

    for col_code, dline in bottom_lines:
        for wrapped in _wrap_box_lines(dline, content_w, indent="  "):
            lines.append(plain_box_line(wrapped, col_code))

    lines.append(f"{border_pre}╰{'─' * W}╯{rst}")

    legend = " · Solid bar = 95% CI significant (excludes 0%); shaded bar = CI spans 0% (ns); clamped at +-30%."
    lines.append(f"\x1b[{MUTED}m{legend}{rst}" if color else legend)

    result = "\n".join(lines)
    assert_clean(
        result,
        public=cm["public"],
        where=f"compare_card({cm['id']})",
        allow_public_fitq=bool(cm.get("allow_public_fitq")),
    )
    return result


def render_segment(seg: str, fg: str | None, bold: bool, dim: bool) -> str:
    styles = []
    if fg:
        styles.append(f"color:{fg}")
    if bold:
        styles.append("font-weight:700")
    if dim:
        styles.append("opacity:0.78")
    style_attr = f' style="{";".join(styles)}"' if styles else ""

    out = []
    buf = []

    def flush() -> None:
        if not buf:
            return
        txt = html.escape("".join(buf))
        buf.clear()
        out.append(f"<span{style_attr}>{txt}</span>" if style_attr else txt)

    for ch in seg:
        cp = ord(ch)
        if 0x2800 <= cp <= 0x28FF:
            flush()
            out.append(f'<span class="br"{style_attr}>{html.escape(ch)}</span>')
        else:
            buf.append(ch)
    flush()
    return "".join(out)


def ansi_to_html(text: str) -> str:
    out_lines = []
    for line in text.splitlines():
        fg = None
        bold = False
        dim = False
        parts = []
        pos = 0
        for match in ANSI_RE.finditer(line):
            seg = line[pos : match.start()]
            if seg:
                parts.append(render_segment(seg, fg, bold, dim))
            codes = [int(c) for c in match.group(1).split(";") if c.isdigit()] if match.group(1) else [0]
            i = 0
            while i < len(codes):
                code = codes[i]
                if code == 0:
                    fg, bold, dim = None, False, False
                elif code == 1:
                    bold = True
                elif code == 2:
                    dim = True
                elif code == 22:
                    bold, dim = False, False
                elif code == 39:
                    fg = None
                elif code == 38 and i + 4 < len(codes) and codes[i + 1] == 2:
                    fg = f"rgb({codes[i+2]},{codes[i+3]},{codes[i+4]})"
                    i += 4
                elif code == 48 and i + 4 < len(codes) and codes[i + 1] == 2:
                    i += 4
                i += 1
            pos = match.end()
        tail = line[pos:]
        if tail:
            parts.append(render_segment(tail, fg, bold, dim))
        out_lines.append("".join(parts))
    return "\n".join(out_lines)


CARD_BRAND_LABEL = "Kindling AI · QuantMark"
CARD_REPO_URL = "github.com/kindlingai/quantmark"

CARD_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #13100d;
    padding: 24px;
    display: inline-block;
    font-family: "DejaVu Sans Mono", "Liberation Mono", ui-monospace, monospace;
    -webkit-font-smoothing: antialiased;
  }
  .term {
    background: #1c1917;
    border: 1px solid #35302c;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 18px 44px rgba(0,0,0,0.55);
    display: inline-block;
  }
  .bar {
    background: #231f1c;
    border-bottom: 1px solid #35302c;
    padding: 10px 16px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  .r { background: #ff5f56; }
  .y { background: #ffbd2e; }
  .g { background: #27c93f; }
  .title {
    margin-left: 10px;
    color: #e6e0d6;
    font-size: 13px;
    font-family: "Space Grotesk", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-weight: 600;
  }
  .badge {
    margin-left: auto;
    color: #eab531;
    background: rgba(234, 181, 49, 0.12);
    border: 1px solid rgba(234, 181, 49, 0.32);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 11.5px;
    font-family: "Space Grotesk", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-weight: 600;
    white-space: nowrap;
  }
  .badge-pass {
    color: #6ee7a0;
    background: rgba(110, 231, 160, 0.14);
    border-color: rgba(110, 231, 160, 0.36);
  }
  .badge-reject {
    color: #ef6a50;
    background: rgba(239, 106, 80, 0.16);
    border-color: rgba(239, 106, 80, 0.40);
  }
  pre {
    padding: 18px 22px 16px 22px;
    color: #e6e0d6;
    font-family: "DejaVu Sans Mono", "Liberation Mono", ui-monospace, monospace;
    font-size: 13.5px;
    line-height: 1.18;
    white-space: pre;
    font-variant-ligatures: none;
  }
  .br { display: inline-block; width: 1ch; text-align: center; }
  .footer {
    background: #231f1c;
    border-top: 1px solid #35302c;
    padding: 8px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    font-size: 12px;
    color: #92897b;
    font-family: "DejaVu Sans Mono", "Liberation Mono", ui-monospace, monospace;
  }
  .footer-brand {
    color: #92897b;
    font-weight: 500;
  }
  .footer-url {
    color: #eab531;
    font-weight: 600;
    letter-spacing: 0.01em;
  }
"""


def build_html_doc(
    title: str,
    badge: str,
    body_html: str,
    public: bool = False,
    badge_tone: str = "amber",
    allow_public_fitq: bool = False,
) -> str:
    assert_clean(title, public=public, where="window_title", allow_public_fitq=allow_public_fitq)
    assert_clean(badge, public=public, where="badge", allow_public_fitq=allow_public_fitq)
    assert_clean(CARD_BRAND_LABEL, public=public, where="footer_brand", allow_public_fitq=allow_public_fitq)
    assert_clean(CARD_REPO_URL, public=public, where="footer", allow_public_fitq=allow_public_fitq)
    bcls = "badge"
    if badge_tone == "pass":
        bcls = "badge badge-pass"
    elif badge_tone == "reject":
        bcls = "badge badge-reject"
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{CARD_CSS}</style></head><body>"
        '<div class="term">'
        '<div class="bar">'
        '<span class="dot r"></span><span class="dot y"></span><span class="dot g"></span>'
        f'<span class="title">{html.escape(safe_text(title))}</span>'
        f'<span class="{bcls}">{html.escape(safe_text(badge))}</span>'
        "</div>"
        f"<pre>{body_html}</pre>"
        '<div class="footer">'
        f'<span class="footer-brand">{html.escape(CARD_BRAND_LABEL)}</span>'
        f'<span class="footer-url">{html.escape(CARD_REPO_URL)}</span>'
        "</div>"
        "</div></body></html>"
    )


def render_jobs_to_png(jobs: list[dict[str, Any]], strip_meta: bool = True) -> None:
    """Render one or more prepared card HTML docs to @2x Retina PNGs in one Chromium session."""
    if not jobs:
        return
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "playwright is required to render PNG cards: pip install playwright && playwright install chromium"
        ) from exc

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1500}, device_scale_factor=2)
        for job in jobs:
            out_path = Path(job["out"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            page.set_content(job["html"])
            raw_png = page.locator("body").screenshot()
            final_png = strip_png_bytes(raw_png) if strip_meta else raw_png
            out_path.write_bytes(final_png)
            print(f"wrote {out_path} ({len(final_png):,} B)")
        browser.close()


def prepare_arm_job(
    arm_dir: Path,
    out_path: Path,
    prefer_slice: str = "auto",
    title: str | None = None,
    badge: str | None = None,
    compare_path: Path | None = None,
    public: bool = False,
    strict_bpw: bool = True,
    benchmax_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    metrics = load_arm_metrics(
        arm_dir,
        prefer_slice=prefer_slice,
        compare_path=compare_path,
        public=public,
        strict_bpw=strict_bpw,
        benchmax_override=benchmax_override,
    )
    fmt_ple = f"{metrics['format'].upper()} / {metrics['ple_mode']}" if metrics["ple_mode"] else metrics["format"].upper()
    bpw_tag = ""
    if metrics.get("effective_bpw") is not None:
        bpw_tag = f" · {metrics['effective_bpw']:.2f} eff. bpw"
    elif metrics.get("routed_bpw") is not None:
        bpw_tag = f" · {metrics['routed_bpw']:.2f}r bpw"
    final_badge = badge or ("QuantMark Fast" if metrics["is_fast"] else "QuantMark")
    final_title = title or f"{metrics['family_display']} · {metrics['arm']} · {fmt_ple}{bpw_tag}"
    ansi_card = build_card_ansi(metrics, color=True)
    doc_html = build_html_doc(
        final_title,
        final_badge,
        ansi_to_html(ansi_card),
        public=public,
        allow_public_fitq=bool(metrics.get("allow_public_fitq")),
    )
    return {"out": str(out_path), "html": doc_html}, ansi_card, metrics


def prepare_compare_job(
    compare_path: Path,
    out_path: Path,
    title: str | None = None,
    badge: str | None = None,
    public: bool = False,
    baseline_arm_override: str | None = None,
    candidate_arm_override: str | None = None,
    family_override: str | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    cm = load_compare_metrics(
        compare_path,
        public=public,
        baseline_arm_override=baseline_arm_override,
        candidate_arm_override=candidate_arm_override,
        family_override=family_override,
    )
    bpw_bit = ""
    if cm.get("base_bpw") is not None and cm.get("cand_bpw") is not None:
        bpw_bit = f" ({cm['cand_bpw']:.2f} vs {cm['base_bpw']:.2f} bpw)"
    final_title = title or f"{cm['family_display']} · {cm['candidate_arm']} vs {cm['baseline_arm']}{bpw_bit}"
    final_badge = badge or f"QuantMark H2H · {cm['verdict']}"
    tone = "pass" if cm["verdict"] == "PASS" else ("reject" if cm["verdict"] in ("REJECT", "FAIL") else "amber")
    ansi_card = build_compare_card_ansi(cm, color=True)
    doc_html = build_html_doc(
        final_title,
        final_badge,
        ansi_to_html(ansi_card),
        public=public,
        badge_tone=tone,
        allow_public_fitq=bool(cm.get("allow_public_fitq")),
    )
    return {"out": str(out_path), "html": doc_html}, ansi_card, cm


def discover_arm_dirs(results_dir: Path) -> list[Path]:
    """Auto-discover every <arm> directory under results_dir that has scores/summary.json."""
    if not results_dir.is_dir():
        return []
    found: list[Path] = []
    for child in sorted(results_dir.iterdir()):
        if child.is_dir() and (child / "scores" / "summary.json").is_file():
            found.append(child)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm_dir", nargs="?", type=Path, help="Completed QuantMark arm directory (contains scores/summary.json)")
    ap.add_argument("--out", type=Path, default=None, help="Output PNG path")
    ap.add_argument("--compare-card", type=Path, default=None, help="Render a Paired Head-to-Head Diff PNG card from a compare_*.json receipt")
    ap.add_argument("--all", action="store_true", help="Batch-render all discovered arms under --results-dir")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory to scan with --all")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output card directory with --all (default: <results-dir>/hub-leaderboard/cards)")
    ap.add_argument("--slice", dest="prefer_slice", default="auto", choices=["auto", "full_release", "fast_core"], help="Slice to render")
    ap.add_argument("--title", default=None, help="Override terminal window title")
    ap.add_argument("--badge", default=None, help="Override window pill badge")
    ap.add_argument("--compare", type=Path, default=None, help="Optional paired compare_*.json to summarize in single-arm diagnostics")
    ap.add_argument("--public", action="store_true", help="Enforce strict public scrub (skip private arms in --all)")
    ap.add_argument("--exclude-pattern", default=None, help="Optional regex to exclude matching arms in --all mode")
    ap.add_argument("--print-text", action="store_true", help="Print plain-text card to stdout (no PNG if --out omitted)")
    ap.add_argument("--print-ansi", action="store_true", help="Print ANSI-colored card to stdout (no PNG if --out omitted)")
    ap.add_argument("--no-strip", action="store_true", help="Do not strip ancillary PNG metadata chunks")
    ap.add_argument("--allow-bpw-mismatch", action="store_true", help="Flag rather than fail-closed on contradictory effective_bpw vs 8*bytes/params")
    args = ap.parse_args()

    extra_excl = re.compile(args.exclude_pattern, re.IGNORECASE) if args.exclude_pattern else None
    strict_bpw = not args.allow_bpw_mismatch

    if args.compare_card:
        out_path = args.out or args.compare_card.with_suffix(".png")
        job, ansi_card, _ = prepare_compare_job(
            args.compare_card,
            out_path,
            title=args.title,
            badge=args.badge,
            public=args.public,
        )
        if args.print_ansi:
            print(ansi_card)
        elif args.print_text:
            print(ANSI_RE.sub("", ansi_card))
        if args.out or (not args.print_text and not args.print_ansi):
            render_jobs_to_png([job], strip_meta=not args.no_strip)
        return

    if args.all:
        if not args.results_dir.is_dir():
            raise SystemExit(f"ERROR: Results directory does not exist: {args.results_dir}")
        arm_dirs = discover_arm_dirs(args.results_dir)
        out_dir = args.out_dir or (args.results_dir / "hub-leaderboard" / "cards")
        jobs: list[dict[str, Any]] = []
        skipped = 0
        for adir in arm_dirs:
            sum_obj = _load_json_opt(adir / "scores" / "summary.json") or {}
            run_meta = _load_json_opt(adir / "run_meta.json") or {}
            meta = dict(sum_obj.get("metadata") or {})
            meta.update({k: v for k, v in run_meta.items() if v is not None})
            arm_nm = str(meta.get("arm") or adir.name)
            fmt_s = str(meta.get("format") or "")
            hf_s = str(meta.get("model_id_or_path") or meta.get("hf_repo") or "")
            if args.public and (
                is_private_arm(adir.name, fmt_s, visibility=meta.get("visibility"), extra_exclude=extra_excl, hf_repo=hf_s)
                or is_private_arm(arm_nm, fmt_s, visibility=meta.get("visibility"), extra_exclude=extra_excl, hf_repo=hf_s)
            ):
                skipped += 1
                continue
            job, _, _ = prepare_arm_job(
                adir,
                out_dir / f"{adir.name}.png",
                prefer_slice=args.prefer_slice,
                title=args.title,
                badge=args.badge,
                public=args.public,
                strict_bpw=strict_bpw,
            )
            jobs.append(job)
        render_jobs_to_png(jobs, strip_meta=not args.no_strip)
        print(f"Rendered {len(jobs)} QuantMark card(s) into {out_dir} (skipped {skipped} private).")
        return

    if not args.arm_dir:
        ap.error("Provide <arm_dir>, --compare-card <json>, or --all")

    out_path = args.out or (args.arm_dir / "quantmark_card.png")
    job, ansi_card, _ = prepare_arm_job(
        args.arm_dir,
        out_path,
        prefer_slice=args.prefer_slice,
        title=args.title,
        badge=args.badge,
        compare_path=args.compare,
        public=args.public,
        strict_bpw=strict_bpw,
    )
    if args.print_ansi:
        print(ansi_card)
    elif args.print_text:
        print(ANSI_RE.sub("", ansi_card))

    if args.out or (not args.print_text and not args.print_ansi):
        render_jobs_to_png([job], strip_meta=not args.no_strip)


if __name__ == "__main__":
    main()

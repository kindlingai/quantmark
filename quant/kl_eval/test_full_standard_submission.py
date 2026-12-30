"""Community exact `full_standard` runs: validation, frontier rule, promotion and superseding."""
from __future__ import annotations

import json
import math
import shlex
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from quant.kl_eval import build_leaderboard as bl
from quant.kl_eval import validate_submission as vs
from quant.kl_eval.test_card_and_leaderboard import _write_arm

REPO, SHA1 = "maker/Qwen4-35B-A3B-iqr", "a" * 40


def _sub(slug: str, file: str, kl: float = 0.01, exact: bool = True, **over: Any) -> dict[str, Any]:
    repo, rev, dtype = vs.TEACHERS["qwen4"]
    n = 21 if exact else 7
    d: dict[str, Any] = {
        "schema_version": vs.SCHEMA_VERSION_V11 if exact else vs.SCHEMA_VERSION,
        "model_family": "qwen4", "teacher_repo": repo, "teacher_revision": rev, "teacher_dtype": dtype,
        "slug": slug, "display_label": slug, "provider": "Maker", "format": "rad", "hf_repo": REPO,
        "commit_sha": SHA1, "quant_file": file, "corpus_version": vs.CORPUS_VERSION, "corpus_sha256": "b" * 64,
        "kl_mode": "exact_full_vocab" if exact else "topk_api_k20", "topk_k": 0 if exact else 20,
        "scoring_mode": "exact_full_vocab" if exact else "topk_lower_bound",
        "disk_size_gib": 25.0, "gpu_vram_gib": 15.0, "ram_offload_gib": 10.0, "effective_bpw": 3.677,
        "macro_all_kl": kl, "fidelity_pct": round(100 * math.exp(-kl), 4), "top1_match_rate": 0.95,
        "by_domain": {
            x: {"mean_kl": kl, "rows": n, "scored_tokens": n * 10, "fidelity_pct": round(100 * math.exp(-kl), 4),
                "is_canary": x in vs.CANARY_DOMAINS} for x in vs.DOMAINS
        },
        "runner": "quantmark-cli", "submitter": "@tester", "trust_tier": "community", "tokenizer_hash": "d" * 64,
        "slice": "full_standard" if exact else "fast_core", "suite_complete": False,
    }
    if exact:
        d["logit_hash_spec"] = vs.LOGIT_HASH_SPEC
        d["row_receipts"] = [
            {"row_id": f"{x}:{i}", "domain": x, "slice": "fast_core", "scored_tokens": 10, "row_kl": kl,
             "row_top1_pct": 95.0, "row_logit_hash": "e" * 64} for x in vs.DOMAINS for i in range(n)
        ]
        d["row_receipts_sha256"] = vs.canonical_sha256(d["row_receipts"])
    d.update(over)
    return _seal(d)


def _seal(d: dict[str, Any]) -> dict[str, Any]:
    d["run_digest_sha256"] = vs.compute_run_digest(d)
    return d


def _verification(sub: dict[str, Any], **over: Any) -> dict[str, Any]:
    v = {
        "status": "verified", "verifier_version": "quantmark-verify-fast-v1.0", "verified_at_utc": "2026-12-23T21:00:00Z",
        "run_digest_sha256": sub["run_digest_sha256"], "commit_sha_verified": sub["commit_sha"],
        "sampled_public_rows": 8, "max_abs_row_kl_diff": 2e-6, "private_canary_rows": 10, "canary_did_status": "PASS",
        "private_canary_macro_kl": 0.0123, **over,
    }
    v["verification_digest_sha256"] = vs.canonical_sha256(v)
    return v


def _build(tmp_path: Path, subs: list[dict[str, Any]], verifications: list[dict[str, Any]] = ()) -> dict[str, Any]:
    res, sd = tmp_path / "results", tmp_path / "subs"
    _write_arm(res, "qwen4-ours", macro_kl=0.05, effective_bpw=3.5, disk_size_gib=26.0, v1_fields=True)
    sd.mkdir()
    for i, s in enumerate(subs):
        (sd / f"{i}.json").write_text(json.dumps(s), encoding="utf-8")
    for i, v in enumerate(verifications):
        (res / "verifications").mkdir(exist_ok=True)
        (res / "verifications" / f"{i}.json").write_text(json.dumps(v), encoding="utf-8")
    return bl.build_leaderboard(results_dir=res, submissions_dir=sd, out_dir=tmp_path / "out", public=True,
                                skip_cards=True, assets_src=tmp_path / "none")


def test_full_standard_is_valid_and_receipts_must_match() -> None:
    assert vs.validate_submission_dict(_sub("s", "q4.rad")) == []

    def errs(mutate: Any, reseal_rows: bool = True) -> str:
        d = _sub("s", "q4.rad")
        mutate(d)
        if reseal_rows and "row_receipts" in d:
            d["row_receipts_sha256"] = vs.canonical_sha256(d["row_receipts"])
        return " ".join(vs.validate_submission_dict(_seal(d)))

    # Honest rows with a better headline number: the domains no longer follow from the rows.
    def inflate(d: dict[str, Any]) -> None:
        for s in d["by_domain"].values():
            s.update(mean_kl=0.001, fidelity_pct=round(100 * math.exp(-0.001), 4))
        d.update(macro_all_kl=0.001, fidelity_pct=round(100 * math.exp(-0.001), 4))

    assert "do not reproduce by_domain" in errs(inflate)
    assert "do not reproduce top1_match_rate" in errs(lambda d: d.update(top1_match_rate=0.99))
    assert "row_receipts_sha256 mismatch" in errs(lambda d: d["row_receipts"][0].update(row_logit_hash="f" * 64), False)
    assert "invalid or duplicate row receipt" in errs(lambda d: d["row_receipts"][1].update(row_id="agentic:0"))
    assert "invalid or duplicate row receipt" in errs(lambda d: d["row_receipts"][1].update(row_kl=float("nan")))
    assert "do not reproduce by_domain" in errs(lambda d: d["row_receipts"].pop())
    assert "logit_hash_spec" in errs(lambda d: [d.pop(k) for k in vs.RECEIPT_FIELDS])
    assert "invalid slice or suite" in errs(lambda d: d.update(suite_complete=True))
    # A submission cannot carry its own verification.
    assert "unsupported submission fields" in errs(lambda d: d.update(verification=_verification(d)))


def test_unverified_run_shows_but_stays_off_the_frontier(tmp_path: Path) -> None:
    a = {x["slug"]: x for x in _build(tmp_path, [_sub("maker-q4", "q4.rad")])["arms"]}["maker-q4"]
    assert (a["trust_tier"], a["scoring_mode"], a["slice"]) == ("community", "exact_full_vocab", "full_standard")
    assert a["full"]["macro_all_kl"] == pytest.approx(0.01) and a["is_full_10_domain"] is True
    assert a["is_primary_ranked"] is False and a["full"]["is_pareto_vram"] is False and a["full"]["is_pareto_total"] is False
    assert "row_receipts" not in a and "--suite full_standard" in a["repro_cmd"]


def test_spot_check_promotes_to_verified_and_the_frontier(tmp_path: Path) -> None:
    sub = _sub("maker-q4", "q4.rad")
    payload = _build(tmp_path, [sub], [_verification(sub)])
    a = {x["slug"]: x for x in payload["arms"]}["maker-q4"]
    assert a["trust_tier"] == "verified" and a["is_primary_ranked"] is True and a["full"]["is_pareto_vram"] is True
    assert "private_canary_macro_kl" not in a["fast_verification"]
    assert not [e for e in bl.validate_leaderboard_invariants(payload, require_pinned_shas=False) if "maker-q4" in e]


def test_edited_submission_loses_its_promotion(tmp_path: Path) -> None:
    old = _sub("maker-q4", "q4.rad")
    a = {x["slug"]: x for x in _build(tmp_path, [_sub("maker-q4", "q4.rad", kl=0.002)], [_verification(old)])["arms"]}
    assert a["maker-q4"]["trust_tier"] == "community" and a["maker-q4"]["is_primary_ranked"] is False


@pytest.mark.parametrize("over", [
    {"status": "rejected"},
    {"max_abs_row_kl_diff": 1e-4},  # legacy receipt without rel/bias fields fails at 1e-4
    {"max_abs_row_kl_diff": 0.001, "max_rel_row_kl_diff": 0.015, "mean_signed_row_kl_diff": 0.0, "public_sampled_macro_kl": 0.2},
    {"max_abs_row_kl_diff": 0.0005, "max_rel_row_kl_diff": 0.003, "mean_signed_row_kl_diff": -0.0049, "public_sampled_macro_kl": 0.006},
    {"max_abs_row_kl_diff": 0.0005, "max_rel_row_kl_diff": 0.003, "mean_signed_row_kl_diff": 0.0049, "public_sampled_macro_kl": 0.006},
    {"max_abs_row_kl_diff": 0.0049, "max_rel_row_kl_diff": 0.0098, "mean_signed_row_kl_diff": -0.0049, "public_sampled_macro_kl": 0.50},
    {"max_abs_row_top1_pct_diff": 2.0},
    {"sampled_public_rows": 4}, {"canary_did_status": "WATCH"},
    {"private_canary_rows": 0}, {"commit_sha_verified": "c" * 40},
])
def test_failed_or_mismatched_verification_stops_the_build(tmp_path: Path, over: dict[str, Any]) -> None:
    sub = _sub("maker-q4", "q4.rad")
    with pytest.raises(ValueError, match="(?i)verif"):
        _build(tmp_path, [sub], [_verification(sub, **over)])


def _v1_1_verification(sub: dict[str, Any], *, row_pairs: list[tuple[str, float, float, float]] | None = None, **over: Any) -> dict[str, Any]:
    """Build a complete v1.1 verification receipt with reconciled sampled_row_checks."""
    pairs = row_pairs or [
        ("fast_core:19", 0.08942556, 0.09007877, 0.0),
        ("fast_core:40", 0.22688584, 0.22639455, 0.2924),
        ("fast_core:43", 0.21638407, 0.21642369, 0.3644),
        ("full_extension:61", 0.24658540, 0.24562098, 0.3315),
        ("full_extension:98", 0.17894089, 0.17923785, 0.2031),
        ("full_extension:136", 0.15071764, 0.15131927, 0.2932),
    ]
    rel_pivot = 2.5e-4 / 0.015
    checks = []
    signed = []
    abs_d = []
    rel_d = []
    reps = []
    t1s = []
    for rid, sk, rk, t1 in pairs:
        sd = sk - rk
        ad = abs(sd)
        rd = ad / max(rk, rel_pivot)
        signed.append(sd)
        abs_d.append(ad)
        rel_d.append(rd)
        reps.append(rk)
        t1s.append(t1)
        checks.append({
            "row_id": rid,
            "submitted_kl": sk,
            "replayed_kl": rk,
            "signed_kl_diff": round(sd, 8),
            "abs_kl_diff": round(ad, 8),
            "rel_kl_diff": round(rd, 8),
            "row_kl_tol": round(max(2.5e-4, 0.015 * rk), 8),
            "abs_top1_pct_diff": round(t1, 4),
            "logit_hash_match": False,
        })
    v: dict[str, Any] = {
        "status": "verified",
        "verifier_version": "quantmark-verify-fast-v1.1",
        "verified_at_utc": "2026-12-30T20:06:46Z",
        "run_digest_sha256": sub["run_digest_sha256"],
        "commit_sha_verified": sub["commit_sha"],
        "sampled_public_rows": len(checks),
        "max_abs_row_kl_diff": round(max(abs_d), 8),
        "max_rel_row_kl_diff": round(max(rel_d), 8),
        "mean_signed_row_kl_diff": round(sum(signed) / len(signed), 8),
        "kl_tol_nats": 2.5e-4,
        "kl_rtol": 0.015,
        "bias_atol_nats": 1.5e-4,
        "bias_rtol": 0.0075,
        "top1_tol_pct": 2.0,
        "max_abs_row_top1_pct_diff": round(max(t1s), 4),
        "exact_logit_hash_matches": 0,
        "private_canary_rows": 10,
        "public_sampled_macro_kl": round(sum(reps) / len(reps), 6),
        "canary_did_status": "PASS",
        "hardware": "gb10-spark",
        "verifier_backend": "gguf",
        "sampled_row_checks": checks,
    }
    for k, val in over.items():
        if val is None and k == "__drop__":
            continue
        v[k] = val
    v["verification_digest_sha256"] = vs.canonical_sha256(v)
    return v


def test_cross_gpu_verification_drift_promotes_within_tolerance(tmp_path: Path) -> None:
    """Real zero-mean cross-SM drift (RTX 5090 sm_120 -> DGX Spark sm_121) promotes cleanly on v1.1."""
    sub = _sub("maker-q4", "q4.rad")
    payload = _build(tmp_path, [sub], [_v1_1_verification(sub)])
    a = {x["slug"]: x for x in payload["arms"]}["maker-q4"]
    assert a["trust_tier"] == "verified" and a["is_primary_ranked"] is True


def test_v1_1_receipt_requires_complete_rows_top1_and_aggregate_reconciliation(tmp_path: Path) -> None:
    """P2 hardening: stripping sampled_row_checks or top1 (even with re-sealed digest) MUST fail."""
    sub = _sub("maker-q4", "q4.rad")

    # 1. Stripped sampled_row_checks
    v_no_rows = _v1_1_verification(sub)
    v_no_rows.pop("sampled_row_checks")
    v_no_rows.pop("verification_digest_sha256")
    v_no_rows["verification_digest_sha256"] = vs.canonical_sha256(v_no_rows)
    with pytest.raises(ValueError, match="(?i)verif"):
        _build(tmp_path / "no_rows", [sub], [v_no_rows])

    # 2. Stripped max_abs_row_top1_pct_diff
    v_no_top1 = _v1_1_verification(sub)
    v_no_top1.pop("max_abs_row_top1_pct_diff")
    v_no_top1.pop("verification_digest_sha256")
    v_no_top1["verification_digest_sha256"] = vs.canonical_sha256(v_no_top1)
    with pytest.raises(ValueError, match="(?i)verif"):
        _build(tmp_path / "no_top1", [sub], [v_no_top1])

    # 3. Duplicate row_id in sampled_row_checks
    v_dup = _v1_1_verification(sub)
    v_dup["sampled_row_checks"][1]["row_id"] = v_dup["sampled_row_checks"][0]["row_id"]
    v_dup.pop("verification_digest_sha256")
    v_dup["verification_digest_sha256"] = vs.canonical_sha256(v_dup)
    with pytest.raises(ValueError, match="(?i)verif"):
        _build(tmp_path / "dup_rid", [sub], [v_dup])

    # 4. Aggregate does not reconcile to sampled_row_checks
    v_bad_agg = _v1_1_verification(sub)
    v_bad_agg["mean_signed_row_kl_diff"] = 0.0001
    v_bad_agg.pop("verification_digest_sha256")
    v_bad_agg["verification_digest_sha256"] = vs.canonical_sha256(v_bad_agg)
    with pytest.raises(ValueError, match="(?i)verif"):
        _build(tmp_path / "bad_agg", [sub], [v_bad_agg])

    # 5. Unknown verifier_version fails closed
    v_bad_ver = _v1_1_verification(sub, verifier_version="quantmark-verify-fast-v9.9")
    with pytest.raises(ValueError, match="(?i)verif"):
        _build(tmp_path / "bad_ver", [sub], [v_bad_ver])


def test_exact_run_replaces_only_the_same_quant(tmp_path: Path) -> None:
    """One repo and commit can hold many quants: only the matching top-K row goes away."""
    topk = [_sub(f"maker-{q}-api", f"Qwen4-35B-A3B-iqr-{q}.rad", exact=False) for q in ("q3", "q4", "q5")]
    slugs = {a["slug"] for a in _build(tmp_path, topk + [_sub("maker-q4", "q4.rad", kl=0.03)])["arms"]}
    assert slugs == {"qwen4-ours", "maker-q3-api", "maker-q5-api", "maker-q4"}


def test_quant_file_names_and_bare_labels_match() -> None:
    n, r = bl._norm_manifest_id, "bartowski/GLM-5.3-Flash-BF16-GGUF"
    assert n("Q6_K", r) == n("GLM-5.3-Flash-BF16-Q6_K.gguf", r) == "q6_k"
    assert n("zai-org_GLM-5.3-Flash-BF16-Q6_K-00001-of-00004.gguf", r) == "q6_k"
    assert n("GLM-5.3-Flash-BF16-UD-Q6_K.gguf", r) != "q6_k"


@pytest.mark.parametrize("fmt,loader", [("gguf", "gguf"), ("exl3", "exl3"), ("nvfp4", "hf")])
def test_row_command_has_every_flag_the_runner_requires(fmt: str, loader: str) -> None:
    cmd = bl._build_repro_cmd("Qwen/Qwen4-35B-A3B", "maker/repo", fmt, "q4", slice_name="full_standard", disk_size_gib=26.0,
                              gpu_vram_gib=16.0, ram_offload_gib=10.0)
    assert f"--format {loader}" in cmd and "--disk-size-gib 26.00 --gpu-vram-gib 16.00 --ram-offload-gib 10.00" in cmd
    assert ("--quant-format nvfp4" in cmd) is (fmt == "nvfp4")


def test_runner_output_validates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs the real command line. Only the downloads and the model itself are replaced."""
    er = pytest.importorskip("quant.kl_eval.exact_runner")
    torch = pytest.importorskip("torch")
    teacher = vs.TEACHERS["qwen38"]
    rows = [{"row_id": f"{d}:{i}", "domain": d, "slice": "fast_core", "tier": "public", "scored_tokens": 4}
            for d in vs.DOMAINS for i in range(21)]
    manifest = {
        "teacher_repo": teacher[0], "teacher_revision": teacher[1], "teacher_dtype": teacher[2], "split": "full_standard",
        "tokenizer_fingerprint_sha256": "a" * 64, "source_pack_sha256": "b" * 64, "public_pack_sha256": "c" * 64,
        "kl_mode": "exact_full_vocab", "logit_hash_spec": vs.LOGIT_HASH_SPEC, "softcap": 0.0, "vocab_size": 8,
    }
    gen = torch.Generator().manual_seed(0)
    pack = (manifest, rows, np.zeros((len(rows), 5), dtype=np.int32), np.ones((len(rows), 4), dtype=np.int8),
            torch.randn((4 * len(rows), 6), generator=gen), torch.randn((8, 6), generator=gen))
    monkeypatch.setattr(er, "ensure_public_exact_teacher_pack", lambda **k: tmp_path)
    monkeypatch.setattr(er.tp, "load_public_exact_teacher_pack", lambda p: pack)
    monkeypatch.setattr(er, "resolve_local_or_hf_quant_artifact", lambda **k: tmp_path / k["quant_file"])
    monkeypatch.setattr(er, "make_gguf_row_logit_fn", lambda *a, **k: (lambda seq, pos: torch.zeros(len(pos), 8), lambda: None))
    monkeypatch.chdir(tmp_path)
    argv = shlex.split(
        "--suite full_standard --model Qwen/Qwen3.8-27B --quant unsloth/Qwen3.8-27B-GGUF --format gguf "
        "--file Qwen3.8-27B-UD-Q4_K_XL.gguf --commit-sha 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 "
        "--disk-size-gib 16.45 --submitter @your-handle --out out/sub.json"
    )
    assert er.run_exact_full_standard_cli(argv) == 0
    out = json.loads((tmp_path / "out/sub.json").read_text(encoding="utf-8"))
    assert vs.validate_submission_dict(out, where="runner") == []
    assert (out["slice"], out["kl_mode"], out["submitter"]) == ("full_standard", "exact_full_vocab", "@your-handle")

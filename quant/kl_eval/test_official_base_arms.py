"""Regression tests for official upstream base-weight checkpoints (c373)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from quant.kl_eval import build_leaderboard as bl
from quant.kl_eval import render_card as rc
from quant.kl_eval import seo_and_agents as seo
from quant.kl_eval import validate_submission as vs


REPO_ROOT = Path(__file__).resolve().parents[2]
SITE_LB = REPO_ROOT / "site" / "data" / "leaderboard.json"


def _minimal_arm(
    *,
    slug: str,
    family_key: str = "ds41",
    kl: float = 0.05,
    gpu_bpw: float = 4.0,
    total_bpw: float = 4.5,
    gpu_vram_gib: float = 200.0,
    total_gib: float = 350.0,
    is_official_base: bool = False,
    bm_status: str = "OK",
) -> dict[str, Any]:
    return {
        "arm": slug,
        "slug": slug,
        "display_label": slug,
        "family_key": family_key,
        "family_display": "DeepSeek-V4.1-Flash",
        "family_short": "DS-V4.1",
        "provider": "Official" if is_official_base else "Kindling",
        "format": "fp8-fp4" if is_official_base else "exlr8",
        "format_label": "FP8/FP4" if is_official_base else "EXLR8",
        "trust_tier": "verified",
        "scoring_mode": "exact_full_vocab",
        "is_primary_ranked": True,
        "is_full_10_domain": True,
        "is_official_base": is_official_base,
        "gpu_bpw": gpu_bpw,
        "total_bpw": total_bpw,
        "bpw_for_plot": gpu_bpw,
        "effective_bpw": gpu_bpw,
        "gpu_vram_gib": gpu_vram_gib,
        "ram_offload_gib": max(0.0, total_gib - gpu_vram_gib),
        "total_footprint_gib": total_gib,
        "disk_size_gib": total_gib,
        "hf_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214" if is_official_base else "kindlingai/ds41-test",
        "hf_direct_url": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "full": {
            "macro_all_kl": kl,
            "fidelity_pct": round(100.0 * (2.718281828459045 ** (-kl)), 2),
            "scored_tokens": 1_000_000,
            "benchmax_status": bm_status,
            "use_case_pills": {
                "CODE": {"mean_kl": kl, "fidelity_pct": 100.0 if kl == 0 else 95.0, "tier": "GOOD"},
            },
        },
        "fast": None,
        "proc": None,
    }


def test_official_base_sorts_first_and_renders_gold_base_badge_on_static_pages() -> None:
    """H2 & M1: KL=0.0 base arm must sort #1 (never treated as falsy -> 999.0) and BASE pill must use bm-base, not bm-bad."""
    base = _minimal_arm(slug="ds41-official-base", kl=0.0, gpu_bpw=4.324, total_bpw=5.359, is_official_base=True, bm_status="BASE")
    q1 = _minimal_arm(slug="ds41-q1", kl=0.012, gpu_bpw=3.5, total_bpw=4.2)
    q2 = _minimal_arm(slug="ds41-q2", kl=0.045, gpu_bpw=2.8, total_bpw=3.5)
    payload = {
        "generated_at_utc": "2026-12-24T00:00:00Z",
        "models": [{"key": "ds41", "display_name": "DeepSeek-V4.1-Flash", "short_name": "DS-V4.1", "teacher_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "teacher_precision": "Native FP8/FP4", "status": "active"}],
        "arms": [q2, q1, base],
    }
    best_doc, per_model = seo.build_agent_datasets(payload)
    ordered_slugs = [a["slug"] for a in per_model["ds41"]["arms"]]
    assert ordered_slugs[0] == "ds41-official-base", f"Base arm must sort #1, got {ordered_slugs}"
    assert ordered_slugs == ["ds41-official-base", "ds41-q1", "ds41-q2"]

    html = seo.build_model_page_html(per_model["ds41"], best_doc["models"], public=True)
    assert '<span class="badge bm-base">BASE</span>' in html
    assert '<span class="badge bm-bad">BASE</span>' not in html
    assert "Top quantized fidelity: ds41-q1" in html
    assert "+150.0 NVMe)" in html
    assert per_model["ds41"]["offload_storage"] == "nvme"
    # NVMe-streamed Engram does not block 4x Spark / 384-512 GB unified tiers
    assert best_doc["models"]["ds41"]["best_by_total_tier"]["unbounded"]["slug"] == "ds41-official-base"

    llms = seo.build_llms_txt(best_doc)
    assert "[Official Base]" in llms
    assert "[Base]" in llms


def test_official_base_excluded_from_bpw_equivalence_reference_hull() -> None:
    """M4: Adding an official base (KL=0) must NOT alter delta_bpw_eq_vram or delta_bpw_eq_total of peer quants."""
    q1 = _minimal_arm(slug="q1", kl=0.080, gpu_bpw=2.5, total_bpw=3.0)
    q2 = _minimal_arm(slug="q2", kl=0.030, gpu_bpw=3.5, total_bpw=4.0)
    q3 = _minimal_arm(slug="q3", kl=0.015, gpu_bpw=4.5, total_bpw=5.0)
    q_mid = _minimal_arm(slug="q-mid", kl=0.020, gpu_bpw=4.1, total_bpw=4.6)

    arms_without = [copy.deepcopy(a) for a in (q1, q2, q3, q_mid)]
    bl.annotate_pareto_frontier(arms_without, "full")
    before = {a["slug"]: (a["full"]["delta_bpw_eq_vram"], a["full"]["delta_bpw_eq_total"]) for a in arms_without}

    base = _minimal_arm(slug="ds41-official-base", kl=0.0, gpu_bpw=4.324, total_bpw=5.359, is_official_base=True, bm_status="BASE")
    arms_with = [copy.deepcopy(a) for a in (q1, q2, q3, q_mid, base)]
    bl.annotate_pareto_frontier(arms_with, "full")
    after = {a["slug"]: (a["full"]["delta_bpw_eq_vram"], a["full"]["delta_bpw_eq_total"]) for a in arms_with if not a.get("is_official_base")}

    assert before == after, f"Non-base delta_bpw_eq changed when official base added: {before} != {after}"
    base_after = next(a for a in arms_with if a.get("is_official_base"))
    assert base_after["full"]["is_pareto_vram"] is True
    assert base_after["full"]["is_pareto_total"] is True
    assert base_after["full"]["delta_bpw_eq_vram"] is None
    assert base_after["full"]["delta_bpw_eq_total"] is None


def test_validate_submission_aux_cap_enforces_per_family_mtp_limit() -> None:
    """Per-family MTP/aux cap rejects values above the pinned teacher's BF16 MTP limit while permitting valid official teacher aux."""
    # Start from a valid sealed official base receipt if available, else construct minimal valid dict
    teacher_repo, teacher_rev, teacher_dtype = vs.TEACHERS["ds41"]
    base_sub = {
        "schema_version": "quantmark-submission-v1",
        "model_family": "ds41",
        "teacher_repo": teacher_repo,
        "teacher_revision": teacher_rev,
        "teacher_dtype": teacher_dtype,
        "tokenizer_hash": "a" * 64,
        "slice": "fast_core",
        "suite_complete": False,
        "scoring_mode": "exact_full_vocab",
        "trust_tier": "community",
        "slug": "ds41-test-aux",
        "display_label": "Test Aux",
        "provider": "Community",
        "format": "bf16",
        "hf_repo": "randomuser/DS41-merge",
        "commit_sha": "b" * 40,
        "corpus_version": vs.CORPUS_VERSION,
        "corpus_sha256": "c" * 64,
        "kl_mode": "exact_full_vocab",
        "topk_k": 0,
        "runner": "quantmark_exact",
        "run_digest_sha256": "d" * 64,
        "disk_size_gib": 475.25,
        "gpu_vram_gib": 277.82,
        "ram_offload_gib": 189.13,
        "mtp_excluded_gib": 7.388,
        "visual_excluded_gib": 0.904,
        "macro_all_kl": 0.01,
        "fidelity_pct": 99.0,
        "by_domain": {"coding": 0.01},
    }
    too_big = dict(base_sub)
    too_big["mtp_excluded_gib"] = 27.5
    errs_over_cap = vs.validate_submission_dict(too_big)
    assert any("exceeds the ds41 limit" in e or "mtp_excluded_gib outside" in e for e in errs_over_cap), errs_over_cap

    teacher_sub = dict(base_sub)
    teacher_sub["hf_repo"] = teacher_repo
    teacher_sub["commit_sha"] = teacher_rev
    errs_teacher = vs.validate_submission_dict(teacher_sub)
    assert not any("mtp_excluded_gib" in e or "excluded auxiliary" in e for e in errs_teacher), errs_teacher


def test_clean_hardware_display_teacher_identity() -> None:
    """M6: Teacher-identity official base hardware renders explicitly as N/A (Teacher Identity), never DGX Spark."""
    assert rc.clean_hardware_display("teacher-identity") == "N/A (Teacher Identity)"


def test_site_official_base_arms_have_clean_scores_and_receipts() -> None:
    """H1, M2, M3, M6: Built site leaderboard official base arms have 100% floor/pills, GOOD tiers, no stale hardware/tool_fork/beta*."""
    if not SITE_LB.is_file():
        return
    lb = json.loads(SITE_LB.read_text(encoding="utf-8"))
    base_arms = [a for a in lb.get("arms", []) if a.get("is_official_base") is True]
    if not base_arms:
        return
    assert len(base_arms) == 10
    for a in base_arms:
        assert a.get("hardware") == "N/A (Teacher Identity)", f"{a['slug']} hardware={a.get('hardware')!r}"
        for sl_k in ("full", "fast"):
            sl = a.get(sl_k)
            if not sl:
                continue
            assert sl["macro_all_kl"] == 0.0
            assert sl["fidelity_pct"] == 100.0
            assert sl["benchmax_status"] == "BASE"
            assert sl.get("beta_star") is None, f"{a['slug']}.{sl_k} beta_star={sl.get('beta_star')}"
            wf = sl.get("worst_domain_floor")
            if isinstance(wf, dict):
                assert wf.get("fidelity_pct") == 100.0, f"{a['slug']}.{sl_k} worst_domain_floor={wf}"
                assert wf.get("mean_kl") == 0.0, f"{a['slug']}.{sl_k} worst_domain_floor={wf}"
            pills = sl.get("use_case_pills")
            if isinstance(pills, dict):
                for pk, pv in pills.items():
                    if isinstance(pv, dict):
                        assert pv.get("fidelity_pct") == 100.0, f"{a['slug']}.{sl_k}.{pk}={pv}"
                        assert pv.get("tier") == "GOOD", f"{a['slug']}.{sl_k}.{pk}={pv}"
            elif isinstance(pills, list):
                for pv in pills:
                    assert pv.get("fidelity_pct") == 100.0, f"{a['slug']}.{sl_k}={pv}"
                    assert pv.get("tier") == "GOOD", f"{a['slug']}.{sl_k}={pv}"
            tf = sl.get("tool_fork")
            if isinstance(tf, dict):
                if tf.get("top1_match_rate") is not None:
                    assert tf["top1_match_rate"] == 1.0, f"{a['slug']}.{sl_k} tool_fork={tf}"
                if tf.get("close_margin_flip_rate") is not None:
                    assert tf["close_margin_flip_rate"] == 0.0, f"{a['slug']}.{sl_k} tool_fork={tf}"
        rec_recipes = a.get("recipes") or []
        for r in rec_recipes:
            assert "Quant Author" not in str(r.get("title") or ""), f"{a['slug']} recipe={r}"


def test_ds41_nvme_engram_cli_and_display_consistency() -> None:
    """N1, N2, N3, L3: CLI --total-gib agrees with best_by_total_tier for ds41 NVMe Engram, and ds41 display notes/recipes match NVMe."""
    # Unit test with synthetic ds41 arms (decoder <=128 GiB, total >199 GiB, base decoder 277.82 GiB)
    base = _minimal_arm(
        slug="ds41-official-base",
        kl=0.0,
        gpu_bpw=4.324,
        total_bpw=5.359,
        gpu_vram_gib=277.82,
        total_gib=466.95,
        is_official_base=True,
        bm_status="BASE",
    )
    q_small = _minimal_arm(slug="ds41-small", kl=0.09, gpu_bpw=1.6, total_bpw=3.2, gpu_vram_gib=116.7, total_gib=305.8)
    q_mid = _minimal_arm(slug="ds41-mid", kl=0.02, gpu_bpw=3.0, total_bpw=4.2, gpu_vram_gib=210.0, total_gib=399.1)
    payload = {
        "generated_at_utc": "2026-12-24T00:00:00Z",
        "models": [
            {
                "key": "ds41",
                "display_name": "DeepSeek-V4.1-Flash",
                "short_name": "DS-V4.1",
                "teacher_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "teacher_precision": "Native FP8/FP4",
                "offload_storage": "nvme",
                "status": "active",
            }
        ],
        "arms": [q_small, q_mid, base],
    }
    best_doc, per_model = seo.build_agent_datasets(payload)
    tier_map = best_doc["models"]["ds41"]["best_by_total_tier"]

    # CLI query must agree with best_by_total_tier on every finite tier
    for tier_name, cap in seo.VRAM_TIERS:
        if cap is None:
            continue
        res = seo.query_best_quant(per_model["ds41"], model="ds41", total_gib=cap)
        expected = tier_map[tier_name]
        assert res["found"] is (expected is not None)
        if expected is not None:
            assert res["pick"]["slug"] == expected["slug"], f"CLI != tier_map at {tier_name}: {res['pick']['slug']} != {expected['slug']}"

    # 442 GiB (4x Spark usable) must return ds41-official-base (277.82 GiB VRAM), NOT fail due to 466.95 GiB NVMe total
    res_442 = seo.query_best_quant(per_model["ds41"], model="ds41", total_gib=442.0)
    assert res_442["found"] is True
    assert res_442["pick"]["slug"] == "ds41-official-base"

    # Too-small budget must report smallest runtime footprint (116.7 GiB), not 305.8 GiB
    res_64 = seo.query_best_quant(per_model["ds41"], model="ds41", total_gib=64.0)
    assert res_64["found"] is False
    assert "116.7 GiB" in res_64["reason"]
    assert "NVMe-streamed table excluded" in res_64["reason"]

    # llms.txt documents the NVMe exception and static ds41 page footnote mentions NVMe-streamed Engram
    llms = seo.build_llms_txt(best_doc)
    assert 'offload_storage == "nvme"' in llms
    html = seo.build_model_page_html(per_model["ds41"], best_doc["models"], public=True)
    assert "NVMe-streamed Engram" in html
    assert "GPU VRAM + System RAM offload" not in html

    # Build-time offload_note normalization
    assert bl._normalize_offload_note("ds41", "Engram in System RAM") == "Engram streamed from NVMe"
    assert bl._normalize_offload_note("ds41", "4-bit lm4 Engram in host RAM; active") == "4-bit lm4 Engram streamed from NVMe; active"
    assert bl._normalize_offload_note("qwen4", "PLE in System RAM") == "PLE in System RAM"

    # Built site leaderboard invariants for all 49 ds41 arms (when site exists)
    if SITE_LB.is_file():
        lb = json.loads(SITE_LB.read_text(encoding="utf-8"))
        ds41_arms = [a for a in lb.get("arms", []) if a.get("family_key") == "ds41"]
        for a in ds41_arms:
            note = str(a.get("offload_note") or "")
            assert "system ram" not in note.lower() and "host ram" not in note.lower(), f"{a['slug']} offload_note={note!r}"
            for r in a.get("recipes") or []:
                summ = str(r.get("summary") or "")
                assert "host-ram" not in summ.lower(), f"{a['slug']} recipe={summ!r}"


def test_zero_kl_card_suppresses_high_markers_and_tail_footnotes(tmp_path: Path) -> None:
    """L2: Teacher-identity (KL=0) cards must not draw red x=hi markers or fake p99 tail footnotes."""
    from quant.kl_eval.test_card_and_leaderboard import _write_arm

    arm_dir = _write_arm(
        tmp_path,
        "ds41-official-base",
        arm="ds41-official-base",
        family="ds41",
        fmt="fp8-fp4",
        macro_kl=0.0,
        effective_bpw=4.324,
        disk_size_gib=466.95,
    )
    # Zero out all domain & row KLs + set benchmax BASE to mirror teacher-identity base arm
    for sp in (arm_dir / "scores" / "summary.json", arm_dir / "scores" / "full_release.json", arm_dir / "scores" / "fast_core.json"):
        if not sp.is_file():
            continue
        doc = json.loads(sp.read_text(encoding="utf-8"))
        for blk in (doc, doc.get("full_release"), doc.get("fast_core")):
            if not isinstance(blk, dict):
                continue
            if "macro_all_kl" in blk:
                blk["macro_all_kl"] = 0.0
            if "macro_core_kl" in blk:
                blk["macro_core_kl"] = 0.0
            if "macro_canary_kl" in blk:
                blk["macro_canary_kl"] = 0.0
            if "fidelity_pct" in blk:
                blk["fidelity_pct"] = 100.0
            if isinstance(blk.get("row_kl"), list):
                blk["row_kl"] = [0.0] * len(blk["row_kl"])
            if isinstance(blk.get("by_domain"), dict):
                for dinfo in blk["by_domain"].values():
                    if isinstance(dinfo, dict) and "mean_kl" in dinfo:
                        dinfo["mean_kl"] = 0.0
                        dinfo["fidelity_pct"] = 100.0
            if isinstance(blk.get("benchmax"), dict):
                blk["benchmax"]["status"] = "BASE"
                blk["benchmax"]["flagged_domains"] = []
        sp.write_text(json.dumps(doc), encoding="utf-8")

    m = rc.load_arm_metrics(arm_dir, public=True)
    assert m["footnotes"] == [], f"Zero-KL base arm must not emit tail footnotes: {m['footnotes']}"
    txt = rc.build_card_ansi(m, color=False)
    assert "nats, x=hi" not in txt
    assert "p99 tail" not in txt

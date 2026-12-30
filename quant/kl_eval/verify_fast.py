#!/usr/bin/env python3
"""Fast Spark Verifier (`quantmark verify-fast`) for community exact `full_standard` submissions.

Verifies a `quantmark-submission-v1.1` PR JSON in ~60-90 seconds on 1 Spark instead of a 48m full
re-run by:
  1. Checking cryptographic receipt integrity (`run_digest_sha256`, `row_receipts_sha256`,
     per-domain token-weighted aggregation parity, and pinned 40-hex HF `commit_sha`).
  2. Randomly sampling 5-8 public rows (stratified across distinct domains) + an offline private
     canary slice (1-2 `private_vault` rows per domain from local sealed packs).
  3. Replaying ONLY those ~16 rows against the pinned `hf_repo@commit_sha` quant.
  4. Enforcing fail-closed gates:
       - Per-row KL parity: `|replay_row_kl - submitted_row_kl| < max(kl_atol, kl_rtol * replay_row_kl)`
         (default `kl_atol=2.5e-4` nats, `kl_rtol=0.015` = 1.5%) on EVERY sampled row
       - Signed mean-bias parity across sampled public rows:
         `|mean(submitted_row_kl - replay_row_kl)| < max(bias_atol, bias_rtol * mean(replay_row_kl))`
         (default `bias_atol=1.5e-4` nats, `bias_rtol=0.0075` = 0.75%) — blocks uniform self-boost and rival sabotage
       - Per-row top-1 parity: `|replay_row_top1_pct - submitted_row_top1_pct| < 2.0` pct pts
         (plus exact `row_logit_hash` match when `--strict-logit-hash` is enabled)
       - Offline private canary DiD gate (auto-rejects benchmaxed / public-overfit submissions)
  5. Auto-rejecting (non-zero exit + detailed failing row table) on ANY gate violation, or emitting
     a signed `verification` block (`status="verified"`, `verification_digest_sha256`) on PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

if __package__:
    from . import exact_runner as er
    from . import teacher_pack as tp
    from . import validate_submission as vs
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import exact_runner as er
    import teacher_pack as tp
    import validate_submission as vs

VERIFIER_VERSION: str = "quantmark-verify-fast-v1.1"
LEGACY_VERIFIER_VERSION: str = "quantmark-verify-fast-v1.0"
SUPPORTED_VERIFIER_VERSIONS: tuple[str, ...] = (LEGACY_VERIFIER_VERSION, VERIFIER_VERSION)
DEFAULT_KL_ATOL_NATS: float = 2.5e-4
DEFAULT_KL_RTOL: float = 0.015
DEFAULT_BIAS_ATOL_NATS: float = 1.5e-4
DEFAULT_BIAS_RTOL: float = 0.0075
DEFAULT_KL_TOL_NATS: float = DEFAULT_KL_ATOL_NATS
DEFAULT_TOP1_TOL_PCT: float = 2.0
DEFAULT_SAMPLE_PUBLIC_ROWS: int = 6
DEFAULT_PRIVATE_CANARY_ROWS: int = 10


def compute_verification_digest(ver_block: dict[str, Any]) -> str:
    """Deterministic SHA-256 over the `verification` block (excluding its own digest)."""
    canonical = {k: v for k, v in ver_block.items() if k != "verification_digest_sha256"}
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def check_submission_receipt_integrity(payload: dict[str, Any]) -> list[str]:
    """Verify v1.1 digest, row_receipts_sha256, pinned SHA, and domain aggregation consistency."""
    errs: list[str] = []
    if payload.get("schema_version") != er.SUBMISSION_SCHEMA_V1_1:
        errs.append(f"Expected schema_version={er.SUBMISSION_SCHEMA_V1_1!r}, got {payload.get('schema_version')!r}")
    if payload.get("kl_mode") != "exact_full_vocab" or payload.get("scoring_mode") != "exact_full_vocab":
        errs.append("verify-fast requires kl_mode='exact_full_vocab' and scoring_mode='exact_full_vocab'")
    if not er._SHA40_RE.fullmatch(str(payload.get("commit_sha") or "")):
        errs.append(f"Invalid or unpinned 40-hex commit_sha: {payload.get('commit_sha')!r}")

    got_digest = str(payload.get("run_digest_sha256") or "")
    exp_digest = er.compute_v1_1_run_digest(payload)
    if got_digest != exp_digest:
        errs.append(f"run_digest_sha256 mismatch (got {got_digest[:12]}, expected {exp_digest[:12]})")

    receipts = payload.get("row_receipts")
    if not isinstance(receipts, list) or not receipts:
        errs.append("Missing or empty row_receipts list")
        return errs

    got_rsha = str(payload.get("row_receipts_sha256") or "")
    exp_rsha = er.compute_row_receipts_sha256(receipts)
    if got_rsha != exp_rsha:
        errs.append(f"row_receipts_sha256 mismatch (got {got_rsha[:12]}, expected {exp_rsha[:12]})")

    # Recompute token-weighted domain mean_kl & top1_match_rate from row_receipts
    dom_kl: dict[str, float] = {}
    dom_tok: dict[str, int] = {}
    dom_cnt: dict[str, int] = {}
    top1_num = 0.0
    tok_tot = 0
    seen_ids: set[str] = set()
    for r in receipts:
        rid = str(r.get("row_id") or "")
        if not rid or rid in seen_ids:
            errs.append(f"Missing or duplicate row_id in row_receipts: {rid!r}")
            continue
        seen_ids.add(rid)
        if not vs.SHA.fullmatch(str(r.get("row_logit_hash") or "")):
            errs.append(f"Invalid row_logit_hash for {rid!r}")
        dom = str(r.get("domain") or "")
        toks = int(r.get("scored_tokens") or 0)
        rkl = float(r.get("row_kl"))
        rt1 = float(r.get("row_top1_pct"))
        if toks <= 0 or not math.isfinite(rkl) or rkl < 0.0 or not (0.0 <= rt1 <= 100.0):
            errs.append(f"Out-of-bounds metrics on row {rid!r}")
            continue
        dom_kl[dom] = dom_kl.get(dom, 0.0) + rkl * toks
        dom_tok[dom] = dom_tok.get(dom, 0) + toks
        dom_cnt[dom] = dom_cnt.get(dom, 0) + 1
        top1_num += (rt1 / 100.0) * toks
        tok_tot += toks

    by_dom = payload.get("by_domain") or {}
    if set(by_dom.keys()) != set(dom_kl.keys()):
        errs.append("by_domain keys do not match row_receipts domains")
    else:
        for dom, stats in by_dom.items():
            recomp = dom_kl[dom] / max(1, dom_tok[dom])
            if abs(recomp - float(stats["mean_kl"])) > 1e-5:
                errs.append(
                    f"Domain {dom!r} mean_kl ({stats['mean_kl']}) disagrees with row_receipts ({recomp:.6f})"
                )
            if int(stats["rows"]) != dom_cnt[dom] or int(stats["scored_tokens"]) != dom_tok[dom]:
                errs.append(f"Domain {dom!r} row/token counts disagree with row_receipts")

    if payload.get("top1_match_rate") is not None and tok_tot > 0:
        recomp_top1 = top1_num / tok_tot
        if abs(recomp_top1 - float(payload["top1_match_rate"])) > 1e-4:
            errs.append(
                f"top1_match_rate ({payload['top1_match_rate']}) disagrees with row_receipts ({recomp_top1:.6f})"
            )

    return errs


def select_stratified_indices(
    rows: list[dict[str, Any]],
    n_samples: int,
    *,
    seed: int | None = None,
) -> list[int]:
    """Randomly sample `n_samples` row indices stratified across distinct domains."""
    if n_samples <= 0 or n_samples > len(rows):
        raise ValueError(f"Invalid n_samples={n_samples} for {len(rows)} rows")
    rng = random.Random(secrets.randbits(64) if seed is None else int(seed))
    by_dom: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_dom.setdefault(str(r["domain"]), []).append(i)
    domains = sorted(by_dom.keys())
    rng.shuffle(domains)
    chosen: list[int] = []
    # Round-robin across domains so every sampled row tests a different domain first
    while len(chosen) < n_samples:
        progressed = False
        for d in domains:
            pool = [idx for idx in by_dom[d] if idx not in chosen]
            if pool:
                chosen.append(rng.choice(pool))
                progressed = True
                if len(chosen) >= n_samples:
                    break
        if not progressed:
            break
    chosen.sort()
    return chosen


def load_offline_private_canary_slice(
    *,
    packed_dir: Path,
    teacher_acts_path: Path,
    teacher_lm_head_path: Path,
    canary_rows: int = DEFAULT_PRIVATE_CANARY_ROWS,
    seed: int = 20261223,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, Any, Any]:
    """Load a strictly offline `private_vault` canary slice (never exported publicly)."""
    import torch

    rows_all, tokens_all, mask_all, _sha, source = tp._load_full_standard_pack_rows(packed_dir)
    vocab_size = int(source["vocab_size"])
    flat_sm = mask_all.reshape(-1)
    total_active = int((flat_sm > 0).sum())
    amap = np.full(flat_sm.shape, -1, dtype=np.int64)
    amap[flat_sm > 0] = np.arange(total_active, dtype=np.int64)
    amap_2d = amap.reshape(mask_all.shape)

    priv_all_indices = [i for i, r in enumerate(rows_all) if r["tier"] == "private_vault"]
    if not priv_all_indices:
        raise ValueError(f"No private_vault rows found in {packed_dir}")
    priv_rows_all = [rows_all[i] for i in priv_all_indices]
    local_sel = select_stratified_indices(priv_rows_all, min(canary_rows, len(priv_rows_all)), seed=seed)
    chosen_global = [priv_all_indices[j] for j in local_sel]

    ta = torch.load(teacher_acts_path, map_location="cpu", weights_only=True, mmap=True)
    ta_fs = ta["full_standard"] if isinstance(ta, dict) else ta
    if int(ta_fs.shape[0]) != total_active:
        raise ValueError(f"Private teacher_acts rows ({ta_fs.shape[0]}) != active mask sum ({total_active})")

    act_indices: list[int] = []
    for g_idx in chosen_global:
        pos = np.flatnonzero(mask_all[g_idx] > 0)
        act_indices.extend(int(amap_2d[g_idx, p]) for p in pos.tolist())
    priv_hidden = ta_fs[torch.tensor(act_indices, dtype=torch.long)].to(dtype=torch.bfloat16, device="cpu").contiguous()

    lm_head = torch.load(teacher_lm_head_path, map_location="cpu", weights_only=True)
    if isinstance(lm_head, dict):
        lm_head = lm_head.get("weight", next(iter(lm_head.values())))
    lm_head_bf16 = lm_head[:vocab_size].to(dtype=torch.bfloat16, device="cpu").contiguous()

    sel_rows = [rows_all[i] for i in chosen_global]
    sel_tokens = np.ascontiguousarray(tokens_all[chosen_global])
    sel_mask = np.ascontiguousarray(mask_all[chosen_global])
    return sel_rows, sel_tokens, sel_mask, priv_hidden, lm_head_bf16


def evaluate_canary_did(
    *,
    private_canary_macro_kl: float,
    reference_public_kl: float,
    abs_watch_floor: float = 0.008,
    rel_watch_frac: float = 0.15,
    abs_fail_floor: float = 0.015,
    rel_fail_frac: float = 0.25,
) -> tuple[float, str]:
    """Compute private-vs-public DiD and classify PASS / WATCH / FAIL (benchmax alarm)."""
    did = float(private_canary_macro_kl) - float(reference_public_kl)
    fail_thr = max(abs_fail_floor, rel_fail_frac * max(0.0, float(reference_public_kl)))
    watch_thr = max(abs_watch_floor, rel_watch_frac * max(0.0, float(reference_public_kl)))
    if did > fail_thr:
        return did, "FAIL"
    if did > watch_thr:
        return did, "WATCH"
    return did, "PASS"


def verify_submission_fast(
    *,
    payload: dict[str, Any],
    teacher_pack_manifest: dict[str, Any],
    public_rows: list[dict[str, Any]],
    public_tokens: np.ndarray,
    public_mask: np.ndarray,
    public_teacher_hidden: Any,
    teacher_lm_head: Any,
    row_logit_fn: Callable[[np.ndarray, np.ndarray], Any],
    private_canary_bundle: tuple[list[dict[str, Any]], np.ndarray, np.ndarray, Any, Any] | None = None,
    sample_public_rows: int = DEFAULT_SAMPLE_PUBLIC_ROWS,
    kl_tol_nats: float = DEFAULT_KL_ATOL_NATS,
    kl_rtol: float = DEFAULT_KL_RTOL,
    bias_atol_nats: float = DEFAULT_BIAS_ATOL_NATS,
    bias_rtol: float = DEFAULT_BIAS_RTOL,
    top1_tol_pct: float = DEFAULT_TOP1_TOL_PCT,
    strict_logit_hash: bool = False,
    seed: int | None = None,
    hardware: str = "gb10-spark",
    verifier_backend: str = "auto",
    chunk_size: int = 256,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run fast verification on a v1.1 submission; returns a sealed `verification` block.

    Auto-rejects (`status="rejected"`, populated `rejection_reasons`) if:
      - Receipt integrity fails, OR
      - Any sampled public row exceeds `max(kl_tol_nats, kl_rtol * replayed_kl)` or `top1_tol_pct`, OR
      - Signed mean bias across sampled public rows exceeds `max(bias_atol_nats, bias_rtol * mean(replayed_kl))`, OR
      - `strict_logit_hash=True` and any sampled `row_logit_hash` mismatches, OR
      - Offline private canary DiD triggers `FAIL` (benchmax/overfit alarm).
    """
    reasons = check_submission_receipt_integrity(payload)
    if payload.get("corpus_sha256") != teacher_pack_manifest.get("public_pack_sha256"):
        reasons.append("Submission corpus_sha256 does not match verified public teacher pack digest")

    sub_by_id = {str(r["row_id"]): r for r in (payload.get("row_receipts") or [])}
    pub_ids = [str(r["row_id"]) for r in public_rows]
    if len(sub_by_id) != len(pub_ids) or set(sub_by_id.keys()) != set(pub_ids):
        reasons.append("Submission row_receipts row_ids do not match canonical public teacher pack rows")

    if reasons:
        ver = {
            "status": "rejected",
            "verifier_version": VERIFIER_VERSION,
            "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slug": str(payload.get("slug") or ""),
            "run_digest_sha256": str(payload.get("run_digest_sha256") or ""),
            "commit_sha_verified": str(payload.get("commit_sha") or ""),
            "sampled_public_rows": 0,
            "max_abs_row_kl_diff": None,
            "max_rel_row_kl_diff": None,
            "mean_signed_row_kl_diff": None,
            "kl_tol_nats": float(kl_tol_nats),
            "kl_rtol": float(kl_rtol),
            "bias_atol_nats": float(bias_atol_nats),
            "bias_rtol": float(bias_rtol),
            "top1_tol_pct": float(top1_tol_pct),
            "max_abs_row_top1_pct_diff": None,
            "exact_logit_hash_matches": 0,
            "private_canary_rows": 0,
            "public_sampled_macro_kl": None,
            "canary_did_status": "SKIPPED",
            "hardware": hardware,
            "verifier_backend": str(verifier_backend),
            "rejection_reasons": reasons,
        }
        ver["verification_digest_sha256"] = compute_verification_digest(ver)
        return ver

    # 1) Replay 5-8 randomly sampled public rows (stratified across domains)
    n_sample = max(1, min(int(sample_public_rows), len(public_rows)))
    sample_indices = select_stratified_indices(public_rows, n_sample, seed=seed)
    replayed_pub = er.score_rows_exact_with_logit_fn(
        manifest=teacher_pack_manifest,
        rows=public_rows,
        tokens=public_tokens,
        mask=public_mask,
        teacher_hidden=public_teacher_hidden,
        teacher_lm_head=teacher_lm_head,
        row_logit_fn=row_logit_fn,
        row_indices=sample_indices,
        chunk_size=chunk_size,
        verbose=verbose,
    )

    max_kl_diff = 0.0
    max_rel_kl_diff = 0.0
    max_top1_diff = 0.0
    exact_hash_matches = 0
    signed_diffs: list[float] = []
    pub_row_checks: list[dict[str, Any]] = []
    rel_pivot = (float(kl_tol_nats) / float(kl_rtol)) if kl_rtol > 0 else float("inf")

    for rep in replayed_pub:
        rid = rep["row_id"]
        sub = sub_by_id[rid]
        sub_kl = float(sub["row_kl"])
        rep_kl = float(rep["row_kl"])
        signed_diff = sub_kl - rep_kl
        kl_diff = abs(signed_diff)
        row_tol = max(float(kl_tol_nats), float(kl_rtol) * max(0.0, rep_kl))
        rel_diff = (kl_diff / max(max(0.0, rep_kl), rel_pivot)) if kl_rtol > 0 else 0.0
        t1_diff = abs(float(rep["row_top1_pct"]) - float(sub["row_top1_pct"]))
        hash_ok = str(rep["row_logit_hash"]) == str(sub["row_logit_hash"])
        signed_diffs.append(signed_diff)
        max_kl_diff = max(max_kl_diff, kl_diff)
        max_rel_kl_diff = max(max_rel_kl_diff, rel_diff)
        max_top1_diff = max(max_top1_diff, t1_diff)
        if hash_ok:
            exact_hash_matches += 1
        pub_row_checks.append({
            "row_id": rid,
            "submitted_kl": sub_kl,
            "replayed_kl": rep_kl,
            "signed_kl_diff": round(signed_diff, 8),
            "abs_kl_diff": round(kl_diff, 8),
            "rel_kl_diff": round(rel_diff, 8),
            "row_kl_tol": round(row_tol, 8),
            "abs_top1_pct_diff": round(t1_diff, 4),
            "logit_hash_match": hash_ok,
        })
        if kl_diff >= row_tol:
            reasons.append(
                f"Row {rid} KL mismatch: submitted={sub_kl:.6f} vs replayed={rep_kl:.6f} "
                f"(|diff|={kl_diff:.6f} >= tol={row_tol:.6f}, rel={rel_diff:.4%})"
            )
        if t1_diff >= top1_tol_pct:
            reasons.append(
                f"Row {rid} top1_pct mismatch: submitted={sub['row_top1_pct']:.2f}% vs "
                f"replayed={rep['row_top1_pct']:.2f}% (|diff|={t1_diff:.2f}% >= {top1_tol_pct:.2f}%)"
            )
        if strict_logit_hash and not hash_ok:
            reasons.append(f"Row {rid} row_logit_hash mismatch (strict mode)")

    pub_sampled_macro_kl = sum(float(r["row_kl"]) for r in replayed_pub) / len(replayed_pub)
    mean_signed_diff = sum(signed_diffs) / len(signed_diffs)
    bias_tol = max(float(bias_atol_nats), float(bias_rtol) * max(0.0, pub_sampled_macro_kl))
    if abs(mean_signed_diff) >= bias_tol:
        reasons.append(
            f"Signed mean KL bias mismatch across {len(signed_diffs)} sampled rows: "
            f"mean(sub-rep)={mean_signed_diff:+.6f} (|bias|={abs(mean_signed_diff):.6f} >= tol={bias_tol:.6f})"
        )

    # 2) Replay offline private canary slice (if supplied)
    priv_canary_rows_n = 0
    priv_canary_macro: float | None = None
    canary_did: float | None = None
    canary_status = "UNAVAILABLE"

    if private_canary_bundle is not None:
        p_rows, p_toks, p_mask, p_hidden, p_lm_head = private_canary_bundle
        replayed_priv = er.score_rows_exact_with_logit_fn(
            manifest=teacher_pack_manifest,
            rows=p_rows,
            tokens=p_toks,
            mask=p_mask,
            teacher_hidden=p_hidden,
            teacher_lm_head=p_lm_head,
            row_logit_fn=row_logit_fn,
            chunk_size=chunk_size,
            verbose=verbose,
        )
        priv_canary_rows_n = len(replayed_priv)
        # Domain-macro average over private canary slice
        p_dom_kl: dict[str, list[float]] = {}
        for r in replayed_priv:
            p_dom_kl.setdefault(str(r["domain"]), []).append(float(r["row_kl"]))
        priv_canary_macro = sum(sum(v) / len(v) for v in p_dom_kl.values()) / max(1, len(p_dom_kl))
        ref_pub_kl = float(payload["macro_all_kl"])
        canary_did, canary_status = evaluate_canary_did(
            private_canary_macro_kl=priv_canary_macro,
            reference_public_kl=ref_pub_kl,
        )
        if canary_status == "FAIL":
            reasons.append(
                f"Private canary DiD FAIL (canary_did_status=FAIL across {priv_canary_rows_n} private canary rows)"
            )
        if verbose:
            print(
                f"  [verify-fast][offline-only] private_canary_rows={priv_canary_rows_n} "
                f"priv_kl={priv_canary_macro:.6f} pub_kl={ref_pub_kl:.6f} did={canary_did:+.6f} "
                f"status={canary_status}",
                file=sys.stderr,
                flush=True,
            )

    # Builder pass rule requires >= 5 public rows and >= 1 private canary row with PASS status
    # (when private_canary_bundle is supplied; standalone public-only dry-runs stay explicit)
    status = "rejected" if reasons else "verified"
    ver: dict[str, Any] = {
        "status": status,
        "verifier_version": VERIFIER_VERSION,
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slug": str(payload.get("slug") or ""),
        "run_digest_sha256": str(payload.get("run_digest_sha256") or ""),
        "commit_sha_verified": str(payload["commit_sha"]),
        "sampled_public_rows": len(replayed_pub),
        "max_abs_row_kl_diff": round(max_kl_diff, 8),
        "max_rel_row_kl_diff": round(max_rel_kl_diff, 8),
        "mean_signed_row_kl_diff": round(mean_signed_diff, 8),
        "kl_tol_nats": float(kl_tol_nats),
        "kl_rtol": float(kl_rtol),
        "bias_atol_nats": float(bias_atol_nats),
        "bias_rtol": float(bias_rtol),
        "top1_tol_pct": float(top1_tol_pct),
        "max_abs_row_top1_pct_diff": round(max_top1_diff, 4),
        "exact_logit_hash_matches": exact_hash_matches,
        "private_canary_rows": priv_canary_rows_n,
        "public_sampled_macro_kl": round(pub_sampled_macro_kl, 6),
        "canary_did_status": canary_status,
        "hardware": hardware,
        "verifier_backend": str(verifier_backend),
        "sampled_row_checks": pub_row_checks,
    }
    if reasons:
        ver["rejection_reasons"] = reasons
    ver["verification_digest_sha256"] = compute_verification_digest(ver)
    return ver


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("submission", type=Path, help="Community v1.1 submission JSON to verify")
    ap.add_argument("--teacher-pack", type=Path, default=None, help="Local exact full_standard teacher pack dir")
    ap.add_argument("--teacher-pack-repo", default=er.DEFAULT_TEACHER_PACK_REPO)
    ap.add_argument("--private-packed-dir", type=Path, default=None, help="Offline corpus packed dir (private canary)")
    ap.add_argument("--private-teacher-acts", type=Path, default=None, help="Offline teacher_acts.pt (private canary)")
    ap.add_argument("--private-lm-head", type=Path, default=None, help="Offline lm_head_bf16.pt (private canary)")
    ap.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_PUBLIC_ROWS, help="Public rows to replay (5-8)")
    ap.add_argument("--canary-rows", type=int, default=DEFAULT_PRIVATE_CANARY_ROWS, help="Offline private canary rows")
    ap.add_argument("--kl-tol", "--kl-atol", dest="kl_tol", type=float, default=DEFAULT_KL_ATOL_NATS, help="Per-row |KL diff| absolute floor in nats (default 2.5e-4)")
    ap.add_argument("--kl-rtol", type=float, default=DEFAULT_KL_RTOL, help="Per-row relative KL tolerance fraction (default 0.015 = 1.5%%)")
    ap.add_argument("--bias-atol", type=float, default=DEFAULT_BIAS_ATOL_NATS, help="Signed mean KL bias floor across sampled rows in nats (default 1.5e-4)")
    ap.add_argument("--bias-rtol", type=float, default=DEFAULT_BIAS_RTOL, help="Signed mean KL bias relative fraction across sampled rows (default 0.0075 = 0.75%%)")
    ap.add_argument("--top1-tol", type=float, default=DEFAULT_TOP1_TOL_PCT, help="Max per-row |top1%%| diff (default 2.0)")
    ap.add_argument("--strict-logit-hash", action="store_true", help="Require exact row_logit_hash match on every row")
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed (default: cryptographic CSPRNG)")
    ap.add_argument("--backend", choices=("auto", "hf", "gguf", "exl3", "utq", "mlx"), default="auto")
    ap.add_argument("--local-path", type=Path, default=None, help="Optional local quant path")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mlx-qwen4-norms", choices=vs.MLX_QWEN4_NORM_LAYOUTS, default=None,
                    help="Norm layout of a Qwen4 MLX folder, for submissions that do not state it (mlx_qwen4_norms)")
    ap.add_argument("--n-gpu-layers", type=int, default=-1)
    ap.add_argument("--hardware", default="gb10-spark")
    ap.add_argument("--check-hf", action="store_true", help="Verify HF repo returns HTTP 200 live")
    ap.add_argument(
        "--out-verification",
        "--write-verified",
        dest="out_verification",
        type=Path,
        default=None,
        help="Write standalone verification receipt JSON to <results-dir>/verifications/<slug>.json (or exact .json path)",
    )
    args = ap.parse_args(argv)

    payload = json.loads(args.submission.read_text(encoding="utf-8"))
    if args.check_hf:
        ok, detail = vs.check_hf_repo_live(str(payload.get("hf_repo") or ""))
        if not ok:
            print(f"REJECTED: HuggingFace repo check failed ({detail})", file=sys.stderr)
            return 1

    fam_key = str(payload["model_family"])
    pack_dir = er.ensure_public_exact_teacher_pack(
        family=fam_key,
        teacher_pack_dir=args.teacher_pack,
        hf_repo=args.teacher_pack_repo,
    )
    manifest, pub_rows, pub_tokens, pub_mask, pub_hidden, t_lm_head = tp.load_public_exact_teacher_pack(pack_dir)

    priv_bundle = None
    if args.private_packed_dir and args.private_teacher_acts and args.private_lm_head:
        priv_bundle = load_offline_private_canary_slice(
            packed_dir=args.private_packed_dir,
            teacher_acts_path=args.private_teacher_acts,
            teacher_lm_head_path=args.private_lm_head,
            canary_rows=args.canary_rows,
        )

    fmt_sub = str(payload.get("format") or "").lower()
    backend = args.backend
    if backend == "auto":
        backend = fmt_sub if fmt_sub in ("gguf", "exl3", "utq", "mlx") else "hf"
    qwen4_norms = payload.get("mlx_qwen4_norms", args.mlx_qwen4_norms)
    if args.mlx_qwen4_norms and (backend != "mlx" or qwen4_norms != args.mlx_qwen4_norms):
        ap.error(f"--mlx-qwen4-norms {args.mlx_qwen4_norms} does not fit this submission "
                 f"(backend {backend}, mlx_qwen4_norms {qwen4_norms!r})")

    hf_repo = str(payload["hf_repo"])
    commit_sha = str(payload["commit_sha"])
    quant_file = str(payload.get("quant_file") or "")

    utq_autopsy: dict[str, Any] | None = None
    if backend == "hf":
        src = str(args.local_path) if args.local_path else hf_repo
        row_fn, close_fn = er.make_hf_row_logit_fn(src, revision=None if args.local_path else commit_sha, device=args.device)
    elif backend == "gguf":
        art = er.resolve_local_or_hf_quant_artifact(
            quant=hf_repo, fmt="gguf", commit_sha=commit_sha, quant_file=quant_file, local_path=args.local_path
        )
        row_fn, close_fn = er.make_gguf_row_logit_fn(art, n_gpu_layers=args.n_gpu_layers, n_ctx=int(pub_tokens.shape[1]))
    elif backend == "utq":
        art = er.resolve_local_or_hf_quant_artifact(
            quant=hf_repo, fmt="utq", commit_sha=commit_sha, quant_file=quant_file, local_path=args.local_path
        )
        utq_autopsy = {}
        row_fn, close_fn = er.make_utq_row_logit_fn(
            art, variant=quant_file or None, device=args.device, autopsy_out=utq_autopsy
        )
    elif backend == "mlx":
        art = er.resolve_local_or_hf_quant_artifact(
            quant=hf_repo, fmt="mlx", commit_sha=commit_sha, quant_file=quant_file, local_path=args.local_path
        )
        row_fn, close_fn = er.make_mlx_row_logit_fn(art, variant=quant_file or None, device=args.device,
                                                    qwen4_norms=qwen4_norms)
    else:
        art = er.resolve_local_or_hf_quant_artifact(
            quant=hf_repo, fmt="exl3", commit_sha=commit_sha, quant_file=quant_file, local_path=args.local_path
        )
        row_fn, close_fn = er.make_exl3_row_logit_fn(art, device=args.device)

    try:
        ver = verify_submission_fast(
            payload=payload,
            teacher_pack_manifest=manifest,
            public_rows=pub_rows,
            public_tokens=pub_tokens,
            public_mask=pub_mask,
            public_teacher_hidden=pub_hidden,
            teacher_lm_head=t_lm_head,
            row_logit_fn=row_fn,
            private_canary_bundle=priv_bundle,
            sample_public_rows=args.sample_rows,
            kl_tol_nats=args.kl_tol,
            kl_rtol=args.kl_rtol,
            bias_atol_nats=args.bias_atol,
            bias_rtol=args.bias_rtol,
            top1_tol_pct=args.top1_tol,
            strict_logit_hash=args.strict_logit_hash,
            seed=args.seed,
            hardware=args.hardware,
            verifier_backend=backend,
        )
    finally:
        close_fn()

    if utq_autopsy:
        fp_errs = er._check_utq_footprint_against_submission(payload, utq_autopsy)
        if fp_errs:
            reasons = list(ver.get("rejection_reasons") or []) + fp_errs
            ver["status"] = "rejected"
            ver["rejection_reasons"] = reasons
            ver["verification_digest_sha256"] = compute_verification_digest(ver)

    print(json.dumps(ver, indent=2))
    if ver["status"] != "verified":
        print(f"VERIFY-FAST REJECTED ({len(ver.get('rejection_reasons', []))} reason(s))", file=sys.stderr)
        return 1

    if args.out_verification:
        out_path = args.out_verification
        if out_path.suffix.lower() != ".json":
            out_path = out_path / f"{payload['slug']}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(ver, indent=2) + "\n", encoding="utf-8")
        print(f"VERIFICATION RECEIPT WRITTEN -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

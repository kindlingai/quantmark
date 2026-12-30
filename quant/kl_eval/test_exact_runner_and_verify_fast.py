"""Unit tests for QuantMark v1.1 exact full_standard teacher packs, runner, and verify-fast."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from quant.kl_eval import exact_runner as er
from quant.kl_eval import schema
from quant.kl_eval import teacher_pack as tp
from quant.kl_eval import validate_submission as vs
from quant.kl_eval import verify_fast as vf
from quant.kl_eval.pack_corpus import sha256_file


def _make_synthetic_packed_dir(root: Path, *, vocab_size: int = 64, seq_len: int = 16, hidden_size: int = 8):
    """Build a minimal valid packed corpus dir with fast_core + full_extension (public + private_vault)."""
    from quant.kl_eval import pack_corpus as pc
    from quant.kl_eval.loaders.base import file_digest

    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    files_manifest: dict[str, Any] = {}
    public_binding: dict[str, Any] = {}
    row_meta: dict[str, Any] = {}
    all_masks: list[np.ndarray] = []

    for sl, rows_per_dom_tier in (("fast_core", 1), ("full_extension", 2)):
        n_rows = len(schema.DOMAINS) * rows_per_dom_tier * 2
        ids = rng.integers(0, vocab_size, size=(n_rows, seq_len), dtype=np.int32)
        score_mask = np.zeros((n_rows, seq_len - 1), dtype=bool)
        score_mask[:, 2:10] = True
        valid_mask = np.ones((n_rows, seq_len - 1), dtype=bool)
        pos_buckets = np.zeros((n_rows, seq_len - 1), dtype=np.int8)
        domain_ids = np.zeros((n_rows,), dtype=np.int32)
        tier_ids = np.zeros((n_rows,), dtype=np.int32)
        idx = 0
        for d_i in range(len(schema.DOMAINS)):
            for t_i in (0, 1):  # 0=public, 1=private_vault
                for _ in range(rows_per_dom_tier):
                    domain_ids[idx] = d_i
                    tier_ids[idx] = t_i
                    idx += 1
        all_masks.append(score_mask)
        b = dict(
            ids=ids,
            score_mask=score_mask,
            valid_mask=valid_mask,
            pos_buckets=pos_buckets,
            domain_ids=domain_ids,
            tier_ids=tier_ids,
        )
        files_manifest[sl] = pc._save_bundle(root, sl, b)
        public_binding[sl] = pc._compute_public_binding_for_arrays(sl, b)
        row_meta[sl] = [
            dict(
                row=i,
                tier=schema.ID_TO_TIER[int(t)],
                domain=schema.ID_TO_DOMAIN[int(d)],
                scored_tokens=int(sm.sum()),
                valid_tokens=int(vm.sum()),
            )
            for i, (t, d, sm, vm) in enumerate(zip(tier_ids, domain_ids, score_mask, valid_mask))
        ]

    (root / "row_meta.json").write_text(json.dumps(row_meta), encoding="utf-8")
    tok_fp = hashlib.sha256(b"synthetic-tokenizer-v1").hexdigest()
    pack_manifest = {
        "corpus_version": schema.CORPUS_VERSION,
        "vocab_size": vocab_size,
        "teacher_repo": "Qwen/Qwen4-35B-A3B",
        "teacher_revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        "teacher_dtype": "bf16",
        "tokenizer_fingerprint_sha256": tok_fp,
        "row_meta_sha256": file_digest(root / "row_meta.json"),
        "files": files_manifest,
        "public_binding": public_binding,
    }
    (root / "pack_manifest.json").write_text(json.dumps(pack_manifest, indent=2), encoding="utf-8")

    total_active = int(sum(int(m.sum()) for m in all_masks))
    gen = torch.Generator().manual_seed(42)
    teacher_hidden = torch.randn((total_active, hidden_size), generator=gen, dtype=torch.bfloat16)
    lm_head = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.bfloat16)
    return pack_manifest, teacher_hidden, lm_head


def _make_deterministic_student(teacher_hidden, lm_head, tokens_all, mask_all, noise_scale: float = 0.05, priv_noise: float = 0.05, tier_ids: list[str] | None = None):
    """Build a synthetic student row_logit_fn keyed by token sequence bytes."""
    flat_sm = mask_all.reshape(-1)
    amap = np.full(flat_sm.shape, -1, dtype=np.int64)
    amap[flat_sm > 0] = np.arange(int((flat_sm > 0).sum()), dtype=np.int64)
    amap_2d = amap.reshape(mask_all.shape)

    seq_to_row: dict[bytes, tuple[int, str]] = {}
    for i in range(len(tokens_all)):
        tier = tier_ids[i] if tier_ids else "public"
        seq_to_row[tokens_all[i].tobytes()] = (i, tier)

    def _fn(seq: np.ndarray, pos: np.ndarray) -> torch.Tensor:
        r_idx, tier = seq_to_row[seq.tobytes()]
        act_ids = [int(amap_2d[r_idx, p]) for p in pos.tolist()]
        h = teacher_hidden[torch.tensor(act_ids, dtype=torch.long)]
        logits = F.linear(h.float(), lm_head.float())
        scale = priv_noise if tier != "public" else noise_scale
        if scale > 0.0:
            g = torch.Generator().manual_seed(1000 + r_idx)
            logits = logits + scale * torch.randn(logits.shape, generator=g, dtype=torch.float32)
        return logits

    return _fn


def test_public_exact_pack_export_excludes_private_and_self_kl_zero(tmp_path: Path):
    packed_dir = tmp_path / "packed"
    out_dir = tmp_path / "exact_pack"
    pm, t_hidden, lm_head = _make_synthetic_packed_dir(packed_dir)

    manifest = tp.export_public_full_standard_teacher_pack(
        packed_dir=packed_dir,
        out_dir=out_dir,
        teacher_repo=pm["teacher_repo"],
        teacher_revision=pm["teacher_revision"],
        teacher_dtype=pm["teacher_dtype"],
        teacher_full_standard_hidden=t_hidden,
        teacher_lm_head=lm_head,
        softcap=0.0,
    )
    assert manifest["schema_version"] == tp.PUBLIC_EXACT_PACK_SCHEMA
    assert manifest["private_vault_excluded"] is True
    assert manifest["tier"] == "public_only"
    assert manifest["kl_mode"] == "exact_full_vocab"
    assert manifest["public_rows"] == 30
    assert manifest["excluded_private_rows"] == 30

    m_ld, rows, toks, mask, h_pub, lm_pub = tp.load_public_exact_teacher_pack(out_dir)
    assert m_ld["public_pack_sha256"] == manifest["public_pack_sha256"]
    assert all(r["tier"] == "public" for r in rows)
    assert "private" not in (out_dir / "public_rows.json").read_text(encoding="utf-8").lower()

    # Self-KL must be 0.0 and top-1 agreement must be 100.0%
    h0 = h_pub[: rows[0]["scored_tokens"]]
    self_logits = F.linear(h0.float(), lm_pub.float())
    res = tp.compute_exact_full_vocab_row_metrics(self_logits, h0, lm_pub, row_id=rows[0]["row_id"])
    assert res["row_kl"] == 0.0
    assert res["row_top1_pct"] == 100.0
    assert len(res["row_logit_hash"]) == 64

    # Tampering any artifact must fail-closed
    (out_dir / "public_rows.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        tp.load_public_exact_teacher_pack(out_dir)


def test_exact_runner_and_verify_fast_pass_and_reject_tamper_and_benchmax(tmp_path: Path):
    packed_dir = tmp_path / "packed"
    pack_dir = tmp_path / "exact_pack"
    pm, t_hidden, lm_head = _make_synthetic_packed_dir(packed_dir)

    tp.export_public_full_standard_teacher_pack(
        packed_dir=packed_dir,
        out_dir=pack_dir,
        teacher_repo=pm["teacher_repo"],
        teacher_revision=pm["teacher_revision"],
        teacher_dtype=pm["teacher_dtype"],
        teacher_full_standard_hidden=t_hidden,
        teacher_lm_head=lm_head,
    )
    m_pub, pub_rows, pub_toks, pub_mask, pub_hidden, pub_lm = tp.load_public_exact_teacher_pack(pack_dir)

    # Save offline private teacher files for canary verification
    acts_pt = tmp_path / "teacher_acts.pt"
    lm_pt = tmp_path / "lm_head_bf16.pt"
    torch.save({"full_standard": t_hidden}, acts_pt)
    torch.save(lm_head, lm_pt)
    priv_bundle = vf.load_offline_private_canary_slice(
        packed_dir=packed_dir,
        teacher_acts_path=acts_pt,
        teacher_lm_head_path=lm_pt,
        canary_rows=10,
        seed=7,
    )

    all_rows, all_toks, all_mask, _, _ = tp._load_full_standard_pack_rows(packed_dir)
    all_tiers = [r["tier"] for r in all_rows]

    # 1) Honest student (same small noise on public & private) -> PASS
    honest_fn = _make_deterministic_student(t_hidden, lm_head, all_toks, all_mask, noise_scale=0.15, priv_noise=0.15, tier_ids=all_tiers)
    receipts = er.score_rows_exact_with_logit_fn(
        manifest=m_pub,
        rows=pub_rows,
        tokens=pub_toks,
        mask=pub_mask,
        teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=honest_fn,
        verbose=False,
    )
    payload = er.build_v1_1_submission_payload(
        manifest=m_pub,
        model_family="qwen4",
        slug="qwen4-test-honest",
        display_label="Test Honest Q4",
        provider="TestLab",
        fmt="gguf",
        hf_repo="TestLab/Qwen4-35B-A3B-GGUF",
        commit_sha="a" * 40,
        quant_file="model.gguf",
        file_sha256="b" * 64,
        disk_size_gib=22.5,
        gpu_vram_gib=12.66,
        ram_offload_gib=9.84,
        effective_bpw=4.1,
        routed_bpw=3.8,
        runner="quantmark_exact_gguf_v1_1",
        hardware="rtx4090-24g",
        submitter="tester",
        row_receipts=receipts,
    )
    assert vf.check_submission_receipt_integrity(payload) == []

    ver_ok = vf.verify_submission_fast(
        payload=payload,
        teacher_pack_manifest=m_pub,
        public_rows=pub_rows,
        public_tokens=pub_toks,
        public_mask=pub_mask,
        public_teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=honest_fn,
        private_canary_bundle=priv_bundle,
        sample_public_rows=6,
        strict_logit_hash=True,
        seed=99,
        verbose=False,
    )
    assert ver_ok["status"] == "verified"
    assert ver_ok["slug"] == payload["slug"]
    assert ver_ok["run_digest_sha256"] == payload["run_digest_sha256"]
    assert ver_ok["commit_sha_verified"] == payload["commit_sha"]
    assert ver_ok["sampled_public_rows"] == 6
    assert ver_ok["exact_logit_hash_matches"] == 6
    assert ver_ok["max_abs_row_kl_diff"] < 1e-7
    assert ver_ok["private_canary_rows"] == 10
    assert ver_ok["canary_did_status"] == "PASS"
    assert "private_canary_macro_kl" not in ver_ok
    assert "canary_did_nats" not in ver_ok
    assert "verification" not in payload
    assert payload["suite_complete"] is False
    assert ver_ok["verification_digest_sha256"] == vf.compute_verification_digest(ver_ok)

    # 2) Forged/fudged row_kl (-0.0049 self-boost AND +0.0049 rival-sabotage, re-sealed digest) -> AUTO-REJECT
    for delta, label in ((-0.0049, "self-boost"), (+0.0049, "rival-sabotage")):
        forged_receipts = [dict(r) for r in receipts]
        for r in forged_receipts:
            r["row_kl"] = max(0.0, round(r["row_kl"] + delta, 8))
        forged_payload = er.build_v1_1_submission_payload(
            manifest=m_pub,
            model_family="qwen4",
            slug=f"qwen4-test-forged-{label}",
            display_label=f"Test Forged {label}",
            provider="TestLab",
            fmt="gguf",
            hf_repo="TestLab/Qwen4-35B-A3B-GGUF",
            commit_sha="a" * 40,
            quant_file="model.gguf",
            file_sha256="b" * 64,
            disk_size_gib=22.5,
            gpu_vram_gib=12.66,
            ram_offload_gib=9.84,
            effective_bpw=4.1,
            routed_bpw=3.8,
            runner="quantmark_exact_gguf_v1_1",
            hardware="rtx4090-24g",
            submitter="tester",
            row_receipts=forged_receipts,
        )
        ver_tamper = vf.verify_submission_fast(
            payload=forged_payload,
            teacher_pack_manifest=m_pub,
            public_rows=pub_rows,
            public_tokens=pub_toks,
            public_mask=pub_mask,
            public_teacher_hidden=pub_hidden,
            teacher_lm_head=pub_lm,
            row_logit_fn=honest_fn,
            private_canary_bundle=priv_bundle,
            sample_public_rows=6,
            seed=99,
            verbose=False,
        )
        assert ver_tamper["status"] == "rejected", f"{label} ({delta:+.4f}) must be rejected"
        assert any("KL mismatch" in x or "Signed mean KL bias" in x for x in ver_tamper["rejection_reasons"])

    # Keep ver_forged reference for downstream assertions below
    ver_forged = ver_tamper

    # 2b) Realistic zero-mean cross-SM drift (alternating ±0.3% rel, ±0.0001 on small rows) -> PASS
    cross_gpu_receipts = [dict(r) for r in receipts]
    for idx_r, r in enumerate(cross_gpu_receipts):
        sign = 1.0 if (idx_r % 2 == 0) else -1.0
        jitter = sign * min(0.00012, max(0.00005, 0.003 * float(r["row_kl"])))
        r["row_kl"] = max(0.0, round(float(r["row_kl"]) + jitter, 8))
    cross_payload = er.build_v1_1_submission_payload(
        manifest=m_pub,
        model_family="qwen4",
        slug="qwen4-test-cross-gpu",
        display_label="Test Cross GPU",
        provider="TestLab",
        fmt="gguf",
        hf_repo="TestLab/Qwen4-35B-A3B-GGUF",
        commit_sha="a" * 40,
        quant_file="model.gguf",
        file_sha256="b" * 64,
        disk_size_gib=22.5,
        gpu_vram_gib=12.66,
        ram_offload_gib=9.84,
        effective_bpw=4.1,
        routed_bpw=3.8,
        runner="quantmark_exact_gguf_v1_1",
        hardware="rtx5090-32g",
        submitter="tester",
        row_receipts=cross_gpu_receipts,
    )
    ver_cross = vf.verify_submission_fast(
        payload=cross_payload,
        teacher_pack_manifest=m_pub,
        public_rows=pub_rows,
        public_tokens=pub_toks,
        public_mask=pub_mask,
        public_teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=honest_fn,
        private_canary_bundle=priv_bundle,
        sample_public_rows=6,
        seed=99,
        verbose=False,
    )
    assert ver_cross["status"] == "verified", f"zero-mean cross-GPU drift should pass: {ver_cross}"
    assert ver_cross["max_rel_row_kl_diff"] < vf.DEFAULT_KL_RTOL
    assert abs(ver_cross["mean_signed_row_kl_diff"]) < max(
        vf.DEFAULT_BIAS_ATOL_NATS, vf.DEFAULT_BIAS_RTOL * ver_cross["public_sampled_macro_kl"]
    )
    assert ver_forged["status"] == "rejected"
    assert any("KL mismatch" in r for r in ver_forged["rejection_reasons"])

    # 3) Benchmaxed student (great on public rows, terrible on private_vault canary) -> AUTO-REJECT
    benchmax_fn = _make_deterministic_student(t_hidden, lm_head, all_toks, all_mask, noise_scale=0.05, priv_noise=1.25, tier_ids=all_tiers)
    bm_receipts = er.score_rows_exact_with_logit_fn(
        manifest=m_pub,
        rows=pub_rows,
        tokens=pub_toks,
        mask=pub_mask,
        teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=benchmax_fn,
        verbose=False,
    )
    bm_payload = er.build_v1_1_submission_payload(
        manifest=m_pub,
        model_family="qwen4",
        slug="qwen4-test-benchmax",
        display_label="Test Benchmax Q4",
        provider="TestLab",
        fmt="gguf",
        hf_repo="TestLab/Qwen4-35B-A3B-GGUF",
        commit_sha="a" * 40,
        quant_file="model.gguf",
        file_sha256="b" * 64,
        disk_size_gib=22.5,
        gpu_vram_gib=12.66,
        ram_offload_gib=9.84,
        effective_bpw=4.1,
        routed_bpw=3.8,
        runner="quantmark_exact_gguf_v1_1",
        hardware="rtx4090-24g",
        submitter="tester",
        row_receipts=bm_receipts,
    )
    ver_bm = vf.verify_submission_fast(
        payload=bm_payload,
        teacher_pack_manifest=m_pub,
        public_rows=pub_rows,
        public_tokens=pub_toks,
        public_mask=pub_mask,
        public_teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=benchmax_fn,
        private_canary_bundle=priv_bundle,
        sample_public_rows=6,
        seed=99,
        verbose=False,
    )
    assert ver_bm["status"] == "rejected"
    assert ver_bm["canary_did_status"] == "FAIL"
    assert any("Private canary DiD FAIL" in r for r in ver_bm["rejection_reasons"])


def test_split_gguf_expansion_and_download(tmp_path: Path, monkeypatch) -> None:
    parts = er.expand_split_gguf_filenames("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    assert parts == [
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    ]
    # Also normalizes when user passes shard 2 of 3
    assert er.expand_split_gguf_filenames("model-00002-of-00003.gguf") == [
        "model-00001-of-00003.gguf",
        "model-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
    ]
    assert er.expand_split_gguf_filenames("Qwen3.8-27B-UD-Q4_K_XL.gguf") == ["Qwen3.8-27B-UD-Q4_K_XL.gguf"]

    downloaded: list[tuple[str, str, str]] = []

    def _fake_dl(*, repo_id: str, filename: str, revision: str) -> str:
        downloaded.append((repo_id, filename, revision))
        out = tmp_path / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"gguf")
        return str(out)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)
    res = er.resolve_local_or_hf_quant_artifact(
        quant="unsloth/Qwen4-35B-A3B-GGUF",
        fmt="gguf",
        commit_sha="a" * 40,
        quant_file="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    )
    assert res.name == "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    assert [f for _, f, _ in downloaded] == parts


def test_format_hf_requires_quant_format(tmp_path: Path) -> None:
    out_json = tmp_path / "sub.json"
    with pytest.raises(SystemExit) as excinfo:
        er.run_exact_full_standard_cli([
            "--suite", "full_standard",
            "--model", "qwen4",
            "--quant", "nvidia/Qwen4-35B-A3B-NVFP4",
            "--format", "hf",
            "--commit-sha", "a" * 40,
            "--disk-size-gib", "20.0",
            "--out", str(out_json),
        ])
    assert excinfo.value.code == 2


def test_fast_hf_materialize_ctx_clones_and_restores(monkeypatch) -> None:
    import sys
    import types

    calls: list[str] = []

    class _FakeTensor:
        dtype = "bf16"

        def clone(self):
            calls.append("clone")
            return self

        def to(self, *, device=None, dtype=None):
            if device is not None:
                calls.append(f"dev:{device}")
            if dtype is not None:
                calls.append(f"dtype:{dtype}")
                self.dtype = dtype
            return self

    class _FakeSlice:
        def __getitem__(self, key):
            calls.append("slice")
            return _FakeTensor()

    orig_sentinel = lambda t, device=None, dtype=None: ("orig", t)  # noqa: E731
    fake_cml = types.SimpleNamespace(_materialize_copy=orig_sentinel)
    fake_transformers = types.SimpleNamespace(core_model_loading=fake_cml)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.core_model_loading", fake_cml)

    with er._fast_hf_materialize_ctx():
        assert fake_cml._materialize_copy is not orig_sentinel
        res = fake_cml._materialize_copy(_FakeSlice(), device="cuda:0", dtype="bf16")
        assert isinstance(res, _FakeTensor)
        # Same dtype skipped; device copy ran after clone
        assert calls == ["slice", "clone", "dev:cuda:0"]
        res2 = fake_cml._materialize_copy(_FakeSlice(), device="cuda:0", dtype="fp32")
        assert res2.dtype == "fp32"
        assert calls[-4:] == ["slice", "clone", "dev:cuda:0", "dtype:fp32"]

    assert fake_cml._materialize_copy is orig_sentinel


def test_validate_submission_v1_1_and_leaderboard_ingestion(tmp_path: Path) -> None:
    from quant.kl_eval import build_leaderboard as bl
    from quant.kl_eval import validate_submission as vs

    # Build a valid synthetic v1.1 full_standard payload across all 10 canonical domains (21 rows/domain)
    row_receipts = []
    for dom in schema.DOMAINS:
        for i in range(21):
            row_receipts.append({
                "row_id": f"{'fast_core' if i < 7 else 'full_extension'}:{dom}:{i}",
                "domain": dom,
                "slice": "fast_core" if i < 7 else "full_extension",
                "scored_tokens": 100,
                "row_kl": 0.05,
                "row_top1_pct": 95.0,
                "row_logit_hash": hashlib.sha256(f"{dom}:{i}".encode()).hexdigest(),
            })
    manifest = {
        "teacher_repo": "Qwen/Qwen3.8-27B",
        "teacher_dtype": "bf16",
        "teacher_revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "tokenizer_fingerprint_sha256": "a" * 64,
        "public_pack_sha256": "b" * 64,
        "split": "full_standard",
        "logit_hash_spec": tp.LOGIT_HASH_SPEC,
    }
    payload = er.build_v1_1_submission_payload(
        manifest=manifest,
        model_family="qwen38",
        slug="qwen38-test-fp8",
        display_label="Qwen3.8 Test FP8",
        provider="Qwen",
        fmt="fp8",
        hf_repo="Qwen/Qwen3.8-27B-FP8",
        commit_sha="c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
        quant_file="",
        file_sha256="",
        disk_size_gib=28.75,
        effective_bpw=8.89,
        routed_bpw=None,
        runner="quantmark_exact_hf_v1_1",
        hardware="local-gpu",
        submitter="kindlingai",
        row_receipts=row_receipts,
    )
    assert vs.validate_submission_dict(payload, where="valid_v1_1.json") == []

    # A pull request cannot carry its own verification: ours live in <results-dir>/verifications/
    self_verified = dict(payload, verification={"status": "verified"})
    assert any("unsupported submission fields" in e for e in vs.validate_submission_dict(self_verified))

    # Tampered row_receipts fails both row_receipts_sha256 and domain parity
    tampered = json.loads(json.dumps(payload))
    tampered["row_receipts"][0]["row_kl"] = 0.99
    errs = vs.validate_submission_dict(tampered, where="tampered_v1_1.json")
    assert any("row_receipts_sha256" in e for e in errs)
    tampered["row_receipts_sha256"] = er.compute_row_receipts_sha256(tampered["row_receipts"])
    errs = vs.validate_submission_dict(tampered, where="resealed_v1_1.json")
    assert any("do not reproduce by_domain" in e for e in errs)

    # Leaderboard ingests v1.1 full_standard submission cleanly with exact full_standard repro_cmd
    sub_file = tmp_path / "qwen38-test-fp8.json"
    sub_file.write_text(json.dumps(payload), encoding="utf-8")
    rec = bl.load_community_submission(sub_file, public=True)
    assert rec is not None
    assert rec["slice"] == "full_standard"
    assert rec["has_full"] is True
    assert rec["is_full_10_domain"] is True
    assert rec["is_primary_ranked"] is False  # until our own verify-fast result promotes it
    assert rec["scoring_mode"] == "exact_full_vocab"
    assert "--suite full_standard" in rec.get("repro_cmd", "")
    assert "seal_receipt_cmd" not in rec




@pytest.mark.parametrize("family", ["muse-glimmer-30b", "gemma4-26b", "gemma4-31b"])
def test_output_scaling_applies_to_teacher_only(tmp_path: Path, family: str):
    """Engines return final logits, so a lossless quant must score 0 and raw lm_head output must be refused."""
    repo, revision, dtype = vs.TEACHERS[family]
    mult, cap = tp.OUTPUT_SCALING[repo]
    pm, t_hidden, lm_head = _make_synthetic_packed_dir(tmp_path / "packed")
    out_dir = tmp_path / "pack"
    export = dict(packed_dir=tmp_path / "packed", out_dir=out_dir, teacher_repo=repo, teacher_revision=revision,
                  teacher_dtype=dtype, teacher_full_standard_hidden=t_hidden * 8, teacher_lm_head=lm_head * 8)
    with pytest.raises(ValueError, match="does not match"):
        tp.export_public_full_standard_teacher_pack(**export, softcap=0.0)
    tp.export_public_full_standard_teacher_pack(**export)
    m, rows, toks, mask, hidden, lm = tp.load_public_exact_teacher_pack(out_dir)
    assert (m["output_multiplier"], m["softcap"]) == (mult, cap)

    raw = F.linear(hidden.float(), lm.float())
    assert float(raw.abs().max()) > cap  # the cap must matter, or this test proves nothing
    final = cap * torch.tanh(raw * mult / cap)
    offsets = {toks[i].tobytes(): er._build_row_offsets(rows, mask)[i] for i in range(len(rows))}

    def score(logits):
        return er.score_rows_exact_with_logit_fn(
            manifest=m, rows=rows, tokens=toks, mask=mask, teacher_hidden=hidden, teacher_lm_head=lm,
            row_logit_fn=lambda seq, pos: logits[slice(*offsets[seq.tobytes()])], verbose=False)

    assert max(r["row_kl"] for r in score(final)) < 1e-9
    assert max(r["row_kl"] for r in score(cap * torch.tanh(final / cap))) > 1e-3  # the old double cap
    with pytest.raises(ValueError, match="raw lm_head output"):
        score(raw)

    # A pack without the right scaling, or with the digest of the first packs, is refused.
    path = out_dir / "manifest.json"
    old_digest = hashlib.sha256(json.dumps(m["artifacts_sha256"], sort_keys=True).encode()).hexdigest()
    assert old_digest != m["public_pack_sha256"]
    for change, message in (({"output_multiplier": 1.0, "softcap": 0.0}, "retired pack"),
                            ({"public_pack_sha256": old_digest}, "digest mismatch")):
        path.write_text(json.dumps({**m, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            tp.load_public_exact_teacher_pack(out_dir)


def test_verify_fast_api_refuses_retired_packs(tmp_path: Path):
    """The Python API gets a manifest directly, so the check cannot live only in the pack loader."""
    for sha, family in vs.RETIRED_PACK_SHA256.items():
        repo = vs.TEACHERS[family][0]
        mult, cap = tp.OUTPUT_SCALING[repo]
        rows = [{"row_id": "fast_core:0", "domain": "code", "slice": "fast_core", "scored_tokens": 2}]
        toks, mask = np.zeros((1, 3), dtype=np.int32), np.ones((1, 2), dtype=np.int8)
        hidden, lm = torch.ones((2, 1)), torch.tensor([[10.0], [8.0], [-1.0]])
        final = cap * torch.tanh(F.linear(hidden, lm) * mult / cap)
        args = dict(rows=rows, tokens=toks, mask=mask, teacher_hidden=hidden, teacher_lm_head=lm,
                    row_logit_fn=lambda seq, pos: final, verbose=False)
        good = {"teacher_repo": repo, "teacher_revision": "a" * 40, "teacher_dtype": "bf16", "split": "full_standard",
                "tokenizer_fingerprint_sha256": "a" * 64, "output_multiplier": mult, "softcap": cap, "public_pack_sha256": "c" * 64}
        receipts = er.score_rows_exact_with_logit_fn(manifest=good, **args)
        assert receipts[0]["row_kl"] == 0.0
        bad = [{**good, "public_pack_sha256": sha}]
        if family == "muse-glimmer-30b":  # its first manifest had no scaling at all
            bad.append({**good, "public_pack_sha256": sha, "output_multiplier": 1.0, "softcap": 0.0})
        for manifest in (good, *bad):
            payload = er.build_v1_1_submission_payload(
                manifest=manifest, model_family=family, slug="x", display_label="x", provider="x", fmt="gguf", hf_repo="a/b",
                commit_sha="a" * 40, quant_file="", file_sha256="", disk_size_gib=1.0, effective_bpw=None, routed_bpw=None,
                runner="x", hardware="x", submitter="x", row_receipts=receipts)
            replay = dict(payload=payload, teacher_pack_manifest=manifest, public_rows=rows, public_tokens=toks, public_mask=mask,
                          public_teacher_hidden=hidden, teacher_lm_head=lm, row_logit_fn=lambda seq, pos: final, verbose=False)
            if manifest is good:
                assert vf.verify_submission_fast(**replay)["status"] == "verified"
            else:
                with pytest.raises(ValueError, match="retired"):
                    vf.verify_submission_fast(**replay)


def test_pack_digest_is_unchanged_without_output_scaling():
    artifacts = {"b": "2" * 64, "a": "1" * 64}
    assert tp.exact_pack_digest(artifacts, 1.0, 0.0) == hashlib.sha256(json.dumps(artifacts, sort_keys=True).encode()).hexdigest()


def test_scores_from_retired_packs_fail_validation():
    for sha, family in vs.RETIRED_PACK_SHA256.items():
        errs = vs.validate_submission_dict({"model_family": family, "corpus_sha256": sha}, where="x")
        assert any(f"retired {family} full_standard teacher pack" in e for e in errs)
        assert not any("retired" in e for e in vs.validate_submission_dict({"model_family": family, "corpus_sha256": "0" * 64}, where="x"))


def test_gguf_file_name_selects_that_file():
    """`--file` names a real file: measure that file's own group, or stop. Never a similar one."""
    from quant.kl_eval.inspect_quant import select_gguf

    def pick(variant, *names):
        return [e["path"] for e in select_gguf([{"path": n, "size": 1} for n in names], variant)]

    q8 = ["Q8/M-Q8-00001-of-00002.gguf", "Q8/M-Q8-00002-of-00002.gguf"]
    names = ["M-Q4_K.gguf", "M-Q4_K.v2.gguf", "M-Q4_K_M.gguf", "old/M-Q4_K.gguf", *q8]
    for name in names[:4]:
        assert pick(name, *names) == [name]
    assert pick("m-q4_k_m.GGUF", *names) == ["M-Q4_K_M.gguf"]
    assert pick(q8[0], *names) == pick(q8[1], *names) == pick("Q8/M-Q8", *names) == q8
    assert pick("Q8/M-Q8.gguf", "Q8/M-Q8.gguf", *q8) == ["Q8/M-Q8.gguf"]
    assert pick("Q4_K_M", *names) == ["M-Q4_K_M.gguf"]  # a variant without .gguf still matches loosely

    # literal case wins; two files that differ only in case are ambiguous for a third spelling
    assert pick("a.gguf", "A.gguf", "a.gguf") == ["a.gguf"]
    for variant, present in (
        ("M-Q4_K.gguf", ["M-Q4_K_M.gguf"]),
        ("M-Q4_K.gguf", ["old/M-Q4_K.gguf"]),
        ("Q8/M-Q8-00001-of-00003.gguf", q8),
        ("aB.gguf", ["AB.gguf", "ab.gguf"]),
    ):
        with pytest.raises(ValueError, match="GGUF file"):
            pick(variant, *present)

    # names that share a normalized group stay apart
    upper = [n.replace(".gguf", ".GGUF") for n in q8]
    for name in ("a.gguf", "a.GGUF"):
        assert pick(name, "a.gguf", "a.GGUF") == [name]
    assert pick(q8[0], *q8, *upper) == q8
    assert pick(upper[1], *q8, *upper) == upper
    for present in ([q8[0]], [q8[0], "Q8/M-Q8.gguf-00002-of-00002.gguf"], [q8[0], upper[1]]):
        with pytest.raises(ValueError, match="Incomplete"):
            pick(q8[0], *present)


def _pack_utq_trellis_tensor(rng: np.random.Generator, pfx: str, rows: int, cols: int, *, bpw_x2: int = 4) -> dict[str, np.ndarray]:
    """Build a valid synthetic 2D UTQ trellis tensor triple (.trellis U32, .scales F32, .signs U32)."""
    n_rt = (rows + 31) // 32
    n_cb = ((cols + 127) // 128) * 16
    tr = rng.integers(0, 1 << 32, size=(n_rt, n_cb, 4 * bpw_x2), dtype=np.uint32)
    sc = (rng.random((n_rt * 32,), dtype=np.float32) * 0.05 + 0.01).astype(np.float32)
    sg = rng.integers(0, 1 << 32, size=((n_cb * 8) // 32,), dtype=np.uint32)
    return {f"{pfx}.trellis": tr, f"{pfx}.scales": sc, f"{pfx}.signs": sg}


def _pack_utq_ragged_moe_tensor(
    rng: np.random.Generator,
    pfx: str,
    n_experts: int,
    rows: int,
    cols: int,
    *,
    bpw_x2_list: list[int],
    cb_list: list[int],
) -> dict[str, np.ndarray]:
    """Build a valid synthetic 3D ragged UTQ MoE tensor (.trellis_flat U32 + side tables)."""
    n_rt = (rows + 31) // 32
    n_cb = ((cols + 127) // 128) * 16
    chunks = [
        rng.integers(0, 1 << 32, size=(n_rt * n_cb * 4 * b,), dtype=np.uint32)
        for b in bpw_x2_list
    ]
    flat = np.concatenate(chunks, axis=0)
    sc = (rng.random((n_experts, n_rt * 32), dtype=np.float32) * 0.05 + 0.01).astype(np.float32)
    sg = rng.integers(0, 1 << 32, size=((n_cb * 8) // 32,), dtype=np.uint32)
    return {
        f"{pfx}.trellis_flat": flat,
        f"{pfx}.scales": sc,
        f"{pfx}.signs": sg,
        f"{pfx}.expert_bpw_x2": np.array(bpw_x2_list, dtype=np.uint8),
        f"{pfx}.expert_codebook_id": np.array(cb_list, dtype=np.uint8),
    }


def _build_synthetic_utq_llama_ckpt(
    ckpt_dir: Path,
    *,
    drop_key: str | None = None,
    bad_shape_key: str | None = None,
    include_optional_aux: bool = True,
) -> Any:
    """Create a real tiny LlamaForCausalLM utq.v1 checkpoint (trellis + plain)."""
    from safetensors.numpy import save_file as save_np
    from safetensors.torch import save_file as save_pt
    from transformers import LlamaConfig

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    cfg_dict = cfg.to_dict()
    cfg_dict["architectures"] = ["LlamaForCausalLM"]
    cfg_dict["quantization_config"] = {"quant_method": "utq", "version": "utq.v1"}
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    rng = np.random.default_rng(2026)
    trellis_tensors: dict[str, np.ndarray] = {}
    orig_shapes: dict[str, list[int]] = {}
    trellis_specs = [
        ("model.layers.0.self_attn.q_proj", 32, 32),
        ("model.layers.0.self_attn.k_proj", 32, 32),
        ("model.layers.0.self_attn.v_proj", 32, 32),
        ("model.layers.0.self_attn.o_proj", 32, 32),
        ("model.layers.0.mlp.gate_proj", 64, 32),
        ("model.layers.0.mlp.up_proj", 64, 32),
        ("model.layers.0.mlp.down_proj", 32, 64),
    ]
    for pfx, r, c in trellis_specs:
        if drop_key == f"{pfx}.weight":
            continue
        rr = r + 16 if bad_shape_key == f"{pfx}.weight" else r
        trellis_tensors.update(_pack_utq_trellis_tensor(rng, pfx, rr, c, bpw_x2=4))
        orig_shapes[pfx] = [rr, c]

    save_np(
        trellis_tensors,
        str(ckpt_dir / "model-00001-of-00002.safetensors"),
        metadata={
            "format": "utq.v1",
            "schema_version": "utq.v1",
            "mul_const": "0x6B859E4D",
            "bit_order": "lsb_ring",
            "scale_factor": "128.0",
            "codebook_id": "0",
            "orig_shapes_json": json.dumps(orig_shapes),
        },
    )

    gen = torch.Generator().manual_seed(99)
    aux_tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((64, 32), generator=gen, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.input_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "lm_head.weight": torch.randn((64, 32), generator=gen, dtype=torch.bfloat16) * 0.05,
    }
    if include_optional_aux:
        aux_tensors["model.visual.patch.weight"] = torch.zeros((8, 8), dtype=torch.bfloat16)
        aux_tensors["mtp.fc.weight"] = torch.zeros((8, 8), dtype=torch.bfloat16)
    save_pt(aux_tensors, str(ckpt_dir / "model-00002-of-00002.safetensors"))
    return cfg


def test_utq_exact_runner_and_verify_fast_dense_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """Real tiny Llama utq.v1 checkpoint -> eval --format utq -> validate -> verify-fast --backend auto."""
    ckpt_dir = tmp_path / "utq_llama"
    _build_synthetic_utq_llama_ckpt(ckpt_dir)

    packed_dir = tmp_path / "packed"
    pack_dir = tmp_path / "exact_pack"
    from quant.kl_eval import pack_corpus as pc
    from quant.kl_eval.loaders.base import file_digest

    packed_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)
    vocab_size, seq_len = 64, 10
    files_manifest: dict[str, Any] = {}
    public_binding: dict[str, Any] = {}
    row_meta: dict[str, Any] = {}
    all_ids: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for sl, rows_per_dom_tier in (("fast_core", 7), ("full_extension", 14)):
        n_rows = len(schema.DOMAINS) * rows_per_dom_tier * 2
        ids = rng.integers(0, vocab_size, size=(n_rows, seq_len), dtype=np.int32)
        score_mask = np.zeros((n_rows, seq_len - 1), dtype=bool)
        score_mask[:, 2:7] = True
        valid_mask = np.ones((n_rows, seq_len - 1), dtype=bool)
        pos_buckets = np.zeros((n_rows, seq_len - 1), dtype=np.int8)
        domain_ids = np.zeros((n_rows,), dtype=np.int32)
        tier_ids = np.zeros((n_rows,), dtype=np.int32)
        idx = 0
        for d_i in range(len(schema.DOMAINS)):
            for t_i in (0, 1):
                for _ in range(rows_per_dom_tier):
                    domain_ids[idx] = d_i
                    tier_ids[idx] = t_i
                    idx += 1
        all_ids.append(ids)
        all_masks.append(score_mask)
        b = dict(
            ids=ids, score_mask=score_mask, valid_mask=valid_mask,
            pos_buckets=pos_buckets, domain_ids=domain_ids, tier_ids=tier_ids,
        )
        files_manifest[sl] = pc._save_bundle(packed_dir, sl, b)
        public_binding[sl] = pc._compute_public_binding_for_arrays(sl, b)
        row_meta[sl] = [
            dict(
                row=i, tier=schema.ID_TO_TIER[int(t)], domain=schema.ID_TO_DOMAIN[int(d)],
                scored_tokens=int(sm.sum()), valid_tokens=int(vm.sum()),
            )
            for i, (t, d, sm, vm) in enumerate(zip(tier_ids, domain_ids, score_mask, valid_mask))
        ]

    (packed_dir / "row_meta.json").write_text(json.dumps(row_meta), encoding="utf-8")
    tok_fp = hashlib.sha256(b"utq-synth-tok").hexdigest()
    t_repo, t_rev, t_dtype = vs.TEACHERS["qwen38"]
    pack_manifest = {
        "corpus_version": schema.CORPUS_VERSION,
        "vocab_size": vocab_size,
        "teacher_repo": t_repo,
        "teacher_revision": t_rev,
        "teacher_dtype": t_dtype,
        "tokenizer_fingerprint_sha256": tok_fp,
        "row_meta_sha256": file_digest(packed_dir / "row_meta.json"),
        "files": files_manifest,
        "public_binding": public_binding,
    }
    (packed_dir / "pack_manifest.json").write_text(json.dumps(pack_manifest, indent=2), encoding="utf-8")

    from quant.kl_eval.loaders.utq_adapter import UTQAdapter

    skel = er._build_empty_utq_skeleton(ckpt_dir, dtype=torch.bfloat16)
    with UTQAdapter(ckpt_dir) as ad:
        er._materialize_utq_adapter_into_skeleton(
            skel, ad, dtype=torch.bfloat16, device_map=None, default_device=torch.device("cpu")
        )
    skel.eval()
    lm_head_w = skel.lm_head.weight.detach().clone().to(dtype=torch.bfloat16)
    full_ids = np.concatenate(all_ids, axis=0)
    full_masks = np.concatenate(all_masks, axis=0)
    hidden_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(len(full_ids)):
            pos = np.flatnonzero(full_masks[i] > 0)
            inp = torch.as_tensor(full_ids[i], dtype=torch.long).unsqueeze(0)
            h = skel.model(input_ids=inp, use_cache=False).last_hidden_state[0]
            hidden_chunks.append(h[torch.as_tensor(pos, dtype=torch.long)].to(dtype=torch.bfloat16))
    t_hidden = torch.cat(hidden_chunks, dim=0).contiguous()

    tp.export_public_full_standard_teacher_pack(
        packed_dir=packed_dir,
        out_dir=pack_dir,
        teacher_repo=t_repo,
        teacher_revision=t_rev,
        teacher_dtype=t_dtype,
        teacher_full_standard_hidden=t_hidden,
        teacher_lm_head=lm_head_w,
    )

    utq_init_calls = 0
    orig_utq_init = UTQAdapter.__init__

    def _spy_utq_init(self, *args, **kwargs):
        nonlocal utq_init_calls
        utq_init_calls += 1
        return orig_utq_init(self, *args, **kwargs)

    monkeypatch.setattr(UTQAdapter, "__init__", _spy_utq_init)

    out_json = tmp_path / "utq_sub.json"
    rc = er.run_exact_full_standard_cli([
        "--suite", "full_standard",
        "--model", "qwen38",
        "--quant", "synthetic-org/TinyModel-UTQ-Test",
        "--format", "utq",
        "--local-path", str(ckpt_dir),
        "--commit-sha", "a" * 40,
        "--disk-size-gib", "12.5",
        "--teacher-pack", str(pack_dir),
        "--device", "cpu",
        "--hardware", "cpu-test",
        "--submitter", "@tester",
        "--out", str(out_json),
    ])
    assert rc == 0
    assert utq_init_calls == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["format"] == "utq"
    assert payload["runner"] == "quantmark_exact_utq_v1_1"
    assert payload["schema_version"] == er.SUBMISSION_SCHEMA_V1_1
    assert payload["effective_bpw"] is not None
    assert payload["macro_all_kl"] < 1e-6
    assert payload["top1_match_rate"] >= 0.99
    assert vs.validate_submission_dict(payload, where=str(out_json)) == []

    # Fail-closed pre-scoring validation: invalid footprint returns non-zero BEFORE scoring runs
    score_calls = 0
    orig_score = er.score_rows_exact_with_logit_fn

    def _spy_score(*args, **kwargs):
        nonlocal score_calls
        score_calls += 1
        return orig_score(*args, **kwargs)

    monkeypatch.setattr(er, "score_rows_exact_with_logit_fn", _spy_score)
    bad_json = tmp_path / "utq_bad.json"
    bad_rc = er.run_exact_full_standard_cli([
        "--suite", "full_standard",
        "--model", "qwen38",
        "--quant", "synthetic-org/TinyModel-UTQ-Test",
        "--format", "utq",
        "--local-path", str(ckpt_dir),
        "--commit-sha", "a" * 40,
        "--disk-size-gib", "12.5",
        "--gpu-vram-gib", "5.0",
        "--ram-offload-gib", "0.0",
        "--teacher-pack", str(pack_dir),
        "--device", "cpu",
        "--out", str(bad_json),
    ])
    assert bad_rc == 1
    assert score_calls == 0
    assert not bad_json.exists()
    monkeypatch.setattr(er, "score_rows_exact_with_logit_fn", orig_score)

    # Verify via `verify-fast --backend auto` (must auto-dispatch to UTQAdapter and pass strict hash)
    ver_json = tmp_path / "ver.json"
    v_rc = vf.main([
        str(out_json),
        "--teacher-pack", str(pack_dir),
        "--backend", "auto",
        "--local-path", str(ckpt_dir),
        "--device", "cpu",
        "--strict-logit-hash",
        "--seed", "42",
        "--out-verification", str(ver_json),
    ])
    assert v_rc == 0
    ver = json.loads(ver_json.read_text(encoding="utf-8"))
    assert ver["status"] == "verified"
    assert ver["sampled_public_rows"] == 6
    assert ver["exact_logit_hash_matches"] == 6
    assert ver["max_abs_row_kl_diff"] < 1e-7


def test_utq_exact_runner_fused_moe_auto_detection(tmp_path: Path) -> None:
    """Mixtral 3D fused-MoE skeleton auto-enables UTQAdapter(fuse_moe_experts=True) and matches bit-exact."""
    from safetensors.numpy import save_file as save_np
    from safetensors.torch import save_file as save_pt
    from transformers import AutoModelForCausalLM, MixtralConfig
    from quant.kl_eval.loaders.utq_adapter import UTQAdapter

    ckpt_dir = tmp_path / "utq_mixtral"
    ckpt_dir.mkdir()
    cfg = MixtralConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    cfg_dict = cfg.to_dict()
    cfg_dict["architectures"] = ["MixtralForCausalLM"]
    cfg_dict["quantization_config"] = {"quant_method": "utq", "version": "utq.v1"}
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    rng = np.random.default_rng(314)
    t_map: dict[str, np.ndarray] = {}
    orig_shapes: dict[str, list[int]] = {}
    attn_pfxs = (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
    )
    for pfx in attn_pfxs:
        t_map.update(_pack_utq_trellis_tensor(rng, pfx, 32, 32, bpw_x2=4))
        orig_shapes[pfx] = [32, 32]
    for pfx, r, c in (
        ("model.layers.0.mlp.experts.gate_proj", 64, 32),
        ("model.layers.0.mlp.experts.up_proj", 64, 32),
        ("model.layers.0.mlp.experts.down_proj", 32, 64),
    ):
        t_map.update(_pack_utq_ragged_moe_tensor(rng, pfx, 2, r, c, bpw_x2_list=[4, 8], cb_list=[0, 2]))
        orig_shapes[pfx] = [2, r, c]

    save_np(
        t_map,
        str(ckpt_dir / "model-00001-of-00002.safetensors"),
        metadata={
            "format": "utq.v1",
            "schema_version": "utq.v1",
            "min_reader_version": "1",
            "mul_const": "0x6B859E4D",
            "bit_order": "lsb_ring",
            "scale_factor": "128.0",
            "codebook_map_json": json.dumps({pfx: 0 for pfx in attn_pfxs}),
            "required_features_json": json.dumps(["per_expert_bpw"]),
            "orig_shapes_json": json.dumps(orig_shapes),
        },
    )
    gen = torch.Generator().manual_seed(7)
    save_pt(
        {
            "model.embed_tokens.weight": torch.randn((64, 32), generator=gen, dtype=torch.bfloat16) * 0.05,
            "model.layers.0.mlp.gate.weight": torch.randn((2, 32), generator=gen, dtype=torch.bfloat16) * 0.05,
            "model.layers.0.input_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
            "model.layers.0.post_attention_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
            "model.norm.weight": torch.ones((32,), dtype=torch.bfloat16),
            "lm_head.weight": torch.randn((64, 32), generator=gen, dtype=torch.bfloat16) * 0.05,
        },
        str(ckpt_dir / "model-00002-of-00002.safetensors"),
    )

    row_fn, close_fn = er.make_utq_row_logit_fn(ckpt_dir, device="cpu", dtype_str="bf16")
    try:
        seq = np.array([1, 5, 12, 3, 9, 2], dtype=np.int32)
        pos = np.array([1, 2, 4], dtype=np.int64)
        got = row_fn(seq, pos)
    finally:
        close_fn()

    ref = AutoModelForCausalLM.from_config(cfg).to(dtype=torch.bfloat16)
    with UTQAdapter(ckpt_dir, fuse_moe_experts=True) as ad:
        sd = {k: ad.load_tensor(k, device="cpu", dtype=torch.bfloat16) for k in ad.list_tensors()}
        fp = er._extract_utq_footprint(ad.autopsy())
    res = ref.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    assert fp["routed_bpw"] is not None and fp["routed_bpw"] > 0.0
    ref.eval()
    with torch.no_grad():
        exp = ref(input_ids=torch.as_tensor(seq, dtype=torch.long).unsqueeze(0), use_cache=False).logits[0][pos]
    assert torch.equal(got, exp)


def test_utq_exact_runner_fail_closed_and_auto_device_map(tmp_path: Path, monkeypatch) -> None:
    """Missing decoder weight and shape mismatch fail closed; device='auto' pins PLE/Engram to CPU."""
    d_miss = tmp_path / "missing_weight"
    _build_synthetic_utq_llama_ckpt(d_miss, drop_key="model.layers.0.self_attn.o_proj.weight")
    with pytest.raises(ValueError, match="missing .* required decoder weight"):
        er.make_utq_row_logit_fn(d_miss, device="cpu")

    d_shape = tmp_path / "bad_shape"
    _build_synthetic_utq_llama_ckpt(d_shape, bad_shape_key="model.layers.0.self_attn.o_proj.weight")
    with pytest.raises(ValueError, match="shape mismatch"):
        er.make_utq_row_logit_fn(d_shape, device="cpu")

    fp = er._extract_utq_footprint({
        "disk_bytes": int(round(29.17 * (1 << 30))),
        "gpu_vram_gib": 17.7779,
        "ram_offload_gib": 10.133,
        "offload_note": "PLE in System RAM",
        "visual_excluded_gib": 0.8318,
        "mtp_excluded_gib": 0.4256,
        "container_overhead_gib": 0.0017,
        "decoder_effective_bpw": 4.3581,
        "routed_bpw_payload": 4.0000,
    })
    assert fp["gpu_vram_gib"] == 17.7779
    assert fp["ram_offload_gib"] == 10.133
    assert fp["offload_note"] == "PLE in System RAM"
    assert fp["visual_excluded_gib"] == 0.8318
    assert fp["mtp_excluded_gib"] == 0.4256
    assert fp["effective_bpw"] == 4.3581
    assert fp["routed_bpw"] == 4.0
    assert abs(
        (fp["gpu_vram_gib"] + fp["ram_offload_gib"] + fp["visual_excluded_gib"] + fp["mtp_excluded_gib"] + fp["container_overhead_gib"])
        - fp["disk_size_gib"]
    ) < 1e-3

    class _FakePLEWrap(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("offsets", torch.zeros(4, dtype=torch.long), persistent=False)
            self.ngram_embedding = torch.nn.Embedding(4096, 64)

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(16, 16)
            self.model.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False)])
            self.model.ple = _FakePLEWrap()
            self.lm_head = torch.nn.Linear(16, 16, bias=False)

    with torch.device("meta"):
        fm = _FakeModel()

    # 1. Total fits GPU 0 -> no device_map, no CPU offload
    assert er._plan_utq_auto_device_map(fm, dtype=torch.bfloat16, free_vram_by_gpu={0: 10 << 20}) == (None, set())
    # 2. Decoder fits GPU 0, PLE offloaded directly to CPU (no accelerate hooks, even when parent owns buffers)
    dmap, cpu_leaves = er._plan_utq_auto_device_map(fm, dtype=torch.bfloat16, free_vram_by_gpu={0: 100 << 10})
    assert dmap is None
    assert cpu_leaves == {"model.ple.ngram_embedding"}
    # 3. Decoder alone exceeds single GPU VRAM -> fail closed with clear RuntimeError (never "1TiB" crash)
    with pytest.raises(RuntimeError, match="exceeds usable GPU VRAM"):
        er._plan_utq_auto_device_map(fm, dtype=torch.bfloat16, free_vram_by_gpu={0: 128})
    # 4. Multi-GPU split uses integer max_memory["cpu"] (never "1TiB") and swaps PLE out during planning
    import sys
    import types

    seen_mm: list[dict[Any, Any]] = []
    seen_ple_params: list[int] = []

    def _fake_infer(m, *, max_memory, no_split_module_classes, dtype):
        seen_mm.append(dict(max_memory))
        seen_ple_params.append(sum(p.numel() for p in m.model.ple.ngram_embedding.parameters()))
        return {"model.embed_tokens": 0, "model.layers": 0, "model.ple": 0, "lm_head": 1}

    monkeypatch.setitem(sys.modules, "accelerate", types.SimpleNamespace(infer_auto_device_map=_fake_infer))
    mg_dmap, mg_leaves = er._plan_utq_auto_device_map(
        fm, dtype=torch.bfloat16, free_vram_by_gpu={0: 1200, 1: 1200}
    )
    assert mg_dmap is not None
    assert mg_leaves == {"model.ple.ngram_embedding"}
    assert "model.ple.ngram_embedding" not in mg_dmap
    assert seen_mm and isinstance(seen_mm[0]["cpu"], int)
    assert seen_ple_params == [0]
    assert sum(p.numel() for p in fm.model.ple.ngram_embedding.parameters()) == 4096 * 64

    # Verify CPU offload hooks keep embedding on CPU cleanly
    fm_cpu = _FakeModel().to(dtype=torch.bfloat16)
    er._install_cpu_offload_hooks(fm_cpu, {"model.ple.ngram_embedding"})
    out_emb = fm_cpu.model.ple.ngram_embedding(torch.tensor([0, 1], dtype=torch.long))
    assert out_emb.shape == (2, 64) and out_emb.device.type == "cpu"

    # Footprint mismatch helper catches forged submission sizes against UTQ autopsy
    good_sub = {"disk_size_gib": 29.17, "gpu_vram_gib": 17.78, "ram_offload_gib": 10.13}
    assert er._check_utq_footprint_against_submission(good_sub, {
        "disk_bytes": int(round(29.17 * (1 << 30))), "gpu_vram_gib": 17.7779, "ram_offload_gib": 10.133,
    }) == []
    bad_fp_errs = er._check_utq_footprint_against_submission(
        {"disk_size_gib": 29.17, "gpu_vram_gib": 12.0, "ram_offload_gib": 10.13},
        {"disk_bytes": int(round(29.17 * (1 << 30))), "gpu_vram_gib": 17.7779, "ram_offload_gib": 10.133},
    )
    assert any("gpu_vram_gib" in e for e in bad_fp_errs)

    # Sharded PLE embedding reassembly (.shard_0.weight .. .shard_N-1.weight -> .weight)
    class _ShardedPLEModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.ngram_embedding = torch.nn.Embedding(6, 4)

    class _FakeShardedAdapter:
        def __init__(self, shards: dict[str, torch.Tensor]) -> None:
            self._s = shards
            self.load_calls: list[str] = []

        def list_tensors(self) -> list[str]:
            return sorted(self._s)

        def load_tensor(self, name: str, *, device: Any = "cpu", dtype: Any = torch.bfloat16) -> torch.Tensor:
            self.load_calls.append(name)
            return self._s[name].to(device=device, dtype=dtype)

    s0 = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    s1 = (torch.arange(12, dtype=torch.bfloat16) + 100).reshape(3, 4)
    with torch.device("meta"):
        spm = _ShardedPLEModel()
    er._materialize_utq_adapter_into_skeleton(
        spm,
        _FakeShardedAdapter({
            "model.language_model.ngram_embedding.shard_0.weight": s0,
            "model.language_model.ngram_embedding.shard_1.weight": s1,
        }),
        dtype=torch.bfloat16,
        device_map=None,
        default_device=torch.device("cpu"),
    )
    assert torch.equal(spm.model.ngram_embedding.weight.data, torch.cat([s0, s1], dim=0))

    # Non-contiguous shard indices must fail closed
    with torch.device("meta"):
        spm_bad = _ShardedPLEModel()
    with pytest.raises(ValueError, match="non-contiguous shard indices"):
        er._materialize_utq_adapter_into_skeleton(
            spm_bad,
            _FakeShardedAdapter({
                "model.language_model.ngram_embedding.shard_0.weight": s0,
                "model.language_model.ngram_embedding.shard_2.weight": s1,
            }),
            dtype=torch.bfloat16,
            device_map=None,
            default_device=torch.device("cpu"),
        )

    # Unmapped non-optional decoder tensor must fail closed (never silently ignored)
    with torch.device("meta"):
        spm_extra = _ShardedPLEModel()
    with pytest.raises(ValueError, match="unmapped decoder tensor"):
        er._materialize_utq_adapter_into_skeleton(
            spm_extra,
            _FakeShardedAdapter({
                "model.language_model.ngram_embedding.shard_0.weight": s0,
                "model.language_model.ngram_embedding.shard_1.weight": s1,
                "model.layers.99.stray.bias": torch.zeros(4, dtype=torch.bfloat16),
            }),
            dtype=torch.bfloat16,
            device_map=None,
            default_device=torch.device("cpu"),
        )

    # Per-expert split skeleton caches 3D expert tensors per layer (1 load per 3D tensor, not E)
    class _SplitExpertLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(4, 8, bias=False)
            self.up_proj = torch.nn.Linear(4, 8, bias=False)
            self.down_proj = torch.nn.Linear(8, 4, bias=False)

    class _SplitMoEModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.model.layers[0].mlp = torch.nn.Module()
            self.model.layers[0].mlp.experts = torch.nn.ModuleList([_SplitExpertLayer() for _ in range(3)])

    g3 = torch.randn((3, 8, 4), dtype=torch.bfloat16)
    u3 = torch.randn((3, 8, 4), dtype=torch.bfloat16)
    d3 = torch.randn((3, 4, 8), dtype=torch.bfloat16)
    ad_split = _FakeShardedAdapter({
        "model.layers.0.mlp.experts.gate_proj.weight": g3,
        "model.layers.0.mlp.experts.up_proj.weight": u3,
        "model.layers.0.mlp.experts.down_proj.weight": d3,
    })
    with torch.device("meta"):
        smm = _SplitMoEModel()
    er._materialize_utq_adapter_into_skeleton(
        smm, ad_split, dtype=torch.bfloat16, device_map=None, default_device=torch.device("cpu")
    )
    assert len(ad_split.load_calls) == 3
    for ei in range(3):
        assert torch.equal(smm.model.layers[0].mlp.experts[ei].gate_proj.weight.data, g3[ei])
        assert torch.equal(smm.model.layers[0].mlp.experts[ei].up_proj.weight.data, u3[ei])
        assert torch.equal(smm.model.layers[0].mlp.experts[ei].down_proj.weight.data, d3[ei])


def test_utq_exact_runner_tied_weights_explicit_vs_shared(tmp_path: Path) -> None:
    """On tie_word_embeddings=True skeletons, explicit lm_head.weight is preserved; absent lm_head ties to embed."""
    from safetensors.torch import save_file as save_pt
    from transformers import LlamaConfig

    for explicit_head in (True, False):
        d = tmp_path / ("tied_explicit" if explicit_head else "tied_shared")
        _build_synthetic_utq_llama_ckpt(d)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        cfg["tie_word_embeddings"] = True
        (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        from safetensors.torch import load_file

        aux = load_file(str(d / "model-00002-of-00002.safetensors"))
        emb_w = aux["model.embed_tokens.weight"].clone()
        head_w = (emb_w * -2.0 + 0.125).to(dtype=torch.bfloat16)
        if explicit_head:
            aux["lm_head.weight"] = head_w
        else:
            aux.pop("lm_head.weight", None)
        save_pt(aux, str(d / "model-00002-of-00002.safetensors"))

        from quant.kl_eval.loaders.utq_adapter import UTQAdapter

        skel = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
        with UTQAdapter(d) as ad:
            er._materialize_utq_adapter_into_skeleton(
                skel, ad, dtype=torch.bfloat16, device_map=None, default_device=torch.device("cpu")
            )
        if explicit_head:
            assert torch.equal(skel.lm_head.weight.data, head_w)
            assert not torch.equal(skel.lm_head.weight.data, emb_w)
            assert skel.lm_head.weight is not skel.model.embed_tokens.weight
        else:
            assert torch.equal(skel.lm_head.weight.data, emb_w)
            assert skel.lm_head.weight is skel.model.embed_tokens.weight


def test_utq_reinit_non_persistent_buffers_fails_closed() -> None:
    """Remaining NaN sentinel in a non-persistent meta buffer raises ValueError instead of leaking NaNs."""
    class _NoConfigBuf(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("inv_freq", torch.ones(4, dtype=torch.float32), persistent=False)

    class _ParamAndConfigBuf(torch.nn.Module):
        def __init__(self, cfg: object) -> None:
            super().__init__()
            self.config = cfg
            self.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
            self.register_buffer("inv_freq", torch.ones(4, dtype=torch.float32), persistent=False)

    class _RotaryFallbackBuf(torch.nn.Module):
        def __init__(self, cfg: object) -> None:
            super().__init__()
            self.config = cfg
            self.register_buffer("inv_freq", torch.arange(4, dtype=torch.float32) + 1.0, persistent=False)

    class _ComplexNoConfigBuf(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("freqs_cis", torch.ones(4, dtype=torch.complex64), persistent=False)

    class _BadCtorConfigBuf(torch.nn.Module):
        def __init__(self, cfg: object, required_extra: int) -> None:
            super().__init__()
            self.config = cfg
            self.register_buffer("inv_freq", torch.ones(4, dtype=torch.float32), persistent=False)

    class _IntFallbackBuf(torch.nn.Module):
        def __init__(self, cfg: object) -> None:
            super().__init__()
            self.config = cfg
            self.register_buffer("position_ids", torch.arange(4, dtype=torch.long), persistent=False)

    with torch.device("meta"):
        m1 = _NoConfigBuf()
    with pytest.raises(ValueError, match="uninitialized non-persistent buffer"):
        er._reinit_meta_non_persistent_buffers(m1, device_map=None, default_device=torch.device("cpu"))

    with torch.device("meta"):
        m2 = _ParamAndConfigBuf(object())
    with pytest.raises(ValueError, match="uninitialized non-persistent buffer"):
        er._reinit_meta_non_persistent_buffers(m2, device_map=None, default_device=torch.device("cpu"))

    with torch.device("meta"):
        m_cplx = _ComplexNoConfigBuf()
    with pytest.raises(ValueError, match="uninitialized non-persistent buffer"):
        er._reinit_meta_non_persistent_buffers(m_cplx, device_map=None, default_device=torch.device("cpu"))

    with torch.device("meta"):
        m_ctor = _BadCtorConfigBuf(object(), 1)
    with pytest.raises(ValueError, match="uninitialized non-persistent buffer"):
        er._reinit_meta_non_persistent_buffers(m_ctor, device_map=None, default_device=torch.device("cpu"))

    with torch.device("meta"):
        m3 = _RotaryFallbackBuf(object())
    er._reinit_meta_non_persistent_buffers(m3, device_map=None, default_device=torch.device("cpu"))
    assert torch.equal(m3.inv_freq, torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32))

    with torch.device("meta"):
        m4 = _IntFallbackBuf(object())
    er._reinit_meta_non_persistent_buffers(m4, device_map=None, default_device=torch.device("cpu"))
    assert torch.equal(m4.position_ids, torch.tensor([0, 1, 2, 3], dtype=torch.long))


def test_utq_footprint_check_bpw_and_required_offload_split() -> None:
    """Footprint verification enforces effective_bpw/routed_bpw and forbids omitting offload split."""
    autopsy = {
        "disk_bytes": int(round(29.17 * (1 << 30))),
        "gpu_vram_gib": 17.7779,
        "ram_offload_gib": 10.133,
        "decoder_effective_bpw": 4.3581,
        "routed_bpw_payload": 4.0,
    }
    good = {
        "disk_size_gib": 29.17,
        "gpu_vram_gib": 17.78,
        "ram_offload_gib": 10.13,
        "effective_bpw": 4.36,
        "routed_bpw": 4.0,
    }
    assert er._check_utq_footprint_against_submission(good, autopsy) == []

    # Forged effective_bpw and routed_bpw must fail
    bad_eff = er._check_utq_footprint_against_submission({**good, "effective_bpw": 3.5}, autopsy)
    assert any("effective_bpw" in e for e in bad_eff)
    bad_rb = er._check_utq_footprint_against_submission({**good, "routed_bpw": 2.0}, autopsy)
    assert any("routed_bpw" in e for e in bad_rb)
    bad_nan = er._check_utq_footprint_against_submission({**good, "effective_bpw": float("nan")}, autopsy)
    assert any("effective_bpw" in e for e in bad_nan)

    # Omitting gpu_vram_gib or ram_offload_gib when autopsy reports ram_offload_gib > 0 must fail
    no_split = {"disk_size_gib": 29.17, "effective_bpw": 4.36, "routed_bpw": 4.0}
    miss_errs = er._check_utq_footprint_against_submission(no_split, autopsy)
    assert any("gpu_vram_gib" in e for e in miss_errs)
    assert any("ram_offload_gib" in e for e in miss_errs)

    miss_ram_only = {"disk_size_gib": 29.17, "gpu_vram_gib": 17.78}
    assert any("ram_offload_gib" in e for e in er._check_utq_footprint_against_submission(miss_ram_only, autopsy))

    # Non-offloaded checkpoint (ram_offload_gib == 0) still allows omitting gpu_vram_gib / ram_offload_gib
    dense_autopsy = {
        "disk_bytes": int(round(12.5 * (1 << 30))),
        "gpu_vram_gib": 12.5,
        "ram_offload_gib": 0.0,
        "decoder_effective_bpw": 4.1,
    }
    assert er._check_utq_footprint_against_submission({"disk_size_gib": 12.5, "effective_bpw": 4.1}, dense_autopsy) == []
    # Submitting routed_bpw when checkpoint autopsy has no routed experts must fail
    unsub_rb = er._check_utq_footprint_against_submission(
        {"disk_size_gib": 12.5, "effective_bpw": 4.1, "routed_bpw": 2.0}, dense_autopsy
    )
    assert any("unsubstantiated routed_bpw" in e for e in unsub_rb)
    # Even when disk_size_gib < min_disk_gib, ram_offload_gib > 0 must not skip offload split checks
    small_offload_autopsy = {
        "disk_bytes": int(round(0.05 * (1 << 30))),
        "gpu_vram_gib": 0.03,
        "ram_offload_gib": 0.02,
    }
    small_miss = er._check_utq_footprint_against_submission({"disk_size_gib": 0.05}, small_offload_autopsy)
    assert any("gpu_vram_gib" in e for e in small_miss) and any("ram_offload_gib" in e for e in small_miss)


def test_utq_subfolder_variant_config_and_vlm_key_edge_cases(tmp_path: Path) -> None:
    """Subfolder variant config.json, leading language_model. stripping, and *.lm_head.weight tying."""
    # 1. Subfolder variant config.json overrides root config.json
    repo_dir = tmp_path / "multi_variant_repo"
    repo_dir.mkdir()
    # Root config has incompatible hidden_size=16; subfolder variant has real hidden_size=32
    root_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
    }
    (repo_dir / "config.json").write_text(json.dumps(root_cfg), encoding="utf-8")
    _build_synthetic_utq_llama_ckpt(repo_dir / "utq_sub")

    row_fn, close_fn = er.make_utq_row_logit_fn(repo_dir, variant="utq_sub", device="cpu", dtype_str="bf16")
    try:
        logits = row_fn(np.array([1, 2, 3, 4], dtype=np.int32), np.array([1, 2], dtype=np.int64))
        assert tuple(logits.shape) == (2, 64)
    finally:
        close_fn()

    with pytest.raises(ValueError, match="Unsafe UTQ variant path"):
        er._build_empty_utq_skeleton(repo_dir, variant="../escape", dtype=torch.bfloat16)

    # variant="." / "./" / whitespace must not fail; unrelated subdir matching shard prefix must not hijack root config
    root_only = tmp_path / "root_with_decoy_subdir"
    _build_synthetic_utq_llama_ckpt(root_only)
    (root_only / "model").mkdir()
    (root_only / "model" / "config.json").write_text(json.dumps(root_cfg), encoding="utf-8")
    for v_dot in (".", "./", "   "):
        assert er._resolve_utq_config_dir(root_only, variant=v_dot) == root_only
    assert er._resolve_utq_config_dir(root_only, variant="model") == root_only

    # Symlinked variant directory escape and symlinked config.json escape must raise
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    (outside_dir / "config.json").write_text(json.dumps(root_cfg), encoding="utf-8")
    (repo_dir / "escape_dir").symlink_to(outside_dir)
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        er._resolve_utq_config_dir(repo_dir, variant="escape_dir")
    esc_cfg_sub = repo_dir / "escape_cfg_sub"
    esc_cfg_sub.mkdir()
    (esc_cfg_sub / "config.json").symlink_to(outside_dir / "config.json")
    with pytest.raises(ValueError, match="escapes|symlink"):
        er._resolve_utq_config_dir(repo_dir, variant="escape_cfg_sub")

    # HF shared-blob double symlink for subfolder config.json must be accepted
    hub = tmp_path / "hf_hub"
    shared_blob = hub / "blobs" / "aa" / ("a" * 64)
    shared_blob.parent.mkdir(parents=True)
    shared_blob.write_text((repo_dir / "utq_sub" / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    repo_blob = hub / "models--org--m" / "blobs" / ("b" * 40)
    repo_blob.parent.mkdir(parents=True)
    repo_blob.symlink_to(shared_blob)
    snap = hub / "models--org--m" / "snapshots" / ("c" * 40)
    (snap / "sub_hf").mkdir(parents=True)
    (snap / "sub_hf" / "config.json").symlink_to(Path("../../../blobs") / ("b" * 40))
    assert er._resolve_utq_config_dir(snap, variant="sub_hf") == snap / "sub_hf"

    # 2. _utq_key_candidates strips leading language_model. and handles model.language_model.
    lm_head_cands = er._utq_key_candidates("language_model.lm_head.weight")
    assert "lm_head.weight" in lm_head_cands
    assert "model.lm_head.weight" in lm_head_cands
    lm_layer_cands = er._utq_key_candidates("language_model.model.layers.0.self_attn.q_proj.weight")
    assert "model.layers.0.self_attn.q_proj.weight" in lm_layer_cands
    assert "model.language_model.layers.0.self_attn.q_proj.weight" in lm_layer_cands
    assert "layers.0.self_attn.q_proj.weight" in lm_layer_cands
    mlm_cands = er._utq_key_candidates("model.language_model.layers.0.self_attn.q_proj.weight")
    assert "model.layers.0.self_attn.q_proj.weight" in mlm_cands

    # 3. VLM skeleton with language_model.lm_head.weight preserves explicit lm_head and clears tie flag
    import types

    class _FakeVLMSkel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(
                tie_word_embeddings=True,
                text_config=types.SimpleNamespace(tie_word_embeddings=True),
            )
            self.language_model = torch.nn.Module()
            self.language_model.config = types.SimpleNamespace(tie_word_embeddings=True)
            self.language_model.model = torch.nn.Module()
            self.language_model.model.embed_tokens = torch.nn.Embedding(16, 8)
            self.language_model.lm_head = torch.nn.Linear(8, 16, bias=False)
            self.language_model.lm_head.weight = self.language_model.model.embed_tokens.weight

        def tie_weights(self) -> None:
            if self.language_model.config.tie_word_embeddings:
                self.language_model.lm_head.weight = self.language_model.model.embed_tokens.weight

    class _FakeInnerVLMSkel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(tie_word_embeddings=True)
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.config = types.SimpleNamespace(tie_word_embeddings=True)
            self.model.language_model.embed_tokens = torch.nn.Embedding(16, 8)
            self.model.language_model.lm_head = torch.nn.Linear(8, 16, bias=False)
            self.model.language_model.lm_head.weight = self.model.language_model.embed_tokens.weight

        def tie_weights(self) -> None:
            if self.model.language_model.config.tie_word_embeddings:
                self.model.language_model.lm_head.weight = self.model.language_model.embed_tokens.weight

    class _FakeTiedWithMTP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(tie_word_embeddings=True)
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(16, 8)
            self.lm_head = torch.nn.Linear(8, 16, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight
            self.mtp = torch.nn.Module()
            self.mtp.lm_head = torch.nn.Linear(8, 16, bias=False)

        def tie_weights(self) -> None:
            if self.config.tie_word_embeddings:
                self.lm_head.weight = self.model.embed_tokens.weight

    class _MapAdapter:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self._t = tensors

        def list_tensors(self) -> list[str]:
            return sorted(self._t)

        def load_tensor(self, name: str, *, device: Any = "cpu", dtype: Any = torch.bfloat16) -> torch.Tensor:
            return self._t[name].to(device=device, dtype=dtype)

    emb_w = torch.randn((16, 8), dtype=torch.bfloat16)
    head_w = (emb_w * -1.5 + 0.25).to(dtype=torch.bfloat16)
    with torch.device("meta"):
        vlm = _FakeVLMSkel()
    er._materialize_utq_adapter_into_skeleton(
        vlm,
        _MapAdapter({"model.embed_tokens.weight": emb_w, "lm_head.weight": head_w}),
        dtype=torch.bfloat16,
        device_map=None,
        default_device=torch.device("cpu"),
    )
    assert vlm.config.tie_word_embeddings is False
    assert vlm.config.text_config.tie_word_embeddings is False
    assert vlm.language_model.config.tie_word_embeddings is False
    assert torch.equal(vlm.language_model.lm_head.weight.data, head_w)
    assert not torch.equal(vlm.language_model.lm_head.weight.data, emb_w)
    assert vlm.language_model.lm_head.weight is not vlm.language_model.model.embed_tokens.weight

    # model.language_model layout exercises inner_lm_mod
    with torch.device("meta"):
        ivlm = _FakeInnerVLMSkel()
    er._materialize_utq_adapter_into_skeleton(
        ivlm,
        _MapAdapter({"model.embed_tokens.weight": emb_w, "lm_head.weight": head_w}),
        dtype=torch.bfloat16,
        device_map=None,
        default_device=torch.device("cpu"),
    )
    assert ivlm.config.tie_word_embeddings is False
    assert ivlm.model.language_model.config.tie_word_embeddings is False
    assert torch.equal(ivlm.model.language_model.lm_head.weight.data, head_w)

    # Optional mtp.lm_head.weight must NOT disable decoder weight tying
    mtp_w = torch.randn((16, 8), dtype=torch.bfloat16)
    with torch.device("meta"):
        tm = _FakeTiedWithMTP()
    er._materialize_utq_adapter_into_skeleton(
        tm,
        _MapAdapter({"model.embed_tokens.weight": emb_w, "mtp.lm_head.weight": mtp_w}),
        dtype=torch.bfloat16,
        device_map=None,
        default_device=torch.device("cpu"),
    )
    assert tm.config.tie_word_embeddings is True
    assert tm.lm_head.weight is tm.model.embed_tokens.weight
    assert torch.equal(tm.lm_head.weight.data, emb_w)

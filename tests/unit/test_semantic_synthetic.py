"""Tests for Commit 10 Hardening: 5-way splits, measured WER, PII parity, conformal & timeout."""

from __future__ import annotations

import random
import time
from pathlib import Path

import pytest
from src.adapters.outbound.semantic_scorer import (
    ModelIntegrityError,
    OfflineSemanticScorer,
    verify_bundled_model_manifest,
)
from src.adapters.outbound.synthetic_generator import (
    CANONICAL_SPLITS,
    DEFAULT_SEED,
    SyntheticSample,
    _make_verhoeff_12,
    check_split_leakage,
    compute_corpus_digest,
    compute_wer,
    generate_synthetic_split,
)
from src.domain.entities import SemanticScoreRequest
from src.domain.enums import DomainVertical, Speaker
from src.domain.ports import SemanticScorer

_TEST_TENANT_ID = "ten_01J00000000000000000000001"


def test_synthetic_generator_determinism_and_seed_sensitivity() -> None:
    split_a = generate_synthetic_split(split="train", count_per_scenario=3, seed=DEFAULT_SEED)
    split_b = generate_synthetic_split(split="train", count_per_scenario=3, seed=DEFAULT_SEED)
    split_c = generate_synthetic_split(split="train", count_per_scenario=3, seed=DEFAULT_SEED + 1)

    assert len(split_a) > 0
    assert compute_corpus_digest(split_a) == compute_corpus_digest(split_b)
    assert compute_corpus_digest(split_a) != compute_corpus_digest(split_c)
    assert split_a[0].call_session.call_id == split_b[0].call_session.call_id
    assert split_a[0].call_session.call_id != split_c[0].call_session.call_id


def test_five_way_splits_and_leakage_gate() -> None:
    splits = {
        split_name: generate_synthetic_split(
            split=split_name,
            count_per_scenario=4,
            seed=DEFAULT_SEED,
        )
        for split_name in CANONICAL_SPLITS
    }
    report = check_split_leakage(splits)
    assert report.exact_utterance_overlap == 0.0
    assert report.shared_entity_ids == 0
    assert report.shared_template_family_ids == 0
    assert report.max_word_5gram_jaccard < 0.05
    assert report.max_char_5gram_jaccard < 0.05
    assert report.passed is True

    for split_samples in splits.values():
        verticals = {s.call_session.vertical for s in split_samples}
        assert verticals == {
            DomainVertical.COLLECTIONS,
            DomainVertical.YUBI_WEALTH,
            DomainVertical.KYC_SERVICING,
        }


def test_measured_wer_corruption_matches_tiers() -> None:
    test_samples = generate_synthetic_split(split="test", count_per_scenario=4, seed=DEFAULT_SEED)
    by_tier: dict[int, list[SyntheticSample]] = {0: [], 5: [], 15: [], 25: []}
    for sample in test_samples:
        by_tier[sample.target_wer].append(sample)

    assert all(len(items) > 0 for items in by_tier.values())
    for tier in (5, 15, 25):
        for sample in by_tier[tier]:
            agent_turn = [t for t in sample.call_session.turns if t.speaker == Speaker.AGENT][-1]
            observed = agent_turn.text or ""
            assert observed != sample.reference_text
            assert sample.measured_wer > 0.0
            assert pytest.approx(sample.measured_wer, abs=1e-9) == compute_wer(
                sample.reference_text, observed
            )


@pytest.mark.asyncio
async def test_train_save_verify_reload_and_score_test_split(tmp_path: Path) -> None:
    train = generate_synthetic_split(split="train", count_per_scenario=6, seed=DEFAULT_SEED)
    cal = generate_synthetic_split(split="calibration", count_per_scenario=6, seed=DEFAULT_SEED)
    val = generate_synthetic_split(split="validation", count_per_scenario=4, seed=DEFAULT_SEED)
    test = generate_synthetic_split(split="test", count_per_scenario=4, seed=DEFAULT_SEED)
    golden = generate_synthetic_split(split="golden", count_per_scenario=2, seed=DEFAULT_SEED)

    scorer = OfflineSemanticScorer.train_and_calibrate(
        train,
        cal,
        model_version="yvap-semantic-test-v2",
        seed=DEFAULT_SEED,
        conformal_alpha=0.10,
        split_sha256s={
            "train": compute_corpus_digest(train),
            "calibration": compute_corpus_digest(cal),
            "validation": compute_corpus_digest(val),
            "test": compute_corpus_digest(test),
            "golden": compute_corpus_digest(golden),
        },
        slice_metrics={"en": {"macro_f1": 0.85}, "hinglish": {"macro_f1": 0.80}},
        validation_psi_baseline={"max_prob": [0.1, 0.2, 0.3, 0.4]},
    )
    manifest_path = scorer.save(tmp_path / "model")
    verified = verify_bundled_model_manifest(manifest_path)

    assert verified.temperature > 0.0
    assert set(verified.split_sha256s.keys()) == set(CANONICAL_SPLITS)
    assert verified.slice_metrics["en"]["macro_f1"] == 0.85
    assert verified.validation_psi_baseline["max_prob"] == [0.1, 0.2, 0.3, 0.4]
    assert 0.0 <= verified.ece <= 0.35
    assert verified.brier_score >= 0.0
    assert 0.0 <= verified.conformal_q_hat <= 1.0

    reloaded = OfflineSemanticScorer.load_from_manifest(manifest_path)
    proto: SemanticScorer = reloaded
    version, sha = await proto.get_model_version()
    assert version == "yvap-semantic-test-v2"
    assert sha == verified.artifact_sha256

    label_to_idx = {lbl: idx for idx, lbl in enumerate(reloaded.manifest.labels)}
    covered = 0
    for sample in test:
        turn = [t for t in sample.call_session.turns if t.speaker == Speaker.AGENT][-1]
        req = SemanticScoreRequest(
            tenant_id=_TEST_TENANT_ID,
            call_id=sample.call_session.call_id,
            workflow_id=sample.call_session.workflow_id,
            vertical=sample.call_session.vertical,
            text=turn.text or "",
            speaker=turn.speaker,
            language=turn.language,
            asr_confidence=turn.asr_confidence,
            diarization_confidence=turn.diarization_confidence,
        )
        res = await reloaded.score(req, timeout_ms=500)
        assert res.out_of_distribution is False
        assert (
            pytest.approx(sum(float(v) for v in res.label_probabilities.values()), abs=1e-4) == 1.0
        )
        if label_to_idx[sample.expected_semantic_category] in res.conformal_set:
            covered += 1

    assert (covered / len(test)) >= 0.70


def test_conformal_small_n_returns_one_and_pii_never_enters_vocab() -> None:
    rng = random.Random(DEFAULT_SEED)  # noqa: S311
    synth_nid = _make_verhoeff_12(rng)
    train = list(generate_synthetic_split(split="train", count_per_scenario=3, seed=DEFAULT_SEED))
    cal = list(
        generate_synthetic_split(split="calibration", count_per_scenario=2, seed=DEFAULT_SEED)
    )

    # Inject synthetic PAN, OTP, and Verhoeff 12-digit ID into a training turn
    pii_sample = train[0].model_copy(
        update={
            "call_session": train[0].call_session.model_copy(
                update={
                    "turns": [
                        train[0].call_session.turns[-1].model_copy(
                            update={
                                "text": (
                                    f"My PAN ABCDE1234F OTP 482910 Aadhaar {synth_nid}."
                                )
                            }
                        )
                    ]
                }
            )
        }
    )
    train[0] = pii_sample

    # 10 calibration samples -> 5 conformal samples; ceil((5+1)*0.90) = 6 > 5 -> q_hat == 1.0
    small_cal = cal[:10]
    scorer = OfflineSemanticScorer.train_and_calibrate(
        train,
        small_cal,
        seed=DEFAULT_SEED,
        conformal_alpha=0.10,
    )
    assert scorer.manifest.conformal_q_hat == 1.0

    vocab_joined = " ".join(str(f) for f in scorer._feature_names)
    assert "abcde1234f" not in vocab_joined
    assert "482910" not in vocab_joined
    assert synth_nid not in vocab_joined


@pytest.mark.asyncio
async def test_ood_low_asr_and_preemptive_async_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = generate_synthetic_split(split="train", count_per_scenario=4, seed=DEFAULT_SEED)
    cal = generate_synthetic_split(split="calibration", count_per_scenario=3, seed=DEFAULT_SEED)
    scorer = OfflineSemanticScorer.train_and_calibrate(train, cal, seed=DEFAULT_SEED)
    sample = train[0]

    ood_req = SemanticScoreRequest(
        tenant_id=_TEST_TENANT_ID,
        call_id=sample.call_session.call_id,
        workflow_id=sample.call_session.workflow_id,
        vertical=DomainVertical.COLLECTIONS,
        text="zxqvbnm plokijuhy qwertyuiop",
        speaker=Speaker.AGENT,
    )
    ood_res = await scorer.score(ood_req, timeout_ms=500)
    assert ood_res.out_of_distribution is True
    assert ood_res.abstained is True
    assert ood_res.conformal_set == ()

    sample_turn = sample.call_session.turns[-1]
    low_asr_req = SemanticScoreRequest(
        tenant_id=_TEST_TENANT_ID,
        call_id=sample.call_session.call_id,
        workflow_id=sample.call_session.workflow_id,
        vertical=sample.call_session.vertical,
        text=sample_turn.text or "",
        speaker=sample_turn.speaker,
        asr_confidence=0.20,
    )
    low_asr_res = await scorer.score(low_asr_req, timeout_ms=500)
    assert low_asr_res.abstained is True

    def _slow_score(_req: SemanticScoreRequest) -> object:
        time.sleep(0.25)
        raise AssertionError("Should have timed out before completing")

    monkeypatch.setattr(scorer, "_score_sync", _slow_score)
    started = time.perf_counter()
    timeout_res = await scorer.score(low_asr_req, timeout_ms=20)
    elapsed = time.perf_counter() - started
    assert timeout_res.abstained is True
    assert timeout_res.conformal_set == ()
    assert elapsed < 0.18


def test_tampered_or_missing_model_artifact_raises_integrity_error(tmp_path: Path) -> None:
    train = generate_synthetic_split(split="train", count_per_scenario=4, seed=DEFAULT_SEED)
    cal = generate_synthetic_split(split="calibration", count_per_scenario=3, seed=DEFAULT_SEED)
    scorer = OfflineSemanticScorer.train_and_calibrate(train, cal, seed=DEFAULT_SEED)
    manifest_path = scorer.save(tmp_path / "model")

    artifact_path = tmp_path / "model" / "model.pkl"
    raw = bytearray(artifact_path.read_bytes())
    raw[0] ^= 0xFF
    artifact_path.write_bytes(bytes(raw))

    with pytest.raises(ModelIntegrityError):
        verify_bundled_model_manifest(manifest_path)

    with pytest.raises(ModelIntegrityError):
        OfflineSemanticScorer.load_from_manifest(manifest_path)

    artifact_path.unlink()
    with pytest.raises(ModelIntegrityError):
        verify_bundled_model_manifest(manifest_path)

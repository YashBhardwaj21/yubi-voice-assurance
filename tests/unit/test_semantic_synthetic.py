"""Tests for Commit 10: seeded synthetic corpus generator and calibrated conformal scorer."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.adapters.outbound.semantic_scorer import (
    ModelIntegrityError,
    OfflineSemanticScorer,
    verify_bundled_model_manifest,
)
from src.adapters.outbound.synthetic_generator import (
    DEFAULT_SEED,
    compute_corpus_digest,
    generate_synthetic_split,
)
from src.domain.entities import SemanticScoreRequest
from src.domain.enums import DomainVertical, Speaker
from src.domain.normalizer import normalize_text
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


def test_synthetic_splits_are_disjoint_and_cover_all_verticals() -> None:
    train = generate_synthetic_split(split="train", count_per_scenario=4, seed=DEFAULT_SEED)
    cal = generate_synthetic_split(split="calibration", count_per_scenario=3, seed=DEFAULT_SEED)
    ev = generate_synthetic_split(split="eval", count_per_scenario=3, seed=DEFAULT_SEED)

    train_ids = {s.call_session.call_id for s in train}
    cal_ids = {s.call_session.call_id for s in cal}
    ev_ids = {s.call_session.call_id for s in ev}
    assert train_ids.isdisjoint(cal_ids)
    assert train_ids.isdisjoint(ev_ids)
    assert cal_ids.isdisjoint(ev_ids)

    train_texts = {
        normalize_text(" ".join(t.text or "" for t in s.call_session.turns)).normalized.lower()
        for s in train
    }
    cal_texts = {
        normalize_text(" ".join(t.text or "" for t in s.call_session.turns)).normalized.lower()
        for s in cal
    }
    ev_texts = {
        normalize_text(" ".join(t.text or "" for t in s.call_session.turns)).normalized.lower()
        for s in ev
    }
    assert train_texts.isdisjoint(cal_texts)
    assert train_texts.isdisjoint(ev_texts)
    assert cal_texts.isdisjoint(ev_texts)

    for split_samples in (train, cal, ev):
        verticals = {s.call_session.vertical for s in split_samples}
        assert verticals == {
            DomainVertical.COLLECTIONS,
            DomainVertical.YUBI_WEALTH,
            DomainVertical.KYC_SERVICING,
        }


@pytest.mark.asyncio
async def test_train_save_verify_reload_and_score_eval_split(tmp_path: Path) -> None:
    train = generate_synthetic_split(split="train", count_per_scenario=6, seed=DEFAULT_SEED)
    cal = generate_synthetic_split(split="calibration", count_per_scenario=4, seed=DEFAULT_SEED)
    ev = generate_synthetic_split(split="eval", count_per_scenario=3, seed=DEFAULT_SEED)

    scorer = OfflineSemanticScorer.train_and_calibrate(
        train,
        cal,
        model_version="yvap-semantic-test-v1",
        seed=DEFAULT_SEED,
        conformal_alpha=0.10,
    )
    manifest_path = scorer.save(tmp_path / "model")
    verified_manifest = verify_bundled_model_manifest(manifest_path)

    assert 0.0 <= verified_manifest.ece <= 0.35
    assert verified_manifest.brier_score >= 0.0
    assert 0.0 <= verified_manifest.conformal_q_hat <= 1.0

    reloaded = OfflineSemanticScorer.load_from_manifest(manifest_path)
    proto: SemanticScorer = reloaded
    version, sha = await proto.get_model_version()
    assert version == "yvap-semantic-test-v1"
    assert sha == verified_manifest.artifact_sha256

    correct = 0
    for sample in ev:
        agent_turns = [t for t in sample.call_session.turns if t.speaker == Speaker.AGENT]
        turn = agent_turns[-1]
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
        top_label = max(res.label_probabilities, key=lambda k: float(res.label_probabilities[k]))
        if top_label == sample.expected_semantic_category:
            correct += 1

    accuracy = correct / len(ev)
    assert accuracy >= 0.75


@pytest.mark.asyncio
async def test_ood_low_asr_and_timeout_fail_closed(tmp_path: Path) -> None:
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

    sample_turn = sample.call_session.turns[0]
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

    timeout_req = SemanticScoreRequest(
        tenant_id=_TEST_TENANT_ID,
        call_id=sample.call_session.call_id,
        workflow_id=sample.call_session.workflow_id,
        vertical=sample.call_session.vertical,
        text=sample_turn.text or "",
        speaker=sample_turn.speaker,
    )
    timeout_res = await scorer.score(timeout_req, timeout_ms=0)
    assert timeout_res.abstained is True
    assert timeout_res.conformal_set == ()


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

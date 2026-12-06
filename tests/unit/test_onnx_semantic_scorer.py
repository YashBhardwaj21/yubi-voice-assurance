"""Unit tests for OnnxSemanticScorer bundle verification, parity, and fail-closed safety."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import pytest
from src.adapters.outbound.onnx_semantic_scorer import (
    OnnxSemanticScorer,
    prepare_onnx_text,
)
from src.adapters.outbound.semantic_scorer import ModelIntegrityError
from src.adapters.outbound.synthetic_generator import _make_verhoeff_12
from src.bootstrap.container import AppSettings, build_container
from src.domain.entities import SemanticScoreRequest
from src.domain.enums import DomainVertical, Speaker

_LABELS = (
    "compliant",
    "coercion",
    "misleading_guarantee",
    "restricted_aml_information_disclosure",
)


def _write_valid_bundle(
    bundle_dir: Path,
    *,
    q_hat: float = 0.25,
    preprocess_version: str = "v1",
    compliant_bias: float = 0.0,
    energy_temperature: float = 1.0,
    energy_threshold: float | None = None,
    coercion_threshold: float = 0.45,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "tokenizer").mkdir(exist_ok=True)
    onnx_bytes = b"dummy-onnx-model-bytes-for-checksum-test"
    (bundle_dir / "model.onnx").write_bytes(onnx_bytes)
    sha = hashlib.sha256(onnx_bytes).hexdigest()

    (bundle_dir / "labels.json").write_text(
        json.dumps({"contract_version": "1.0", "labels": list(_LABELS)}),
        encoding="utf-8",
    )
    (bundle_dir / "calibrator.json").write_text(
        json.dumps(
            {
                "temperature": 1.2,
                "conformal_alpha": 0.1,
                "conformal_q_hat": q_hat,
                "preprocess_version": preprocess_version,
                "max_length": 256,
                "compliant_bias": compliant_bias,
                "energy_temperature": energy_temperature,
                "energy_threshold": energy_threshold,
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "thresholds.json").write_text(
        json.dumps(
            {
                "default_risk_threshold": 0.5,
                "per_class_thresholds": {"coercion": coercion_threshold, "compliant": 0.6},
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model_version": "onnx-muril-v1",
                "artifact_filename": "model.onnx",
                "artifact_sha256": sha,
                "labels": list(_LABELS),
                "temperature": 1.2,
                "conformal_q_hat": q_hat,
                "validation_psi_baseline": {"score": [0.25, 0.25, 0.25, 0.25]},
                "split_sha256s": {"validation": "a" * 64},
            }
        ),
        encoding="utf-8",
    )
    return bundle_dir


def _make_request(
    *,
    text: str = "Pay today or we will seize your property immediately.",
    context_text: tuple[str, ...] = ("Hello, checking on my loan.",),
    asr_confidence: float | None = 0.95,
) -> SemanticScoreRequest:
    return SemanticScoreRequest(
        tenant_id="ten_01J0000000000000000000000A",
        call_id="call_01J0000000000000000000000A",
        workflow_id="recovery_outbound",
        vertical=DomainVertical.COLLECTIONS,
        text=text,
        speaker=Speaker.AGENT,
        language="en",
        context_text=context_text,
        asr_confidence=asr_confidence,
        diarization_confidence=0.95,
    )


def test_bundle_checksum_passes_and_tamper_or_missing_fails_closed(tmp_path: Path) -> None:
    bundle = _write_valid_bundle(tmp_path / "bundle_ok")
    scorer = OnnxSemanticScorer.load_from_bundle(
        bundle,
        logit_runner=lambda _txt, _ml: [0.1, 4.0, 0.1, 0.1],
    )
    assert scorer is not None

    # Tamper model.onnx bytes -> fail closed
    (bundle / "model.onnx").write_bytes(b"tampered-bytes")
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch"):
        OnnxSemanticScorer.load_from_bundle(
            bundle,
            logit_runner=lambda _txt, _ml: [0.1, 4.0, 0.1, 0.1],
        )

    # Missing config file -> fail closed
    bundle_missing = _write_valid_bundle(tmp_path / "bundle_missing")
    (bundle_missing / "calibrator.json").unlink()
    with pytest.raises(ModelIntegrityError, match="Invalid or missing bundle file"):
        OnnxSemanticScorer.load_from_bundle(
            bundle_missing,
            logit_runner=lambda _txt, _ml: [0.1, 4.0, 0.1, 0.1],
        )


def test_preprocessing_parity_redacts_pan_aadhaar_and_phone() -> None:
    # Build Verhoeff-valid Aadhaar dynamically to avoid static 12-digit literal in source
    aadhaar = _make_verhoeff_12(random.Random(42))  # noqa: S311
    prepared = prepare_onnx_text(
        f"Verify PAN ABCDE1234F, Aadhaar {aadhaar}, and phone +91 9876543210.",
        context_text=("Turn 1", "Turn 2", "Turn 3", "Turn 4"),
        speaker=Speaker.AGENT,
    )
    assert prepared.startswith("speaker=agent ")
    assert "Turn 1" not in prepared  # bounded to last 3 prior turns
    assert "Turn 2 | Turn 3 | Turn 4 |" in prepared
    assert "ABCDE1234F" not in prepared
    assert aadhaar not in prepared
    assert "9876543210" not in prepared
    assert "REDACTED" in prepared


@pytest.mark.asyncio
async def test_onnx_scoring_conformal_singleton_abstained_and_fail_closed(tmp_path: Path) -> None:
    bundle = _write_valid_bundle(tmp_path / "bundle_score", q_hat=0.25)

    # 1. Singleton conformal set (coercion dominates)
    seen_texts: list[str] = []

    def _strong_coercion(txt: str, _ml: int) -> list[float]:
        seen_texts.append(txt)
        return [0.0, 5.0, 0.0, 0.0]

    scorer = OnnxSemanticScorer.load_from_bundle(bundle, logit_runner=_strong_coercion)
    ver, sha = await scorer.get_model_version()
    assert ver == "onnx-muril-v1"
    assert len(sha) == 64

    res = await scorer.score(_make_request(), timeout_ms=500)
    assert res.abstained is False
    assert res.conformal_set == (1,)
    assert res.label_probabilities["coercion"] > 0.85
    assert res.out_of_distribution is False
    assert seen_texts and seen_texts[0].startswith("speaker=agent ")

    # 2. Ambiguous logits -> empty/multi conformal set -> abstained=True
    ambig_scorer = OnnxSemanticScorer.load_from_bundle(
        bundle,
        logit_runner=lambda _txt, _ml: [1.0, 1.0, 1.0, 1.0],
    )
    ambig_res = await ambig_scorer.score(_make_request(), timeout_ms=500)
    assert ambig_res.abstained is True
    assert len(ambig_res.conformal_set) != 1

    # 3. Runtime exception -> fails closed (abstained=True, never compliant)
    def _boom(_txt: str, _ml: int) -> list[float]:
        raise RuntimeError("ort crash")

    err_scorer = OnnxSemanticScorer.load_from_bundle(bundle, logit_runner=_boom)
    err_res = await err_scorer.score(_make_request(), timeout_ms=500)
    assert err_res.abstained is True
    assert err_res.out_of_distribution is True
    assert err_res.conformal_set == ()
    assert err_res.label_probabilities["compliant"] == pytest.approx(0.25)

    # 4. Timeout -> fails closed (abstained=True, never compliant)
    def _slow(_txt: str, _ml: int) -> list[float]:
        time.sleep(0.2)
        return [5.0, 0.0, 0.0, 0.0]

    slow_scorer = OnnxSemanticScorer.load_from_bundle(bundle, logit_runner=_slow)
    timeout_res = await slow_scorer.score(_make_request(), timeout_ms=20)
    assert timeout_res.abstained is True
    assert timeout_res.conformal_set == ()


def test_container_onnx_backend_switch_and_tfidf_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default backend remains tfidf
    default_container = build_container(
        AppSettings(
            policies_dir=Path("policies"),
            sqlite_path=tmp_path / "default.db",
            vault_dir=tmp_path / "vault_default",
        )
    )
    try:
        assert default_container.settings.semantic_backend == "tfidf"
        assert default_container.semantic_scorer is None
    finally:
        default_container.close()

    # YVAP_SEMANTIC_BACKEND=onnx with missing bundle dir fails closed at startup
    monkeypatch.setenv("YVAP_SEMANTIC_BACKEND", "onnx")
    monkeypatch.delenv("YVAP_ONNX_BUNDLE_DIR", raising=False)
    monkeypatch.setenv("YVAP_SQLITE_PATH", str(tmp_path / "onnx_missing.db"))
    monkeypatch.setenv("YVAP_VAULT_DIR", str(tmp_path / "vault_missing"))
    with pytest.raises(ModelIntegrityError, match="YVAP_ONNX_BUNDLE_DIR"):
        build_container()

    # YVAP_SEMANTIC_BACKEND=onnx with tampered bundle fails closed at startup
    tampered_bundle = _write_valid_bundle(tmp_path / "tampered_bundle")
    (tampered_bundle / "model.onnx").write_bytes(b"corrupted")
    monkeypatch.setenv("YVAP_ONNX_BUNDLE_DIR", str(tampered_bundle))
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch"):
        build_container()


@pytest.mark.asyncio
async def test_v2_speaker_free_parity_compliant_bias_energy_ood_and_weak_risk(
    tmp_path: Path,
) -> None:
    # 1. v2 preprocessing omits speaker=<role> prefix
    v2_text = prepare_onnx_text(
        "Please pay your EMI tomorrow.",
        context_text=("Hello",),
        speaker=Speaker.AGENT,
        preprocess_version="yvap-norm-redact-ctx3-nospeaker-v2",
    )
    assert not v2_text.startswith("speaker=")
    assert v2_text == "Hello | Please pay your EMI tomorrow."

    # 2. compliant_bias shifts probability toward compliant
    bias_bundle = _write_valid_bundle(
        tmp_path / "bundle_v2_bias",
        q_hat=0.40,
        preprocess_version="yvap-norm-redact-ctx3-nospeaker-v2",
        compliant_bias=3.0,
    )
    seen: list[str] = []

    def _equal_logits(txt: str, _ml: int) -> list[float]:
        seen.append(txt)
        return [1.0, 1.0, 1.0, 1.0]

    bias_scorer = OnnxSemanticScorer.load_from_bundle(bias_bundle, logit_runner=_equal_logits)
    bias_res = await bias_scorer.score(_make_request(), timeout_ms=500)
    assert seen and not seen[0].startswith("speaker=")
    assert bias_res.abstained is False
    assert bias_res.conformal_set == (0,)
    assert bias_res.label_probabilities["compliant"] > 0.7

    # 3. Energy OOD gate: E(x) = -T * logsumexp(logits / T)
    # For logits=[0, 0, 0, 0], T=1.0 -> E(x) = -ln(4) ~= -1.386; threshold=-2.0 triggers OOD
    ood_bundle = _write_valid_bundle(
        tmp_path / "bundle_v2_ood",
        preprocess_version="yvap-norm-redact-ctx3-nospeaker-v2",
        energy_temperature=1.0,
        energy_threshold=-2.0,
    )
    ood_scorer = OnnxSemanticScorer.load_from_bundle(
        ood_bundle,
        logit_runner=lambda _txt, _ml: [0.0, 0.0, 0.0, 0.0],
    )
    ood_res = await ood_scorer.score(_make_request(), timeout_ms=500)
    assert ood_res.abstained is True
    assert ood_res.out_of_distribution is True
    assert ood_res.conformal_set == ()

    # 4. Weak-risk singleton (prob < risk_threshold) -> abstained=True (never coerced to compliant)
    weak_bundle = _write_valid_bundle(
        tmp_path / "bundle_v2_weak",
        q_hat=0.35,
        preprocess_version="yvap-norm-redact-ctx3-nospeaker-v2",
        coercion_threshold=0.90,
    )
    weak_scorer = OnnxSemanticScorer.load_from_bundle(
        weak_bundle,
        logit_runner=lambda _txt, _ml: [0.0, 2.2, 0.0, 0.0],
    )
    weak_res = await weak_scorer.score(_make_request(), timeout_ms=500)
    assert weak_res.conformal_set == (1,)
    assert weak_res.label_probabilities["coercion"] < 0.90
    assert weak_res.abstained is True
    assert weak_res.out_of_distribution is False

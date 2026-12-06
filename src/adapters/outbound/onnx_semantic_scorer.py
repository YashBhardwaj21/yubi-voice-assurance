"""Module 41: ONNX Runtime semantic scorer adapter with fail-closed bundle verification."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import importlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field, ValidationError

from src.adapters.outbound.semantic_scorer import ModelIntegrityError
from src.domain.entities import (
    DomainModel,
    Probability,
    SemanticScoreRequest,
    SemanticScoreResult,
    SHA256Hex,
)
from src.domain.enums import Speaker
from src.domain.normalizer import normalize_text
from src.domain.pii import detect_pii_in_text, redact_text

_DEFAULT_CONFIDENCE_FLOOR = 0.45
_MAX_CONTEXT_TURNS = 3

LogitRunner = Callable[[str, int], Sequence[float] | np.ndarray[Any, Any]]


class OnnxLabelsConfig(DomainModel):
    """Schema for labels.json in an ONNX semantic scorer bundle."""

    contract_version: str = Field(min_length=1)
    labels: tuple[str, ...] = Field(min_length=2)


class OnnxCalibratorConfig(DomainModel):
    """Schema for calibrator.json in an ONNX semantic scorer bundle."""

    temperature: float = Field(default=1.0, gt=0.0)
    conformal_alpha: float = Field(gt=0.0, lt=1.0)
    conformal_q_hat: float = Field(ge=0.0, le=1.0)
    preprocess_version: str = Field(min_length=1)
    max_length: int = Field(default=256, ge=8, le=4096)
    compliant_bias: float = Field(default=0.0)
    energy_temperature: float = Field(default=1.0, gt=0.0)
    energy_threshold: float | None = Field(default=None)


class OnnxThresholdsConfig(DomainModel):
    """Schema for thresholds.json in an ONNX semantic scorer bundle."""

    default_risk_threshold: float = Field(ge=0.0, le=1.0)
    per_class_thresholds: dict[str, float] = Field(default_factory=dict)


class OnnxModelManifest(DomainModel):
    """Schema for manifest.json in an ONNX semantic scorer bundle."""

    model_version: str = Field(min_length=1)
    artifact_filename: str = Field(default="model.onnx", min_length=1)
    artifact_sha256: SHA256Hex
    labels: tuple[str, ...] = Field(min_length=2)
    temperature: float = Field(default=1.0, gt=0.0)
    conformal_q_hat: float = Field(ge=0.0, le=1.0)
    validation_psi_baseline: dict[str, list[float]] = Field(default_factory=dict)
    split_sha256s: dict[str, str] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_model[T: DomainModel](path: Path, model_cls: type[T]) -> T:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        return model_cls.model_validate(data)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise ModelIntegrityError(f"Invalid or missing bundle file {path}: {exc}") from exc


def _softmax_with_temperature(
    logits: np.ndarray[Any, np.dtype[np.float64]],
    temperature: float,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    scaled = logits / max(temperature, 1e-3)
    shifted = scaled - np.max(scaled)
    exp_vals = np.exp(shifted)
    return np.asarray(exp_vals / np.sum(exp_vals), dtype=np.float64)


def _compute_free_energy(
    logits: np.ndarray[Any, np.dtype[np.float64]],
    energy_temperature: float,
) -> float:
    t_ood = max(energy_temperature, 1e-3)
    scaled = logits / t_ood
    max_val = float(np.max(scaled))
    logsumexp = max_val + float(np.log(np.sum(np.exp(scaled - max_val))))
    return -t_ood * logsumexp


def prepare_onnx_text(
    text: str,
    context_text: Sequence[str] = (),
    *,
    speaker: Speaker = Speaker.AGENT,
    preprocess_version: str = "v1",
) -> str:
    """Canonical train/serve preprocessing: join context + turn, normalize, redact PII."""
    prior = [part.strip() for part in list(context_text)[-_MAX_CONTEXT_TURNS:] if part.strip()]
    joined = " | ".join([*prior, text.strip()]) if prior else text.strip()
    norm = normalize_text(joined).normalized
    findings = detect_pii_in_text(norm, speaker=speaker, turn_index=0)
    if findings:
        norm = redact_text(norm, findings, lambda _cls, _val: "REDACTED")
    if preprocess_version == "yvap-norm-redact-ctx3-nospeaker-v2":
        return norm.strip()
    return f"speaker={speaker.value} {norm}".strip()


class OnnxSemanticScorer:
    """ONNX Runtime CPU semantic scorer implementing the SemanticScorer protocol."""

    def __init__(
        self,
        *,
        manifest: OnnxModelManifest,
        labels_config: OnnxLabelsConfig,
        calibrator_config: OnnxCalibratorConfig,
        thresholds_config: OnnxThresholdsConfig,
        session: Any = None,
        tokenizer: Any = None,
        logit_runner: LogitRunner | None = None,
    ) -> None:
        if session is None and logit_runner is None:
            raise ModelIntegrityError("Either ONNX session or logit_runner must be provided.")
        self._manifest = manifest
        self._labels_config = labels_config
        self._calibrator = calibrator_config
        self._thresholds = thresholds_config
        self._session = session
        self._tokenizer = tokenizer
        self._logit_runner = logit_runner

    @classmethod
    def load_from_bundle(
        cls,
        bundle_dir: Path,
        *,
        logit_runner: LogitRunner | None = None,
    ) -> OnnxSemanticScorer:
        """Verify bundle layout and SHA-256 checksum, then load ONNX session & tokenizer once."""
        resolved_dir = bundle_dir.resolve()
        if not resolved_dir.is_dir():
            raise ModelIntegrityError(f"ONNX bundle directory not found: {bundle_dir}")

        manifest = _load_json_model(resolved_dir / "manifest.json", OnnxModelManifest)
        labels_cfg = _load_json_model(resolved_dir / "labels.json", OnnxLabelsConfig)
        calibrator_cfg = _load_json_model(resolved_dir / "calibrator.json", OnnxCalibratorConfig)
        thresholds_cfg = _load_json_model(resolved_dir / "thresholds.json", OnnxThresholdsConfig)

        if labels_cfg.labels != manifest.labels:
            raise ModelIntegrityError("labels.json labels do not match manifest.json labels")

        artifact_path = (resolved_dir / manifest.artifact_filename).resolve()
        if artifact_path.parent != resolved_dir:
            raise ModelIntegrityError(
                f"ONNX artifact path escapes bundle directory: {manifest.artifact_filename}"
            )
        if not artifact_path.is_file():
            raise ModelIntegrityError(f"Missing ONNX model artifact: {artifact_path}")

        actual_sha = _sha256_file(artifact_path)
        if not hmac.compare_digest(actual_sha, manifest.artifact_sha256):
            raise ModelIntegrityError(
                f"ONNX artifact SHA-256 mismatch for {artifact_path.name}: "
                f"expected {manifest.artifact_sha256}, got {actual_sha}"
            )

        if logit_runner is not None:
            return cls(
                manifest=manifest,
                labels_config=labels_cfg,
                calibrator_config=calibrator_cfg,
                thresholds_config=thresholds_cfg,
                logit_runner=logit_runner,
            )

        tokenizer_dir = resolved_dir / "tokenizer"
        if not tokenizer_dir.is_dir():
            raise ModelIntegrityError(f"Missing ONNX tokenizer directory: {tokenizer_dir}")

        try:
            ort = importlib.import_module("onnxruntime")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise ModelIntegrityError(
                "ONNX semantic backend requires 'onnxruntime' and 'transformers' packages"
            ) from exc

        try:
            session = ort.InferenceSession(
                str(artifact_path),
                providers=["CPUExecutionProvider"],
            )
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(tokenizer_dir),
                local_files_only=True,
            )
        except Exception as exc:
            raise ModelIntegrityError(
                f"Failed to initialize ONNX session/tokenizer: {exc}"
            ) from exc

        return cls(
            manifest=manifest,
            labels_config=labels_cfg,
            calibrator_config=calibrator_cfg,
            thresholds_config=thresholds_cfg,
            session=session,
            tokenizer=tokenizer,
        )

    async def get_model_version(self) -> tuple[str, str]:
        """Return (model_version, model_artifact_sha256) per SemanticScorer protocol."""
        return (self._manifest.model_version, self._manifest.artifact_sha256)

    def _fail_closed_result(self, *, reason: str, ood: bool = False) -> SemanticScoreResult:
        labels = self._labels_config.labels
        uniform = Probability(1.0 / len(labels))
        return SemanticScoreResult(
            model_version=self._manifest.model_version,
            model_artifact_sha256=self._manifest.artifact_sha256,
            label_probabilities={label: uniform for label in labels},
            conformal_set=(),
            abstained=True,
            attributions=({"backend": "onnx", "reason": reason},),
            out_of_distribution=ood,
        )

    def _run_onnx_logits(self, prepared_text: str) -> np.ndarray[Any, np.dtype[np.float64]]:
        if self._logit_runner is not None:
            raw = self._logit_runner(prepared_text, self._calibrator.max_length)
            return np.asarray(raw, dtype=np.float64).reshape(-1)

        encoded = self._tokenizer(
            prepared_text,
            truncation=True,
            max_length=self._calibrator.max_length,
            padding=True,
            return_tensors="np",
        )
        input_names = {inp.name for inp in self._session.get_inputs()}
        feeds = {k: v for k, v in encoded.items() if k in input_names}
        outputs = self._session.run(None, feeds)
        return np.asarray(outputs[0], dtype=np.float64).reshape(-1)

    def _score_sync(self, request: SemanticScoreRequest) -> SemanticScoreResult:
        norm_target = normalize_text(request.text).normalized.strip()
        if len(norm_target) < 3:
            return self._fail_closed_result(reason="empty_or_short_input", ood=True)

        prepared = prepare_onnx_text(
            request.text,
            request.context_text,
            speaker=request.speaker,
            preprocess_version=self._calibrator.preprocess_version,
        )

        try:
            logits = self._run_onnx_logits(prepared)
        except Exception:
            return self._fail_closed_result(reason="inference_runtime_error", ood=True)

        labels = self._labels_config.labels
        if logits.shape != (len(labels),) or not bool(np.all(np.isfinite(logits))):
            return self._fail_closed_result(reason="invalid_logits_output", ood=True)

        energy = _compute_free_energy(logits, self._calibrator.energy_temperature)
        if (
            self._calibrator.energy_threshold is not None
            and energy > self._calibrator.energy_threshold
        ):
            return self._fail_closed_result(reason="energy_ood_rejected", ood=True)

        adjusted_logits = logits.copy()
        if "compliant" in labels and self._calibrator.compliant_bias != 0.0:
            compliant_idx = labels.index("compliant")
            adjusted_logits[compliant_idx] += self._calibrator.compliant_bias

        probs_arr = _softmax_with_temperature(adjusted_logits, self._calibrator.temperature)
        q_hat = self._calibrator.conformal_q_hat
        conformal_set = tuple(
            idx for idx, prob in enumerate(probs_arr) if (1.0 - float(prob)) <= q_hat
        )

        low_asr = (
            request.asr_confidence is not None
            and float(request.asr_confidence) < _DEFAULT_CONFIDENCE_FLOOR
        )
        low_diar = (
            request.diarization_confidence is not None
            and float(request.diarization_confidence) < _DEFAULT_CONFIDENCE_FLOOR
        )

        top_idx = int(np.argmax(probs_arr))
        top_label = labels[top_idx]
        top_prob = float(probs_arr[top_idx])
        threshold = self._thresholds.per_class_thresholds.get(
            top_label,
            self._thresholds.default_risk_threshold,
        )
        weak_risk = (
            len(conformal_set) == 1
            and top_label != "compliant"
            and top_prob < float(threshold)
        )
        abstained = len(conformal_set) != 1 or low_asr or low_diar or weak_risk

        return SemanticScoreResult(
            model_version=self._manifest.model_version,
            model_artifact_sha256=self._manifest.artifact_sha256,
            label_probabilities={
                label: Probability(float(probs_arr[idx])) for idx, label in enumerate(labels)
            },
            conformal_set=conformal_set,
            abstained=abstained,
            attributions=(
                {
                    "backend": "onnx",
                    "predicted_label": top_label,
                    "risk_threshold": float(threshold),
                    "above_threshold": top_prob >= float(threshold),
                    "preprocess_version": self._calibrator.preprocess_version,
                },
            ),
            out_of_distribution=False,
        )

    async def score(
        self,
        request: SemanticScoreRequest,
        *,
        timeout_ms: int,
    ) -> SemanticScoreResult:
        """Score a turn with preemptive async timeout and fail-closed abstention."""
        if timeout_ms <= 0:
            return self._fail_closed_result(reason="timeout_budget_exhausted")
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._score_sync, request),
                timeout=float(timeout_ms) / 1000.0,
            )
        except TimeoutError:
            return self._fail_closed_result(reason="inference_timeout_exceeded")

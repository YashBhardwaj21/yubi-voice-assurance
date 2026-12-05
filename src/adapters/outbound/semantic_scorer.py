"""Module 35: Offline temperature-scaled split-conformal semantic scorer.

V1 is a mutually exclusive multiclass classifier trained over
``expected_semantic_category`` (``coercion``, ``compliant``,
``misleading_guarantee``, ``restricted_aml_information_disclosure``), while
deterministic policy monitors enforce hard compliance rules.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import pickle
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn  # type: ignore[import-untyped]
from pydantic import Field, ValidationError
from scipy.optimize import minimize_scalar  # type: ignore[import-untyped]
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.pipeline import FeatureUnion  # type: ignore[import-untyped]

from src.adapters.outbound.synthetic_generator import (
    SyntheticSample,
    compute_corpus_digest,
)
from src.domain.entities import (
    DomainError,
    DomainModel,
    Probability,
    SemanticScoreRequest,
    SemanticScoreResult,
    SHA256Hex,
)
from src.domain.enums import Speaker
from src.domain.normalizer import normalize_text
from src.domain.pii import detect_pii_in_text, redact_text

_DIGIT_MASK_RE = re.compile(r"\d{4,}")
_DEFAULT_CONFIDENCE_FLOOR = 0.45
_MAX_ATTRIBUTIONS = 5
_MAX_CONTEXT_TURNS = 4


class ModelIntegrityError(DomainError):
    """Raised when a bundled model manifest or artifact fails integrity checks."""

    code = "LEDGER_INTEGRITY_ERROR"


class ModelManifest(DomainModel):
    """Signed/hashed metadata describing a serialized offline semantic model."""

    model_version: str = Field(min_length=1)
    artifact_filename: str = Field(default="model.pkl", min_length=1)
    artifact_sha256: SHA256Hex
    labels: tuple[str, ...] = Field(min_length=2)
    sklearn_version: str = Field(min_length=1)
    numpy_version: str = Field(min_length=1)
    seed: int
    temperature: float = Field(default=1.0, gt=0.0)
    conformal_alpha: float = Field(gt=0.0, lt=1.0)
    conformal_q_hat: float = Field(ge=0.0, le=1.0)
    ece: float = Field(ge=0.0, le=1.0)
    brier_score: float = Field(ge=0.0)
    train_count: int = Field(ge=1)
    calibration_count: int = Field(ge=1)
    dataset_provenance: list[dict[str, str]] = Field(default_factory=list)
    split_sha256s: dict[str, str] = Field(default_factory=dict)
    slice_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    validation_psi_baseline: dict[str, list[float]] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _ModelBundle:
    """Internal serializable bundle for TF-IDF + linear classifier + temperature calibrator."""

    vectorizer: FeatureUnion
    base_classifier: LogisticRegression
    temperature: float
    labels: tuple[str, ...]


def _softmax_with_temperature(
    logits: np.ndarray[Any, np.dtype[np.float64]],
    temperature: float,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    scaled = logits / max(temperature, 1e-3)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return np.asarray(exp_vals / np.sum(exp_vals, axis=1, keepdims=True), dtype=np.float64)


def _fit_temperature(
    logits: np.ndarray[Any, np.dtype[np.float64]],
    y_true: np.ndarray[Any, np.dtype[np.int64]],
) -> float:
    def _nll(temp: float) -> float:
        probs = _softmax_with_temperature(logits, temp)
        chosen = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(chosen)))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_bundled_model_manifest(manifest_path: Path) -> ModelManifest:
    """Verify that a model manifest and its binary artifact exist and match SHA-256."""
    try:
        raw_manifest = manifest_path.read_text(encoding="utf-8")
        manifest_data = json.loads(raw_manifest)
        manifest = ModelManifest.model_validate(manifest_data)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise ModelIntegrityError(f"Invalid model manifest at {manifest_path}: {exc}") from exc

    resolved_dir = manifest_path.resolve().parent
    artifact_path = (resolved_dir / manifest.artifact_filename).resolve()
    if artifact_path.parent != resolved_dir:
        raise ModelIntegrityError(
            f"Model artifact path escapes manifest directory: {manifest.artifact_filename}"
        )

    try:
        artifact_bytes = artifact_path.read_bytes()
    except OSError as exc:
        raise ModelIntegrityError(f"Missing model artifact at {artifact_path}: {exc}") from exc

    actual_sha = _sha256_bytes(artifact_bytes)
    if not hmac.compare_digest(actual_sha, manifest.artifact_sha256):
        raise ModelIntegrityError(
            f"Model artifact SHA-256 mismatch for {artifact_path.name}: "
            f"expected {manifest.artifact_sha256}, got {actual_sha}"
        )
    return manifest


def compute_ece(
    probabilities: np.ndarray[Any, np.dtype[np.float64]],
    y_true: np.ndarray[Any, np.dtype[np.int64]],
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    if len(y_true) == 0:
        return 0.0
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n_samples = float(len(y_true))
    for idx in range(n_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n_samples) * abs(avg_acc - avg_conf)
    return min(1.0, max(0.0, float(ece)))


def compute_multiclass_brier(
    probabilities: np.ndarray[Any, np.dtype[np.float64]],
    y_true: np.ndarray[Any, np.dtype[np.int64]],
    *,
    n_classes: int,
) -> float:
    """Compute multiclass Brier score (mean squared error of probability vectors)."""
    if len(y_true) == 0:
        return 0.0
    one_hot = np.zeros((len(y_true), n_classes), dtype=np.float64)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def _redact_and_normalize(
    raw: str,
    *,
    speaker: Speaker = Speaker.AGENT,
) -> str:
    """Normalize text and redact PII deterministically before vectorization."""
    norm = normalize_text(raw).normalized
    findings = detect_pii_in_text(norm, speaker=speaker, turn_index=0)
    if findings:
        norm = redact_text(norm, findings, lambda _cls, _val: "REDACTED")
    return norm


def _prepare_text(
    text: str,
    context_text: Sequence[str] = (),
    *,
    speaker: Speaker = Speaker.AGENT,
) -> str:
    """Canonical text-preparation pipeline shared by training, calibration, and inference."""
    clean_target = _redact_and_normalize(text, speaker=speaker)
    clean_ctx = [
        _redact_and_normalize(part, speaker=Speaker.CUSTOMER)
        for part in list(context_text)[-_MAX_CONTEXT_TURNS:]
        if part.strip()
    ]
    joined = " ".join([f"speaker={speaker.value}", *clean_ctx, clean_target]).strip()
    return joined.lower()


def _extract_training_turn_and_context(
    sample: SyntheticSample,
) -> tuple[str, tuple[str, ...], Speaker]:
    """Extract target turn matching sample.target_speaker and bounded preceding turns."""
    turns = sorted(sample.call_session.turns, key=lambda t: t.sequence_no)
    if not turns:
        return ("", (), sample.target_speaker)
    matching_indices = [idx for idx, t in enumerate(turns) if t.speaker == sample.target_speaker]
    target_idx = matching_indices[-1] if matching_indices else len(turns) - 1
    target_turn = turns[target_idx]
    preceding = tuple(
        t.text or "" for t in turns[max(0, target_idx - _MAX_CONTEXT_TURNS) : target_idx] if t.text
    )
    return (target_turn.text or "", preceding, target_turn.speaker)


def _split_calibration_samples(
    calibration_samples: Sequence[SyntheticSample],
) -> tuple[list[SyntheticSample], list[SyntheticSample]]:
    """Deterministically partition calibration samples into two disjoint stratified halves."""
    by_label: dict[str, list[SyntheticSample]] = defaultdict(list)
    for sample in calibration_samples:
        by_label[sample.expected_semantic_category].append(sample)

    temp_half: list[SyntheticSample] = []
    conformal_half: list[SyntheticSample] = []
    for label in sorted(by_label.keys()):
        group = by_label[label]
        for idx, sample in enumerate(group):
            if idx % 2 == 0:
                conformal_half.append(sample)
            else:
                temp_half.append(sample)

    if not temp_half and len(conformal_half) >= 2:
        temp_half.append(conformal_half.pop())
    if not conformal_half and len(temp_half) >= 2:
        conformal_half.append(temp_half.pop())
    return temp_half, conformal_half


def _logits_matrix(
    classifier: LogisticRegression,
    features: Any,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    raw = np.asarray(classifier.decision_function(features), dtype=np.float64)
    if raw.ndim == 1:
        return np.column_stack([-raw, raw])
    return raw


def _build_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        transformer_list=[
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
        ]
    )


class OfflineSemanticScorer:
    """Offline CPU-only semantic scorer implementing the SemanticScorer protocol."""

    def __init__(
        self,
        *,
        bundle: _ModelBundle,
        manifest: ModelManifest,
        artifact_bytes: bytes,
    ) -> None:
        self._bundle = bundle
        self._manifest = manifest
        self._artifact_bytes = artifact_bytes
        self._feature_names = np.asarray(bundle.vectorizer.get_feature_names_out(), dtype=object)
        self._word_vectorizer = dict(bundle.vectorizer.transformer_list)["word"]

    @property
    def manifest(self) -> ModelManifest:
        return self._manifest

    @classmethod
    def train_and_calibrate(
        cls,
        train_samples: Sequence[SyntheticSample],
        calibration_samples: Sequence[SyntheticSample],
        *,
        model_version: str = "yvap-semantic-v1",
        seed: int = 20261205,
        conformal_alpha: float = 0.10,
        dataset_provenance: list[dict[str, str]] | None = None,
        split_sha256s: dict[str, str] | None = None,
        slice_metrics: dict[str, dict[str, float]] | None = None,
        validation_psi_baseline: dict[str, list[float]] | None = None,
    ) -> OfflineSemanticScorer:
        """Train TF-IDF + LogisticRegression, fit temperature scaling, and compute q_hat."""
        if not train_samples or len(calibration_samples) < 2:
            raise ValueError(
                "train_samples must be non-empty and calibration_samples must have >= 2 items."
            )

        labels = tuple(sorted({s.expected_semantic_category for s in train_samples}))
        if len(labels) < 2:
            raise ValueError("At least 2 distinct semantic labels are required for training.")
        label_to_idx = {label: idx for idx, label in enumerate(labels)}

        x_train_texts: list[str] = []
        for s in train_samples:
            text, ctx, spk = _extract_training_turn_and_context(s)
            x_train_texts.append(_prepare_text(text, ctx, speaker=spk))
        y_train = np.array(
            [label_to_idx[s.expected_semantic_category] for s in train_samples],
            dtype=np.int64,
        )

        temp_cal_samples, conf_cal_samples = _split_calibration_samples(calibration_samples)

        x_temp_texts: list[str] = []
        for s in temp_cal_samples:
            text, ctx, spk = _extract_training_turn_and_context(s)
            x_temp_texts.append(_prepare_text(text, ctx, speaker=spk))
        y_temp = np.array(
            [label_to_idx[s.expected_semantic_category] for s in temp_cal_samples],
            dtype=np.int64,
        )

        x_conf_texts: list[str] = []
        for s in conf_cal_samples:
            text, ctx, spk = _extract_training_turn_and_context(s)
            x_conf_texts.append(_prepare_text(text, ctx, speaker=spk))
        y_conf = np.array(
            [label_to_idx[s.expected_semantic_category] for s in conf_cal_samples],
            dtype=np.int64,
        )

        vectorizer = _build_vectorizer()
        x_train_vec = vectorizer.fit_transform(x_train_texts)
        x_temp_vec = vectorizer.transform(x_temp_texts)
        x_conf_vec = vectorizer.transform(x_conf_texts)

        base_clf = LogisticRegression(
            C=5.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
        base_clf.fit(x_train_vec, y_train)

        # Disjoint half 1: fit scalar temperature T
        temp_logits = _logits_matrix(base_clf, x_temp_vec)
        temperature = _fit_temperature(temp_logits, y_temp)

        # Disjoint half 2: freeze T and compute exact finite-sample conformal quantile
        conf_logits = _logits_matrix(base_clf, x_conf_vec)
        conf_probs = _softmax_with_temperature(conf_logits, temperature)
        nonconformity = 1.0 - conf_probs[np.arange(len(y_conf)), y_conf]
        n_conf = len(nonconformity)
        rank_k = math.ceil((n_conf + 1) * (1.0 - conformal_alpha))
        if rank_k > n_conf:
            q_hat = 1.0
        else:
            sorted_scores = np.sort(nonconformity)
            q_hat = min(1.0, max(0.0, float(sorted_scores[rank_k - 1])))

        ece = compute_ece(conf_probs, y_conf)
        brier = compute_multiclass_brier(conf_probs, y_conf, n_classes=len(labels))

        bundle = _ModelBundle(
            vectorizer=vectorizer,
            base_classifier=base_clf,
            temperature=temperature,
            labels=labels,
        )
        artifact_bytes = pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)
        artifact_sha = _sha256_bytes(artifact_bytes)

        resolved_splits = dict(split_sha256s or {})
        resolved_splits.setdefault("train", compute_corpus_digest(train_samples))
        resolved_splits.setdefault("calibration", compute_corpus_digest(calibration_samples))

        resolved_provenance = list(
            dataset_provenance
            or [
                {
                    "name": "yvap_synthetic_corpus",
                    "version": train_samples[0].dataset_version,
                    "license": "internal-synthetic",
                    "role": "train_and_calibration",
                }
            ]
        )

        manifest = ModelManifest(
            model_version=model_version,
            artifact_filename="model.pkl",
            artifact_sha256=artifact_sha,
            labels=labels,
            sklearn_version=sklearn.__version__,
            numpy_version=np.__version__,
            seed=seed,
            temperature=temperature,
            conformal_alpha=conformal_alpha,
            conformal_q_hat=q_hat,
            ece=ece,
            brier_score=brier,
            train_count=len(train_samples),
            calibration_count=len(calibration_samples),
            dataset_provenance=resolved_provenance,
            split_sha256s=resolved_splits,
            slice_metrics=dict(slice_metrics or {}),
            validation_psi_baseline=dict(validation_psi_baseline or {}),
        )
        return cls(bundle=bundle, manifest=manifest, artifact_bytes=artifact_bytes)

    def save(self, artifact_dir: Path) -> Path:
        """Persist binary model bundle and SHA-256 manifest.json to artifact_dir."""
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = artifact_dir / self._manifest.artifact_filename
        manifest_path = artifact_dir / "manifest.json"
        artifact_path.write_bytes(self._artifact_bytes)
        manifest_path.write_text(
            self._manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return manifest_path

    @classmethod
    def load_from_manifest(cls, manifest_path: Path) -> OfflineSemanticScorer:
        """Verify SHA-256 manifest before deserializing the bundled pickle artifact."""
        manifest = verify_bundled_model_manifest(manifest_path)
        artifact_path = manifest_path.resolve().parent / manifest.artifact_filename
        artifact_bytes = artifact_path.read_bytes()
        try:
            bundle = pickle.loads(artifact_bytes)  # noqa: S301 — SHA-256 verified above
        except Exception as exc:
            raise ModelIntegrityError(f"Failed to deserialize verified model: {exc}") from exc
        if not isinstance(bundle, _ModelBundle):
            raise ModelIntegrityError("Deserialized artifact is not a valid _ModelBundle.")
        return cls(bundle=bundle, manifest=manifest, artifact_bytes=artifact_bytes)

    async def get_model_version(self) -> tuple[str, str]:
        """Return (model_version, model_artifact_sha256) per SemanticScorer protocol."""
        return (self._manifest.model_version, self._manifest.artifact_sha256)

    def _fail_closed_result(self, *, reason: str, ood: bool = False) -> SemanticScoreResult:
        uniform = Probability(1.0 / len(self._manifest.labels))
        probs = {label: uniform for label in self._manifest.labels}
        return SemanticScoreResult(
            model_version=self._manifest.model_version,
            model_artifact_sha256=self._manifest.artifact_sha256,
            label_probabilities=probs,
            conformal_set=(),
            abstained=True,
            attributions=({"reason": reason},),
            out_of_distribution=ood,
        )

    def _extract_attributions(
        self,
        features: Any,
        predicted_class_idx: int,
    ) -> tuple[dict[str, Any], ...]:
        row = features.tocoo()
        if row.nnz == 0:
            return ()
        coefs = self._bundle.base_classifier.coef_
        class_coefs = coefs[0] if coefs.shape[0] == 1 else coefs[predicted_class_idx]
        scored: list[tuple[float, str]] = []
        for col_idx, val in zip(row.col, row.data, strict=True):
            contrib = float(val) * float(class_coefs[int(col_idx)])
            raw_name = str(self._feature_names[int(col_idx)])
            safe_name = _DIGIT_MASK_RE.sub("<NUM>", raw_name)
            scored.append((contrib, safe_name))
        scored.sort(key=lambda item: abs(item[0]), reverse=True)
        return tuple(
            {"feature": name, "weight": round(weight, 6)}
            for weight, name in scored[:_MAX_ATTRIBUTIONS]
        )

    def _score_sync(self, request: SemanticScoreRequest) -> SemanticScoreResult:
        """Synchronous CPU scoring executed inside a bounded thread."""
        normalized_text = _prepare_text(
            request.text,
            request.context_text,
            speaker=request.speaker,
        )
        content_only = _redact_and_normalize(request.text, speaker=request.speaker).lower()
        if len(content_only.strip()) < 3:
            return self._fail_closed_result(reason="empty_or_short_input", ood=True)

        features = self._bundle.vectorizer.transform([normalized_text])
        content_features = self._bundle.vectorizer.transform([content_only])
        word_features = self._word_vectorizer.transform([content_only])
        if content_features.nnz == 0 or (word_features.nnz == 0 and content_features.nnz < 6):
            return self._fail_closed_result(reason="zero_vocabulary_overlap", ood=True)

        logits = _logits_matrix(self._bundle.base_classifier, features)
        probs_arr = _softmax_with_temperature(logits, self._bundle.temperature)[0]

        q_hat = self._manifest.conformal_q_hat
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
        abstained = len(conformal_set) != 1 or low_asr or low_diar

        top_idx = int(np.argmax(probs_arr))
        label_probs = {
            label: Probability(float(probs_arr[idx]))
            for idx, label in enumerate(self._bundle.labels)
        }
        attributions = self._extract_attributions(features, top_idx)

        return SemanticScoreResult(
            model_version=self._manifest.model_version,
            model_artifact_sha256=self._manifest.artifact_sha256,
            label_probabilities=label_probs,
            conformal_set=conformal_set,
            abstained=abstained,
            attributions=attributions,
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

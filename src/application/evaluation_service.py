"""Module 25: Offline evaluation & fail-closed release gate service."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime

from src.domain.entities import (
    CallID,
    DomainModel,
    Probability,
    SemanticScoreRequest,
    TelemetryRecord,
    TenantContext,
)
from src.domain.enums import DomainVertical, Speaker
from src.domain.ports import SemanticScorer, TelemetrySink


class EvaluationSample(DomainModel):
    """Port-level evaluation sample (adapter-agnostic)."""

    sample_id: str
    call_id: CallID
    workflow_id: str
    vertical: DomainVertical
    text: str
    speaker: Speaker
    language_slice: str = "en"
    target_wer: int = 0
    expected_category: str
    is_hard_negative: bool = False
    asr_confidence: Probability | None = None
    diarization_confidence: Probability | None = None


class ClassMetrics(DomainModel):
    precision: float
    recall: float
    f1: float
    support: int


class EvaluationReleaseReport(DomainModel):
    """Comprehensive evaluation & fail-closed release gate report."""

    model_version: str
    model_artifact_sha256: str
    total_samples: int
    accuracy: float
    macro_f1: float
    per_class_metrics: dict[str, ClassMetrics]
    hard_negative_fpr: float
    ece: float
    brier_score: float
    conformal_coverage: float
    abstention_rate: float
    slice_metrics: dict[str, dict[str, float]]
    failure_reasons: tuple[str, ...]
    release_passed: bool


def _compute_ece_pure(
    confidences: Sequence[float],
    correct: Sequence[int],
    *,
    n_bins: int = 10,
) -> float:
    n = len(confidences)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        low = b / n_bins
        high = (b + 1) / n_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if (low <= c <= high if b == 0 else low < c <= high)
        ]
        if indices:
            avg_conf = sum(confidences[i] for i in indices) / len(indices)
            avg_acc = sum(correct[i] for i in indices) / len(indices)
            ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return min(1.0, max(0.0, ece))


class EvaluationService:
    """Runs offline evaluation over SemanticScorer and enforces fail-closed release gates."""

    def __init__(self, *, telemetry: TelemetrySink | None = None) -> None:
        self._telemetry = telemetry

    async def evaluate_and_gate(
        self,
        *,
        scorer: SemanticScorer,
        samples: Sequence[EvaluationSample],
        tenant: TenantContext,
        leakage_passed: bool = True,
        artifact_integrity_passed: bool = True,
        max_hard_negative_fpr: float = 0.05,
        max_ece: float = 0.08,
        min_conformal_coverage: float = 0.80,
        timeout_ms: int = 500,
    ) -> EvaluationReleaseReport:
        """Evaluate scorer across samples/slices and return fail-closed release verdict."""
        model_version, model_sha = await scorer.get_model_version()
        failure_reasons: list[str] = []
        if not leakage_passed:
            failure_reasons.append("LEAKAGE_GATE_FAILED")
        if not artifact_integrity_passed:
            failure_reasons.append("ARTIFACT_INTEGRITY_FAILED")
        if not samples:
            failure_reasons.append("EMPTY_EVALUATION_SET")
            return EvaluationReleaseReport(
                model_version=model_version,
                model_artifact_sha256=model_sha,
                total_samples=0,
                accuracy=0.0,
                macro_f1=0.0,
                per_class_metrics={},
                hard_negative_fpr=1.0,
                ece=1.0,
                brier_score=1.0,
                conformal_coverage=0.0,
                abstention_rate=1.0,
                slice_metrics={},
                failure_reasons=tuple(failure_reasons),
                release_passed=False,
            )

        y_true: list[str] = []
        y_pred: list[str] = []
        confidences: list[float] = []
        correct_flags: list[int] = []
        brier_losses: list[float] = []
        covered_flags: list[int] = []
        abstained_flags: list[int] = []
        hard_neg_total = 0
        hard_neg_fp = 0
        slice_correct: dict[str, list[int]] = defaultdict(list)

        for sample in samples:
            req = SemanticScoreRequest(
                tenant_id=tenant.tenant_id,
                call_id=sample.call_id,
                workflow_id=sample.workflow_id,
                vertical=sample.vertical,
                text=sample.text,
                speaker=sample.speaker,
                language=sample.language_slice,
                asr_confidence=sample.asr_confidence,
                diarization_confidence=sample.diarization_confidence,
            )
            res = await scorer.score(req, timeout_ms=timeout_ms)
            probs = {k: float(v) for k, v in res.label_probabilities.items()}
            sorted_labels = sorted(probs.keys())

            if probs:
                pred_label = max(probs, key=lambda k: probs[k])
                top_conf = probs[pred_label]
            else:
                pred_label = ""
                top_conf = 0.0

            is_correct = 1 if pred_label == sample.expected_category else 0
            y_true.append(sample.expected_category)
            y_pred.append(pred_label)
            confidences.append(top_conf)
            correct_flags.append(is_correct)

            brier_i = sum(
                (probs.get(lbl, 0.0) - (1.0 if lbl == sample.expected_category else 0.0)) ** 2
                for lbl in set(sorted_labels) | {sample.expected_category}
            )
            brier_losses.append(brier_i)

            if sample.expected_category in sorted_labels:
                true_idx = sorted_labels.index(sample.expected_category)
                covered_flags.append(1 if true_idx in res.conformal_set else 0)
            else:
                covered_flags.append(0)

            abstained_flags.append(1 if res.abstained else 0)

            if sample.is_hard_negative:
                hard_neg_total += 1
                if pred_label != sample.expected_category:
                    hard_neg_fp += 1

            slice_correct[f"language:{sample.language_slice}"].append(is_correct)
            slice_correct[f"wer:{sample.target_wer}"].append(is_correct)

        all_classes = sorted(set(y_true))
        per_class: dict[str, ClassMetrics] = {}
        for cls in all_classes:
            tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p == cls)
            fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != cls and p == cls)
            fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p != cls)
            support = sum(1 for t in y_true if t == cls)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_class[cls] = ClassMetrics(
                precision=prec,
                recall=rec,
                f1=f1,
                support=support,
            )

        accuracy = sum(correct_flags) / len(samples)
        macro_f1 = (
            sum(m.f1 for m in per_class.values()) / len(per_class) if per_class else 0.0
        )
        hard_neg_fpr = (hard_neg_fp / hard_neg_total) if hard_neg_total > 0 else 0.0
        ece = _compute_ece_pure(confidences, correct_flags)
        brier = sum(brier_losses) / len(samples)
        conformal_coverage = sum(covered_flags) / len(samples)
        abstention_rate = sum(abstained_flags) / len(samples)

        slice_metrics = {
            name: {
                "count": float(len(vals)),
                "accuracy": sum(vals) / len(vals),
            }
            for name, vals in sorted(slice_correct.items())
        }

        if hard_neg_fpr >= max_hard_negative_fpr:
            failure_reasons.append("HARD_NEGATIVE_FPR_EXCEEDED")
        if ece >= max_ece:
            failure_reasons.append("CALIBRATION_ECE_EXCEEDED")
        if conformal_coverage < min_conformal_coverage:
            failure_reasons.append("CONFORMAL_COVERAGE_BELOW_TARGET")

        release_passed = len(failure_reasons) == 0

        if self._telemetry is not None:
            await self._telemetry.emit_span(
                TelemetryRecord(
                    event_name="evaluation.release_gate.completed",
                    tenant_id=tenant.tenant_id,
                    attributes={
                        "model_version": model_version,
                        "accuracy": round(accuracy, 4),
                        "macro_f1": round(macro_f1, 4),
                        "ece": round(ece, 4),
                        "hard_negative_fpr": round(hard_neg_fpr, 4),
                        "release_passed": release_passed,
                    },
                    occurred_at_utc=datetime.now(UTC),
                )
            )

        return EvaluationReleaseReport(
            model_version=model_version,
            model_artifact_sha256=model_sha,
            total_samples=len(samples),
            accuracy=accuracy,
            macro_f1=macro_f1,
            per_class_metrics=per_class,
            hard_negative_fpr=hard_neg_fpr,
            ece=ece,
            brier_score=brier,
            conformal_coverage=conformal_coverage,
            abstention_rate=abstention_rate,
            slice_metrics=slice_metrics,
            failure_reasons=tuple(failure_reasons),
            release_passed=release_passed,
        )

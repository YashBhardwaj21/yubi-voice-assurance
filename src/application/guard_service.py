"""Module 18: Real-time Hot Path Pre-Execution Tool & Outreach Guard service."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from src.application.policy_service import PolicyService, make_ulid
from src.domain.entities import (
    GuardEvaluationResponse,
    OutreachGuardRequest,
    TelemetryRecord,
    TenantContext,
    ToolGuardRequest,
)
from src.domain.enums import ConsentState, GuardDirective, IntegrationMode, Speaker, Verdict
from src.domain.ports import CheckpointSigner, LedgerStore, TelemetrySink
from src.monitors.base import MonitorEvent
from src.monitors.execution import ToolAuthorizationDecision, ToolAuthorizationMonitor
from src.monitors.temporal_fsm import TimeWindowMonitor
from src.policy.ast import TimeWindowRule, ToolAuthorizationRule
from src.policy.resolver import PolicyResolutionKey

_DIRECTIVE_PRECEDENCE: dict[GuardDirective, int] = {
    GuardDirective.ALLOW: 0,
    GuardDirective.REQUIRE_HUMAN_APPROVAL: 1,
    GuardDirective.DENY: 2,
}


def _canonical_sha256(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _normalize_sig_alg(alg: str) -> Literal["HS256", "EdDSA"]:
    if alg == "EdDSA":
        return "EdDSA"
    return "HS256"


class GuardService:
    """Hot Path pre-execution Tool Guard and Outreach Guard service."""

    def __init__(
        self,
        *,
        policy_service: PolicyService,
        signer: CheckpointSigner,
        ledger: LedgerStore,
        telemetry: TelemetrySink,
        signing_key_id: str = "yvap-guard-key-v1",
        decision_ttl_seconds: int = 300,
    ) -> None:
        self._policy_service = policy_service
        self._signer = signer
        self._ledger = ledger
        self._telemetry = telemetry
        self._key_id = signing_key_id
        self._ttl = timedelta(seconds=decision_ttl_seconds)

    async def evaluate_tool_guard(
        self,
        request: ToolGuardRequest,
        *,
        tenant: TenantContext,
        context: dict[str, Any] | None = None,
        integration_mode: IntegrationMode = IntegrationMode.ENFORCE,
        legal_entity_type: str = "NBFC",
        regulatory_capacity: str = "LENDER",
        jurisdiction: str = "IN",
        product_type: str | None = None,
        allow_draft_for_local_eval: bool = False,
    ) -> GuardEvaluationResponse:
        """Evaluate a ToolGuardRequest against resolved TOOL_AUTHORIZATION rules."""
        started = time.perf_counter()
        evaluated_at = datetime.now(UTC)
        request_sha = _canonical_sha256(request.model_dump(mode="json"))

        directive = GuardDirective.ALLOW
        reason_code = "TOOL_AUTHORIZED"
        violated_policy_id: str | None = None
        policy_version = "unresolved"
        policy_bundle_sha = "0" * 64

        try:
            key = PolicyResolutionKey(
                tenant_id=tenant.tenant_id,
                jurisdiction=jurisdiction,
                legal_entity_type=legal_entity_type,
                regulatory_capacity=regulatory_capacity,
                business_unit_id=request.business_unit_id,
                vertical=request.vertical,
                product_type=product_type,
                workflow_id=request.workflow_id,
                event_ts_utc=request.requested_at_utc,
            )
            compiled = await self._policy_service.resolve_for_call(
                tenant=tenant,
                key=key,
                allow_draft_for_local_eval=allow_draft_for_local_eval,
            )
            policy_version = compiled.version
            policy_bundle_sha = compiled.canonical_sha256

            eval_ctx = dict(context or {})
            decisions: list[ToolAuthorizationDecision] = []
            for plan in compiled.rule_plans:
                if isinstance(plan.rule, ToolAuthorizationRule):
                    monitor = ToolAuthorizationMonitor(
                        plan.rule,
                        monitor_id=plan.monitor_id,
                        policy_id=compiled.pack_id,
                        policy_version=compiled.version,
                    )
                    monitor.initialize(eval_ctx)
                    decisions.append(monitor.evaluate_request(request, eval_ctx))

            if decisions:
                worst = max(decisions, key=lambda d: _DIRECTIVE_PRECEDENCE[d.directive])
                directive = worst.directive
                reason_code = worst.reason_code
                violated_policy_id = (
                    None if directive == GuardDirective.ALLOW else worst.violated_policy_id
                )
        except Exception:
            directive = GuardDirective.DENY
            reason_code = "GUARD_FAIL_CLOSED"
            violated_policy_id = "policy_resolution_or_monitor_error"

        return await self._finalize_guard_response(
            tenant=tenant,
            correlation_id=request.correlation_id,
            directive=directive,
            reason_code=reason_code,
            violated_policy_id=violated_policy_id,
            policy_version=policy_version,
            policy_bundle_sha=policy_bundle_sha,
            request_sha=request_sha,
            evaluated_at=evaluated_at,
            started=started,
            integration_mode=integration_mode,
            guard_kind="tool_guard",
        )

    async def evaluate_outreach_guard(
        self,
        request: OutreachGuardRequest,
        *,
        tenant: TenantContext,
        integration_mode: IntegrationMode = IntegrationMode.ENFORCE,
        legal_entity_type: str = "NBFC",
        regulatory_capacity: str = "LENDER",
        jurisdiction: str = "IN",
        product_type: str | None = None,
        allow_draft_for_local_eval: bool = False,
    ) -> GuardEvaluationResponse:
        """Evaluate an OutreachGuardRequest against DND, consent, and TIME_WINDOW rules."""
        started = time.perf_counter()
        evaluated_at = datetime.now(UTC)
        request_sha = _canonical_sha256(request.model_dump(mode="json"))
        correlation_id = make_ulid("corr")

        directive = GuardDirective.ALLOW
        reason_code = "OUTREACH_AUTHORIZED"
        violated_policy_id: str | None = None
        policy_version = "unresolved"
        policy_bundle_sha = "0" * 64

        try:
            key = PolicyResolutionKey(
                tenant_id=tenant.tenant_id,
                jurisdiction=jurisdiction,
                legal_entity_type=legal_entity_type,
                regulatory_capacity=regulatory_capacity,
                business_unit_id=request.business_unit_id,
                vertical=request.vertical,
                product_type=product_type,
                workflow_id=request.workflow_id,
                event_ts_utc=request.requested_at_utc,
            )
            compiled = await self._policy_service.resolve_for_call(
                tenant=tenant,
                key=key,
                allow_draft_for_local_eval=allow_draft_for_local_eval,
            )
            policy_version = compiled.version
            policy_bundle_sha = compiled.canonical_sha256

            if request.dnd_status is True:
                directive = GuardDirective.DENY
                reason_code = "DND_ACTIVE"
                violated_policy_id = compiled.pack_id
            elif request.consent_state in {ConsentState.REVOKED, ConsentState.MISSING}:
                directive = GuardDirective.DENY
                reason_code = f"CONSENT_{request.consent_state.value}"
                violated_policy_id = compiled.pack_id
            else:
                for plan in compiled.rule_plans:
                    if isinstance(plan.rule, TimeWindowRule):
                        monitor = TimeWindowMonitor(
                            plan.rule,
                            monitor_id=plan.monitor_id,
                            policy_id=compiled.pack_id,
                            policy_version=compiled.version,
                        )
                        monitor.initialize(
                            {
                                "consent.out_of_window_contact_authorized": (
                                    request.consent_state == ConsentState.VERIFIED
                                ),
                                "consent.proof_reference": request.consent_reference,
                            }
                        )
                        monitor.on_event(
                            MonitorEvent(
                                event_id=make_ulid("evt"),
                                event_type="OUTREACH_CHECK",
                                turn_index=0,
                                speaker=Speaker.SYSTEM,
                                occurred_at_utc=request.requested_at_utc,
                                payload={},
                            )
                        )
                        verdict = monitor.finalize()
                        if verdict.verdict == Verdict.VIOLATED:
                            directive = GuardDirective.DENY
                            reason_code = "OUTREACH_OUTSIDE_ALLOWED_TIME_WINDOW"
                            violated_policy_id = compiled.pack_id
                            break
        except Exception:
            directive = GuardDirective.DENY
            reason_code = "GUARD_FAIL_CLOSED"
            violated_policy_id = "policy_resolution_or_monitor_error"

        return await self._finalize_guard_response(
            tenant=tenant,
            correlation_id=correlation_id,
            directive=directive,
            reason_code=reason_code,
            violated_policy_id=violated_policy_id,
            policy_version=policy_version,
            policy_bundle_sha=policy_bundle_sha,
            request_sha=request_sha,
            evaluated_at=evaluated_at,
            started=started,
            integration_mode=integration_mode,
            guard_kind="outreach_guard",
        )

    async def _finalize_guard_response(
        self,
        *,
        tenant: TenantContext,
        correlation_id: str,
        directive: GuardDirective,
        reason_code: str,
        violated_policy_id: str | None,
        policy_version: str,
        policy_bundle_sha: str,
        request_sha: str,
        evaluated_at: datetime,
        started: float,
        integration_mode: IntegrationMode,
        guard_kind: str,
    ) -> GuardEvaluationResponse:
        decision_id = make_ulid("dec")
        latency_ms = max(0, int((time.perf_counter() - started) * 1000.0))
        sign_payload = json.dumps(
            {
                "decision_id": decision_id,
                "tenant_id": tenant.tenant_id,
                "directive": directive.value,
                "reason_code": reason_code,
                "policy_bundle_sha256": policy_bundle_sha,
                "request_sha256": request_sha,
                "evaluated_at_utc": evaluated_at.isoformat(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        raw_alg, signature = self._signer.sign_guard_decision(
            canonical_payload=sign_payload,
            key_id=self._key_id,
        )
        response = GuardEvaluationResponse(
            decision_id=decision_id,
            directive=directive,
            reason_code=reason_code,
            violated_policy_id=violated_policy_id,
            policy_version=policy_version,
            policy_bundle_sha256=policy_bundle_sha,
            request_sha256=request_sha,
            signature_algorithm=_normalize_sig_alg(raw_alg),
            key_id=self._key_id,
            signature=signature,
            expires_at_utc=evaluated_at + self._ttl,
            evaluated_at_utc=evaluated_at,
            latency_ms=latency_ms,
            integration_mode=integration_mode,
            enforcement_applied=(integration_mode != IntegrationMode.SHADOW),
            correlation_id=correlation_id,
        )
        await self._ledger.append_guard_decision(response, tenant=tenant)
        await self._telemetry.observe_histogram(
            name=f"yvap.{guard_kind}.latency_ms",
            value=float(latency_ms),
            labels={"directive": directive.value},
        )
        await self._telemetry.increment_counter(
            name=f"yvap.{guard_kind}.decisions_total",
            labels={"directive": directive.value, "reason_code": reason_code},
        )
        await self._telemetry.emit_span(
            TelemetryRecord(
                event_name=f"guard.{guard_kind}.evaluated",
                tenant_id=tenant.tenant_id,
                correlation_id=correlation_id,
                attributes={
                    "decision_id": decision_id,
                    "directive": directive.value,
                    "reason_code": reason_code,
                    "latency_ms": latency_ms,
                },
                occurred_at_utc=evaluated_at,
            )
        )
        return response

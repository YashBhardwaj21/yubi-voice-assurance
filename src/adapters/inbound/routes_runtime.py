"""Module 28: Hot, Warm, and Cold runtime FastAPI routes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request, status

from src.adapters.inbound.auth import (
    SchemaValidationError,
    authenticate_request,
    enforce_no_body_tenant_authority,
    require_idempotency_key,
)
from src.adapters.inbound.otel_adapter import ingest_otlp_traces
from src.domain.entities import (
    AuditAcceptedResponse,
    AuditQuery,
    CallSessionIngress,
    EventAcceptedResponse,
    GuardEvaluationResponse,
    OTelAcceptedResponse,
    OutreachGuardRequest,
    ReconciliationAcceptedResponse,
    ReconciliationTask,
    SoREventPayload,
    StreamEventIngress,
    ToolGuardRequest,
)
from src.domain.enums import AuditOutcome, AuditStatus, ReconciliationStatus, UserRole

if TYPE_CHECKING:
    from src.bootstrap.container import AppContainer


async def _read_json_body(request: Request, *, header_tenant_id: str) -> dict[str, Any]:
    raw_bytes = await request.body()
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SchemaValidationError("Malformed JSON request body") from exc
    if not isinstance(parsed, dict):
        raise SchemaValidationError("Request body must be a JSON object")
    enforce_no_body_tenant_authority(parsed, header_tenant_id)
    return parsed


def create_runtime_router(container: AppContainer) -> APIRouter:
    """Build APIRouter for Hot Path guard, Warm Path ingestion/audit, and Cold SoR reconcile."""
    router = APIRouter(prefix="/v1", tags=["runtime"])

    @router.post("/guard/outreach-check", response_model=GuardEvaluationResponse)
    async def outreach_check(request: Request) -> GuardEvaluationResponse:
        auth = authenticate_request(
            request,
            container,
            required_roles=(
                UserRole.PLATFORM_ENGINEER,
                UserRole.COMPLIANCE_OFFICER,
                UserRole.OPS_SUPERVISOR,
            ),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        allow_draft = request.headers.get("X-Allow-Draft-Policy", "").lower() == "true"
        req = OutreachGuardRequest.model_validate(body)
        return await container.guard_service.evaluate_outreach_guard(
            req,
            tenant=auth.tenant,
            legal_entity_type=request.headers.get("X-Legal-Entity-Type", "nbfc"),
            regulatory_capacity=request.headers.get("X-Regulatory-Capacity", "nbfc_lender"),
            jurisdiction=request.headers.get("X-Jurisdiction", "IN"),
            product_type=request.headers.get("X-Product-Type"),
            allow_draft_for_local_eval=allow_draft,
        )

    @router.post("/guard/tool-check", response_model=GuardEvaluationResponse)
    async def tool_check(request: Request) -> GuardEvaluationResponse:
        auth = authenticate_request(
            request,
            container,
            required_roles=(
                UserRole.PLATFORM_ENGINEER,
                UserRole.COMPLIANCE_OFFICER,
                UserRole.OPS_SUPERVISOR,
            ),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        allow_draft = request.headers.get("X-Allow-Draft-Policy", "").lower() == "true"
        req = ToolGuardRequest.model_validate(body)
        return await container.guard_service.evaluate_tool_guard(
            req,
            tenant=auth.tenant,
            legal_entity_type=request.headers.get("X-Legal-Entity-Type", "nbfc"),
            regulatory_capacity=request.headers.get("X-Regulatory-Capacity", "nbfc_lender"),
            jurisdiction=request.headers.get("X-Jurisdiction", "IN"),
            product_type=request.headers.get("X-Product-Type"),
            allow_draft_for_local_eval=allow_draft,
        )

    @router.post(
        "/calls/audit",
        response_model=AuditAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def ingest_and_audit_call(request: Request) -> AuditAcceptedResponse:
        auth = authenticate_request(
            request,
            container,
            required_roles=(
                UserRole.PLATFORM_ENGINEER,
                UserRole.COMPLIANCE_OFFICER,
                UserRole.OPS_SUPERVISOR,
            ),
        )
        idempotency_key = require_idempotency_key(request)
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        session = CallSessionIngress.model_validate(body)
        allow_draft = request.headers.get("X-Allow-Draft-Policy", "").lower() == "true"

        acceptance, _evidence = await container.ingestion_service.ingest_call_session(
            session,
            tenant=auth.tenant,
            idempotency_key=idempotency_key,
        )
        if acceptance.duplicate:
            existing, _ = await container.ledger.query_audits(
                tenant=auth.tenant,
                query=AuditQuery(workflow_id=session.workflow_id, limit=20, offset=0),
            )
            matching = [r for r in existing if r.call_id == session.call_id]
            if matching:
                rec = matching[0]
                return AuditAcceptedResponse(
                    audit_id=rec.audit_id,
                    call_id=rec.call_id,
                    lifecycle_status=rec.lifecycle_status,
                    aggregate_outcome=rec.aggregate_outcome,
                    accepted=True,
                    duplicate=True,
                    status_url=f"/v1/audits/{rec.audit_id}",
                    correlation_id=auth.correlation_id,
                    received_at_utc=datetime.now(UTC),
                )
            return AuditAcceptedResponse(
                audit_id="aud_01J00000000000000000000000",
                call_id=session.call_id,
                lifecycle_status=AuditStatus.PROVISIONAL,
                aggregate_outcome=AuditOutcome.REVIEW_REQUIRED,
                accepted=True,
                duplicate=True,
                status_url="/v1/audits",
                correlation_id=auth.correlation_id,
                received_at_utc=datetime.now(UTC),
            )

        record = await container.audit_service.audit_call(
            session,
            tenant=auth.tenant,
            legal_entity_type=request.headers.get("X-Legal-Entity-Type", "nbfc"),
            regulatory_capacity=request.headers.get("X-Regulatory-Capacity", "nbfc_lender"),
            jurisdiction=request.headers.get("X-Jurisdiction", "IN"),
            product_type=request.headers.get("X-Product-Type"),
            allow_draft_for_local_eval=allow_draft,
        )
        return AuditAcceptedResponse(
            audit_id=record.audit_id,
            call_id=record.call_id,
            lifecycle_status=record.lifecycle_status,
            aggregate_outcome=record.aggregate_outcome,
            accepted=True,
            duplicate=False,
            status_url=f"/v1/audits/{record.audit_id}",
            correlation_id=auth.correlation_id,
            received_at_utc=datetime.now(UTC),
        )

    @router.post(
        "/calls/events",
        response_model=EventAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def ingest_stream_event(request: Request) -> EventAcceptedResponse:
        auth = authenticate_request(
            request,
            container,
            required_roles=(
                UserRole.PLATFORM_ENGINEER,
                UserRole.COMPLIANCE_OFFICER,
                UserRole.OPS_SUPERVISOR,
            ),
        )
        idempotency_key = require_idempotency_key(request)
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        event = StreamEventIngress.model_validate(body)
        acceptance, _evidence = await container.ingestion_service.ingest_stream_event(
            event,
            tenant=auth.tenant,
            idempotency_key=idempotency_key,
        )
        return EventAcceptedResponse(
            event_id=event.event_id,
            call_id=event.call_id,
            accepted=acceptance.accepted,
            duplicate=acceptance.duplicate,
            inbox_status=acceptance.status,
            correlation_id=auth.correlation_id,
            received_at_utc=datetime.now(UTC),
        )

    @router.post(
        "/otel/traces",
        response_model=OTelAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def ingest_otel(request: Request) -> OTelAcceptedResponse:
        auth = authenticate_request(
            request,
            container,
            required_roles=(
                UserRole.PLATFORM_ENGINEER,
                UserRole.COMPLIANCE_OFFICER,
                UserRole.OPS_SUPERVISOR,
            ),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        return await ingest_otlp_traces(
            payload=body,
            tenant=auth.tenant,
            correlation_id=auth.correlation_id,
            ingestion_service=container.ingestion_service,
        )

    @router.post(
        "/outcomes/reconcile",
        response_model=ReconciliationAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def reconcile_outcome(request: Request) -> ReconciliationAcceptedResponse:
        auth = authenticate_request(
            request,
            container,
            required_roles=(
                UserRole.PLATFORM_ENGINEER,
                UserRole.COMPLIANCE_OFFICER,
                UserRole.RECON_ANALYST,
            ),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        sor_event = SoREventPayload.model_validate(body)
        container.sor_connector.register_outcome(
            tenant_id=auth.tenant.tenant_id,
            payload=sor_event,
        )

        rows = container.ledger._conn.execute(
            """
            SELECT payload_json FROM reconciliation_tasks
            WHERE tenant_id = ? AND call_id = ?
            ORDER BY task_id DESC
            """,
            (auth.tenant.tenant_id, sor_event.call_id),
        ).fetchall()

        matched_task_id: str | None = None
        recon_status = ReconciliationStatus.PENDING
        for row in rows:
            task = ReconciliationTask.model_validate_json(row["payload_json"])
            if task.source_system != sor_event.system_of_record:
                continue
            updated_task, _res, _alert = await container.reconciliation_service.reconcile_task(
                task,
                tenant=auth.tenant,
                sor_events=(sor_event,),
            )
            matched_task_id = updated_task.task_id
            recon_status = updated_task.status

        return ReconciliationAcceptedResponse(
            event_id=sor_event.event_id,
            accepted=True,
            duplicate=False,
            reconciliation_status=recon_status,
            task_id=matched_task_id,
            correlation_id=auth.correlation_id,
            received_at_utc=datetime.now(UTC),
        )

    return router

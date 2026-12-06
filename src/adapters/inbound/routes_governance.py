"""Module 29: Governance, audit, review, checkpoint, health, and metrics routes."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import Field

from src.adapters.inbound.auth import (
    ResourceNotFoundError,
    SchemaValidationError,
    authenticate_request,
    enforce_no_body_tenant_authority,
)
from src.application.policy_service import make_ulid
from src.domain.entities import (
    AuditDetailResponse,
    AuditHeader,
    AuditListItem,
    AuditQuery,
    CallAuditRecord,
    CallVolumeSummary,
    CheckpointManifest,
    DomainModel,
    HealthResponse,
    IntegrityMetadata,
    LedgerIntegrityError,
    OverviewResponse,
    OverviewWindow,
    PaginatedResponse,
    PolicyProvenance,
    PolicyRegistryItem,
    ReadyResponse,
    ReconciliationAlert,
    ReconciliationResolutionRecord,
    ReconciliationStateView,
    ReconciliationTask,
    RedactedCallSession,
    ReviewDecision,
    ReviewSubmissionRequest,
    ViolationSeverityCount,
)
from src.domain.enums import (
    AuditOutcome,
    ReconciliationResolutionCode,
    ReconciliationStatus,
    SeverityLevel,
    UserRole,
    Verdict,
)

if TYPE_CHECKING:
    from src.bootstrap.container import AppContainer


class CreateCheckpointRequest(DomainModel):
    partition_keys: tuple[str, ...] = Field(min_length=1)
    sequence_no: int = Field(default=1, ge=1)
    prev_checkpoint_hash: str | None = None


class VerifyCheckpointRequest(DomainModel):
    partition_key: str = Field(min_length=1)
    checkpoint: CheckpointManifest | None = None


class ResolveAlertRequest(DomainModel):
    resolution_code: ReconciliationResolutionCode
    reason: str = Field(min_length=1, max_length=2000)
    evidence_reference: str | None = None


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


def _severity_rank(sev: SeverityLevel) -> int:
    return {
        SeverityLevel.LOW: 1,
        SeverityLevel.MEDIUM: 2,
        SeverityLevel.HIGH: 3,
        SeverityLevel.CRITICAL: 4,
    }[sev]


def _to_audit_list_item(
    record: CallAuditRecord,
    *,
    pending_review: bool,
) -> AuditListItem:
    violated = [v for v in record.verdicts if v.verdict == Verdict.VIOLATED]
    highest = (
        max((v.severity for v in violated), key=_severity_rank) if violated else None
    )
    return AuditListItem(
        audit_id=record.audit_id,
        call_id=record.call_id,
        vertical=record.vertical,
        workflow_id=record.workflow_id,
        agent_id=record.agent_metadata.agent_id,
        agent_version=record.agent_metadata.agent_version,
        lifecycle_status=record.lifecycle_status,
        aggregate_outcome=record.aggregate_outcome,
        highest_severity=highest,
        violation_count=len(violated),
        pending_review=pending_review,
        reconciliation_status=record.reconciliation_status,
        created_at_utc=record.created_at_utc,
    )


def create_governance_router(container: AppContainer) -> APIRouter:
    """Build APIRouter for health, metrics, audits, reviews, reconciliation, and checkpoints."""
    router = APIRouter(tags=["governance"])

    @router.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="yubi-voice-assurance",
            timestamp_utc=datetime.now(UTC),
        )

    @router.get("/readyz", response_model=ReadyResponse)
    async def readyz() -> Response:
        checks: dict[str, Any] = {}
        policy_sha: str | None = None
        model_version: str | None = None
        all_ready = True

        try:
            if container.policy_repository is not None:
                checks["policy_repository"] = "ready"
        except Exception:
            checks["policy_repository"] = "not_ready"
            all_ready = False

        try:
            container.ledger._conn.execute("SELECT 1").fetchone()
            checks["sqlite_ledger"] = "ready"
        except Exception:
            checks["sqlite_ledger"] = "not_ready"
            all_ready = False

        if container.semantic_scorer is not None:
            try:
                model_version, _ = await container.semantic_scorer.get_model_version()
                checks["semantic_scorer"] = "ready"
            except Exception:
                checks["semantic_scorer"] = "not_ready"
                all_ready = False
        else:
            checks["semantic_scorer"] = "degraded"

        body = ReadyResponse(
            status="ready" if all_ready else "not_ready",
            checks=checks,
            policy_bundle_sha256=policy_sha,
            model_version=model_version,
            timestamp_utc=datetime.now(UTC),
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK if all_ready else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=body.model_dump(mode="json"),
        )

    @router.get("/metrics")
    async def metrics() -> Response:
        lines: list[str] = []
        for (name, labels), count in sorted(container.telemetry._counters.items()):
            metric_name = name.replace(".", "_")
            label_str = ",".join(f'{k}="{v}"' for k, v in labels)
            if label_str:
                lines.append(f"{metric_name}{{{label_str}}} {count}")
            else:
                lines.append(f"{metric_name} {count}")
        text = "\n".join(lines) + ("\n" if lines else "")
        return Response(
            content=text,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @router.get("/v1/overview", response_model=OverviewResponse)
    async def get_overview(request: Request) -> OverviewResponse:
        auth = authenticate_request(request, container)
        now = datetime.now(UTC)
        records, total = await container.ledger.query_audits(
            tenant=auth.tenant,
            query=AuditQuery(limit=200, offset=0),
        )
        reviews = await container.review_service.get_review_history(tenant=auth.tenant)
        reviewed_audit_ids = {r.audit_id for r in reviews}

        sev_counts: dict[SeverityLevel, int] = {s: 0 for s in SeverityLevel}
        pending_reviews = 0
        for rec in records:
            if (
                rec.aggregate_outcome in (AuditOutcome.REVIEW_REQUIRED, AuditOutcome.ALERT)
                and rec.audit_id not in reviewed_audit_ids
            ):
                pending_reviews += 1
            for v in rec.verdicts:
                if v.verdict == Verdict.VIOLATED:
                    sev_counts[v.severity] += 1

        pending_recon_row = container.ledger._conn.execute(
            "SELECT COUNT(*) AS cnt FROM reconciliation_tasks WHERE tenant_id = ? AND status = ?",
            (auth.tenant.tenant_id, ReconciliationStatus.PENDING.value),
        ).fetchone()
        pending_recon = int(pending_recon_row["cnt"]) if pending_recon_row else 0
        accounting = await container.ledger.get_accounting_snapshot(tenant=auth.tenant)

        return OverviewResponse(
            window=OverviewWindow(from_utc=now - timedelta(hours=24), to_utc=now),
            calls=CallVolumeSummary(
                total=total,
                audited=total,
                coverage_ratio=1.0 if total > 0 else 0.0,
            ),
            violations_by_severity=tuple(
                ViolationSeverityCount(severity=sev, count=cnt)
                for sev, cnt in sev_counts.items()
            ),
            pending_reviews=pending_reviews,
            pending_reconciliations=pending_recon,
            workflow_breakdown=(),
            event_accounting=accounting,
            generated_at_utc=now,
        )

    @router.get("/v1/audits", response_model=PaginatedResponse[AuditListItem])
    async def list_audits(
        request: Request,
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> PaginatedResponse[AuditListItem]:
        auth = authenticate_request(request, container)
        records, total = await container.ledger.query_audits(
            tenant=auth.tenant,
            query=AuditQuery(limit=limit, offset=offset),
        )
        reviews = await container.review_service.get_review_history(tenant=auth.tenant)
        reviewed_ids = {r.audit_id for r in reviews}
        items = [
            _to_audit_list_item(
                rec,
                pending_review=(
                    rec.aggregate_outcome in (AuditOutcome.REVIEW_REQUIRED, AuditOutcome.ALERT)
                    and rec.audit_id not in reviewed_ids
                ),
            )
            for rec in records
        ]
        return PaginatedResponse[AuditListItem](
            items=items,
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(items)) < total,
        )

    @router.get("/v1/audits/export")
    async def export_audits_jsonl(request: Request) -> Response:
        auth = authenticate_request(
            request,
            container,
            required_roles=(UserRole.COMPLIANCE_OFFICER, UserRole.EXTERNAL_AUDITOR),
        )
        data = await container.replay_gate_service.export_tenant_audit_jsonl(tenant=auth.tenant)
        return Response(content=data, media_type="application/x-ndjson")

    @router.get("/v1/audits/{audit_id}", response_model=AuditDetailResponse)
    async def get_audit_detail(request: Request, audit_id: str) -> AuditDetailResponse:
        auth = authenticate_request(request, container)
        record = await container.ledger.get_audit(tenant=auth.tenant, audit_id=audit_id)
        if record is None:
            raise ResourceNotFoundError(f"Audit {audit_id} not found")

        reviews = tuple(
            await container.review_service.get_review_history(
                tenant=auth.tenant, audit_id=audit_id
            )
        )
        task_rows = container.ledger._conn.execute(
            "SELECT payload_json FROM reconciliation_tasks WHERE tenant_id = ? AND audit_id = ?",
            (auth.tenant.tenant_id, audit_id),
        ).fetchall()
        tasks = tuple(ReconciliationTask.model_validate_json(r["payload_json"]) for r in task_rows)
        alert_rows = container.ledger._conn.execute(
            "SELECT payload_json FROM reconciliation_alerts WHERE tenant_id = ?",
            (auth.tenant.tenant_id,),
        ).fetchall()
        alerts = tuple(
            a
            for a in (
                ReconciliationAlert.model_validate_json(r["payload_json"]) for r in alert_rows
            )
            if a.audit_id == audit_id
        )

        return AuditDetailResponse(
            audit=AuditHeader(
                audit_id=record.audit_id,
                call_id=record.call_id,
                tenant_id=record.tenant_id,
                vertical=record.vertical,
                workflow_id=record.workflow_id,
                lifecycle_status=record.lifecycle_status,
                aggregate_outcome=record.aggregate_outcome,
                created_at_utc=record.created_at_utc,
            ),
            call_session=RedactedCallSession(
                started_at_utc=record.created_at_utc,
                ended_at_utc=record.finalized_at_utc,
                agent_metadata=record.agent_metadata,
                turns=(),
            ),
            verdicts=record.verdicts,
            tool_calls=(),
            reconciliation=ReconciliationStateView(
                tasks=tasks,
                alerts=alerts,
                overall_status=record.reconciliation_status,
            ),
            reviews=reviews,
            policy_provenance=PolicyProvenance(
                policy_ids=record.policy_ids,
                policy_versions=(record.rules_engine_version,),
                policy_bundle_sha256=record.policy_bundle_sha256,
                resolved_at_utc=record.created_at_utc,
            ),
            integrity_metadata=IntegrityMetadata(
                input_sha256=record.input_sha256,
                record_hash=record.record_hash,
                partition_key=record.partition_key,
                sequence_in_partition=record.sequence_in_partition,
                checkpoint_id=None,
                checkpoint_verified=False,
            ),
        )

    @router.get("/v1/reviews", response_model=PaginatedResponse[AuditListItem])
    async def list_reviews(
        request: Request,
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> PaginatedResponse[AuditListItem]:
        auth = authenticate_request(request, container)
        records, total = await container.review_service.list_review_queue(
            tenant=auth.tenant,
            query=AuditQuery(limit=limit, offset=offset),
        )
        items = [_to_audit_list_item(rec, pending_review=True) for rec in records]
        return PaginatedResponse[AuditListItem](
            items=items,
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(items)) < total,
        )

    @router.post(
        "/v1/audits/{audit_id}/review",
        response_model=ReviewDecision,
        status_code=status.HTTP_201_CREATED,
    )
    async def submit_review(request: Request, audit_id: str) -> ReviewDecision:
        auth = authenticate_request(
            request,
            container,
            required_roles=(UserRole.COMPLIANCE_OFFICER, UserRole.OPS_SUPERVISOR),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        export_to_golden = bool(body.pop("export_to_golden", False))
        req = ReviewSubmissionRequest.model_validate(body)
        return await container.review_service.submit_review(
            tenant=auth.tenant,
            audit_id=audit_id,
            request=req,
            export_to_golden=export_to_golden,
        )

    @router.get("/v1/reconciliation/alerts", response_model=PaginatedResponse[ReconciliationAlert])
    async def list_reconciliation_alerts(
        request: Request,
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> PaginatedResponse[ReconciliationAlert]:
        auth = authenticate_request(request, container)
        rows = container.ledger._conn.execute(
            """
            SELECT payload_json FROM reconciliation_alerts
            WHERE tenant_id = ?
            ORDER BY opened_at_utc DESC
            LIMIT ? OFFSET ?
            """,
            (auth.tenant.tenant_id, limit, offset),
        ).fetchall()
        total_row = container.ledger._conn.execute(
            "SELECT COUNT(*) AS cnt FROM reconciliation_alerts WHERE tenant_id = ?",
            (auth.tenant.tenant_id,),
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0
        alerts = [ReconciliationAlert.model_validate_json(r["payload_json"]) for r in rows]
        return PaginatedResponse[ReconciliationAlert](
            items=alerts,
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(alerts)) < total,
        )

    @router.post(
        "/v1/reconciliation/alerts/{alert_id}/resolve",
        response_model=ReconciliationResolutionRecord,
    )
    async def resolve_reconciliation_alert(
        request: Request, alert_id: str
    ) -> ReconciliationResolutionRecord:
        auth = authenticate_request(
            request,
            container,
            required_roles=(UserRole.COMPLIANCE_OFFICER, UserRole.RECON_ANALYST),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        req = ResolveAlertRequest.model_validate(body)
        row = container.ledger._conn.execute(
            "SELECT 1 FROM reconciliation_alerts WHERE tenant_id = ? AND alert_id = ?",
            (auth.tenant.tenant_id, alert_id),
        ).fetchone()
        if row is None:
            raise ResourceNotFoundError(f"Reconciliation alert {alert_id} not found")
        return ReconciliationResolutionRecord(
            resolution_id=make_ulid("res"),
            alert_id=alert_id,
            tenant_id=auth.tenant.tenant_id,
            resolution_code=req.resolution_code,
            reason=req.reason,
            evidence_reference=req.evidence_reference,
            resolved_by=auth.actor_id,
            created_at_utc=datetime.now(UTC),
        )

    @router.get("/v1/policies", response_model=list[PolicyRegistryItem])
    async def list_policies(request: Request) -> list[PolicyRegistryItem]:
        auth = authenticate_request(request, container)
        summaries = await container.policy_repository.list_bundles(tenant=auth.tenant)
        return [
            PolicyRegistryItem(
                pack_id=s.pack_id,
                policy_id=s.pack_id,
                version=s.version,
                vertical=s.vertical,
                jurisdiction=s.jurisdiction,
                effective_from_utc=s.effective_from_utc,
                effective_until_utc=s.effective_until_utc,
                approval_status="APPROVED" if s.approved else "DRAFT",
                bundle_sha256=s.bundle_sha256,
                source_reference=f"policies/{s.pack_id}",
            )
            for s in summaries
        ]

    @router.get("/v1/regression")
    async def get_regression_summary(request: Request) -> dict[str, Any]:
        authenticate_request(request, container)
        model_version: str | None = None
        model_sha: str | None = None
        if container.semantic_scorer is not None:
            model_version, model_sha = await container.semantic_scorer.get_model_version()
        return {
            "status": "ready" if model_version else "no_model_loaded",
            "model_version": model_version,
            "model_artifact_sha256": model_sha,
            "generated_at_utc": datetime.now(UTC).isoformat(),
        }

    @router.post(
        "/v1/checkpoints",
        response_model=CheckpointManifest,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_checkpoint(request: Request) -> CheckpointManifest:
        auth = authenticate_request(
            request,
            container,
            required_roles=(UserRole.PLATFORM_ENGINEER, UserRole.COMPLIANCE_OFFICER),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        req = CreateCheckpointRequest.model_validate(body)
        return await container.replay_gate_service.create_checkpoint(
            tenant=auth.tenant,
            partition_keys=req.partition_keys,
            sequence_no=req.sequence_no,
            prev_checkpoint_hash=req.prev_checkpoint_hash,
        )

    @router.post("/v1/checkpoints/verify")
    async def verify_checkpoint(request: Request) -> dict[str, Any]:
        auth = authenticate_request(
            request,
            container,
            required_roles=(
                UserRole.PLATFORM_ENGINEER,
                UserRole.COMPLIANCE_OFFICER,
                UserRole.EXTERNAL_AUDITOR,
            ),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        req = VerifyCheckpointRequest.model_validate(body)
        verified = await container.replay_gate_service.verify_partition_and_checkpoint(
            tenant=auth.tenant,
            partition_key=req.partition_key,
            checkpoint=req.checkpoint,
        )
        if not verified:
            raise LedgerIntegrityError(
                f"Ledger integrity or checkpoint verification failed for {req.partition_key}"
            )
        return {"verified": True, "partition_key": req.partition_key}

    @router.post("/v1/evidence/{evidence_reference}/shred")
    async def shred_evidence(request: Request, evidence_reference: str) -> dict[str, Any]:
        auth = authenticate_request(
            request,
            container,
            required_roles=(UserRole.COMPLIANCE_OFFICER,),
        )
        body = await _read_json_body(request, header_tenant_id=auth.tenant.tenant_id)
        reason = str(body.get("reason", "")).strip()
        if not reason:
            raise SchemaValidationError("Non-empty reason is required for crypto-shredding")
        await container.replay_gate_service.crypto_shred_evidence(
            tenant=auth.tenant,
            evidence_reference=evidence_reference,
            reason=reason,
        )
        return {"shredded": True, "evidence_reference": evidence_reference}

    return router

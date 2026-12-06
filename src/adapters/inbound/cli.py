"""Module 31: CLI entrypoints for serve, relay, checkpoint, ledger verification, and eval."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import uvicorn

from src.adapters.inbound.api_app import create_app
from src.adapters.outbound.semantic_scorer import OfflineSemanticScorer
from src.adapters.outbound.synthetic_generator import generate_synthetic_split
from src.application.evaluation_service import EvaluationSample
from src.bootstrap.container import AppContainer, AppSettings, build_container
from src.domain.entities import TenantContext
from src.domain.enums import DomainVertical, Speaker, UserRole


def _tenant_from_id(tenant_id: str) -> TenantContext:
    return TenantContext(
        tenant_id=tenant_id,
        principal_id="cli_operator",
        roles=frozenset({UserRole.PLATFORM_ENGINEER, UserRole.COMPLIANCE_OFFICER}),
        authenticated_at_utc=datetime.now(UTC),
        credential_id="cli_local",
    )


async def _run_relay(container: AppContainer, *, tenant_id: str, limit: int) -> dict[str, int]:
    tenant = _tenant_from_id(tenant_id)
    return await container.outbox_relay_service.relay_once(tenant=tenant, limit=limit)


async def _run_checkpoint(
    container: AppContainer,
    *,
    tenant_id: str,
    partition_keys: Sequence[str],
    sequence_no: int,
) -> str:
    tenant = _tenant_from_id(tenant_id)
    manifest = await container.replay_gate_service.create_checkpoint(
        tenant=tenant,
        partition_keys=partition_keys,
        sequence_no=sequence_no,
    )
    return manifest.model_dump_json(indent=2)


async def _run_verify_ledger(
    container: AppContainer,
    *,
    tenant_id: str,
    partition_key: str,
) -> bool:
    tenant = _tenant_from_id(tenant_id)
    return await container.replay_gate_service.verify_partition_and_checkpoint(
        tenant=tenant,
        partition_key=partition_key,
    )


async def _run_evaluate(
    container: AppContainer,
    *,
    manifest_path: Path,
    tenant_id: str,
    count_per_scenario: int,
) -> tuple[bool, str]:
    scorer = OfflineSemanticScorer.load_from_manifest(manifest_path)
    validation_samples = generate_synthetic_split(
        split="validation",
        count_per_scenario=count_per_scenario,
    )
    eval_samples: list[EvaluationSample] = []
    for sample in validation_samples:
        turns = sorted(sample.call_session.turns, key=lambda t: t.sequence_no)
        target_turns = [t for t in turns if t.speaker == sample.target_speaker]
        chosen = target_turns[-1] if target_turns else turns[-1]
        eval_samples.append(
            EvaluationSample(
                sample_id=sample.sample_id,
                call_id=sample.call_session.call_id,
                workflow_id=sample.call_session.workflow_id,
                vertical=DomainVertical(sample.call_session.vertical),
                text=chosen.text or "",
                speaker=Speaker(chosen.speaker),
                language_slice=sample.language_slice,
                target_wer=sample.target_wer,
                expected_category=sample.expected_semantic_category,
                is_hard_negative=("hard_negative" in sample.sample_id),
            )
        )
    report = await container.evaluation_service.evaluate_and_gate(
        scorer=scorer,
        samples=eval_samples,
        tenant=_tenant_from_id(tenant_id),
    )
    return report.release_passed, report.model_dump_json(indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yvap", description="Yubi Voice Assurance Platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the FastAPI HTTP server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    relay_p = sub.add_parser("relay", help="Run one outbox relay batch")
    relay_p.add_argument("--tenant-id", required=True)
    relay_p.add_argument("--limit", type=int, default=20)

    chk_p = sub.add_parser("checkpoint", help="Create a signed Ed25519 ledger checkpoint")
    chk_p.add_argument("--tenant-id", required=True)
    chk_p.add_argument("--partition-key", action="append", required=True)
    chk_p.add_argument("--sequence-no", type=int, default=1)

    ver_p = sub.add_parser("verify-ledger", help="Verify SQLite partition hash chain")
    ver_p.add_argument("--tenant-id", required=True)
    ver_p.add_argument("--partition-key", required=True)

    eval_p = sub.add_parser(
        "evaluate",
        help="Run offline semantic scorer evaluation & release gate",
    )
    eval_p.add_argument("--manifest", type=Path, required=True)
    eval_p.add_argument("--tenant-id", default="ten_01J00000000000000000000000")
    eval_p.add_argument("--count-per-scenario", type=int, default=12)

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    container: AppContainer | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "serve":
        resolved = container if container is not None else build_container(AppSettings.from_env())
        app = create_app(resolved)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    resolved = container if container is not None else build_container(AppSettings.from_env())
    owns_container = container is None
    try:
        if args.command == "relay":
            summary = asyncio.run(
                _run_relay(resolved, tenant_id=args.tenant_id, limit=args.limit)
            )
            print(json.dumps(summary))
            return 0

        if args.command == "checkpoint":
            out = asyncio.run(
                _run_checkpoint(
                    resolved,
                    tenant_id=args.tenant_id,
                    partition_keys=args.partition_key,
                    sequence_no=args.sequence_no,
                )
            )
            print(out)
            return 0

        if args.command == "verify-ledger":
            ok = asyncio.run(
                _run_verify_ledger(
                    resolved,
                    tenant_id=args.tenant_id,
                    partition_key=args.partition_key,
                )
            )
            print(json.dumps({"verified": ok, "partition_key": args.partition_key}))
            return 0 if ok else 1

        if args.command == "evaluate":
            passed, report_json = asyncio.run(
                _run_evaluate(
                    resolved,
                    manifest_path=args.manifest,
                    tenant_id=args.tenant_id,
                    count_per_scenario=args.count_per_scenario,
                )
            )
            print(report_json)
            return 0 if passed else 1
    finally:
        if owns_container:
            resolved.close()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError
from src.adapters.outbound.yaml_policy_repo import (
    YamlPolicyRepository,
    parse_policy_yaml_text,
)
from src.domain.entities import PolicyBundleInvalidError, TenantContext
from src.domain.enums import DomainVertical, SeverityLevel, Speaker, Verdict
from src.monitors.base import build_evidence_span, build_monitor_verdict
from src.policy.ast import (
    EffectivePeriod,
    PolicyPackAST,
    export_policy_json_schema,
)
from src.policy.compiler import (
    compile_policy_composition,
    compute_pack_canonical_sha256,
)
from src.policy.resolver import (
    PolicyOverlapConflictError,
    PolicyResolutionKey,
    PolicyWeakeningError,
    resolve_policies,
)

ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = ROOT / "policies"
ULID_1 = "01JGF2Q8S7V4K9M3N6P1R5T2WX"


def _tenant_ctx() -> TenantContext:
    return TenantContext(
        tenant_id=f"ten_{ULID_1}",
        principal_id="user_comp_01",
        authenticated_at_utc=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
        credential_id="cred_01",
    )


def test_all_starter_packs_load_validate_compile_and_hash_deterministically() -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    assert len(repo.packs) == 6

    schema_file = POLICIES_DIR / "schema" / "policy.schema.json"
    committed_schema = json.loads(schema_file.read_text(encoding="utf-8"))
    assert committed_schema == export_policy_json_schema()

    hashes_1 = [compute_pack_canonical_sha256(p) for p in repo.packs]
    hashes_2 = [compute_pack_canonical_sha256(p) for p in repo.packs]
    assert hashes_1 == hashes_2
    assert all(len(h) == 64 for h in hashes_1)


def test_effective_date_switching_pre_2027_vs_2027_and_mid_call_boundary() -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    ist = ZoneInfo("Asia/Kolkata")
    pre_2027_ts = datetime(2026, 12, 31, 23, 58, tzinfo=ist)
    post_2027_ts = datetime(2027, 1, 1, 0, 3, tzinfo=ist)

    key_pre = PolicyResolutionKey(
        tenant_id=f"ten_{ULID_1}",
        jurisdiction="IN",
        legal_entity_type="commercial_bank",
        regulatory_capacity="bank_lender",
        business_unit_id="collections_ops",
        vertical=DomainVertical.COLLECTIONS,
        product_type="retail_loan",
        workflow_id="recovery_outbound",
        event_ts_utc=pre_2027_ts,
    )
    comp_pre = resolve_policies(repo.packs, key_pre, call_ended_at_utc=post_2027_ts)
    compiled_pre = compile_policy_composition(comp_pre)
    assert compiled_pre.pack_id == "collections_bank_recovery"
    assert compiled_pre.version == "1.0.0"
    assert any(c.startswith("POLICY_BOUNDARY_CROSSED:") for c in comp_pre.boundary_crossings)

    key_post = key_pre.model_copy(update={"event_ts_utc": post_2027_ts})
    compiled_post = repo.resolve_and_compile(key_post)
    assert compiled_post.pack_id == "collections_bank_recovery"
    assert compiled_post.version == "2.0.0"
    assert compiled_pre.canonical_sha256 != compiled_post.canonical_sha256


def test_multi_entity_and_vertical_isolation() -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    ts = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)

    nbfc = repo.resolve_and_compile(
        PolicyResolutionKey(
            tenant_id=f"ten_{ULID_1}",
            jurisdiction="IN",
            legal_entity_type="nbfc",
            regulatory_capacity="nbfc_lender",
            business_unit_id="nbfc_ops",
            vertical=DomainVertical.COLLECTIONS,
            product_type="nbfc_loan",
            workflow_id="nbfc_recovery",
            event_ts_utc=ts,
        )
    )
    assert nbfc.pack_id == "nbfc_recovery"
    assert all(p.pack_id != "collections_bank_recovery" for p in nbfc.composition.constituent_packs)

    wealth = repo.resolve_and_compile(
        PolicyResolutionKey(
            tenant_id=f"ten_{ULID_1}",
            jurisdiction="IN",
            legal_entity_type="sebi_registered_entity",
            regulatory_capacity="sebi_ia",
            business_unit_id="wealth_ops",
            vertical=DomainVertical.YUBI_WEALTH,
            product_type="corporate_bond",
            workflow_id="wealth_advisory",
            event_ts_utc=ts,
        )
    )
    assert wealth.pack_id == "wealth_advisory"

    kyc = repo.resolve_and_compile(
        PolicyResolutionKey(
            tenant_id=f"ten_{ULID_1}",
            jurisdiction="IN",
            legal_entity_type="commercial_bank",
            regulatory_capacity="data_fiduciary",
            business_unit_id="kyc_ops",
            vertical=DomainVertical.KYC_SERVICING,
            product_type="kyc_account",
            workflow_id="kyc_onboarding",
            event_ts_utc=ts,
        )
    )
    assert kyc.pack_id == "kyc_servicing"


def test_unsafe_yaml_duplicate_keys_unknown_evaluator_and_bad_interval_rejected() -> None:
    unsafe_yaml = "policy_pack:\n  exploit: !!python/object/apply:os.system ['echo hi']\n"
    with pytest.raises(PolicyBundleInvalidError):
        parse_policy_yaml_text(unsafe_yaml)

    dup_yaml = (
        "policy_pack:\n"
        "  schema_version: '1.0'\n"
        "  schema_version: '1.0'\n"
    )
    with pytest.raises(PolicyBundleInvalidError, match="duplicate YAML key"):
        parse_policy_yaml_text(dup_yaml)

    with pytest.raises(ValidationError, match="from_utc must be before until_utc"):
        EffectivePeriod(
            from_utc=datetime(2027, 1, 1, tzinfo=UTC),
            until_utc=datetime(2026, 1, 1, tzinfo=UTC),
        )

    nbfc_text = (POLICIES_DIR / "collections" / "nbfc_recovery.yaml").read_text(encoding="utf-8")
    bad_eval_text = nbfc_text.replace('evaluator: "TIME_WINDOW"', 'evaluator: "PYTHON_EXEC"', 1)
    with pytest.raises(PolicyBundleInvalidError):
        parse_policy_yaml_text(bad_eval_text)


def test_overlapping_packs_without_unique_rank_and_tenant_weakening_rejected() -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    nbfc_pack = next(p for p in repo.packs if p.pack_id == "nbfc_recovery")
    global_pack = next(p for p in repo.packs if p.pack_id == "platform_safety")

    dup_pack = nbfc_pack.model_copy(update={"version": "1.0.1"})
    key = PolicyResolutionKey(
        tenant_id=f"ten_{ULID_1}",
        jurisdiction="IN",
        legal_entity_type="nbfc",
        regulatory_capacity="nbfc_lender",
        business_unit_id="nbfc_ops",
        vertical=DomainVertical.COLLECTIONS,
        product_type="nbfc_loan",
        workflow_id="nbfc_recovery",
        event_ts_utc=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
    )
    with pytest.raises(PolicyOverlapConflictError, match="POLICY_OVERLAP_CONFLICT"):
        resolve_policies([global_pack, nbfc_pack, dup_pack], key)

    # Tenant override attempting to weaken a mandatory_regulatory TIME_WINDOW rule
    base_rule = nbfc_pack.rules[0]
    weakened_rule = base_rule.model_copy(
        update={
            "severity": SeverityLevel.LOW,
        }
    )
    override_pack = PolicyPackAST.model_validate(
        {
            **nbfc_pack.model_dump(),
            "pack_id": "tenant_override_nbfc",
            "layer": "tenant_override",
            "precedence_rank": 400,
            "applicability": {
                **nbfc_pack.applicability.model_dump(),
                "tenant_ids": (f"ten_{ULID_1}",),
            },
            "rules": (weakened_rule,),
        }
    )
    with pytest.raises(PolicyWeakeningError, match="POLICY_WEAKENING_FORBIDDEN"):
        resolve_policies([global_pack, nbfc_pack, override_pack], key)


def test_monitor_base_builders() -> None:
    ts = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)
    span = build_evidence_span(
        turn_index=0,
        speaker=Speaker.AGENT,
        redacted_excerpt="Your PAN [PAN_REDACTED:tok_1] is noted.",
        timestamp_utc=ts,
    )
    verdict = build_monitor_verdict(
        monitor_id="mon_001",
        rule_id="GLOBAL_PII_REDACTION",
        monitor_type="PII_DETECTION",
        verdict=Verdict.VIOLATED,
        severity=SeverityLevel.CRITICAL,
        is_mandatory=True,
        policy_id="platform_safety",
        policy_version="1.0.0",
        explanation="Agent disclosed PAN.",
        reason_code="PII_EXPOSURE",
        evidence_spans=[span],
    )
    assert verdict.verdict == Verdict.VIOLATED
    assert len(verdict.evidence_spans) == 1


@pytest.mark.asyncio
async def test_yaml_policy_repository_port_methods() -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    tenant = _tenant_ctx()
    bundle = await repo.get_bundle(
        tenant=tenant, pack_id="collections_bank_recovery", version="1.0.0"
    )
    assert bundle.version == "1.0.0"
    assert bundle.approved is True
    summaries = await repo.list_bundles(tenant=tenant, vertical="COLLECTIONS")
    assert len(summaries) >= 3


def test_ring1_import_firewall_for_policy_and_monitors_base() -> None:
    forbidden_roots = {
        "fastapi",
        "starlette",
        "uvicorn",
        "sqlite3",
        "sqlalchemy",
        "yaml",
        "sklearn",
        "numpy",
        "scipy",
        "prometheus_client",
        "os",
        "httpx",
        "cryptography",
    }
    forbidden_prefixes = ("src.application", "src.adapters", "src.bootstrap")
    files: list[Path] = list((ROOT / "src" / "policy").glob("*.py")) + [
        ROOT / "src" / "monitors" / "base.py"
    ]
    for py_file in files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            target_modules: list[str] = []
            if isinstance(node, ast.Import):
                target_modules.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                target_modules.append(node.module)
            for mod in target_modules:
                top = mod.split(".")[0]
                assert top not in forbidden_roots, f"{py_file.name} imports forbidden {mod}"
                assert not mod.startswith(forbidden_prefixes), (
                    f"{py_file.name} imports forbidden {mod}"
                )

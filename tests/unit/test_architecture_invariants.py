from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

APPROVED_40_MODULES: frozenset[str] = frozenset(
    {
        "src/domain/enums.py",
        "src/domain/entities.py",
        "src/domain/ports.py",
        "src/domain/normalizer.py",
        "src/domain/pii.py",
        "src/policy/ast.py",
        "src/policy/resolver.py",
        "src/policy/compiler.py",
        "src/monitors/base.py",
        "src/monitors/temporal_fsm.py",
        "src/monitors/financial.py",
        "src/monitors/security_privacy.py",
        "src/monitors/acoustic.py",
        "src/monitors/execution.py",
        "src/monitors/reconciliation.py",
        "src/decision/aggregator.py",
        "src/application/policy_service.py",
        "src/application/guard_service.py",
        "src/application/ingestion_service.py",
        "src/application/audit_service.py",
        "src/application/reconciliation_service.py",
        "src/application/review_service.py",
        "src/application/replay_gate_service.py",
        "src/application/outbox_relay.py",
        "src/application/evaluation_service.py",
        "src/adapters/inbound/api_app.py",
        "src/adapters/inbound/auth.py",
        "src/adapters/inbound/routes_runtime.py",
        "src/adapters/inbound/routes_governance.py",
        "src/adapters/inbound/otel_adapter.py",
        "src/adapters/inbound/cli.py",
        "src/adapters/outbound/sqlite_ledger.py",
        "src/adapters/outbound/yaml_policy_repo.py",
        "src/adapters/outbound/crypto_signer.py",
        "src/adapters/outbound/semantic_scorer.py",
        "src/adapters/outbound/onnx_semantic_scorer.py",
        "src/adapters/outbound/synthetic_generator.py",
        "src/adapters/outbound/local_bus.py",
        "src/adapters/outbound/mock_sor.py",
        "src/adapters/outbound/observability.py",
        "src/bootstrap/container.py",
    }
)

FORBIDDEN_RING12_ROOTS: frozenset[str] = frozenset(
    {
        "fastapi",
        "starlette",
        "uvicorn",
        "sqlite3",
        "sqlalchemy",
        "yaml",
        "sklearn",
        "scipy",
        "numpy",
        "httpx",
        "requests",
        "prometheus_client",
        "cryptography",
        "os",
    }
)
FORBIDDEN_RING12_PREFIXES = ("src.adapters", "src.bootstrap")


def test_ring1_and_ring2_ast_import_and_env_firewall() -> None:
    ring_dirs = [
        ROOT / "src" / "domain",
        ROOT / "src" / "policy",
        ROOT / "src" / "monitors",
        ROOT / "src" / "decision",
        ROOT / "src" / "application",
    ]
    for ring_dir in ring_dirs:
        if not ring_dir.is_dir():
            continue
        for py_file in ring_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in FORBIDDEN_RING12_ROOTS, (
                            f"{py_file} imports forbidden {alias.name}"
                        )
                        assert not alias.name.startswith(FORBIDDEN_RING12_PREFIXES), (
                            f"{py_file} imports forbidden {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in FORBIDDEN_RING12_ROOTS, (
                        f"{py_file} imports forbidden {node.module}"
                    )
                    assert not node.module.startswith(FORBIDDEN_RING12_PREFIXES), (
                        f"{py_file} imports forbidden {node.module}"
                    )
                elif isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv"}:
                    raise AssertionError(f"{py_file} accesses env attribute {node.attr}")


def test_monetary_decimal_only_ast_check() -> None:
    for rel in ("src/domain/normalizer.py", "src/monitors/financial.py"):
        py_file = ROOT / rel
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "float", f"{rel} must not call float()"
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                raise AssertionError(f"{rel} contains float literal {node.value!r}")


def test_zero_leakage_repo_hygiene() -> None:
    twelve_digit_re = re.compile(r"(?<!\d)[2-9]\d{11}(?!\d)")
    secret_re = re.compile(
        r"(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA|EC|PRIVATE) KEY-----)"
    )

    scan_paths: list[Path] = [ROOT / ".env.example"]
    for folder in ("src", "policies", "tests"):
        base = ROOT / folder
        if base.is_dir():
            for p in base.rglob("*"):
                if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".json"}:
                    if "src/ui" in p.as_posix():
                        continue
                    scan_paths.append(p)

    for path in scan_paths:
        text = path.read_text(encoding="utf-8")
        assert not secret_re.search(text), f"Potential secret material in {path}"
        # Allow 11-digit prefix in programmatic Verhoeff test generator, forbid 12-digit literals
        assert not twelve_digit_re.search(text), f"Hardcoded 12-digit ID literal in {path}"


def test_forty_module_map_compliance() -> None:
    src_dir = ROOT / "src"
    for py_file in src_dir.rglob("*.py"):
        rel = py_file.relative_to(ROOT).as_posix()
        if rel.startswith("src/ui/") or py_file.name == "__init__.py":
            continue
        assert rel in APPROVED_40_MODULES, f"Unapproved module outside 40-module map: {rel}"

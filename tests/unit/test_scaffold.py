from __future__ import annotations

import re
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def test_required_root_files_and_directories_exist() -> None:
    required_files = [
        "README.md",
        "SUBMISSION.md",
        "Dockerfile",
        ".dockerignore",
        ".env.example",
        ".gitignore",
        "Makefile",
        "pyproject.toml",
        "uv.lock",
    ]
    for rel in required_files:
        assert (ROOT / rel).is_file(), f"Missing required root file: {rel}"

    assert (ROOT / "AGENTS.md").is_file() or (ROOT / "docs" / "AGENTS.md").is_file(), (
        "Missing AGENTS.md (at root or docs/AGENTS.md)"
    )

    required_dirs = ["docs", "policies", "data", "src", "tests", "artifacts"]
    for rel in required_dirs:
        assert (ROOT / rel).is_dir(), f"Missing required directory: {rel}"


def test_dockerfile_security_and_pinning() -> None:
    content = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    from_lines = [line.strip() for line in content.splitlines() if line.strip().startswith("FROM ")]
    assert len(from_lines) == 2, f"Expected 2-stage Dockerfile, found {len(from_lines)} FROM lines"
    for line in from_lines:
        assert "@sha256:" in line, f"FROM line is not digest-pinned: {line}"
        assert ":latest" not in line, f"FROM line must not use :latest: {line}"
        assert "<" not in line and ">" not in line, f"Unresolved placeholder in FROM: {line}"

    assert "ghcr.io/astral-sh/uv:" in content and "@sha256:" in content
    assert "--no-build" in content
    assert "uv sync --locked --no-dev" in content
    assert "--no-editable" in content
    assert "TZ=UTC" in content
    assert "USER 10001:10001" in content
    assert "--gid 10001" in content and "--uid 10001" in content
    assert "/app/artifacts" in content and "/app/runtime_state" in content
    assert "chmod -R a-w /app/src /app/.venv" in content


def test_env_example_has_placeholders_only() -> None:
    content = (ROOT / ".env.example").read_text(encoding="utf-8")
    env_map: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, val = line.partition("=")
        env_map[key] = val

    for secret_key in ("YVAP_HMAC_SECRET", "YVAP_PII_PEPPER", "YVAP_VAULT_KEY"):
        val = env_map.get(secret_key, "")
        assert val.startswith("<GENERATE_") and val.endswith(">"), (
            f"{secret_key} must be a <GENERATE_...> placeholder, got: {val!r}"
        )

    assert env_map.get("YVAP_KMS_KEY_ARN") == ""
    assert env_map.get("YVAP_API_KEYS_JSON") == "{}"
    assert env_map.get("YVAP_PROFILE") == "local"
    assert env_map.get("YVAP_INTEGRATION_MODE") == "SHADOW"


def test_ignore_files_exclude_sensitive_and_generated_paths() -> None:
    required_patterns = [
        ".env",
        "*.db",
        "runtime_state/",
        "*.pem",
        "*.key",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "artifacts/*",
    ]
    for ignore_file in (".gitignore", ".dockerignore"):
        text = (ROOT / ignore_file).read_text(encoding="utf-8")
        for pat in required_patterns:
            assert pat in text, f"{ignore_file} missing exclusion pattern: {pat}"


def test_makefile_defines_four_mandatory_targets() -> None:
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("run", "test", "benchmark", "release-check"):
        assert re.search(rf"^{re.escape(target)}\s*:", text, re.MULTILINE), (
            f"Makefile missing target: {target}"
        )


def test_zoneinfo_asia_kolkata_resolves() -> None:
    ist = ZoneInfo("Asia/Kolkata")
    assert ist.key == "Asia/Kolkata"

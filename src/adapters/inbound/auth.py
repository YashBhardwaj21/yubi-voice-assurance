"""Module 27: Tenant authentication, RBAC role enforcement, and header authority."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fastapi import Request

from src.application.policy_service import make_ulid
from src.domain.entities import DomainError, TenantContext
from src.domain.enums import UserRole

if TYPE_CHECKING:
    from src.bootstrap.container import AppContainer

_TENANT_ID_RE = re.compile(r"^ten_[0-9A-HJKMNP-TV-Z]{26}$")
_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
_CORRELATION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")


class UnauthenticatedError(DomainError):
    code = "UNAUTHENTICATED"


class ForbiddenError(DomainError):
    code = "FORBIDDEN"


class TenantMismatchError(DomainError):
    code = "TENANT_MISMATCH"


class TenantContextInBodyForbiddenError(DomainError):
    code = "TENANT_CONTEXT_IN_BODY_FORBIDDEN"


class SchemaValidationError(DomainError):
    code = "SCHEMA_VALIDATION_FAILED"


class ResourceNotFoundError(DomainError):
    code = "RESOURCE_NOT_FOUND"


@dataclass(frozen=True)
class AuthContext:
    """Authenticated request context derived strictly from headers/tokens, never body."""

    tenant: TenantContext
    actor_id: str
    roles: tuple[UserRole, ...]
    correlation_id: str


def _parse_roles_header(raw: str | None) -> tuple[UserRole, ...]:
    if not raw or not raw.strip():
        return (
            UserRole.COMPLIANCE_OFFICER,
            UserRole.OPS_SUPERVISOR,
            UserRole.RECON_ANALYST,
            UserRole.PLATFORM_ENGINEER,
        )
    parsed: list[UserRole] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        try:
            parsed.append(UserRole(token))
        except ValueError as exc:
            raise ForbiddenError(f"Unsupported role: {token}") from exc
    if not parsed:
        raise ForbiddenError("No valid roles provided")
    return tuple(parsed)


def _extract_bearer_or_api_key(request: Request) -> str | None:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:].strip()
    api_key = request.headers.get("X-API-Key")
    return api_key.strip() if api_key else None


def authenticate_request(
    request: Request,
    container: AppContainer,
    *,
    required_roles: tuple[UserRole, ...] = (),
) -> AuthContext:
    """Validate tenant header, optional API key/bearer token, and RBAC roles."""
    tenant_id = request.headers.get("X-Tenant-ID", "").strip()
    if not tenant_id:
        raise UnauthenticatedError("Missing required X-Tenant-ID header")
    if not _TENANT_ID_RE.match(tenant_id):
        raise UnauthenticatedError("Invalid X-Tenant-ID format")

    cfg = container.settings
    token = _extract_bearer_or_api_key(request)
    if cfg.require_auth_token or (cfg.api_keys and token is not None):
        if not token or token not in cfg.api_keys:
            raise UnauthenticatedError("Invalid or missing authentication credential")
        token_tenant_id, role_strs = cfg.api_keys[token]
        if token_tenant_id != tenant_id:
            raise TenantMismatchError("Credential tenant does not match X-Tenant-ID header")
        roles = tuple(UserRole(r) for r in role_strs)
    else:
        roles = _parse_roles_header(request.headers.get("X-User-Role"))

    if required_roles and not any(role in required_roles for role in roles):
        raise ForbiddenError("Caller role is not authorized for this endpoint")

    corr = request.headers.get("X-Correlation-ID", "").strip()
    if not corr or not _CORRELATION_ID_RE.match(corr):
        corr = make_ulid("corr")

    actor_id = request.headers.get("X-User-ID", "").strip() or "api_caller"
    cred_id = request.headers.get("X-Credential-ID", "").strip() or "header_dev_cred"
    tenant_ctx = TenantContext(
        tenant_id=tenant_id,
        principal_id=actor_id,
        roles=frozenset(roles),
        authenticated_at_utc=datetime.now(UTC),
        credential_id=cred_id,
    )
    return AuthContext(
        tenant=tenant_ctx,
        actor_id=actor_id,
        roles=roles,
        correlation_id=corr,
    )


def enforce_no_body_tenant_authority(payload: Any, header_tenant_id: str) -> None:
    """Reject any request body that supplies tenant_id (403 on mismatch, 422 on match)."""
    if isinstance(payload, dict):
        if "tenant_id" in payload:
            body_tid = str(payload["tenant_id"])
            if body_tid != header_tenant_id:
                raise TenantMismatchError("Request body tenant_id does not match X-Tenant-ID")
            raise TenantContextInBodyForbiddenError(
                "tenant_id must not be supplied in request body"
            )
        for val in payload.values():
            if isinstance(val, (dict, list)):
                enforce_no_body_tenant_authority(val, header_tenant_id)
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, (dict, list)):
                enforce_no_body_tenant_authority(item, header_tenant_id)


def require_idempotency_key(request: Request) -> str:
    """Extract and validate the required Idempotency-Key HTTP header."""
    key = request.headers.get("Idempotency-Key", "").strip()
    if not key or not _IDEMPOTENCY_KEY_RE.match(key):
        raise SchemaValidationError("Missing or invalid Idempotency-Key header")
    return key

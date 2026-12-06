"""Module 26: FastAPI application factory, security middleware, and zero-PII error mapping."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from src.adapters.inbound.routes_governance import create_governance_router
from src.adapters.inbound.routes_runtime import create_runtime_router
from src.application.policy_service import make_ulid
from src.bootstrap.container import AppContainer, build_container
from src.domain.entities import DomainError, ErrorResponse, FieldError
from src.domain.enums import ErrorCode
from src.domain.pii import detect_pii_in_text, redact_text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from starlette.responses import Response

_ERROR_STATUS_MAP: dict[str, int] = {
    ErrorCode.UNAUTHENTICATED.value: status.HTTP_401_UNAUTHORIZED,
    ErrorCode.FORBIDDEN.value: status.HTTP_403_FORBIDDEN,
    ErrorCode.TENANT_MISMATCH.value: status.HTTP_403_FORBIDDEN,
    ErrorCode.RESOURCE_NOT_FOUND.value: status.HTTP_404_NOT_FOUND,
    ErrorCode.IDEMPOTENCY_CONFLICT.value: status.HTTP_409_CONFLICT,
    ErrorCode.RESOURCE_CONFLICT.value: status.HTTP_409_CONFLICT,
    ErrorCode.POLICY_NOT_APPROVED.value: status.HTTP_409_CONFLICT,
    ErrorCode.PAYLOAD_TOO_LARGE.value: status.HTTP_413_CONTENT_TOO_LARGE,
    ErrorCode.UNSUPPORTED_MEDIA_TYPE.value: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    ErrorCode.MALFORMED_JSON.value: status.HTTP_400_BAD_REQUEST,
    ErrorCode.SCHEMA_VALIDATION_FAILED.value: status.HTTP_422_UNPROCESSABLE_ENTITY,
    ErrorCode.INVALID_TIMESTAMP_NAIVE.value: status.HTTP_422_UNPROCESSABLE_ENTITY,
    ErrorCode.INVALID_TIMESTAMP.value: status.HTTP_422_UNPROCESSABLE_ENTITY,
    ErrorCode.FLOAT_NOT_ALLOWED.value: status.HTTP_422_UNPROCESSABLE_ENTITY,
    ErrorCode.UNSUPPORTED_SCHEMA_VERSION.value: status.HTTP_422_UNPROCESSABLE_ENTITY,
    ErrorCode.POLICY_RESOLUTION_FAILED.value: status.HTTP_422_UNPROCESSABLE_ENTITY,
    ErrorCode.POLICY_BUNDLE_INVALID.value: status.HTTP_422_UNPROCESSABLE_ENTITY,
    ErrorCode.TENANT_CONTEXT_IN_BODY_FORBIDDEN.value: status.HTTP_422_UNPROCESSABLE_ENTITY,
    ErrorCode.QUEUE_BACKPRESSURE.value: status.HTTP_429_TOO_MANY_REQUESTS,
    ErrorCode.RATE_LIMITED.value: status.HTTP_429_TOO_MANY_REQUESTS,
    ErrorCode.DEPENDENCY_UNAVAILABLE.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.LEDGER_INTEGRITY_ERROR.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.POLICY_SNAPSHOT_UNAVAILABLE.value: status.HTTP_503_SERVICE_UNAVAILABLE,
}


def _scrub_pii(text: str) -> str:
    findings = detect_pii_in_text(text)
    if not findings:
        return text
    return redact_text(text, findings, lambda _cls, _val: "redacted")


def _correlation_id(request: Request) -> str:
    raw = request.headers.get("X-Correlation-ID", "").strip()
    return raw if len(raw) >= 8 else make_ulid("corr")


def _to_error_code(raw: str) -> ErrorCode:
    try:
        return ErrorCode(raw)
    except ValueError:
        return ErrorCode.INTERNAL_ERROR


def _error_json_response(
    *,
    status_code: int,
    error_code: ErrorCode,
    message: str,
    correlation_id: str,
    field_errors: list[FieldError] | None = None,
) -> JSONResponse:
    safe_message = _scrub_pii(message)[:1000] or "Request error"
    payload = ErrorResponse(
        error_code=error_code,
        message=safe_message,
        correlation_id=correlation_id,
        timestamp_utc=datetime.now(UTC),
        field_errors=field_errors or [],
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create and configure the FastAPI application with security headers and error mapping."""
    resolved_container = container if container is not None else build_container()
    app = FastAPI(
        title="Yubi Voice Assurance Platform",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        telemetry={
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
        },
    )
    app.state.container = resolved_container

    @app.middleware("http")
    async def security_and_size_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        content_len = request.headers.get("Content-Length")
        if content_len is not None:
            try:
                if int(content_len) > resolved_container.settings.max_payload_bytes:
                    return _error_json_response(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        error_code=ErrorCode.PAYLOAD_TOO_LARGE,
                        message="Request payload exceeds maximum allowed size",
                        correlation_id=_correlation_id(request),
                    )
            except ValueError:
                pass

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; frame-ancestors 'none'"
        )
        return response

    @app.exception_handler(DomainError)
    async def handle_domain_error(request: Request, exc: DomainError) -> JSONResponse:
        err_code = _to_error_code(exc.code)
        http_status = _ERROR_STATUS_MAP.get(err_code.value, status.HTTP_500_INTERNAL_SERVER_ERROR)
        return _error_json_response(
            status_code=http_status,
            error_code=err_code,
            message=str(exc) or err_code.value,
            correlation_id=_correlation_id(request),
        )

    def _build_validation_response(
        request: Request, errors: list[Any]
    ) -> JSONResponse:
        field_errors: list[FieldError] = []
        top_code = ErrorCode.SCHEMA_VALIDATION_FAILED
        for err in errors[:20]:
            msg = _scrub_pii(str(err.get("msg", "validation error")))[:500]
            if "INVALID_TIMESTAMP_NAIVE" in msg:
                top_code = ErrorCode.INVALID_TIMESTAMP_NAIVE
            elif "INVALID_TIMESTAMP" in msg and top_code == ErrorCode.SCHEMA_VALIDATION_FAILED:
                top_code = ErrorCode.INVALID_TIMESTAMP
            elif "FLOAT_NOT_ALLOWED" in msg and top_code == ErrorCode.SCHEMA_VALIDATION_FAILED:
                top_code = ErrorCode.FLOAT_NOT_ALLOWED
            loc = tuple(
                part for part in err.get("loc", ()) if isinstance(part, (str, int))
            )
            field_errors.append(
                FieldError(
                    location=loc,
                    code=str(err.get("type", "value_error"))[:128],
                    message=msg or "validation error",
                )
            )
        return _error_json_response(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code=top_code,
            message="Request schema validation failed",
            correlation_id=_correlation_id(request),
            field_errors=field_errors,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _build_validation_response(request, list(exc.errors()))

    @app.exception_handler(ValidationError)
    async def handle_pydantic_validation(request: Request, exc: ValidationError) -> JSONResponse:
        return _build_validation_response(request, list(exc.errors()))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        _ = exc
        return _error_json_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code=ErrorCode.INTERNAL_ERROR,
            message="Internal server error",
            correlation_id=_correlation_id(request),
        )

    app.include_router(create_governance_router(resolved_container))
    app.include_router(create_runtime_router(resolved_container))

    ui_dir = resolved_container.settings.ui_dir
    if ui_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app

import hmac
import ipaddress
import json
from typing import Any


LOOPBACK_CLIENTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    cleaned = host.strip().lower()
    if cleaned in LOOPBACK_CLIENTS:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def is_token_authorized(
    provided_token: str | None,
    expected_token: str | None,
) -> bool:
    """Constant-time validation of a provided API token against the expected token."""
    if not expected_token or not provided_token:
        return False
    return hmac.compare_digest(provided_token.strip(), expected_token)


def extract_token_from_mapping(headers: Any) -> str | None:
    """Extract Bearer or X-LEON-API-Key token from a FastAPI/Starlette Headers mapping."""
    auth_header = headers.get("authorization")
    if isinstance(auth_header, str):
        raw = auth_header.strip()
        if raw.lower().startswith("bearer "):
            return raw[7:].strip() or None
    api_key = headers.get("x-leon-api-key")
    if isinstance(api_key, str):
        return api_key.strip() or None
    return None


class _RequestBodyTooLargeError(Exception):
    pass


async def _send_json_error(
    send: Any,
    *,
    status_code: int,
    detail: str,
) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"x-content-type-options", b"nosniff"),
                (b"x-frame-options", b"DENY"),
                (b"cache-control", b"no-store"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class RequestSizeLimitMiddleware:
    """Pure ASGI middleware enforcing a strict maximum HTTP request body size."""

    def __init__(self, app: Any, *, max_body_bytes: int | None = None) -> None:
        self.app = app
        self._explicit_limit = max_body_bytes

    def _resolve_limit(self, scope: dict[str, Any]) -> int:
        if self._explicit_limit is not None:
            return self._explicit_limit
        app_obj = scope.get("app")
        settings = getattr(getattr(app_obj, "state", None), "settings", None)
        if settings is not None and hasattr(settings, "max_request_body_bytes"):
            return int(settings.max_request_body_bytes)
        return 16 * 1024 * 1024

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        limit = self._resolve_limit(scope)
        for header_name, header_val in scope.get("headers", ()):
            if header_name.lower() == b"content-length":
                try:
                    declared = int(header_val.decode("ascii").strip())
                except ValueError:
                    await _send_json_error(
                        send,
                        status_code=400,
                        detail="Invalid Content-Length header",
                    )
                    return
                if declared > limit:
                    await _send_json_error(
                        send,
                        status_code=413,
                        detail=(
                            f"Request body exceeds maximum allowed size "
                            f"of {limit} bytes"
                        ),
                    )
                    return

        received_bytes = 0
        response_started = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received_bytes
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > limit:
                    raise _RequestBodyTooLargeError()
            return message

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _RequestBodyTooLargeError:
            if not response_started:
                await _send_json_error(
                    send,
                    status_code=413,
                    detail=(
                        f"Request body exceeds maximum allowed size "
                        f"of {limit} bytes"
                    ),
                )


class APIAccessControlMiddleware:
    """Enforces loopback-only default access, optional/LAN API token auth, and security headers."""

    PUBLIC_PATHS = frozenset({"/", "/health"})

    def __init__(self, app: Any) -> None:
        self.app = app

    @staticmethod
    def _extract_token(scope: dict[str, Any]) -> str | None:
        for header_name, header_val in scope.get("headers", ()):
            lower_name = header_name.lower()
            if lower_name == b"authorization":
                raw = header_val.decode("latin-1").strip()
                if raw.lower().startswith("bearer "):
                    return raw[7:].strip()
            elif lower_name == b"x-leon-api-key":
                return header_val.decode("latin-1").strip()
        return None

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        app_obj = scope.get("app")
        settings = getattr(getattr(app_obj, "state", None), "settings", None)
        allow_lan = bool(getattr(settings, "allow_lan_access", False))
        expected_token = getattr(settings, "api_auth_token", None)

        client = scope.get("client")
        client_host = client[0] if client else None

        # 1. Block non-loopback callers unless LAN access was explicitly enabled
        if not allow_lan and not is_loopback_host(client_host):
            await _send_json_error(
                send,
                status_code=403,
                detail="Direct LAN access to LEON API is disabled by default",
            )
            return

        # 2. Enforce bearer / API key auth whenever configured (mandatory for LAN)
        path = scope.get("path", "")
        provided = self._extract_token(scope)
        authenticated = (
            is_token_authorized(provided, expected_token)
            if expected_token
            else (not allow_lan)
        )
        scope.setdefault("state", {})["api_authenticated"] = authenticated

        if expected_token and path not in self.PUBLIC_PATHS:
            if not authenticated:
                await _send_json_error(
                    send,
                    status_code=401,
                    detail="Invalid or missing LEON API authentication token",
                )
                return
        elif allow_lan and not expected_token and path not in self.PUBLIC_PATHS:
            await _send_json_error(
                send,
                status_code=503,
                detail="LAN access requires LEON_API_TOKEN to be configured",
            )
            return

        # 3. Inject defensive security headers on every HTTP response
        async def send_with_security_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {k.lower() for k, _ in headers}
                defaults = (
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"cache-control", b"no-store"),
                )
                for key, val in defaults:
                    if key not in existing:
                        headers.append((key, val))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_security_headers)

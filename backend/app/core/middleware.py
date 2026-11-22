from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
)
_API_CSP_HEADER = (
    "Content-Security-Policy",
    "default-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
)
_DOCS_PATHS = ("/docs", "/docs/oauth2-redirect", "/redoc")


class SecurityHeadersMiddleware:
    """Pure ASGI middleware appending baseline HTTP security headers without duplicating."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in _SECURITY_HEADERS:
                    headers.setdefault(name, value)
                if path not in _DOCS_PATHS:
                    headers.setdefault(_API_CSP_HEADER[0], _API_CSP_HEADER[1])
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


class _PayloadTooLargeError(Exception):
    """Internal sentinel raised when streamed request bytes exceed max_bytes."""


class MaxBodySizeMiddleware:
    """Pure ASGI middleware enforcing a hard HTTP request body-size limit.

    Rejects both oversized Content-Length headers and chunked bodies without
    Content-Length before JSON parsing, avoiding unbounded memory buffering.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int = 1_048_576) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", ()):
            if name.lower() == b"content-length":
                try:
                    if int(value.decode("ascii")) > self.max_bytes:
                        await self._send_413(scope, receive, send)
                        return
                except ValueError:
                    pass
                break

        received_bytes = 0
        exceeded = False
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received_bytes, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_bytes:
                    exceeded = True
                    raise _PayloadTooLargeError()
            return message

        async def intercepted_send(message: Message) -> None:
            nonlocal response_started
            # FastAPI converts exceptions from request.body() into HTTP 400;
            # suppress that 400 when we already tripped the body-size limit.
            if exceeded and not response_started:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, intercepted_send)
        except _PayloadTooLargeError:
            pass

        if exceeded and not response_started:
            await self._send_413(scope, receive, send)

    async def _send_413(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            status_code=413,
            content={
                "error": {
                    "code": 413,
                    "message": (
                        f"Request body exceeds maximum allowed size of "
                        f"{self.max_bytes} bytes."
                    ),
                }
            },
        )
        await response(scope, receive, send)

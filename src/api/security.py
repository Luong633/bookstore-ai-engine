import hmac
import json
import time
from collections import defaultdict, deque
from typing import Any

from starlette.types import ASGIApp, Receive, Scope, Send


class SlidingWindowRateLimiter:
    """Bộ đếm giới hạn tần suất gọi API theo thuật toán cửa sổ trượt (Sliding Window)."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        if max_requests < 1 or window_seconds < 1:
            raise ValueError("max_requests và window_seconds phải lớn hơn hoặc bằng 1.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = defaultdict(deque)

    def is_allowed(self, client_id: str) -> tuple[bool, int]:
        """
        Kiểm tra client_id có được phép gửi request hay không.
        Trả về (True, 0) nếu hợp lệ, hoặc (False, retry_after_seconds) nếu vượt ngưỡng.
        """
        now = time.monotonic()
        cutoff = now - self.window_seconds
        timestamps = self._requests[client_id]

        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()

        if len(timestamps) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - timestamps[0])) + 1)
            return False, retry_after

        timestamps.append(now)
        return True, 0


class APISecurityMiddleware:
    """
    Pure ASGI Middleware thực thi xác thực X-API-Key và Rate Limiting
    cho toàn bộ các endpoint /api/v1/* mà không gây đệm (buffering) luồng SSE.
    """

    def __init__(
        self,
        app: ASGIApp,
        api_key: str | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        protected_prefix: str = "/api/v1",
    ) -> None:
        self.app = app
        self.api_key = (api_key or "").strip()
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter()
        self.protected_prefix = protected_prefix

    @staticmethod
    def _get_header(scope: Scope, header_name: bytes) -> str:
        for key, value in scope.get("headers", []):
            if key.lower() == header_name:
                return value.decode("utf-8", errors="ignore").strip()
        return ""

    @staticmethod
    def _get_client_ip(scope: Scope) -> str:
        forwarded_for = APISecurityMiddleware._get_header(scope, b"x-forwarded-for")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
        client = scope.get("client")
        if client and isinstance(client, tuple | list) and len(client) >= 1:
            return str(client[0])
        return "unknown"

    @staticmethod
    async def _send_json_error(
        send: Send,
        status_code: int,
        error_code: str,
        message: str,
        path: str,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "error_code": error_code,
            "message": message,
            "path": path,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers: list[tuple[bytes, bytes]] = [
            (b"content-type", b"application/json; charset=utf-8"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        if extra_headers:
            headers.extend(extra_headers)

        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": headers,
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": body,
                "more_body": False,
            }
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        method: str = scope.get("method", "GET").upper()

        if method == "OPTIONS" or not path.startswith(self.protected_prefix):
            await self.app(scope, receive, send)
            return

        # 1. Kiểm tra X-API-Key (nếu hệ thống có cấu hình api_key)
        if self.api_key:
            provided_key = self._get_header(scope, b"x-api-key")
            if not provided_key or not hmac.compare_digest(provided_key, self.api_key):
                await self._send_json_error(
                    send=send,
                    status_code=401,
                    error_code="UNAUTHORIZED",
                    message="Thiếu hoặc sai khóa xác thực X-API-Key.",
                    path=path,
                )
                return

        # 2. Kiểm tra Rate Limit theo địa chỉ IP
        client_ip = self._get_client_ip(scope)
        allowed, retry_after = self.rate_limiter.is_allowed(client_ip)
        if not allowed:
            await self._send_json_error(
                send=send,
                status_code=429,
                error_code="RATE_LIMIT_EXCEEDED",
                message=f"Vượt quá giới hạn tần suất truy cập. Vui lòng thử lại sau {retry_after} giây.",
                path=path,
                extra_headers=[(b"retry-after", str(retry_after).encode("ascii"))],
            )
            return

        await self.app(scope, receive, send)
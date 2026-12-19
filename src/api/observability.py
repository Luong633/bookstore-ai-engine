import json
import logging
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def get_request_id() -> str:
    """Lấy mã X-Request-ID của ngữ cảnh thực thi hiện tại."""
    return request_id_ctx.get()


class JSONLogFormatter(logging.Formatter):
    """Định dạng bản ghi log thành chuỗi JSON chuẩn cho hệ thống giám sát tập trung."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "request_id": getattr(record, "request_id", get_request_id()),
            "logger": record.name,
            "message": record.getMessage(),
        }

        for extra_key in ("method", "path", "status_code", "duration_ms", "client_ip"):
            if hasattr(record, extra_key):
                log_entry[extra_key] = getattr(record, extra_key)

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, ensure_ascii=False)


def configure_structured_logging(level: int = logging.INFO) -> None:
    """Cấu hình JSONLogFormatter cho root logger mà không làm mất handler kiểm thử."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    for handler in root_logger.handlers:
        if isinstance(handler.formatter, JSONLogFormatter):
            return

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(JSONLogFormatter())
    root_logger.addHandler(stream_handler)


class RequestTracingMiddleware:
    """
    Pure ASGI Middleware gán X-Request-ID, X-Process-Time-Ms và ghi access log JSON
    cho mọi HTTP request (bao gồm cả SSE streaming và lỗi từ Security Middleware).
    """

    def __init__(
        self,
        app: ASGIApp,
        logger_name: str = "bookstore.access",
    ) -> None:
        self.app = app
        self.logger = logging.getLogger(logger_name)

    @staticmethod
    def _extract_request_id(scope: Scope) -> str:
        for key, value in scope.get("headers", []):
            if key.lower() == b"x-request-id":
                raw = value.decode("utf-8", errors="ignore").strip()
                if raw:
                    return raw[:64]
        return uuid.uuid4().hex[:16]

    @staticmethod
    def _extract_client_ip(scope: Scope) -> str:
        for key, value in scope.get("headers", []):
            if key.lower() == b"x-forwarded-for":
                return value.decode("utf-8", errors="ignore").split(",")[0].strip()
        client = scope.get("client")
        if client and isinstance(client, tuple | list) and len(client) >= 1:
            return str(client[0])
        return "unknown"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        req_id = self._extract_request_id(scope)
        token = request_id_ctx.set(req_id)
        start_time = time.perf_counter()
        status_code = 500
        method = str(scope.get("method", "GET"))
        path = str(scope.get("path", ""))
        client_ip = self._extract_client_ip(scope)

        async def send_with_tracing_headers(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                headers = list(message.get("headers", []))

                if not any(k.lower() == b"x-request-id" for k, _ in headers):
                    headers.append((b"x-request-id", req_id.encode("ascii")))

                process_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
                if not any(k.lower() == b"x-process-time-ms" for k, _ in headers):
                    headers.append(
                        (
                            b"x-process-time-ms",
                            f"{process_time_ms:.2f}".encode("ascii"),
                        )
                    )

                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_tracing_headers)
        finally:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            self.logger.info(
                "%s %s -> %d (%.2f ms)",
                method,
                path,
                status_code,
                duration_ms,
                extra={
                    "request_id": req_id,
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                    "client_ip": client_ip,
                },
            )
            request_id_ctx.reset(token)

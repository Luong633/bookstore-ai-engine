from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.api.app import create_app


class DummyLLM:
    """Stub LLM phục vụ kiểm thử middleware nhanh mà không gọi mạng."""

    def generate(self, **kwargs: object) -> str:
        return '{"answer": "Test", "cited_doc_ids": [], "has_sufficient_info": false}'

    def generate_stream(self, **kwargs: object) -> Iterator[str]:
        yield "Test"


class DummyReranker:
    """Stub Reranker khớp đúng tham số query_text/candidates từ HybridRetriever."""

    def rerank(
        self,
        query_text: str,
        candidates: list[Any],
        top_k: int = 5,
    ) -> list[Any]:
        return list(candidates)[:top_k]


def _build_secured_client(
    tmp_path: Path,
    api_key: str = "secret-bookstore-key",
    max_requests: int = 5,
    window_seconds: int = 60,
) -> TestClient:
    raw_csv = tmp_path / "books_raw.csv"
    raw_csv.write_text(
        "doc_id,title,author,category,price,content,isbn\n"
        'B01,"Clean Code",Robert C. Martin,Software Engineering,220000,'
        '"<p>Clean Code là cuốn sách kinh điển hướng dẫn cách viết '
        'mã nguồn sạch, dễ đọc, dễ bảo trì.</p>",978-0132350884\n',
        encoding="utf-8",
    )
    app = create_app(
        raw_csv_path=raw_csv,
        processed_dir=tmp_path / "processed",
        vector_db_dir=tmp_path / "vector_db",
        reranker=DummyReranker(),  # type: ignore[arg-type]
        llm_client=DummyLLM(),  # type: ignore[arg-type]
        api_key=api_key,
        rate_limit_max_requests=max_requests,
        rate_limit_window_seconds=window_seconds,
    )
    return TestClient(app, raise_server_exceptions=False)


def test_health_endpoint_is_public_without_api_key(tmp_path: Path) -> None:
    with _build_secured_client(tmp_path) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["vector_documents"] > 0


def test_protected_endpoint_rejects_missing_or_wrong_api_key(tmp_path: Path) -> None:
    with _build_secured_client(tmp_path, api_key="my-secret-2026") as client:
        # Thiếu header X-API-Key
        res_missing = client.post("/api/v1/search", json={"query": "Clean Code"})
        assert res_missing.status_code == 401
        assert res_missing.json()["error_code"] == "UNAUTHORIZED"
        assert "X-Request-ID" in res_missing.headers

        # Sai giá trị X-API-Key
        res_wrong = client.post(
            "/api/v1/search",
            json={"query": "Clean Code"},
            headers={"X-API-Key": "wrong-key"},
        )
        assert res_wrong.status_code == 401

        # Đúng giá trị X-API-Key và dữ liệu thực sự đã được lập chỉ mục
        res_valid = client.post(
            "/api/v1/search",
            json={"query": "Clean Code"},
            headers={"X-API-Key": "my-secret-2026"},
        )
        assert res_valid.status_code == 200
        assert res_valid.json()["total_results"] >= 1
        assert float(res_valid.headers["X-Process-Time-Ms"]) >= 0.0


def test_rate_limiter_blocks_excess_requests_with_429(tmp_path: Path) -> None:
    with _build_secured_client(
        tmp_path, api_key="rate-key", max_requests=2, window_seconds=60
    ) as client:
        headers = {"X-API-Key": "rate-key"}

        r1 = client.post("/api/v1/search", json={"query": "code"}, headers=headers)
        r2 = client.post("/api/v1/search", json={"query": "code"}, headers=headers)
        r3 = client.post("/api/v1/search", json={"query": "code"}, headers=headers)

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert r3.json()["error_code"] == "RATE_LIMIT_EXCEEDED"
        assert "Retry-After" in r3.headers


def test_global_exception_handler_formats_unhandled_error(tmp_path: Path) -> None:
    with _build_secured_client(tmp_path, api_key="err-key") as client:
        # Cố tình làm hỏng engine trong app.state để kích hoạt lỗi 500
        client.app.state.hybrid_engine = "invalid_object"  # type: ignore[union-attr]

        resp = client.post(
            "/api/v1/search",
            json={"query": "Clean Code"},
            headers={"X-API-Key": "err-key"},
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body["error_code"] == "INTERNAL_SERVER_ERROR"
        assert body["path"] == "/api/v1/search"

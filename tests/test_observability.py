import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.observability import JSONLogFormatter


class DummyLLM:
    def generate(self, *args: Any, **kwargs: Any) -> str:
        return '{"answer": "Test", "cited_doc_ids": [], "has_sufficient_info": false}'

    def generate_stream(self, *args: Any, **kwargs: Any) -> Iterator[str]:
        yield "Test"


class DummyReranker:
    def rerank(
        self,
        query_text: str = "",
        candidates: list[Any] | None = None,
        results: list[Any] | None = None,
        top_k: int = 5,
        **kwargs: Any,
    ) -> list[Any]:
        docs = candidates if candidates is not None else results
        if docs is None:
            docs = kwargs.get("documents")
        if docs is None:
            docs = next((v for v in kwargs.values() if isinstance(v, list)), [])
        return list(docs)[:top_k]


def _build_client(tmp_path: Path) -> TestClient:
    raw_csv = tmp_path / "books_raw.csv"
    raw_csv.write_text(
        "doc_id,title,author,category,price,content,isbn\n"
        'B01,"Clean Code",Robert C. Martin,Software Engineering,220000,'
        '"<p>Sách hướng dẫn viết mã nguồn sạch và dễ bảo trì.</p>",'
        "978-0132350884\n",
        encoding="utf-8",
    )
    app = create_app(
        raw_csv_path=raw_csv,
        processed_dir=tmp_path / "processed",
        vector_db_dir=tmp_path / "vector_db",
        reranker=DummyReranker(),  # type: ignore[arg-type]
        llm_client=DummyLLM(),  # type: ignore[arg-type]
    )
    return TestClient(app)


def test_response_includes_generated_request_id_and_process_time(
    tmp_path: Path,
) -> None:
    with _build_client(tmp_path) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        req_id = resp.headers.get("X-Request-ID")
        assert req_id is not None
        assert len(req_id) == 16
        assert float(resp.headers["X-Process-Time-Ms"]) >= 0.0


def test_response_propagates_client_request_id(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        custom_id = "trace-ha-noi-2026"
        resp = client.post(
            "/api/v1/search",
            json={"query": "Clean Code"},
            headers={"X-Request-ID": custom_id},
        )
        assert resp.status_code == 200
        assert resp.headers.get("X-Request-ID") == custom_id
        assert float(resp.headers["X-Process-Time-Ms"]) >= 0.0


def test_access_log_emits_structured_json(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bookstore.access")
    formatter = JSONLogFormatter()

    with _build_client(tmp_path) as client:
        client.get("/health", headers={"X-Request-ID": "req-json-check"})

    access_records = [r for r in caplog.records if r.name == "bookstore.access"]
    assert len(access_records) >= 1

    parsed = json.loads(formatter.format(access_records[-1]))
    assert parsed["request_id"] == "req-json-check"
    assert parsed["method"] == "GET"
    assert parsed["path"] == "/health"
    assert parsed["status_code"] == 200
    assert isinstance(parsed["duration_ms"], float)

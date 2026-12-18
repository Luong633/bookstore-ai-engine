import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.cache import TTLLRUCache, build_cache_key


class CountingLLM:
    """Stub LLM đếm số lần sinh văn bản thực tế để kiểm chứng Cache."""

    def __init__(self) -> None:
        self.call_count = 0

    def generate(self, *args: Any, **kwargs: Any) -> str:
        self.call_count += 1
        return (
            '{"answer": "Clean Code là sách hay.", '
            '"cited_doc_ids": ["B01_chunk_0"], "has_sufficient_info": true}'
        )

    def generate_stream(self, *args: Any, **kwargs: Any) -> Iterator[str]:
        self.call_count += 1
        yield "Clean Code"


class DummyReranker:
    """Stub Reranker tương thích tham số query_text/candidates từ HybridRetriever."""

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


def _build_client(tmp_path: Path, llm: CountingLLM) -> TestClient:
    raw_csv = tmp_path / "books_raw.csv"
    raw_csv.write_text(
        "doc_id,title,author,category,price,content,isbn\n"
        'B01,"Clean Code",Robert C. Martin,Software Engineering,220000,'
        '"<p>Clean Code là cuốn sách kinh điển hướng dẫn cách viết mã nguồn sạch, '
        'dễ đọc, dễ bảo trì và tối ưu kiến trúc phần mềm.</p>",978-0132350884\n'
        'B00,"Designing Data-Intensive Applications",Martin Kleppmann,'
        'System Design,450000,'
        '"<p>Cuốn sách kinh điển về kiến trúc hệ thống phân tán '
        'và xử lý dữ liệu lớn.</p>",978-1449373320\n',
        encoding="utf-8",
    )
    app = create_app(
        raw_csv_path=raw_csv,
        processed_dir=tmp_path / "processed",
        vector_db_dir=tmp_path / "vector_db",
        reranker=DummyReranker(),  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
        cache_max_size=10,
        cache_ttl_seconds=60.0,
    )
    return TestClient(app)


def test_ttl_lru_cache_hit_miss_and_lru_eviction() -> None:
    cache = TTLLRUCache(max_size=2, ttl_seconds=60.0)
    cache.set("a", 1)
    cache.set("b", 2)

    # Truy cập 'a' để 'b' trở thành mục ít dùng nhất (LRU)
    assert cache.get("a") == 1
    cache.set("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    metrics = cache.stats()
    assert metrics["size"] == 2
    assert metrics["hits"] == 3
    assert metrics["misses"] == 1
    assert metrics["evictions"] == 1
    assert metrics["hit_rate"] == 0.75


def test_ttl_lru_cache_expires_after_ttl() -> None:
    cache = TTLLRUCache(max_size=5, ttl_seconds=0.05)
    cache.set("temp", "value")
    assert cache.get("temp") == "value"

    time.sleep(0.08)
    assert cache.get("temp") is None
    assert cache.stats()["size"] == 0


def test_build_cache_key_normalizes_whitespace_and_case() -> None:
    key_1 = build_cache_key("search", query="  Clean   CODE  ", top_k=5, category="IT")
    key_2 = build_cache_key("search", query="clean code", top_k=5, category="it")
    key_3 = build_cache_key("search", query="clean code", top_k=5, category="AI")

    assert key_1 == key_2
    assert key_1 != key_3


def test_search_endpoint_caches_response_and_invalidates_on_sync(
    tmp_path: Path,
) -> None:
    llm = CountingLLM()
    with _build_client(tmp_path, llm) as client:
        r1 = client.post("/api/v1/search", json={"query": "Clean Code", "top_k": 5})
        assert r1.status_code == 200
        assert r1.headers.get("X-Cache") == "MISS"

        r2 = client.post("/api/v1/search", json={"query": "  clean   code ", "top_k": 5})
        assert r2.status_code == 200
        assert r2.headers.get("X-Cache") == "HIT"

        metrics_before = client.get("/metrics").json()["search_cache"]
        assert metrics_before["hits"] == 1
        assert metrics_before["misses"] == 1
        assert metrics_before["size"] == 1

        # Kích hoạt Hot-Sync thêm sách mới -> cache phải tự động bị xóa
        client.app.state.sync_service.sync_book(  # type: ignore[union-attr]
            book_id="B02",
            action="upsert",
            title="Refactoring",
            author="Martin Fowler",
            category="Software Engineering",
            price="380.000đ",
            content="Tái cấu trúc mã nguồn an toàn.",
        )

        metrics_after = client.get("/metrics").json()["search_cache"]
        assert metrics_after["size"] == 0

        r3 = client.post("/api/v1/search", json={"query": "Clean Code", "top_k": 5})
        assert r3.status_code == 200
        assert r3.headers.get("X-Cache") == "MISS"

        r4 = client.post("/api/v1/search", json={"query": "Refactoring", "top_k": 5})
        assert r4.status_code == 200
        assert any("Refactoring" in item["title"] for item in r4.json()["results"])


def test_chat_endpoint_caches_and_respects_no_cache_header(tmp_path: Path) -> None:
    llm = CountingLLM()
    with _build_client(tmp_path, llm) as client:
        assert client.get("/health").json()["vector_documents"] > 0

        payload = {"query": "Giới thiệu sách viết mã nguồn sạch", "top_k": 3}

        r1 = client.post("/api/v1/chat", json=payload)
        assert r1.status_code == 200
        assert r1.headers.get("X-Cache") == "MISS"
        assert llm.call_count == 1

        r2 = client.post("/api/v1/chat", json=payload)
        assert r2.status_code == 200
        assert r2.headers.get("X-Cache") == "HIT"
        assert llm.call_count == 1

        # Bỏ qua cache bằng header chuẩn HTTP
        r3 = client.post(
            "/api/v1/chat",
            json=payload,
            headers={"Cache-Control": "no-cache"},
        )
        assert r3.status_code == 200
        assert r3.headers.get("X-Cache") == "BYPASS"
        assert llm.call_count == 2

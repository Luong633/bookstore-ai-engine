import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.semantic_cache import SemanticTTLLRUCache


class CountingLLM:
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


def _build_fake_embedder() -> tuple[Any, dict[str, int]]:
    # Vector mẫu: "clean code" gần "mã nguồn sạch" (cos ~ 0.98);
    # "phân tán" lệch góc (cos = 0.80 < 0.95)
    vectors = {
        "sách viết mã nguồn sạch": [1.0, 0.0, 0.0],
        "tài liệu lập trình clean code": [0.98, 0.199, 0.0],
        "hệ thống phân tán dữ liệu lớn": [0.8, 0.6, 0.0],
    }
    state = {"calls": 0}

    def embed(text: str) -> list[float]:
        state["calls"] += 1
        normalized = " ".join(text.strip().lower().split())
        return vectors.get(normalized, [0.0, 0.0, 1.0])

    return embed, state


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
    embed_fn, _ = _build_fake_embedder()
    app = create_app(
        raw_csv_path=raw_csv,
        processed_dir=tmp_path / "processed",
        vector_db_dir=tmp_path / "vector_db",
        reranker=DummyReranker(),  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
        cache_max_size=10,
        cache_ttl_seconds=60.0,
        cache_similarity_threshold=0.95,
        query_embedder=embed_fn,
    )
    return TestClient(app)


def test_semantic_cache_exact_hit_skips_embedder() -> None:
    embed_fn, state = _build_fake_embedder()
    cache = SemanticTTLLRUCache(
        max_size=10,
        ttl_seconds=60.0,
        similarity_threshold=0.95,
        embed_fn=embed_fn,
    )
    cache.set("ns:default", "Sách viết mã nguồn sạch", {"ok": True})
    calls_after_set = state["calls"]

    result, _ = cache.get_with_meta("ns:default", "  sách   viết mã nguồn sạch ")
    assert result.hit_type == "EXACT"
    assert result.similarity == 1.0
    assert result.value == {"ok": True}
    assert state["calls"] == calls_after_set


def test_semantic_cache_threshold_hit_and_miss() -> None:
    embed_fn, _ = _build_fake_embedder()
    cache = SemanticTTLLRUCache(
        max_size=10,
        ttl_seconds=60.0,
        similarity_threshold=0.95,
        embed_fn=embed_fn,
    )
    cache.set("ns:default", "sách viết mã nguồn sạch", {"book": "Clean Code"})

    hit_res, _ = cache.get_with_meta("ns:default", "tài liệu lập trình clean code")
    assert hit_res.hit_type == "SEMANTIC"
    assert hit_res.similarity >= 0.95
    assert hit_res.value == {"book": "Clean Code"}

    miss_res, _ = cache.get_with_meta("ns:default", "hệ thống phân tán dữ liệu lớn")
    assert miss_res.hit_type == "MISS"
    assert miss_res.similarity < 0.95
    assert miss_res.value is None

    stats = cache.stats()
    assert stats["semantic_enabled"] is True
    assert stats["semantic_hits"] == 1
    assert stats["misses"] == 1


def test_semantic_cache_isolates_namespaces() -> None:
    embed_fn, _ = _build_fake_embedder()
    cache = SemanticTTLLRUCache(
        max_size=10,
        ttl_seconds=60.0,
        similarity_threshold=0.95,
        embed_fn=embed_fn,
    )
    cache.set("cat:software", "sách viết mã nguồn sạch", {"cat": "software"})

    res, _ = cache.get_with_meta("cat:system_design", "tài liệu lập trình clean code")
    assert res.hit_type == "MISS"
    assert res.value is None


def test_semantic_cache_ttl_and_lru_eviction() -> None:
    vectors = {
        "a": [1.0, 0.0, 0.0],
        "b": [0.0, 1.0, 0.0],
        "c": [0.0, 0.0, 1.0],
    }

    def orthogonal_embed(text: str) -> list[float]:
        return vectors[text]

    cache = SemanticTTLLRUCache(
        max_size=2,
        ttl_seconds=0.08,
        similarity_threshold=0.95,
        embed_fn=orthogonal_embed,
    )
    cache.set("ns", "a", 1)
    cache.set("ns", "b", 2)
    # Chạm lại 'a' để 'b' trở thành LRU
    hit_a, _ = cache.get_with_meta("ns", "a")
    assert hit_a.value == 1

    cache.set("ns", "c", 3)
    miss_b, _ = cache.get_with_meta("ns", "b")
    assert miss_b.value is None

    time.sleep(0.1)
    expired_c, _ = cache.get_with_meta("ns", "c")
    assert expired_c.value is None
    assert cache.stats()["size"] == 0


def test_chat_semantic_cache_headers_and_process_time(tmp_path: Path) -> None:
    llm = CountingLLM()
    with _build_client(tmp_path, llm) as client:
        r1 = client.post(
            "/api/v1/chat",
            json={"query": "sách viết mã nguồn sạch", "top_k": 3},
        )
        assert r1.status_code == 200
        assert r1.headers.get("X-Cache") == "MISS"
        assert r1.headers.get("X-Cache-Type") == "MISS"
        assert float(r1.headers["X-Process-Time-Ms"]) >= 0.0
        assert llm.call_count == 1

        # Câu diễn đạt khác nhưng cos ~ 0.98 >= 0.95 -> SEMANTIC HIT, không gọi LLM
        r2 = client.post(
            "/api/v1/chat",
            json={"query": "tài liệu lập trình clean code", "top_k": 3},
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-Cache") == "HIT"
        assert r2.headers.get("X-Cache-Type") == "SEMANTIC"
        assert float(r2.headers["X-Cache-Similarity"]) >= 0.95
        assert float(r2.headers["X-Process-Time-Ms"]) >= 0.0
        assert llm.call_count == 1

        # Câu khác chủ đề (cos = 0.80 < 0.95) -> MISS, phải gọi LLM lần 2
        r3 = client.post(
            "/api/v1/chat",
            json={"query": "hệ thống phân tán dữ liệu lớn", "top_k": 3},
        )
        assert r3.status_code == 200
        assert r3.headers.get("X-Cache") == "MISS"
        assert llm.call_count == 2

        chat_stats = client.get("/metrics").json()["chat_cache"]
        assert chat_stats["semantic_enabled"] is True
        assert chat_stats["semantic_hits"] == 1
        assert chat_stats["misses"] == 2


def test_sync_invalidates_semantic_cache(tmp_path: Path) -> None:
    llm = CountingLLM()
    with _build_client(tmp_path, llm) as client:
        r1 = client.post(
            "/api/v1/search",
            json={"query": "sách viết mã nguồn sạch", "top_k": 3},
        )
        assert r1.status_code == 200
        assert r1.headers.get("X-Cache-Type") == "MISS"

        client.app.state.sync_service.sync_book(  # type: ignore[union-attr]
            book_id="B02",
            action="upsert",
            title="Refactoring",
            author="Martin Fowler",
            category="Software Engineering",
            price="380.000đ",
            content="Tái cấu trúc mã nguồn an toàn.",
        )

        r2 = client.post(
            "/api/v1/search",
            json={"query": "tài liệu lập trình clean code", "top_k": 3},
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-Cache-Type") == "MISS"


def test_cors_preflight_allows_configured_origin(tmp_path: Path) -> None:
    llm = CountingLLM()
    with _build_client(tmp_path, llm) as client:
        resp = client.options(
            "/api/v1/search",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-api-key",
            },
        )
        assert resp.status_code == 200
        allow_origin = resp.headers.get("access-control-allow-origin")
        assert allow_origin == "http://localhost:8501"
        assert "X-Process-Time-Ms" in resp.headers

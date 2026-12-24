from typing import Any

import numpy as np
import pytest

from src.core.hybrid_search import HybridRetriever
from src.core.memory import is_acknowledgment_or_thanks
from src.core.rag_engine import BookstoreRAGEngine
from src.core.schemas import SearchResultSchema
from src.core.semantic_cache import normalize_vector


def _make_hit(
    doc_id: str,
    title: str,
    lex: float = 0.0,
    vec: float = 0.0,
) -> SearchResultSchema:
    return SearchResultSchema(
        doc_id=doc_id,
        title=title,
        content=f"Nội dung mẫu cho {title}",
        lexical_score=lex,
        vector_score=vec,
        final_score=0.0,
        metadata={"category": "Software Engineering"},
    )


class FakeSearchBackend:
    """Stub dùng chung cho BM25Retriever và BookVectorStore (không cần DB/model)."""

    def __init__(self, results: list[SearchResultSchema]) -> None:
        self._results = results
        self.last_top_k: int | None = None
        self.last_category: str | None = None

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        category_filter: str | None = None,
    ) -> list[SearchResultSchema]:
        self.last_top_k = top_k
        self.last_category = category_filter
        return list(self._results)[:top_k]


class RecordingReranker:
    """Stub Reranker ghi lại tham số đầu vào và đảo thứ tự để kiểm chứng luồng gọi."""

    def __init__(self) -> None:
        self.received_kwargs: dict[str, Any] = {}

    def rerank(
        self,
        query_text: str,
        candidates: list[SearchResultSchema],
        top_k: int = 5,
    ) -> list[SearchResultSchema]:
        self.received_kwargs = {
            "query_text": query_text,
            "candidates": candidates,
            "top_k": top_k,
        }
        return list(reversed(candidates))[:top_k]


class FakeRetriever:
    def __init__(self, docs: list[SearchResultSchema]) -> None:
        self._docs = docs

    def search(
        self,
        query_text: str,
        top_k: int = 3,
        category_filter: str | None = None,
    ) -> list[SearchResultSchema]:
        return list(self._docs)[:top_k]


class StubLLM:
    def __init__(self, payload: str) -> None:
        self._payload = payload

    def generate(self, *args: Any, **kwargs: Any) -> str:
        return self._payload


def test_normalize_vector_handles_valid_and_invalid_inputs() -> None:
    v_2d = normalize_vector([[3.0, 4.0]])
    assert v_2d is not None
    assert v_2d.shape == (2,)
    assert v_2d.dtype == np.float32
    assert float(np.linalg.norm(v_2d)) == pytest.approx(1.0, abs=1e-6)
    assert v_2d[0] == pytest.approx(0.6, abs=1e-6)
    assert v_2d[1] == pytest.approx(0.8, abs=1e-6)

    # Vector trực giao -> dot = 0; vector ngược hướng -> dot = -1
    v_orth = normalize_vector([-4.0, 3.0])
    v_opp = normalize_vector([-6.0, -8.0])
    assert v_orth is not None and v_opp is not None
    assert float(v_2d @ v_orth) == pytest.approx(0.0, abs=1e-6)
    assert float(v_2d @ v_opp) == pytest.approx(-1.0, abs=1e-6)

    # Các đầu vào suy biến phải trả None thay vì ném lỗi chia 0 hoặc tạo NaN
    assert normalize_vector([0.0, 0.0, 0.0]) is None
    assert normalize_vector([1.0, float("nan")]) is None
    assert normalize_vector([1.0, float("inf")]) is None
    assert normalize_vector([]) is None
    assert normalize_vector(None) is None


def test_hybrid_rrf_exact_weighted_scores_and_consensus() -> None:
    bm25 = FakeSearchBackend(
        [
            _make_hit("A", "Book A", lex=3.0),
            _make_hit("B", "Book B", lex=2.0),
        ]
    )
    vector = FakeSearchBackend(
        [
            _make_hit("B", "Book B", vec=0.9),
            _make_hit("A", "Book A", vec=0.8),
            _make_hit("C", "Book C", vec=0.5),
        ]
    )

    retriever = HybridRetriever(
        bm25_retriever=bm25,  # type: ignore[arg-type]
        vector_store=vector,  # type: ignore[arg-type]
        reranker=None,
        rrf_k=60,
        bm25_weight=1.0,
        vector_weight=1.5,
    )

    results = retriever.search(
        query_text="clean code",
        top_k=3,
        category_filter="Software Engineering",
        candidate_multiplier=4,
    )

    # Kiểm chứng candidate_k = top_k * candidate_multiplier và filter truyền xuống
    assert bm25.last_top_k == 12
    assert vector.last_top_k == 12
    assert bm25.last_category == "Software Engineering"
    assert vector.last_category == "Software Engineering"

    # Đối chiếu chính xác công thức RRF: B=0.040719 > A=0.040587 > C=0.023810
    assert [r.doc_id for r in results] == ["B", "A", "C"]
    assert results[0].final_score == pytest.approx(
        round(1.0 / 62 + 1.5 / 61, 6), abs=1e-6
    )
    assert results[1].final_score == pytest.approx(
        round(1.0 / 61 + 1.5 / 62, 6), abs=1e-6
    )
    assert results[2].final_score == pytest.approx(round(1.5 / 63, 6), abs=1e-6)
    assert results[0].lexical_score == pytest.approx(2.0, abs=1e-6)
    assert results[0].vector_score == pytest.approx(0.9, abs=1e-6)


def test_hybrid_search_reranker_contract_and_early_exit() -> None:
    bm25 = FakeSearchBackend([_make_hit("A", "Book A", lex=1.0)])
    vector = FakeSearchBackend([_make_hit("B", "Book B", vec=0.9)])
    reranker = RecordingReranker()

    retriever = HybridRetriever(
        bm25_retriever=bm25,  # type: ignore[arg-type]
        vector_store=vector,  # type: ignore[arg-type]
        reranker=reranker,  # type: ignore[arg-type]
    )

    assert retriever.search("   ", top_k=3) == []
    assert retriever.search("clean code", top_k=0) == []

    results = retriever.search("clean code", top_k=2, candidate_multiplier=3)
    assert reranker.received_kwargs["query_text"] == "clean code"
    assert reranker.received_kwargs["top_k"] == 2
    assert len(reranker.received_kwargs["candidates"]) == 2
    # Bằng điểm RRF -> thứ tự ban đầu [A, B], qua RecordingReranker đảo thành [B, A]
    assert [r.doc_id for r in results] == ["B", "A"]


def test_rag_engine_strips_hallucinated_and_duplicate_citations() -> None:
    docs = [_make_hit("B01_chunk_0", "Clean Code", lex=1.5)]
    retriever = FakeRetriever(docs)

    # Trộn ID thật trùng lặp và ID bịa đặt -> chỉ giữ B01_chunk_0 duy nhất
    rag_partial = BookstoreRAGEngine(
        retriever=retriever,  # type: ignore[arg-type]
        llm_client=StubLLM(
            '{"answer": "Clean Code [B01_chunk_0]", '
            '"cited_doc_ids": ["B01_chunk_0", "FAKE_999", "B01_chunk_0"], '
            '"has_sufficient_info": true}'
        ),  # type: ignore[arg-type]
    )
    res_partial = rag_partial.ask(query="Clean Code", top_k=3)
    assert res_partial.cited_doc_ids == ["B01_chunk_0"]
    assert res_partial.has_sufficient_info is True

    # Toàn bộ ID trích dẫn đều giả -> buộc has_sufficient_info = False
    rag_fake = BookstoreRAGEngine(
        retriever=retriever,  # type: ignore[arg-type]
        llm_client=StubLLM(
            '{"answer": "Sách tưởng tượng", '
            '"cited_doc_ids": ["GHOST_01"], '
            '"has_sufficient_info": true}'
        ),  # type: ignore[arg-type]
    )
    res_fake = rag_fake.ask(query="Clean Code", top_k=3)
    assert res_fake.cited_doc_ids == []
    assert res_fake.has_sufficient_info is False


@pytest.mark.parametrize(
    ("raw_price", "expected"),
    [
        (None, "Liên hệ"),
        ("", "Liên hệ"),
        ("   ", "Liên hệ"),
        (220000, "220.000đ"),
        (450000.0, "450.000đ"),
        ("380.000đ", "380.000đ"),
    ],
)
def test_rag_format_price(raw_price: Any, expected: str) -> None:
    assert BookstoreRAGEngine._format_price(raw_price) == expected


@pytest.mark.parametrize(
    "query",
    [
        "Giới thiệu sách viết mã nguồn sạch",
        "Tìm giúp mình sách về kiến trúc microservice",
        "Sách học machine learning cho người mới",
    ],
)
def test_social_ack_does_not_block_real_book_queries(query: str) -> None:
    assert is_acknowledgment_or_thanks(query) is False

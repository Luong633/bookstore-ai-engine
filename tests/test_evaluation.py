import pytest

from src.core.schemas import SearchResultSchema
from src.evaluation.metrics import (
    EvalCase,
    evaluate_search_engine,
    extract_unique_book_ids,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_extract_unique_book_ids_deduplicates_chunks() -> None:
    """Đảm bảo nhiều chunk của cùng 1 cuốn sách được gộp về 1 mã sách gốc duy nhất."""
    mock_hits = [
        SearchResultSchema(
            doc_id="B01_chunk_0",
            title="Sách 1",
            content="Đoạn 0",
            final_score=0.9,
            metadata={"parent_doc_id": "B01"},
        ),
        SearchResultSchema(
            doc_id="B01_chunk_1",
            title="Sách 1",
            content="Đoạn 1",
            final_score=0.85,
            metadata={"parent_doc_id": "B01"},
        ),
        SearchResultSchema(
            doc_id="B02_chunk_0",
            title="Sách 2",
            content="Đoạn 0",
            final_score=0.7,
            metadata={"parent_doc_id": "B02"},
        ),
    ]

    assert extract_unique_book_ids(mock_hits) == ["B01", "B02"]


def test_ir_metrics_calculation() -> None:
    """Kiểm tra tính toán chính xác Precision@K, Recall@K và Reciprocal Rank."""
    retrieved = ["B03", "B01", "B02"]
    relevant = {"B01", "B04"}

    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, relevant, k=3) == pytest.approx(0.5)


def test_reciprocal_rank_returns_zero_when_not_found() -> None:
    """Nếu không có kết quả đúng trong Top-K thì RR phải bằng 0."""
    assert reciprocal_rank(["B02", "B03"], {"B01"}, k=2) == 0.0


def test_evaluate_search_engine_aggregates_scores() -> None:
    """Kiểm tra hàm đánh giá tổng hợp hoạt động chuẩn trên danh sách truy vấn."""
    cases = [
        EvalCase(query="q1", relevant_doc_ids={"B01"}),
        EvalCase(query="q2", relevant_doc_ids={"B02"}),
    ]

    def fake_search(query: str, limit: int) -> list[SearchResultSchema]:
        top_id = "B01_chunk_0" if query == "q1" else "B09_chunk_0"
        parent = top_id.split("_")[0]
        return [
            SearchResultSchema(
                doc_id=top_id,
                title="Demo",
                content="Nội dung",
                final_score=1.0,
                metadata={"parent_doc_id": parent},
            )
        ]

    summary = evaluate_search_engine("MockEngine", fake_search, cases, k=2)
    assert summary.total_queries == 2
    assert summary.mrr == pytest.approx(0.5)
    assert summary.recall_at_k == pytest.approx(0.5)
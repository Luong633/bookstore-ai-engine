import time
from collections.abc import Callable

from pydantic import BaseModel, Field

from src.core.schemas import SearchResultSchema


class EvalCase(BaseModel):
    """Một kịch bản kiểm thử trong bộ dữ liệu chuẩn vàng (Golden Dataset)."""

    query: str = Field(..., min_length=1)
    relevant_doc_ids: set[str] = Field(..., min_length=1)


class EvaluationSummary(BaseModel):
    """Báo cáo tổng hợp hiệu năng của một chiến lược tìm kiếm."""

    engine_name: str
    k: int
    total_queries: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    avg_latency_ms: float


def extract_unique_book_ids(results: list[SearchResultSchema]) -> list[str]:
    """
    Ánh xạ các mảnh chunk về mã sách gốc (parent_doc_id) và loại bỏ trùng lặp
    nhưng vẫn giữ nguyên thứ tự xếp hạng từ cao xuống thấp.
    """
    seen: set[str] = set()
    unique_ids: list[str] = []
    for res in results:
        parent_id = str(res.metadata.get("parent_doc_id", res.doc_id))
        if parent_id not in seen:
            seen.add(parent_id)
            unique_ids.append(parent_id)
    return unique_ids


def precision_at_k(
    retrieved_ids: list[str], relevant_ids: set[str], k: int
) -> float:
    """Tính tỷ lệ kết quả đúng trong Top-K kết quả trả về."""
    if k <= 0:
        return 0.0
    top_k_ids = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k_ids if doc_id in relevant_ids)
    return hits / k


def recall_at_k(
    retrieved_ids: list[str], relevant_ids: set[str], k: int
) -> float:
    """Tính tỷ lệ sách đúng tìm được trong Top-K trên tổng số sách đúng thực tế."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k_ids = set(retrieved_ids[:k])
    hits = len(top_k_ids.intersection(relevant_ids))
    return hits / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str], relevant_ids: set[str], k: int
) -> float:
    """Tính điểm nghịch đảo thứ hạng (1/rank) của kết quả đúng đầu tiên trong Top-K."""
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_search_engine(
    engine_name: str,
    search_fn: Callable[[str, int], list[SearchResultSchema]],
    eval_cases: list[EvalCase],
    k: int = 3,
) -> EvaluationSummary:
    """Chạy đánh giá toàn bộ tập Golden Dataset và tính điểm trung bình các chỉ số."""
    if not eval_cases:
        raise ValueError("Danh sách eval_cases không được để trống.")

    total_precision = 0.0
    total_recall = 0.0
    total_rr = 0.0
    total_latency_ms = 0.0

    for case in eval_cases:
        start_time = time.perf_counter()
        # Lấy dư số lượng chunk (k * 2) để sau khi gộp parent_doc_id vẫn đủ k cuốn sách
        raw_hits = search_fn(case.query, k * 2)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        total_latency_ms += elapsed_ms

        book_ids = extract_unique_book_ids(raw_hits)
        total_precision += precision_at_k(book_ids, case.relevant_doc_ids, k)
        total_recall += recall_at_k(book_ids, case.relevant_doc_ids, k)
        total_rr += reciprocal_rank(book_ids, case.relevant_doc_ids, k)

    n = len(eval_cases)
    return EvaluationSummary(
        engine_name=engine_name,
        k=k,
        total_queries=n,
        precision_at_k=round(total_precision / n, 4),
        recall_at_k=round(total_recall / n, 4),
        mrr=round(total_rr / n, 4),
        avg_latency_ms=round(total_latency_ms / n, 2),
    )
from typing import Any

from src.core.lexical_search import BM25Retriever
from src.core.reranker import CrossEncoderReranker
from src.core.schemas import SearchResultSchema
from src.core.vector_store import BookVectorStore


class HybridRetriever:
    """
    Bộ tìm kiếm lai (Hybrid Search) hợp nhất BM25 (từ khóa) và ChromaDB (ngữ nghĩa)
    bằng thuật toán RRF, hỗ trợ tinh lọc bước 2 qua Cross-Encoder Reranker.
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_store: BookVectorStore,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> None:
        self.bm25_retriever = bm25_retriever
        self.vector_store = vector_store
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        category_filter: str | None = None,
        candidate_multiplier: int = 3,
    ) -> list[SearchResultSchema]:
        """Truy vấn đồng thời BM25 + Vector DB, trộn RRF và tinh lọc bằng Reranker nếu có."""
        if not query_text.strip() or top_k <= 0:
            return []

        candidate_k = top_k * candidate_multiplier

        bm25_results = self.bm25_retriever.search(
            query_text=query_text,
            top_k=candidate_k,
            category_filter=category_filter,
        )
        vector_results = self.vector_store.search(
            query_text=query_text,
            top_k=candidate_k,
            category_filter=category_filter,
        )

        fused_map: dict[str, dict[str, Any]] = {}

        for rank, res in enumerate(bm25_results, start=1):
            rrf_contribution = self.bm25_weight / (self.rrf_k + rank)
            fused_map[res.doc_id] = {
                "title": res.title,
                "content": res.content,
                "metadata": res.metadata,
                "lexical_score": res.lexical_score,
                "vector_score": 0.0,
                "rrf_score": rrf_contribution,
            }

        for rank, res in enumerate(vector_results, start=1):
            rrf_contribution = self.vector_weight / (self.rrf_k + rank)
            if res.doc_id in fused_map:
                fused_map[res.doc_id]["vector_score"] = res.vector_score
                fused_map[res.doc_id]["rrf_score"] += rrf_contribution
            else:
                fused_map[res.doc_id] = {
                    "title": res.title,
                    "content": res.content,
                    "metadata": res.metadata,
                    "lexical_score": 0.0,
                    "vector_score": res.vector_score,
                    "rrf_score": rrf_contribution,
                }

        ranked_items = sorted(
            fused_map.items(),
            key=lambda item: item[1]["rrf_score"],
            reverse=True,
        )

        fused_results: list[SearchResultSchema] = []
        for doc_id, data in ranked_items[:candidate_k]:
            fused_results.append(
                SearchResultSchema(
                    doc_id=doc_id,
                    title=data["title"],
                    content=data["content"],
                    lexical_score=data["lexical_score"],
                    vector_score=data["vector_score"],
                    final_score=round(data["rrf_score"], 6),
                    metadata=data["metadata"],
                )
            )

        if self.reranker is not None:
            return self.reranker.rerank(
                query_text=query_text,
                candidates=fused_results,
                top_k=top_k,
            )

        return fused_results[:top_k]
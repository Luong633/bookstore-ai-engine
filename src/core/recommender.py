from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from src.core.vector_store import BookVectorStore


class BookRecommendationSchema(BaseModel):
    """Hợp đồng dữ liệu đầu ra cho một đầu sách được gợi ý."""

    book_id: str
    title: str
    content: str
    similarity_score: float = Field(..., description="Độ tương đồng Cosine [0.0, 1.0]")
    metadata: dict[str, Any] = Field(default_factory=dict)


class SemanticRecommender:
    """
    Hệ thống gợi ý sách dựa trên nội dung (Content-Based Filtering).
    Hỗ trợ gợi ý sách tương tự (Item-to-Item) và cá nhân hóa theo lịch sử đọc (User Profile).
    """

    def __init__(self, vector_store: BookVectorStore) -> None:
        self.vector_store = vector_store

    @staticmethod
    def _l2_normalize(vector: np.ndarray) -> np.ndarray:
        """Chuẩn hóa vector về độ dài 1 (Unit Vector) để đo Cosine Similarity chính xác."""
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            return vector
        return vector / norm

    def get_book_embedding(self, book_id: str) -> np.ndarray | None:
        """
        Trích xuất vector đại diện của một cuốn sách bằng cách tính trung bình
        các mảnh chunk thuộc parent_doc_id đó trong ChromaDB.
        """
        records = self.vector_store.collection.get(
            where={"parent_doc_id": book_id},
            include=["embeddings"],
        )
        embeddings = records.get("embeddings")

        # Hỗ trợ trường hợp người dùng truyền trực tiếp chunk_id thay vì parent_doc_id
        if embeddings is None or len(embeddings) == 0:
            records = self.vector_store.collection.get(
                ids=[book_id],
                include=["embeddings"],
            )
            embeddings = records.get("embeddings")

        if embeddings is None or len(embeddings) == 0:
            return None

        matrix = np.asarray(embeddings, dtype=np.float32)
        mean_vec = np.mean(matrix, axis=0)
        return self._l2_normalize(mean_vec)

    def build_user_profile_vector(
        self,
        viewed_book_ids: list[str],
        weights: list[float] | None = None,
    ) -> np.ndarray | None:
        """
        Tổng hợp danh sách sách đã xem thành một User Profile Vector duy nhất.
        Nếu truyền weights, các sách có trọng số cao sẽ kéo vector hồ sơ về phía đó nhiều hơn.
        """
        if not viewed_book_ids:
            return None

        if weights is not None and len(weights) != len(viewed_book_ids):
            raise ValueError("Độ dài danh sách weights phải khớp với viewed_book_ids.")

        effective_weights = (
            weights if weights is not None else [1.0] * len(viewed_book_ids)
        )

        weighted_vectors: list[np.ndarray] = []
        valid_weight_sum = 0.0

        for book_id, w in zip(viewed_book_ids, effective_weights):
            if w <= 0:
                continue
            book_vec = self.get_book_embedding(book_id)
            if book_vec is not None:
                weighted_vectors.append(book_vec * float(w))
                valid_weight_sum += float(w)

        if not weighted_vectors or valid_weight_sum == 0.0:
            return None

        combined = np.sum(weighted_vectors, axis=0) / valid_weight_sum
        return self._l2_normalize(combined)

    def _query_by_vector(
        self,
        query_vector: np.ndarray,
        excluded_book_ids: set[str],
        top_k: int,
        category_filter: str | None = None,
    ) -> list[BookRecommendationSchema]:
        """Truy vấn ChromaDB bằng vector hồ sơ, loại trừ sách đã xem và gộp trùng lặp."""
        total_docs = self.vector_store.collection.count()
        if total_docs == 0 or top_k <= 0:
            return []

        # Lấy dư số lượng chunk để bù cho các sách bị loại trừ hoặc trùng chunk
        fetch_k = min(total_docs, max(top_k * 4, top_k + len(excluded_book_ids) * 2))
        where_clause: dict[str, Any] | None = (
            {"category": category_filter} if category_filter else None
        )

        raw = self.vector_store.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=fetch_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw["ids"][0] if raw["ids"] else []
        docs = raw["documents"][0] if raw["documents"] else []
        metas = raw["metadatas"][0] if raw["metadatas"] else []
        dists = raw["distances"][0] if raw["distances"] else []

        seen_books: set[str] = set()
        recommendations: list[BookRecommendationSchema] = []

        for chunk_id, content, meta, dist in zip(ids, docs, metas, dists):
            parent_id = str(meta.get("parent_doc_id", chunk_id))
            if parent_id in excluded_book_ids or parent_id in seen_books:
                continue

            seen_books.add(parent_id)
            similarity = max(0.0, round(1.0 - float(dist), 4))

            recommendations.append(
                BookRecommendationSchema(
                    book_id=parent_id,
                    title=str(meta.get("title", "Không rõ tiêu đề")),
                    content=content,
                    similarity_score=similarity,
                    metadata=dict(meta),
                )
            )
            if len(recommendations) >= top_k:
                break

        return recommendations

    def recommend_similar_books(
        self,
        book_id: str,
        top_k: int = 3,
        category_filter: str | None = None,
    ) -> list[BookRecommendationSchema]:
        """Gợi ý các đầu sách có nội dung tương tự với cuốn sách đang xem."""
        target_vec = self.get_book_embedding(book_id)
        if target_vec is None:
            return []

        return self._query_by_vector(
            query_vector=target_vec,
            excluded_book_ids={book_id},
            top_k=top_k,
            category_filter=category_filter,
        )

    def recommend_for_user(
        self,
        viewed_book_ids: list[str],
        weights: list[float] | None = None,
        top_k: int = 3,
        category_filter: str | None = None,
    ) -> list[BookRecommendationSchema]:
        """Gợi ý cá nhân hóa dựa trên lịch sử các cuốn sách người dùng đã xem."""
        profile_vec = self.build_user_profile_vector(
            viewed_book_ids=viewed_book_ids,
            weights=weights,
        )
        if profile_vec is None:
            return []

        return self._query_by_vector(
            query_vector=profile_vec,
            excluded_book_ids=set(viewed_book_ids),
            top_k=top_k,
            category_filter=category_filter,
        )
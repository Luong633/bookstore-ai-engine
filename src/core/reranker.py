import math
from sentence_transformers import CrossEncoder
from src.core.schemas import SearchResultSchema


class CrossEncoderReranker:
    """
    Bộ xếp hạng lại (Reranker) sử dụng kiến trúc Cross-Encoder.
    Chấm điểm trực tiếp cặp (Query, Document) để tối ưu độ chính xác Top-K.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    ) -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        """Tải mô hình theo cơ chế Lazy Loading khi thực sự cần suy luận."""
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    @staticmethod
    def _sigmoid(logit: float) -> float:
        """Chuẩn hóa điểm logit thô về khoảng xác suất (0.0, 1.0) an toàn."""
        clamped = max(-50.0, min(50.0, float(logit)))
        return 1.0 / (1.0 + math.exp(-clamped))

    def rerank(
        self,
        query_text: str,
        candidates: list[SearchResultSchema],
        top_k: int = 5,
    ) -> list[SearchResultSchema]:
        """Chấm điểm lại danh sách ứng viên từ Hybrid Search và trả về Top-K tốt nhất."""
        if not candidates or not query_text.strip() or top_k <= 0:
            return []

        pairs = [
            (query_text, f"{item.title}: {item.content}") for item in candidates
        ]
        raw_logits = self.model.predict(pairs, show_progress_bar=False)

        reranked_list: list[SearchResultSchema] = []
        for item, logit in zip(candidates, raw_logits):
            prob_score = round(self._sigmoid(float(logit)), 4)
            reranked_list.append(
                item.model_copy(
                    update={
                        "rerank_score": prob_score,
                        "final_score": prob_score,
                    }
                )
            )

        reranked_list.sort(key=lambda x: x.final_score, reverse=True)
        return reranked_list[:top_k]
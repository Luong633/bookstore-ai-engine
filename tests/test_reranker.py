import pytest
from src.core.reranker import CrossEncoderReranker
from src.core.schemas import SearchResultSchema


@pytest.fixture(scope="module")
def shared_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker()


def test_reranker_promotes_true_relevant_document(
    shared_reranker: CrossEncoderReranker,
) -> None:
    """
    Kiểm tra Cross-Encoder đẩy cuốn sách thực sự trả lời đúng câu hỏi lên Top 1
    dù ban đầu nó đứng cuối danh sách ứng viên.
    """
    candidates = [
        SearchResultSchema(
            doc_id="B04_chunk_0",
            title="Nhà Giả Kim",
            content="Hành trình phiêu lưu theo đuổi ước mơ của chàng chăn cừu.",
            lexical_score=1.2,
            vector_score=0.55,
            final_score=0.016,
        ),
        SearchResultSchema(
            doc_id="B06_chunk_0",
            title="Deep Learning Cơ Bản",
            content="Tổng quan mạng nơ-ron nhân tạo và lập trình mô hình học sâu.",
            lexical_score=2.5,
            vector_score=0.62,
            final_score=0.032,
        ),
        SearchResultSchema(
            doc_id="B02_chunk_0",
            title="Clean Code",
            content="Kỹ thuật viết mã nguồn sạch, tái cấu trúc hàm và tổ chức phần mềm dễ bảo trì.",
            lexical_score=0.8,
            vector_score=0.58,
            final_score=0.015,
        ),
    ]

    reranked = shared_reranker.rerank(
        query_text="sách dạy lập trình viên cách viết code sạch và dễ bảo trì",
        candidates=candidates,
        top_k=2,
    )

    assert len(reranked) == 2
    assert reranked[0].doc_id == "B02_chunk_0"
    assert reranked[0].rerank_score > reranked[1].rerank_score
    # Đảm bảo giữ nguyên điểm gốc của tầng Retrieval để phục vụ giải thích (Inspector)
    assert reranked[0].lexical_score == 0.8
    assert reranked[0].vector_score == 0.58
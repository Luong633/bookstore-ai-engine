from pathlib import Path

import numpy as np
import pytest

from src.core.recommender import SemanticRecommender
from src.core.schemas import DocumentSchema
from src.core.vector_store import BookVectorStore


@pytest.fixture
def populated_recommender(tmp_path: Path) -> SemanticRecommender:
    """Khởi tạo kho sách tạm gồm 4 đầu sách thuộc 2 nhóm chủ đề rõ rệt."""
    store = BookVectorStore(persist_dir=tmp_path / "rec_vector_db")
    docs = [
        DocumentSchema(
            doc_id="B01_chunk_0",
            title="Designing Data-Intensive Applications",
            author="Martin Kleppmann",
            category="Technology",
            price=450000,
            content="Kiến trúc hệ thống phân tán, cơ sở dữ liệu lớn và khả năng chịu lỗi.",
            metadata={"parent_doc_id": "B01", "title": "Designing Data-Intensive Applications"},
        ),
        DocumentSchema(
            doc_id="B02_chunk_0",
            title="Clean Code",
            author="Robert C. Martin",
            category="Technology",
            price=220000,
            content="Kỹ thuật viết mã nguồn sạch, tái cấu trúc hàm và kiến trúc phần mềm.",
            metadata={"parent_doc_id": "B02", "title": "Clean Code"},
        ),
        DocumentSchema(
            doc_id="B03_chunk_0",
            title="Microservices Patterns",
            author="Chris Richardson",
            category="Technology",
            price=390000,
            content="Thiết kế hệ thống phân tán microservices, giao tiếp bất đồng bộ và cơ sở dữ liệu.",
            metadata={"parent_doc_id": "B03", "title": "Microservices Patterns"},
        ),
        DocumentSchema(
            doc_id="B04_chunk_0",
            title="Nhà Giả Kim",
            author="Paulo Coelho",
            category="Literature",
            price=95000,
            content="Hành trình phiêu lưu tâm linh theo đuổi vận mệnh của chàng chăn cừu.",
            metadata={"parent_doc_id": "B04", "title": "Nhà Giả Kim"},
        ),
    ]
    store.upsert_documents(docs)
    return SemanticRecommender(vector_store=store)


def test_recommend_similar_books_excludes_self(
    populated_recommender: SemanticRecommender,
) -> None:
    """Gợi ý sách tương tự B01 phải trả về sách công nghệ khác và loại bỏ chính B01."""
    recs = populated_recommender.recommend_similar_books(book_id="B01", top_k=2)

    assert len(recs) == 2
    returned_ids = [r.book_id for r in recs]
    assert "B01" not in returned_ids
    assert returned_ids[0] == "B03"
    assert recs[0].similarity_score > recs[1].similarity_score


def test_recommend_for_user_combines_history_and_excludes_viewed(
    populated_recommender: SemanticRecommender,
) -> None:
    """Xem B01 và B02 phải gợi ý B03 lên đầu và không lặp lại B01, B02."""
    recs = populated_recommender.recommend_for_user(
        viewed_book_ids=["B01", "B02"],
        weights=[1.0, 1.5],
        top_k=2,
    )

    assert len(recs) == 2
    assert recs[0].book_id == "B03"
    assert "B01" not in [r.book_id for r in recs]
    assert "B02" not in [r.book_id for r in recs]


def test_build_user_profile_vector_is_unit_normalized(
    populated_recommender: SemanticRecommender,
) -> None:
    """Kiểm tra User Profile Vector có chuẩn L2 bằng 1.0."""
    profile_vec = populated_recommender.build_user_profile_vector(["B01", "B04"])
    assert profile_vec is not None
    assert float(np.linalg.norm(profile_vec)) == pytest.approx(1.0, abs=1e-5)


def test_recommend_returns_empty_for_unknown_book(
    populated_recommender: SemanticRecommender,
) -> None:
    """Trả về danh sách rỗng an toàn khi mã sách không tồn tại trong kho."""
    assert populated_recommender.recommend_similar_books("UNKNOWN_ID") == []
    assert populated_recommender.recommend_for_user(["UNKNOWN_1", "UNKNOWN_2"]) == []
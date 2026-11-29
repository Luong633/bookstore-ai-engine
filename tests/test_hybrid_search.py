from pathlib import Path
from src.core.hybrid_search import HybridRetriever
from src.core.lexical_search import BM25Retriever
from src.core.schemas import DocumentSchema
from src.core.vector_store import BookVectorStore


def _build_hybrid_engine(tmp_path: Path) -> HybridRetriever:
    """Khởi tạo bộ tìm kiếm lai đầy đủ trên thư mục tạm để phục vụ kiểm thử."""
    docs = [
        DocumentSchema(
            doc_id="B01_chunk_0",
            title="Designing Data-Intensive Applications",
            author="Martin Kleppmann",
            category="System Design",
            price=450000.0,
            content="Kiến trúc hệ thống phân tán, cơ sở dữ liệu lớn và khả năng chịu lỗi.",
            metadata={"parent_doc_id": "B01", "isbn": "978-1449373320"},
        ),
        DocumentSchema(
            doc_id="B02_chunk_0",
            title="Clean Code",
            author="Robert C. Martin",
            category="Software Engineering",
            price=220000.0,
            content="Kỹ thuật viết mã nguồn sạch, tái cấu trúc hàm và tổ chức phần mềm.",
            metadata={"parent_doc_id": "B02", "isbn": "978-0132350884"},
        ),
        DocumentSchema(
            doc_id="B03_chunk_0",
            title="Nhà Giả Kim",
            author="Paulo Coelho",
            category="Văn học",
            price=79000.0,
            content="Hành trình theo đuổi ước mơ và khám phá vận mệnh của chàng chăn cừu.",
            metadata={"parent_doc_id": "B03", "isbn": "978-6045312345"},
        ),
    ]

    bm25 = BM25Retriever()
    bm25.fit(docs)

    vector_store = BookVectorStore(
        persist_dir=tmp_path / "hybrid_chroma_db",
        collection_name="hybrid_test_books",
    )
    vector_store.upsert_documents(docs)

    return HybridRetriever(bm25_retriever=bm25, vector_store=vector_store)


def test_hybrid_search_consensus_boosts_top_result(tmp_path: Path) -> None:
    """Kiểm tra tài liệu khớp cả từ khóa lẫn ngữ nghĩa được đẩy lên Top 1 với đủ 2 điểm."""
    engine = _build_hybrid_engine(tmp_path)

    results = engine.search("hệ thống phân tán Martin Kleppmann", top_k=3)
    assert len(results) >= 1
    assert results[0].doc_id == "B01_chunk_0"
    assert results[0].lexical_score > 0.0
    assert results[0].vector_score > 0.0
    assert results[0].final_score > 0.0


def test_hybrid_search_handles_pure_semantic_query(tmp_path: Path) -> None:
    """Kiểm tra Hybrid Search vẫn tìm trúng sách khi khách không gõ đúng từ khóa gốc."""
    engine = _build_hybrid_engine(tmp_path)

    results = engine.search("cách lập trình viên viết code đẹp và dễ sửa", top_k=2)
    assert len(results) >= 1
    assert results[0].doc_id == "B02_chunk_0"
    assert results[0].vector_score > 0.4


def test_hybrid_search_with_category_filter(tmp_path: Path) -> None:
    """Kiểm tra bộ lọc thể loại hoạt động đồng bộ trên cả BM25 và ChromaDB."""
    engine = _build_hybrid_engine(tmp_path)

    results = engine.search(
        "hành trình khám phá bản thân", top_k=5, category_filter="Văn học"
    )
    assert len(results) == 1
    assert results[0].doc_id == "B03_chunk_0"
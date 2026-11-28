from pathlib import Path
from src.core.schemas import DocumentSchema
from src.core.vector_store import BookVectorStore


def _sample_chunk_docs() -> list[DocumentSchema]:
    return [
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


def test_vector_store_upsert_and_semantic_query(tmp_path: Path) -> None:
    """Kiểm tra nạp dữ liệu vào ChromaDB và tìm kiếm ngữ nghĩa qua HNSW."""
    db_dir = tmp_path / "test_chroma_db"
    store = BookVectorStore(persist_dir=db_dir, collection_name="test_books")

    inserted = store.upsert_documents(_sample_chunk_docs())
    assert inserted == 3
    assert store.collection.count() == 3

    results = store.search("cách viết code sạch và dễ bảo trì", top_k=2)
    assert len(results) == 2
    assert results[0].doc_id == "B02_chunk_0"
    assert results[0].metadata["parent_doc_id"] == "B02"
    assert results[0].vector_score > 0.4


def test_vector_store_metadata_filtering(tmp_path: Path) -> None:
    """Kiểm tra tính năng lọc theo thể loại ngay trong truy vấn Vector DB."""
    db_dir = tmp_path / "test_chroma_filter"
    store = BookVectorStore(persist_dir=db_dir, collection_name="test_filter")
    store.upsert_documents(_sample_chunk_docs())

    # Tìm với bộ lọc chỉ lấy thể loại "Văn học"
    results = store.search(
        "sách hay nên đọc", top_k=5, category_filter="Văn học"
    )
    assert len(results) == 1
    assert results[0].doc_id == "B03_chunk_0"
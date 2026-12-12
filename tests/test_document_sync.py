from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.sync_routes import router as sync_router
from src.core.document_sync import DocumentSyncService


class FakeVectorStore:
    """Giả lập Vector Store trong bộ nhớ để kiểm thử luồng đồng bộ."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def delete_by_parent_id(self, parent_id: str) -> None:
        to_remove = [
            doc_id
            for doc_id, item in self.records.items()
            if item.get("parent_doc_id") == parent_id
        ]
        for doc_id in to_remove:
            del self.records[doc_id]

    def upsert_documents(self, chunks: list[dict[str, Any]]) -> None:
        for chunk in chunks:
            self.records[chunk["doc_id"]] = chunk


class FakeLexicalSearch:
    """Giả lập BM25 Index trong bộ nhớ để kiểm thử cập nhật nóng."""

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.saved_count: int = 0

    def build_index(self, docs: list[dict[str, Any]]) -> None:
        self.documents = list(docs)

    def save(self) -> None:
        self.saved_count += 1


def _build_test_client() -> tuple[TestClient, FakeVectorStore, FakeLexicalSearch]:
    app = FastAPI()
    vector_store = FakeVectorStore()
    lexical_search = FakeLexicalSearch()
    app.state.sync_service = DocumentSyncService(
        vector_store=vector_store,
        lexical_search=lexical_search,
        chunk_size=60,
    )
    app.include_router(sync_router)
    return TestClient(app), vector_store, lexical_search


def test_sync_upsert_and_idempotent_update_removes_stale_chunks() -> None:
    """Kiểm tra thêm sách nhiều chunk, sau đó cập nhật ngắn lại phải xóa sạch chunk thừa."""
    client, vector_store, lexical_search = _build_test_client()

    # 1. Thêm mới sách B99 có 2 câu dài -> tách thành 2 chunks
    res_create = client.post(
        "/api/v1/documents/sync",
        json={
            "book_id": "B99",
            "action": "upsert",
            "title": "Microservices Patterns",
            "author": "Chris Richardson",
            "category": "Software Engineering",
            "price": "420.000đ",
            "content": (
                "Cuốn sách hướng dẫn thiết kế kiến trúc Microservices thực chiến. "
                "Trình bày chi tiết Saga Pattern, CQRS và Event Sourcing."
            ),
        },
    )
    assert res_create.status_code == 200
    assert res_create.json()["chunks_synced"] == 2
    assert len(vector_store.records) == 2
    assert len(lexical_search.documents) == 2

    # 2. Cập nhật B99 với nội dung ngắn chỉ còn 1 chunk -> chunk thứ 2 cũ phải bị xóa sạch
    res_update = client.post(
        "/api/v1/documents/sync",
        json={
            "book_id": "B99",
            "action": "upsert",
            "title": "Microservices Patterns (2nd Ed)",
            "author": "Chris Richardson",
            "category": "Software Engineering",
            "price": "450.000đ",
            "content": "Mô tả ngắn gọn phiên bản mới.",
        },
    )
    assert res_update.status_code == 200
    assert res_update.json()["chunks_synced"] == 1
    assert list(vector_store.records.keys()) == ["B99_chunk_0"]
    assert len(lexical_search.documents) == 1
    assert lexical_search.saved_count == 2


def test_sync_delete_book_removes_all_chunks() -> None:
    """Kiểm tra xóa sách B99 phải dọn sạch cả Vector Store và BM25."""
    client, vector_store, lexical_search = _build_test_client()

    client.post(
        "/api/v1/documents/sync",
        json={
            "book_id": "B99",
            "title": "Test Book",
            "content": "Nội dung sách thử nghiệm.",
        },
    )
    assert len(vector_store.records) == 1

    res_delete = client.post(
        "/api/v1/documents/sync",
        json={"book_id": "B99", "action": "delete"},
    )
    assert res_delete.status_code == 200
    assert res_delete.json()["chunks_synced"] == 0
    assert len(vector_store.records) == 0
    assert len(lexical_search.documents) == 0


def test_sync_validation_rejects_empty_title_on_upsert() -> None:
    """Kiểm tra Pydantic chặn lỗi khi action='upsert' nhưng thiếu title."""
    client, _, _ = _build_test_client()
    res = client.post(
        "/api/v1/documents/sync",
        json={"book_id": "B99", "action": "upsert", "title": "", "content": "Có nội dung"},
    )
    assert res.status_code == 422
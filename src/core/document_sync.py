import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.core.schemas import DocumentSchema


class DocumentSyncService:
    """Dịch vụ đồng bộ nóng dữ liệu sách vào cả Vector Store và BM25 Index."""

    def __init__(
        self,
        vector_store: Any,
        lexical_search: Any,
        chunker: Any = None,
        chunk_size: int = 250,
        chunk_overlap: int = 40,
        index_path: str | Path | None = None,
        on_sync_callback: Callable[[], None] | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.lexical_search = lexical_search
        self.chunker = chunker
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index_path = Path(index_path) if index_path else None
        self.on_sync_callback = on_sync_callback

    @staticmethod
    def _clean_text(text: str) -> str:
        """Loại bỏ thẻ HTML và khoảng trắng thừa."""
        without_html = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", without_html).strip()

    def _split_into_chunks(
        self,
        book_id: str,
        title: str,
        content: str,
        metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Tách nội dung sách thành các chunk chuẩn kèm metadata đầy đủ."""
        cleaned_content = self._clean_text(content)
        if not cleaned_content:
            return []

        if self.chunker is not None and hasattr(self.chunker, "chunk_text"):
            raw_pieces = self.chunker.chunk_text(cleaned_content)
        else:
            raw_pieces = self._fallback_sentence_chunk(cleaned_content)

        category = str(metadata.get("category") or "Tổng hợp")
        author = str(metadata.get("author") or "Chưa cập nhật")
        chunks: list[dict[str, Any]] = []
        for idx, piece in enumerate(raw_pieces):
            chunk_meta = {
                **metadata,
                "parent_doc_id": book_id,
                "title": title,
                "chunk_index": idx,
            }
            chunks.append(
                {
                    "doc_id": f"{book_id}_chunk_{idx}",
                    "parent_doc_id": book_id,
                    "title": title,
                    "author": author,
                    "category": category,
                    "content": piece,
                    "metadata": chunk_meta,
                }
            )
        return chunks

    def _fallback_sentence_chunk(self, text: str) -> list[str]:
        """Tách đoạn theo ranh giới câu nếu không truyền chunker chuyên biệt."""
        if len(text) <= self.chunk_size:
            return [text]

        sentences = re.split(r"(?<=[.!?])\s+", text)
        pieces: list[str] = []
        current = ""
        for sentence in sentences:
            if len(current) + len(sentence) + 1 <= self.chunk_size:
                current = f"{current} {sentence}".strip()
            else:
                if current:
                    pieces.append(current)
                current = sentence
        if current:
            pieces.append(current)
        return pieces

    @staticmethod
    def _to_schema(chunk: dict[str, Any]) -> DocumentSchema:
        """Chuyển đổi chunk dict sang DocumentSchema chuẩn của dự án."""
        meta = chunk.get("metadata", {})
        category = str(chunk.get("category") or meta.get("category") or "Tổng hợp")
        author = str(chunk.get("author") or meta.get("author") or "Chưa cập nhật")
        kwargs: dict[str, Any] = {
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "category": category,
            "content": chunk["content"],
            "metadata": meta,
        }
        if "author" in DocumentSchema.model_fields:
            kwargs["author"] = author
        return DocumentSchema(**kwargs)

    def _delete_from_vector_store(self, book_id: str) -> None:
        """Xóa toàn bộ chunk thuộc book_id khỏi Vector Store."""
        if self.vector_store is None:
            return
        if hasattr(self.vector_store, "delete_by_parent_id"):
            self.vector_store.delete_by_parent_id(book_id)
        elif hasattr(self.vector_store, "collection"):
            self.vector_store.collection.delete(where={"parent_doc_id": book_id})

    def _upsert_to_vector_store(self, chunks: list[dict[str, Any]]) -> None:
        """Nạp danh sách chunk mới vào Vector Store."""
        if self.vector_store is None or not chunks:
            return
        use_schema = hasattr(self.vector_store, "collection")
        payload: list[Any] = (
            [self._to_schema(c) for c in chunks] if use_schema else chunks
        )

        if hasattr(self.vector_store, "upsert_documents"):
            self.vector_store.upsert_documents(payload)
        elif hasattr(self.vector_store, "add_documents"):
            self.vector_store.add_documents(payload)

    @staticmethod
    def _belongs_to_book(doc: Any, book_id: str) -> bool:
        """Kiểm tra một tài liệu trong BM25 có thuộc về book_id hay không."""
        if isinstance(doc, dict):
            doc_id = str(doc.get("doc_id", ""))
            parent_id = doc.get("parent_doc_id") or doc.get("metadata", {}).get(
                "parent_doc_id"
            )
        else:
            doc_id = str(getattr(doc, "doc_id", ""))
            meta = getattr(doc, "metadata", {}) or {}
            parent_id = meta.get("parent_doc_id")
        return parent_id == book_id or doc_id.startswith(f"{book_id}_chunk_")

    def _sync_lexical_index(
        self, book_id: str, new_chunks: list[dict[str, Any]]
    ) -> None:
        """Xóa chunk cũ và tính lại chỉ mục BM25 trong RAM + lưu ra đĩa."""
        if self.lexical_search is None or not hasattr(self.lexical_search, "documents"):
            return

        existing_docs = self.lexical_search.documents
        use_schema = bool(existing_docs) and not isinstance(existing_docs[0], dict)
        if not existing_docs and hasattr(self.lexical_search, "save_index"):
            use_schema = True

        remaining = [
            doc for doc in existing_docs if not self._belongs_to_book(doc, book_id)
        ]
        formatted_new: list[Any] = (
            [self._to_schema(c) for c in new_chunks] if use_schema else new_chunks
        )
        updated_docs = remaining + formatted_new

        if hasattr(self.lexical_search, "fit"):
            self.lexical_search.fit(updated_docs)
        elif hasattr(self.lexical_search, "build_index"):
            self.lexical_search.build_index(updated_docs)
        else:
            self.lexical_search.documents = updated_docs

        if self.index_path and hasattr(self.lexical_search, "save_index"):
            self.lexical_search.save_index(self.index_path)
        elif hasattr(self.lexical_search, "save"):
            self.lexical_search.save()

    def sync_book(
        self,
        book_id: str,
        action: str = "upsert",
        title: str = "",
        author: str = "",
        category: str = "",
        price: str = "",
        content: str = "",
    ) -> dict[str, Any]:
        """Thực thi đồng bộ (upsert hoặc delete) cho một đầu sách."""
        start_time = time.perf_counter()
        normalized_id = book_id.strip()

        self._delete_from_vector_store(normalized_id)

        chunks_created = 0
        if action == "delete":
            self._sync_lexical_index(normalized_id, [])
        else:
            metadata = {
                "author": author.strip() or "Chưa cập nhật",
                "category": category.strip() or "Tổng hợp",
                "price": price.strip() or "Liên hệ",
            }
            new_chunks = self._split_into_chunks(
                book_id=normalized_id,
                title=title.strip(),
                content=content,
                metadata=metadata,
            )
            self._upsert_to_vector_store(new_chunks)
            self._sync_lexical_index(normalized_id, new_chunks)
            chunks_created = len(new_chunks)

        if self.on_sync_callback is not None:
            self.on_sync_callback()

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "status": "success",
            "book_id": normalized_id,
            "action": action,
            "chunks_synced": chunks_created,
            "latency_ms": latency_ms,
        }

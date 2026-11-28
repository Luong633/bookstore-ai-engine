from pathlib import Path
from typing import Any

import chromadb

from src.core.schemas import DocumentSchema, SearchResultSchema
from src.core.semantic_search import SemanticRetriever


class BookVectorStore:
    """
    Kho lưu trữ và tìm kiếm Vector sử dụng ChromaDB (thuật toán chỉ mục HNSW).
    Hỗ trợ lưu trữ bền vững trên ổ cứng và lọc theo metadata.
    """

    def __init__(
        self,
        persist_dir: str | Path = "data/vector_db",
        collection_name: str = "bookstore_chunks",
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.persist_dir = str(persist_dir)
        self.collection_name = collection_name
        # Tái sử dụng bộ mã hóa Deep Learning đã xây dựng ở Ngày 8
        self.encoder = SemanticRetriever(model_name=model_name)

        # Khởi tạo ChromaDB lưu trữ xuống ổ cứng
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        # Cấu hình không gian khoảng cách là Cosine Similarity (hnsw:space = cosine)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_documents(self, documents: list[DocumentSchema]) -> int:
        """
        Thêm mới hoặc cập nhật (Upsert) danh sách tài liệu vào Vector Database.
        Trả về số lượng bản ghi đã nạp thành công.
        """
        if not documents:
            return 0

        ids = [doc.doc_id for doc in documents]
        contents = [doc.content for doc in documents]

        # Ghép thông tin tiêu đề + tác giả + nội dung để vector mang đầy đủ ngữ cảnh
        texts_to_embed = [
            f"{doc.title} - {doc.author} ({doc.category}): {doc.content}"
            for doc in documents
        ]
        embeddings = self.encoder.encode_texts(texts_to_embed).tolist()

        # ChromaDB yêu cầu giá trị trong metadata phải là kiểu nguyên thủy (str, int, float, bool)
        metadatas: list[dict[str, str | int | float | bool]] = []
        for doc in documents:
            meta: dict[str, str | int | float | bool] = {
                "title": doc.title,
                "author": doc.author,
                "category": doc.category,
                "price": float(doc.price),
            }
            for k, v in doc.metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v
            metadatas.append(meta)

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=contents,
            metadatas=metadatas,
        )
        return len(documents)

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        category_filter: str | None = None,
    ) -> list[SearchResultSchema]:
        """Tìm kiếm ngữ nghĩa qua đồ thị HNSW kèm bộ lọc thể loại tùy chọn."""
        total_items = self.collection.count()
        if total_items == 0 or not query_text.strip():
            return []

        query_embedding = self.encoder.encode_texts([query_text])[0].tolist()

        # Xây dựng điều kiện lọc metadata nếu có
        where_clause: dict[str, Any] | None = None
        if category_filter:
            where_clause = {"category": category_filter}

        # Đảm bảo n_results không vượt quá số lượng bản ghi hiện có trong DB
        n_results = min(top_k, total_items)

        raw_results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        results: list[SearchResultSchema] = []
        ids_list = raw_results.get("ids", [[]])[0]
        docs_list = raw_results.get("documents", [[]])[0]
        metas_list = raw_results.get("metadatas", [[]])[0]
        distances_list = raw_results.get("distances", [[]])[0]

        for doc_id, content, meta, dist in zip(
            ids_list, docs_list, metas_list, distances_list
        ):
            meta_dict = dict(meta) if meta else {}
            # Trong không gian Cosine của ChromaDB: distance = 1 - cosine_similarity
            # Nên ta quy đổi ngược lại thành điểm tương đồng (càng gần 1 càng giống)
            similarity_score = max(0.0, round(1.0 - float(dist), 4))

            title = str(meta_dict.pop("title", ""))
            # Loại bỏ các trường gốc đã có sẵn trên Schema để metadata gọn gàng
            meta_dict.pop("author", None)
            meta_dict.pop("category", None)
            meta_dict.pop("price", None)

            results.append(
                SearchResultSchema(
                    doc_id=str(doc_id),
                    title=title,
                    content=str(content),
                    lexical_score=0.0,
                    vector_score=similarity_score,
                    final_score=similarity_score,
                    metadata=meta_dict,
                )
            )

        return results
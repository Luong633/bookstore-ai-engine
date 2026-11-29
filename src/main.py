import json
from pathlib import Path

from src.core.hybrid_search import HybridRetriever
from src.core.lexical_search import BM25Retriever
from src.core.schemas import DocumentSchema
from src.core.vector_store import BookVectorStore
from src.data.pipeline import DataIngestionPipeline


def run_demo() -> None:
    """Chạy toàn trình hệ thống Bookstore AI Engine từ dữ liệu thô tới Hybrid Search."""
    # 1. Chạy đường ống làm sạch, cắt nhỏ và lập chỉ mục BM25
    pipeline = DataIngestionPipeline(chunk_size=250, chunk_overlap=40)
    pipeline.run()

    # 2. Nạp chỉ mục BM25 và danh sách chunks đã xử lý
    bm25 = BM25Retriever.load_index("data/processed/bm25_index.json")
    with Path("data/processed/books_chunks.json").open("r", encoding="utf-8") as f:
        chunks = [DocumentSchema(**item) for item in json.load(f)]

    # 3. Nạp các chunks vào Vector Database (ChromaDB)
    vector_store = BookVectorStore(persist_dir="data/vector_db")
    vector_store.upsert_documents(chunks)

    # 4. Khởi tạo bộ máy Hybrid Search
    engine = HybridRetriever(bm25_retriever=bm25, vector_store=vector_store)

    sample_queries = [
        "sách của Martin Kleppmann",
        "hướng dẫn lập trình viên viết code đẹp và dễ bảo trì",
        "nghệ thuật giao tiếp ứng xử trong cuộc sống",
    ]

    print("=== KẾT QUẢ TÌM KIẾM LAI (HYBRID SEARCH - RRF) ===")
    for query in sample_queries:
        print(f"\n🔍 Truy vấn: '{query}'")
        hits = engine.search(query, top_k=2)
        for idx, hit in enumerate(hits, start=1):
            print(
                f"  {idx}. [{hit.doc_id}] {hit.title} | "
                f"BM25: {hit.lexical_score} | Vector: {hit.vector_score} | RRF: {hit.final_score}"
            )


if __name__ == "__main__":
    run_demo()
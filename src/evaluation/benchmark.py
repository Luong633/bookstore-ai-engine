import json
from pathlib import Path

from src.core.hybrid_search import HybridRetriever
from src.core.lexical_search import BM25Retriever
from src.core.schemas import DocumentSchema
from src.core.vector_store import BookVectorStore
from src.data.pipeline import DataIngestionPipeline
from src.evaluation.metrics import EvalCase, evaluate_search_engine


GOLDEN_DATASET: list[EvalCase] = [
    EvalCase(
        query="sách của tác giả Martin Kleppmann",
        relevant_doc_ids={"B01"},
    ),
    EvalCase(
        query="cách lập trình viên viết code đẹp và dễ sửa",
        relevant_doc_ids={"B02"},
    ),
    EvalCase(
        query="nhập môn xử lý dữ liệu với thư viện Pandas",
        relevant_doc_ids={"B03"},
    ),
    EvalCase(
        query="tiểu thuyết phiêu lưu theo đuổi ước mơ của chàng chăn cừu",
        relevant_doc_ids={"B04"},
    ),
    EvalCase(
        query="nghệ thuật giao tiếp ứng xử thu phục lòng người",
        relevant_doc_ids={"B05"},
    ),
    EvalCase(
        query="toán học mạng nơ-ron tích chập và xử lý ngôn ngữ tự nhiên",
        relevant_doc_ids={"B06"},
    ),
]


def run_benchmark(k: int = 3) -> None:
    """Chạy so sánh định lượng giữa BM25, Vector Search và Hybrid Search."""
    pipeline = DataIngestionPipeline(chunk_size=250, chunk_overlap=40)
    pipeline.run()

    bm25 = BM25Retriever.load_index("data/processed/bm25_index.json")
    with Path("data/processed/books_chunks.json").open("r", encoding="utf-8") as f:
        chunks = [DocumentSchema(**item) for item in json.load(f)]

    vector_store = BookVectorStore(persist_dir="data/vector_db")
    vector_store.upsert_documents(chunks)

    hybrid = HybridRetriever(bm25_retriever=bm25, vector_store=vector_store)

    summaries = [
        evaluate_search_engine(
            engine_name="1. BM25 Only (Từ khóa)",
            search_fn=lambda q, limit: bm25.search(q, top_k=limit),
            eval_cases=GOLDEN_DATASET,
            k=k,
        ),
        evaluate_search_engine(
            engine_name="2. Vector Only (HNSW)",
            search_fn=lambda q, limit: vector_store.search(q, top_k=limit),
            eval_cases=GOLDEN_DATASET,
            k=k,
        ),
        evaluate_search_engine(
            engine_name="3. Hybrid Search (RRF)",
            search_fn=lambda q, limit: hybrid.search(q, top_k=limit),
            eval_cases=GOLDEN_DATASET,
            k=k,
        ),
    ]

    print(f"\n=== BẢNG SO SÁNH HIỆU NĂNG TÌM KIẾM (TOP-{k} | {len(GOLDEN_DATASET)} TRUY VẤN) ===")
    header = (
        f"{'Chiến lược tìm kiếm':<28} | {'Precision@' + str(k):<12} | "
        f"{'Recall@' + str(k):<10} | {'MRR':<8} | {'Latency (ms)':<12}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.engine_name:<28} | {s.precision_at_k:<12.4f} | "
            f"{s.recall_at_k:<10.4f} | {s.mrr:<8.4f} | {s.avg_latency_ms:<12.2f}"
        )
    print("-" * len(header))


if __name__ == "__main__":
    run_benchmark(k=3)
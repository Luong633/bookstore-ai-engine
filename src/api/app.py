import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.core.hybrid_search import HybridRetriever
from src.core.lexical_search import BM25Retriever
from src.core.schemas import DocumentSchema, SearchResultSchema
from src.core.vector_store import BookVectorStore
from src.data.pipeline import DataIngestionPipeline


class SearchRequest(BaseModel):
    """Hợp đồng dữ liệu đầu vào cho API tìm kiếm."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Câu truy vấn tìm kiếm bằng ngôn ngữ tự nhiên hoặc từ khóa",
        examples=["cách viết code sạch và dễ bảo trì"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Số lượng kết quả tối đa trả về",
    )
    category: str | None = Field(
        default=None,
        description="Lọc theo thể loại sách (ví dụ: System Design, Văn học)",
    )
    bm25_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=5.0,
        description="Trọng số ưu tiên cho tìm kiếm từ khóa BM25",
    )
    vector_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=5.0,
        description="Trọng số ưu tiên cho tìm kiếm ngữ nghĩa Vector",
    )


class SearchResponse(BaseModel):
    """Hợp đồng dữ liệu đầu ra chuẩn của API tìm kiếm."""

    query: str
    total_results: int
    latency_ms: float
    results: list[SearchResultSchema]


def create_app(
    raw_csv_path: str | Path = "data/raw/books_raw.csv",
    processed_dir: str | Path = "data/processed",
    vector_db_dir: str | Path = "data/vector_db",
) -> FastAPI:
    """Factory khởi tạo ứng dụng FastAPI và quản lý vòng đời nạp chỉ mục AI."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        proc_path = Path(processed_dir)
        bm25_path = proc_path / "bm25_index.json"
        chunks_path = proc_path / "books_chunks.json"
        clean_path = proc_path / "books_clean.json"

        # Nếu chưa có chỉ mục trên ổ cứng, tự động chạy Pipeline khởi tạo
        if not bm25_path.exists() or not chunks_path.exists():
            pipeline = DataIngestionPipeline(chunk_size=250, chunk_overlap=40)
            pipeline.run(
                raw_csv_path=raw_csv_path,
                clean_json_path=clean_path,
                chunks_json_path=chunks_path,
                bm25_index_path=bm25_path,
            )

        bm25 = BM25Retriever.load_index(bm25_path)
        vector_store = BookVectorStore(persist_dir=vector_db_dir)

        if vector_store.collection.count() == 0:
            with chunks_path.open("r", encoding="utf-8") as f:
                chunks = [DocumentSchema(**item) for item in json.load(f)]
            vector_store.upsert_documents(chunks)

        # Lưu bộ máy Hybrid Search vào trạng thái dùng chung của toàn ứng dụng
        application.state.hybrid_engine = HybridRetriever(
            bm25_retriever=bm25,
            vector_store=vector_store,
        )
        yield
        application.state.hybrid_engine = None

    application = FastAPI(
        title="Bookstore AI Engine API",
        description="Dịch vụ tìm kiếm thông minh Hybrid Search (BM25 + ChromaDB HNSW + RRF)",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", tags=["System"])
    def health_check(request: Request) -> dict[str, str | int]:
        """Kiểm tra trạng thái hoạt động và số lượng tài liệu đã lập chỉ mục."""
        engine: HybridRetriever | None = getattr(
            request.app.state, "hybrid_engine", None
        )
        if engine is None:
            raise HTTPException(
                status_code=503, detail="Bộ máy tìm kiếm chưa sẵn sàng."
            )
        return {
            "status": "healthy",
            "bm25_documents": len(engine.bm25_retriever.documents),
            "vector_documents": engine.vector_store.collection.count(),
        }

    @application.post(
        "/api/v1/search", response_model=SearchResponse, tags=["Search"]
    )
    def search_books(payload: SearchRequest, request: Request) -> SearchResponse:
        """Tìm kiếm sách bằng thuật toán lai Hybrid Search (RRF)."""
        engine: HybridRetriever | None = getattr(
            request.app.state, "hybrid_engine", None
        )
        if engine is None:
            raise HTTPException(
                status_code=503, detail="Bộ máy tìm kiếm chưa sẵn sàng."
            )

        start_time = time.perf_counter()

        # Tạo bộ điều phối nhẹ theo trọng số của từng request (đảm bảo thread-safe)
        retriever = HybridRetriever(
            bm25_retriever=engine.bm25_retriever,
            vector_store=engine.vector_store,
            rrf_k=engine.rrf_k,
            bm25_weight=payload.bm25_weight,
            vector_weight=payload.vector_weight,
        )
        hits = retriever.search(
            query_text=payload.query,
            top_k=payload.top_k,
            category_filter=payload.category,
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return SearchResponse(
            query=payload.query,
            total_results=len(hits),
            latency_ms=elapsed_ms,
            results=hits,
        )

    return application


app = create_app()
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from src.api.observability import (
    RequestTracingMiddleware,
    configure_structured_logging,
)
from src.api.security import APISecurityMiddleware, SlidingWindowRateLimiter
from src.api.sync_routes import router as sync_router
from src.core.cache import build_cache_key
from src.core.document_sync import DocumentSyncService
from src.core.hybrid_search import HybridRetriever
from src.core.lexical_search import BM25Retriever
from src.core.llm_client import GeminiClient, LLMClientError
from src.core.memory import ContextualQueryRewriter, ConversationMemoryStore
from src.core.rag_engine import BookstoreRAGEngine
from src.core.recommender import BookRecommendationSchema, SemanticRecommender
from src.core.reranker import CrossEncoderReranker
from src.core.schemas import DocumentSchema, SearchResultSchema
from src.core.semantic_cache import SemanticTTLLRUCache
from src.core.vector_store import BookVectorStore
from src.data.pipeline import DataIngestionPipeline

logger = logging.getLogger(__name__)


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
    use_reranker: bool = Field(
        default=False,
        description="Bật tầng tinh lọc Cross-Encoder Reranker để tối ưu độ chính xác Top-K",
    )


class SearchResponse(BaseModel):
    """Hợp đồng dữ liệu đầu ra chuẩn của API tìm kiếm."""

    query: str
    total_results: int
    latency_ms: float
    results: list[SearchResultSchema]


class ChatRequest(BaseModel):
    """Hợp đồng dữ liệu đầu vào cho API hỏi đáp trợ lý nhà sách (RAG)."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Câu hỏi cần tư vấn hoặc tra cứu thông tin sách",
        examples=["Tôi muốn học cách viết code sạch thì đọc sách nào?"],
    )
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Mã phiên hội thoại để ghi nhớ ngữ cảnh các câu hỏi nối tiếp",
        examples=["user_session_01"],
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Số lượng đoạn trích dẫn tối đa đưa vào ngữ cảnh LLM",
    )
    category: str | None = Field(
        default=None,
        description="Giới hạn phạm vi tra cứu theo thể loại sách",
    )


class ChatResponse(BaseModel):
    """Hợp đồng dữ liệu đầu ra của API hỏi đáp RAG có trích dẫn nguồn."""

    query: str
    rewritten_query: str
    session_id: str | None = None
    answer: str
    cited_doc_ids: list[str]
    has_sufficient_info: bool
    latency_ms: float
    sources: list[SearchResultSchema]


class RecommendationRequest(BaseModel):
    """Hợp đồng dữ liệu đầu vào cho API gợi ý sách tương tự hoặc cá nhân hóa."""

    book_id: str | None = Field(
        default=None,
        description="Mã sách đang xem (dùng cho chế độ gợi ý sách tương tự)",
    )
    viewed_book_ids: list[str] | None = Field(
        default=None,
        description="Danh sách mã sách đã xem (dùng cho chế độ cá nhân hóa User Profile)",
    )
    weights: list[float] | None = Field(
        default=None,
        description="Trọng số quan tâm tương ứng với từng sách trong viewed_book_ids",
    )
    top_k: int = Field(default=3, ge=1, le=20)
    category: str | None = Field(default=None)

    @model_validator(mode="after")
    def validate_target_provided(self) -> "RecommendationRequest":
        """Bắt buộc truyền ít nhất book_id hoặc viewed_book_ids."""
        if not self.book_id and not self.viewed_book_ids:
            raise ValueError(
                "Phải cung cấp 'book_id' hoặc danh sách 'viewed_book_ids' không rỗng."
            )
        return self


class RecommendationResponse(BaseModel):
    """Hợp đồng dữ liệu đầu ra của API gợi ý sách."""

    mode: str
    total_results: int
    latency_ms: float
    recommendations: list[BookRecommendationSchema]


def _resolve_cors_origins(cors_allowed_origins: list[str] | None) -> list[str]:
    """Đọc danh sách origin CORS từ tham số, biến môi trường hoặc mặc định cục bộ."""
    if cors_allowed_origins is not None:
        return cors_allowed_origins
    raw = os.getenv("BOOKSTORE_CORS_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def _resolve_query_embedder(vector_store: Any) -> Callable[[str], Any] | None:
    """Tái sử dụng hàm embedding sẵn có trên BookVectorStore (không nạp model lần 2)."""
    if hasattr(vector_store, "embed_query") and callable(vector_store.embed_query):
        logger.info("SemanticCache gắn embedder từ vector_store.embed_query")
        return lambda text: vector_store.embed_query(text)

    for attr in ("encoder", "embedder", "embedding_model", "model"):
        target = getattr(vector_store, attr, None)
        if target is None:
            continue
        if hasattr(target, "encode_texts") and callable(target.encode_texts):
            logger.info(
                "SemanticCache gắn embedder từ vector_store.%s.encode_texts", attr
            )
            return lambda text, t=target: t.encode_texts([text])[0]
        if hasattr(target, "embed_query") and callable(target.embed_query):
            logger.info(
                "SemanticCache gắn embedder từ vector_store.%s.embed_query", attr
            )
            return lambda text, t=target: t.embed_query(text)
        if hasattr(target, "encode") and callable(target.encode):
            logger.info("SemanticCache gắn embedder từ vector_store.%s.encode", attr)
            return lambda text, t=target: t.encode(text)

    collection = getattr(vector_store, "collection", None)
    chroma_ef = getattr(collection, "_embedding_function", None)
    if chroma_ef is not None and callable(chroma_ef):
        logger.info("SemanticCache gắn embedder từ collection._embedding_function")
        return lambda text, ef=chroma_ef: ef([text])

    logger.warning(
        "Không tìm thấy hàm embedding trên BookVectorStore; "
        "SemanticCache tạm chạy chế độ Exact-only."
    )
    return None



def _register_exception_handlers(application: FastAPI) -> None:
    """Đăng ký bộ xử lý ngoại lệ toàn cục chuẩn hóa JSON trả về cho client."""

    @application.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        detail_msg = str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": f"HTTP_{exc.status_code}",
                "message": detail_msg,
                "detail": detail_msg,
                "path": request.url.path,
            },
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        encoded_errors = jsonable_encoder(exc.errors())
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "VALIDATION_ERROR",
                "message": "Dữ liệu đầu vào không hợp lệ.",
                "detail": encoded_errors,
                "details": encoded_errors,
                "path": request.url.path,
            },
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Lỗi không xác định tại %s: %s", request.url.path, exc)
        msg = "Hệ thống gặp sự cố nội bộ. Vui lòng thử lại sau."
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": msg,
                "detail": msg,
                "path": request.url.path,
            },
        )


def create_app(
    raw_csv_path: str | Path = "data/raw/books_raw.csv",
    processed_dir: str | Path = "data/processed",
    vector_db_dir: str | Path = "data/vector_db",
    reranker: CrossEncoderReranker | None = None,
    llm_client: GeminiClient | None = None,
    api_key: str | None = None,
    rate_limit_max_requests: int = 30,
    rate_limit_window_seconds: int = 60,
    cache_max_size: int = 256,
    cache_ttl_seconds: float = 300.0,
    cache_similarity_threshold: float = 0.95,
    query_embedder: Callable[[str], Any] | None = None,
    cors_allowed_origins: list[str] | None = None,
) -> FastAPI:
    """Factory khởi tạo ứng dụng FastAPI và quản lý vòng đời các bộ máy AI."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        proc_path = Path(processed_dir)
        bm25_path = proc_path / "bm25_index.json"
        chunks_path = proc_path / "books_chunks.json"
        clean_path = proc_path / "books_clean.json"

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

        active_reranker = reranker if reranker is not None else CrossEncoderReranker()
        active_llm = llm_client if llm_client is not None else GeminiClient()
        active_embedder = (
            query_embedder
            if query_embedder is not None
            else _resolve_query_embedder(vector_store)
        )

        hybrid_with_rerank = HybridRetriever(
            bm25_retriever=bm25,
            vector_store=vector_store,
            reranker=active_reranker,
        )

        search_cache = SemanticTTLLRUCache(
            max_size=cache_max_size,
            ttl_seconds=cache_ttl_seconds,
            similarity_threshold=cache_similarity_threshold,
            embed_fn=active_embedder,
        )
        chat_cache = SemanticTTLLRUCache(
            max_size=cache_max_size,
            ttl_seconds=cache_ttl_seconds,
            similarity_threshold=cache_similarity_threshold,
            embed_fn=active_embedder,
        )

        def invalidate_caches() -> None:
            search_cache.clear()
            chat_cache.clear()

        application.state.hybrid_engine = hybrid_with_rerank
        application.state.rag_engine = BookstoreRAGEngine(
            retriever=hybrid_with_rerank,
            llm_client=active_llm,
        )
        application.state.recommender = SemanticRecommender(vector_store=vector_store)
        application.state.memory_store = ConversationMemoryStore(max_turns=5)
        application.state.query_rewriter = ContextualQueryRewriter(llm_client=active_llm)
        application.state.search_cache = search_cache
        application.state.chat_cache = chat_cache
        application.state.sync_service = DocumentSyncService(
            vector_store=vector_store,
            lexical_search=bm25,
            index_path=bm25_path,
            on_sync_callback=invalidate_caches,
        )

        yield

        application.state.hybrid_engine = None
        application.state.rag_engine = None
        application.state.recommender = None
        application.state.memory_store = None
        application.state.query_rewriter = None
        application.state.search_cache = None
        application.state.chat_cache = None
        application.state.sync_service = None

    application = FastAPI(
        title="Bookstore AI Engine API",
        description=(
            "Hệ thống AI Nhà sách: Hybrid Search + Cross-Encoder Reranker "
            "+ Grounded RAG + Semantic Recommender + Semantic Cache"
        ),
        version="2.4.0",
        lifespan=lifespan,
    )

    configure_structured_logging()

    resolved_api_key = (
        api_key if api_key is not None else os.getenv("BOOKSTORE_API_KEY", "")
    )
    limiter = SlidingWindowRateLimiter(
        max_requests=rate_limit_max_requests,
        window_seconds=rate_limit_window_seconds,
    )
    allowed_origins = _resolve_cors_origins(cors_allowed_origins)

    application.add_middleware(
        APISecurityMiddleware,
        api_key=resolved_api_key,
        rate_limiter=limiter,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=all(origin != "*" for origin in allowed_origins),
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-ID",
            "X-Process-Time-Ms",
            "X-Cache",
            "X-Cache-Type",
            "X-Cache-Similarity",
        ],
    )
    application.add_middleware(RequestTracingMiddleware)
    _register_exception_handlers(application)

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

    @application.get("/metrics", tags=["System"])
    def get_metrics(request: Request) -> dict[str, dict[str, int | float | bool]]:
        """Trả về số liệu hiệu năng bộ nhớ đệm Exact + Semantic Cache."""
        s_cache: SemanticTTLLRUCache | None = getattr(
            request.app.state, "search_cache", None
        )
        c_cache: SemanticTTLLRUCache | None = getattr(
            request.app.state, "chat_cache", None
        )
        if s_cache is None or c_cache is None:
            raise HTTPException(
                status_code=503, detail="Hệ thống bộ nhớ đệm chưa sẵn sàng."
            )
        return {
            "search_cache": s_cache.stats(),
            "chat_cache": c_cache.stats(),
        }

    @application.post(
        "/api/v1/search", response_model=SearchResponse, tags=["Search"]
    )
    def search_books(
        payload: SearchRequest, request: Request, response: Response
    ) -> SearchResponse:
        """Tìm kiếm sách Hybrid Search (RRF), tùy chọn Reranker và Semantic Cache."""
        engine: HybridRetriever | None = getattr(
            request.app.state, "hybrid_engine", None
        )
        if engine is None:
            raise HTTPException(
                status_code=503, detail="Bộ máy tìm kiếm chưa sẵn sàng."
            )

        start_time = time.perf_counter()
        cache: SemanticTTLLRUCache | None = getattr(
            request.app.state, "search_cache", None
        )
        bypass_cache = "no-cache" in request.headers.get("cache-control", "").lower()
        namespace = build_cache_key(
            "search",
            top_k=payload.top_k,
            category=payload.category,
            bm25_weight=payload.bm25_weight,
            vector_weight=payload.vector_weight,
            use_reranker=payload.use_reranker,
            rrf_k=engine.rrf_k,
        )

        lookup = None
        query_vec = None
        if cache is not None and not bypass_cache:
            lookup, query_vec = cache.get_with_meta(namespace, payload.query)

        if lookup is not None and lookup.value is not None:
            response.headers["X-Cache"] = "HIT"
            response.headers["X-Cache-Type"] = lookup.hit_type
            response.headers["X-Cache-Similarity"] = f"{lookup.similarity:.4f}"
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return SearchResponse(
                query=payload.query,
                total_results=lookup.value["total_results"],
                latency_ms=elapsed_ms,
                results=[
                    SearchResultSchema(**item) for item in lookup.value["results"]
                ],
            )

        active_reranker = engine.reranker if payload.use_reranker else None
        retriever = HybridRetriever(
            bm25_retriever=engine.bm25_retriever,
            vector_store=engine.vector_store,
            reranker=active_reranker,
            rrf_k=engine.rrf_k,
            bm25_weight=payload.bm25_weight,
            vector_weight=payload.vector_weight,
        )
        hits = retriever.search(
            query_text=payload.query,
            top_k=payload.top_k,
            category_filter=payload.category,
        )

        if cache is not None:
            cache.set(
                namespace,
                payload.query,
                {
                    "total_results": len(hits),
                    "results": [hit.model_dump() for hit in hits],
                },
                vector=query_vec,
                auto_embed=bypass_cache,
            )

        response.headers["X-Cache"] = "BYPASS" if bypass_cache else "MISS"
        response.headers["X-Cache-Type"] = "BYPASS" if bypass_cache else "MISS"
        if lookup is not None:
            response.headers["X-Cache-Similarity"] = f"{lookup.similarity:.4f}"

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return SearchResponse(
            query=payload.query,
            total_results=len(hits),
            latency_ms=elapsed_ms,
            results=hits,
        )

    @application.post(
        "/api/v1/chat", response_model=ChatResponse, tags=["RAG Assistant"]
    )
    def chat_with_bookstore(
        payload: ChatRequest, request: Request, response: Response
    ) -> ChatResponse:
        """Hỏi đáp tư vấn sách có trích dẫn nguồn, nhớ ngữ cảnh và Semantic Cache."""
        rag_engine: BookstoreRAGEngine | None = getattr(
            request.app.state, "rag_engine", None
        )
        memory_store: ConversationMemoryStore | None = getattr(
            request.app.state, "memory_store", None
        )
        query_rewriter: ContextualQueryRewriter | None = getattr(
            request.app.state, "query_rewriter", None
        )
        if rag_engine is None or memory_store is None or query_rewriter is None:
            raise HTTPException(
                status_code=503, detail="Bộ máy RAG chưa sẵn sàng."
            )

        start_time = time.perf_counter()
        try:
            effective_query = payload.query.strip()
            if payload.session_id:
                history = memory_store.get_history(payload.session_id)
                effective_query = query_rewriter.rewrite(
                    query=effective_query,
                    history=history,
                )

            cache: SemanticTTLLRUCache | None = getattr(
                request.app.state, "chat_cache", None
            )
            bypass_cache = (
                "no-cache" in request.headers.get("cache-control", "").lower()
            )
            namespace = build_cache_key(
                "chat",
                top_k=payload.top_k,
                category=payload.category,
            )

            lookup = None
            query_vec = None
            if cache is not None and not bypass_cache:
                lookup, query_vec = cache.get_with_meta(namespace, effective_query)

            if lookup is not None and lookup.value is not None:
                response.headers["X-Cache"] = "HIT"
                response.headers["X-Cache-Type"] = lookup.hit_type
                response.headers["X-Cache-Similarity"] = f"{lookup.similarity:.4f}"
                if payload.session_id:
                    memory_store.append_turn(
                        session_id=payload.session_id,
                        user_query=payload.query,
                        assistant_answer=lookup.value["answer"],
                    )
                elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
                return ChatResponse(
                    query=payload.query,
                    rewritten_query=effective_query,
                    session_id=payload.session_id,
                    answer=lookup.value["answer"],
                    cited_doc_ids=list(lookup.value["cited_doc_ids"]),
                    has_sufficient_info=lookup.value["has_sufficient_info"],
                    latency_ms=elapsed_ms,
                    sources=[
                        SearchResultSchema(**item) for item in lookup.value["sources"]
                    ],
                )

            rag_result = rag_engine.ask(
                query=effective_query,
                top_k=payload.top_k,
                category_filter=payload.category,
            )

            if cache is not None:
                cache.set(
                    namespace,
                    effective_query,
                    {
                        "answer": rag_result.answer,
                        "cited_doc_ids": list(rag_result.cited_doc_ids),
                        "has_sufficient_info": rag_result.has_sufficient_info,
                        "sources": [src.model_dump() for src in rag_result.sources],
                    },
                    vector=query_vec,
                    auto_embed=bypass_cache,
                )

            response.headers["X-Cache"] = "BYPASS" if bypass_cache else "MISS"
            response.headers["X-Cache-Type"] = "BYPASS" if bypass_cache else "MISS"
            if lookup is not None:
                response.headers["X-Cache-Similarity"] = f"{lookup.similarity:.4f}"

            if payload.session_id:
                memory_store.append_turn(
                    session_id=payload.session_id,
                    user_query=payload.query,
                    assistant_answer=rag_result.answer,
                )
        except LLMClientError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Dịch vụ sinh ngôn ngữ (LLM) tạm thời gián đoạn: {exc}",
            ) from exc

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return ChatResponse(
            query=payload.query,
            rewritten_query=effective_query,
            session_id=payload.session_id,
            answer=rag_result.answer,
            cited_doc_ids=rag_result.cited_doc_ids,
            has_sufficient_info=rag_result.has_sufficient_info,
            latency_ms=elapsed_ms,
            sources=rag_result.sources,
        )

    @application.post(
        "/api/v1/chat/stream",
        tags=["RAG Assistant"],
        response_class=StreamingResponse,
    )
    def chat_stream_with_bookstore(
        payload: ChatRequest, request: Request
    ) -> StreamingResponse:
        """Hỏi đáp tư vấn sách theo thời gian thực qua giao thức Server-Sent Events (SSE)."""
        rag_engine: BookstoreRAGEngine | None = getattr(
            request.app.state, "rag_engine", None
        )
        memory_store: ConversationMemoryStore | None = getattr(
            request.app.state, "memory_store", None
        )
        query_rewriter: ContextualQueryRewriter | None = getattr(
            request.app.state, "query_rewriter", None
        )
        if rag_engine is None or memory_store is None or query_rewriter is None:
            raise HTTPException(
                status_code=503, detail="Bộ máy RAG chưa sẵn sàng."
            )

        def event_generator() -> Iterator[str]:
            start_time = time.perf_counter()
            try:
                effective_query = payload.query.strip()
                if payload.session_id:
                    history = memory_store.get_history(payload.session_id)
                    effective_query = query_rewriter.rewrite(
                        query=effective_query,
                        history=history,
                    )

                meta_event = {
                    "type": "metadata",
                    "query": payload.query,
                    "rewritten_query": effective_query,
                    "session_id": payload.session_id,
                }
                yield f"data: {json.dumps(meta_event, ensure_ascii=False)}\n\n"

                for event in rag_engine.ask_stream(
                    query=effective_query,
                    top_k=payload.top_k,
                    category_filter=payload.category,
                ):
                    if event.get("type") == "done":
                        event["latency_ms"] = round(
                            (time.perf_counter() - start_time) * 1000, 2
                        )
                        if payload.session_id:
                            memory_store.append_turn(
                                session_id=payload.session_id,
                                user_query=payload.query,
                                assistant_answer=str(event.get("answer", "")),
                            )
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except LLMClientError as exc:
                err_event = {
                    "type": "error",
                    "detail": f"Dịch vụ sinh ngôn ngữ (LLM) tạm thời gián đoạn: {exc}",
                }
                yield f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n"
            except Exception as exc:
                err_event = {
                    "type": "error",
                    "detail": f"Lỗi xử lý nội bộ trong luồng AI: {exc}",
                }
                yield f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post(
        "/api/v1/recommendations",
        response_model=RecommendationResponse,
        tags=["Recommendations"],
    )
    def recommend_books(
        payload: RecommendationRequest, request: Request
    ) -> RecommendationResponse:
        """Gợi ý sách tương tự (book_id) hoặc cá nhân hóa theo lịch sử (viewed_book_ids)."""
        recommender: SemanticRecommender | None = getattr(
            request.app.state, "recommender", None
        )
        if recommender is None:
            raise HTTPException(
                status_code=503, detail="Bộ máy gợi ý chưa sẵn sàng."
            )

        start_time = time.perf_counter()
        try:
            if payload.viewed_book_ids:
                mode = "user_profile"
                recs = recommender.recommend_for_user(
                    viewed_book_ids=payload.viewed_book_ids,
                    weights=payload.weights,
                    top_k=payload.top_k,
                    category_filter=payload.category,
                )
            else:
                mode = "similar_books"
                recs = recommender.recommend_similar_books(
                    book_id=str(payload.book_id),
                    top_k=payload.top_k,
                    category_filter=payload.category,
                )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return RecommendationResponse(
            mode=mode,
            total_results=len(recs),
            latency_ms=elapsed_ms,
            recommendations=recs,
        )

    application.include_router(sync_router)

    return application


app = create_app()

# 📚 Bookstore AI Engine

Hệ thống tìm kiếm lai (**Hybrid RAG**), hỏi đáp trích dẫn nguồn (**Streaming SSE**) và gợi ý sách ngữ nghĩa dành cho nhà sách — đóng gói theo chuẩn **AI Microservice** với FastAPI, Streamlit Inspector, bảo mật API Key/Rate Limit, Semantic Cache và Docker Multi-stage.

> **Trạng thái dự án:** Hoàn thiện đầy đủ kiến trúc lõi, kiểm thử tự động, đóng gói Docker (2 chế độ: Compose 2 container & 1-container Demo) và Blueprint triển khai microservice (`render.yaml`).

---

## 1. Bài toán & Mục tiêu kỹ thuật

Các hệ thống tìm kiếm nhà sách truyền thống dựa trên `SQL LIKE` thường thất bại trước hai nhóm truy vấn thực tế:
- **Truy vấn ngữ nghĩa / ý niệm** (ví dụ: *"cách lập trình viên viết code đẹp và dễ sửa"* hoặc *"tiểu thuyết phiêu lưu của chàng chăn cừu"*): không khớp từ khóa chính xác.
- **Truy vấn tên riêng / mã ISBN** (ví dụ: *"Martin Kleppmann"*, *"Clean Code"*): chỉ dùng Vector Search dễ bị trôi hạng trước từ khóa hiếm/chính xác.

**Giải pháp:** Thiết kế đường ống truy xuất 2 tầng (**BM25 + Dense Vector HNSW → RRF Fusion → Cross-Encoder Reranking**) kết hợp **LLM sinh câu trả lời có căn cứ (Grounded Generation)**, **bộ nhớ hội thoại đa lượt (Contextual Query Rewriting)** và **bộ nhớ đệm 2 tầng (Exact + Semantic Cache)** để tối ưu cả độ chính xác lẫn độ trễ.

---

## 2. Kiến trúc hệ thống

```mermaid
flowchart TB
    subgraph Offline["1. Luồng Offline Indexing (src/data/)"]
        CSV["data/raw/books_raw.csv<br/>(9 dòng: 6 sách hợp lệ + 3 dòng lỗi kiểm thử)"]
        CLN["Làm sạch HTML, khử trùng lặp<br/>& kiểm định Pydantic (cleaner.py)"]
        CHK["Recursive Text Chunker<br/>(chunk_size=250, overlap=40)"]
        BM25_I["BM25 JSON Index<br/>(data/processed/bm25_index.json)"]
        VEC_I["Bi-Encoder đa ngôn ngữ (384 chiều)<br/>paraphrase-multilingual-MiniLM-L12-v2<br/>-> ChromaDB HNSW"]
        CSV --> CLN --> CHK
        CHK --> BM25_I
        CHK --> VEC_I
    end

    subgraph Online["2. Luồng Online Serving (src/api/ & src/core/)"]
        REQ["Client / Streamlit UI<br/>(X-API-Key, CORS, Rate Limiting)"]
        CACHE["SemanticTTLLRUCache<br/>(Exact SHA-256 + Cosine >= 0.95)"]
        MEM["Multi-turn Memory &<br/>Query Rewriting (memory.py)"]
        HYB["Hybrid Retrieval (RRF)<br/>BM25 + ChromaDB HNSW"]
        RRK["Cross-Encoder Reranker (lazy-load)<br/>mmarco-mMiniLMv2-L12-H384-v1"]
        LLM["Gemini API (gemini-3.5-flash-lite)<br/>Streaming SSE + Kiểm tra trích dẫn"]
        SYNC["POST /api/v1/documents/sync<br/>(Đồng bộ sách mới từ Backend ngoài)"]

        REQ --> CACHE
        CACHE -->|Cache HIT ~2.1–2.6 ms| REQ
        CACHE -->|Cache MISS| MEM --> HYB --> RRK --> LLM --> REQ
        SYNC -.-> CLN
    end
```


### Minh họa giao diện & API

| RAG Chat đa lượt (Streaming SSE & Trích dẫn) | Hybrid Search + Explainable AI Inspector |
| :---: | :---: |
| ![RAG Chat Streaming](docs/images/01_rag_chat_streaming.png) | ![Hybrid Search Inspector](docs/images/02_hybrid_search_inspector.png) |

| Gợi ý sách ngữ nghĩa (Recommendations) | Swagger UI — 7 Microservice Endpoints |
| :---: | :---: |
| ![Recommendations](docs/images/03_recommendations_tab.png) | ![Swagger API Docs](docs/images/04_swagger_api_docs.png) |

### Các mô hình & cấu hình mặc định
| Thành phần | Mô hình / Thuật toán | Tệp cấu hình |
| --- | --- | --- |
| **Lexical Retrieval** | BM25 tự cài đặt + lưu/nạp JSON index | `src/core/lexical_search.py` |
| **Bi-Encoder Embedding** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 chiều) | `src/core/config.py` |
| **Vector Store** | ChromaDB nhúng (chỉ mục đồ thị HNSW + lọc metadata) | `src/core/vector_store.py` |
| **Hybrid Fusion** | Reciprocal Rank Fusion (RRF) | `src/core/hybrid_search.py` |
| **Cross-Encoder Reranker** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (nạp lười khi cần) | `src/core/reranker.py` |
| **LLM Generator** | `gemini-3.5-flash-lite` qua `google-genai` SDK (sync & stream) | `src/core/llm_client.py` |
| **Retrieval Defaults** | `TOP_K_RETRIEVAL = 20`, `TOP_K_RERANK = 5` | `src/core/config.py` |

---

## 3. Đánh đổi kỹ thuật (Engineering Trade-offs)

| Quyết định thiết kế | Lựa chọn hiện tại | Lý do & phương án nâng cấp khi mở rộng |
| --- | --- | --- |
| **Vector Database** | **ChromaDB nhúng** (persistent volume local) | Giảm số container và phụ thuộc hạ tầng cho bản MVP/portfolio. Khi mở rộng nhiều replica hoặc hàng triệu vector, tách sang **Qdrant / Qdrant Cloud** để lưu trữ bền vững độc lập với container API. |
| **Chiến lược truy xuất 2 tầng** | **Bi-Encoder (nhanh) + Cross-Encoder (chính xác)** | Chạy Cross-Encoder trực tiếp trên toàn kho rất chậm trên CPU; chỉ chấm điểm lại Top ứng viên từ Hybrid Search giữ độ trễ khả thi mà vẫn cải thiện thứ hạng. |
| **Quản lý bộ nhớ mô hình** | **PyTorch CPU wheel + lazy-load Reranker + 1 Uvicorn worker** | Cài bản PyTorch CPU tránh kéo gói CUDA `> 2.5 GB`. Giới hạn `TOKENIZERS_PARALLELISM=false` và `OMP_NUM_THREADS=1` giúp giảm số luồng nền (từ `74` PIDs ở container `api` xuống `52` PIDs ở container gộp demo). |
| **Triển khai thực tế (Chi phí vs. Kiến trúc)** | **Giữ `render.yaml` Blueprint + `Dockerfile.hf` 1-container Demo + HTTPS Tunnel tạm khi demo** | Đo thực tế cho thấy `bookstore-api` tiêu thụ **`1.209 GiB` RAM** (đủ Bi-Encoder + Cross-Encoder + ChromaDB), vượt ngưỡng các gói web miễn phí nhỏ; đồng thời Render Blueprint và Docker trên Hugging Face Spaces hiện yêu cầu gói trả phí. Do đó dự án giữ sẵn cấu hình Cloud/Blueprint trong repo nhưng ưu tiên chạy local container và mở tunnel tạm (Cloudflare Tunnel / ngrok) khi demo trực tiếp để không phát sinh phí hay lỗi OOM (`exit 137`). |
| **Dữ liệu hạt giống (`books_raw.csv`)** | **6 đầu sách hợp lệ + 3 dòng lỗi kiểm thử có chủ đích** | Đảm bảo repo gọn, tái lập tức thì pipeline làm sạch (strip HTML `<br>`, loại bản trùng, từ chối giá âm/mô tả ngắn) và hỗ trợ mở rộng động qua `POST /api/v1/documents/sync`. |

---

## 4. Kết quả đo lường & Kiểm thử thực tế

### 4.1. Hiệu năng độ trễ & tài nguyên Docker (đo trực tiếp trên máy cục bộ)

| Hạng mục đo | Kết quả thực tế | Ghi chú kỹ thuật |
| --- | --- | --- |
| **`bookstore-api` RAM** | **`1.209 GiB`** (`74` PIDs) | Đã nạp đầy đủ Bi-Encoder, Cross-Encoder & ChromaDB |
| **`bookstore-ui` RAM** | **`38.64 – 38.82 MiB`** (`1` PID) | Trạng thái chờ (tăng thêm theo số phiên trình duyệt) |
| **1-container Demo (`bookstore-demo`)** | **`1.138 GiB`** (`52` PIDs) | Gộp FastAPI nội bộ (`127.0.0.1:8000`) + Streamlit (`7860`), đo sau khi `/_stcore/health` trả `200 OK` |
| **Kích thước Docker Image** | **`710 MB`** nén / **`3.29 GB`** giải nén | Multi-stage Build (`builder` → `runtime`), PyTorch CPU, user non-root `appuser` |
| **`GET /health` Latency** | **`2.48 – 7.68 ms`** *(lần đầu: `28.29 ms`)* | Kiểm tra bên trong container `bookstore-api` |
| **Search Cold `MISS` (`use_reranker=True`)** | **`11,195.65 ms`** | Lần đầu nạp trọng số Cross-Encoder vào RAM + suy luận CPU |
| **Search Warm `MISS` (`use_reranker=True`)** | **`1,406.24 ms`** | Model đã nằm sẵn trong RAM, truy vấn Hybrid + Rerank trên CPU |
| **Search Exact Cache `HIT`** | **`2.13 – 2.63 ms`** *(sau idle: `82.05 ms`)* | Nhanh hơn **~535×** so với Warm `MISS` (`1406.24 / 2.63`) |

> **Observability & Bảo mật:** Mọi response đính kèm header `X-Request-ID`, `X-Process-Time-Ms`, `X-Cache` (`MISS`/`HIT`) và `X-Cache-Type` (`EXACT`/semantic/`MISS`), kèm log truy cập JSON có cấu trúc (`bookstore.access`) và endpoint `/metrics`.

### 4.2. Đánh giá chất lượng truy xuất (IR Evaluation)

Đo trên `GOLDEN_DATASET` trong `src/evaluation/benchmark.py` (**6 truy vấn tiếng Việt**, ánh xạ về mã sách gốc `B01`–`B06`, Top-3):

| Chiến lược tìm kiếm | Precision@3 | Recall@3 | MRR | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: |
| **1. BM25 Only (Từ khóa)** | `0.3333` | `1.0000` | `1.0000` | `0.14` |
| **2. Vector Only (HNSW)** | `0.3333` | `1.0000` | `0.9167` | `35.53` |
| **3. Hybrid Search (RRF)** | `0.3333` | `1.0000` | `1.0000` | `39.58` |

* **Lưu ý diễn giải chỉ số:**
  * Mỗi truy vấn chỉ gán đúng **1** mã sách liên quan (`|relevant_doc_ids| = 1`), nên **giá trị tối đa lý thuyết** của `Precision@3` là `1/3 = 0.3333`.
  * `Vector Only` đạt `MRR = 0.9167` (5/6 truy vấn đứng #1, 1/6 đứng #2); **Hybrid Search (RRF)** khôi phục `MRR` lên **`1.0000`** với chi phí hợp nhất chỉ **`+4.05 ms`** so với Vector Only.
  * Tập dữ liệu hạt giống hiện chỉ có **6 đầu sách hợp lệ** (nên BM25 cũng đạt `1.0000`) và script này chưa bật Cross-Encoder Reranker. Khi mở rộng lên hàng nghìn đầu sách với nhiều cách diễn đạt đồng nghĩa, khoảng cách chất lượng của Hybrid + Reranker mới bộc lộ rõ rệt.

Tái lập bảng số liệu:
```bash
python -m src.evaluation.benchmark
```

### 4.3. Kiểm thử tự động (Pytest & Ruff)

- `tests/` gồm **24 module kiểm thử** + `conftest.py`, bao phủ: toán học Cosine/RRF, Cleaner, Chunker, Pipeline, BM25, Semantic Search, Vector Store, Hybrid Search, Reranker, LLM Client, RAG Engine, Memory, Recommender, API, Streaming SSE, Security/Rate Limit, Observability, Semantic Cache, Document Sync, Evaluation, UI Helpers và Docker/Render Config.
- Kết quả chạy toàn bộ suite: **`92 passed in 36.76s`** (`pytest -q`, sử dụng model caching dùng chung trong `tests/conftest.py`). Riêng kiểm tra hạ tầng Docker/Render (`tests/test_docker_config.py`): **`4 passed in 0.12s`**.

## 5. Khởi chạy nhanh (< 5 phút)

### Cách 1: Docker Compose (Khuyến nghị — 2 container tách biệt)

1. Tạo file `.env` từ mẫu và điền `GEMINI_API_KEY` thật (tùy chọn đặt `BOOKSTORE_API_KEY` để bật xác thực):
   ```bash
   cp .env.example .env
   ```
   *(Trên Windows CMD dùng `copy .env.example .env`.)*

2. Build và khởi chạy hệ thống (image tự động tách volume cho `data/processed`, `data/vector_db` và cache mô hình HuggingFace `HF_HOME`):
   ```bash
   docker compose up --build -d
   docker compose ps
   ```

3. Truy cập dịch vụ:
   - **Streamlit UI + Explainable AI Inspector** (3 tab: Chat, Search, Recommendations): `http://localhost:8501`
   - **FastAPI Swagger UI:** `http://localhost:8000/docs`
   - **Health & Metrics:** `http://localhost:8000/health` · `http://localhost:8000/metrics`

### Cách 2: Chạy gộp 1 Container Demo (`Dockerfile.hf`)

Phù hợp khi cần đóng gói gọn 1 cổng duy nhất (Streamlit mở ở `7860`, FastAPI chỉ lắng nghe nội bộ `127.0.0.1:8000`):

```bash
docker build -f Dockerfile.hf -t bookstore-hf-demo .
docker run --rm -p 7860:7860 --env-file .env -e PORT=7860 -e BOOKSTORE_API_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000) --name bookstore-demo bookstore-hf-demo
```

*(Để tránh tải lại trọng số mô hình mỗi lần chạy, thêm `-v bookstore-ai-engine_hf_model_cache:/home/appuser/.cache/huggingface`.)*

### Cách 3: Chạy cục bộ với `.venv` (Phát triển & Kiểm thử)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
# Chạy API:
uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
# Mở terminal thứ 2 chạy UI:
streamlit run src/ui/streamlit_app.py
```

Chạy kiểm thử & lint:
```bash
pytest -q
ruff check src/ tests/
```

---

## 6. Giao diện API & Biến môi trường

### Các endpoint chính
| Method | Endpoint | Nhóm (Tag) | Chức năng |
| --- | --- | --- | --- |
| `GET` | `/health` | System | Kiểm tra trạng thái dịch vụ (dùng cho Docker/Cloud healthcheck) |
| `GET` | `/metrics` | System | Thông số vận hành & thống kê bộ nhớ đệm |
| `POST` | `/api/v1/search` | Search | Tìm kiếm lai BM25 + Vector HNSW + RRF + Cross-Encoder Rerank (`SearchResponse`) |
| `POST` | `/api/v1/chat` | RAG Assistant | Hỏi đáp RAG chuẩn JSON không streaming (`ChatResponse`) |
| `POST` | `/api/v1/chat/stream` | RAG Assistant | Hỏi đáp RAG streaming (SSE) kèm bộ nhớ đa lượt & trích dẫn (`StreamingResponse`) |
| `POST` | `/api/v1/recommendations` | Recommendations | Gợi ý sách tương đồng ngữ nghĩa / theo lịch sử xem (`RecommendationResponse`) |
| `POST` | `/api/v1/documents/sync` | Microservice Data Sync | Đồng bộ nóng dữ liệu sách vào Hybrid Search (BM25 + Vector DB) (`DocumentSyncResponse`) |

*(Tài liệu schema request/response đầy đủ có sẵn tại `/docs` khi API đang chạy.)*


### Biến môi trường (`.env`)
| Biến | Bắt buộc | Mô tả |
| --- | --- | --- |
| `GEMINI_API_KEY` | Có (cho RAG Chat) | Khóa gọi Gemini API (`gemini-3.5-flash-lite`) |
| `BOOKSTORE_API_KEY` | Tùy chọn | Nếu đặt giá trị, toàn bộ API được bảo vệ qua header `X-API-Key` |
| `BOOKSTORE_API_URL` | Tùy chọn | URL backend mà Streamlit gọi tới (Compose: `http://api:8000`, Local: `http://127.0.0.1:8000`) |
| `BOOKSTORE_CORS_ORIGINS` | Tùy chọn | Danh sách origin được phép gọi API từ trình duyệt (phân tách dấu `,`) |
| `EMBEDDING_MODEL_NAME` | Tùy chọn | Mặc định `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `TOP_K_RETRIEVAL` / `TOP_K_RERANK` | Tùy chọn | Mặc định `20` / `5` |
| `TOKENIZERS_PARALLELISM` / `OMP_NUM_THREADS` | Khuyến nghị trên container | Đặt `false` / `1` để giảm luồng nền và giữ RAM ổn định |

---

## 7. Cấu trúc thư mục

```text
bookstore-ai-engine/
├── data/raw/books_raw.csv            # Dữ liệu hạt giống (6 sách hợp lệ + 3 dòng lỗi test)
├── notebooks/
│   └── 01_math_similarity_benchmark.ipynb
├── scripts/
│   └── start_all.sh                  # Script điều phối FastAPI nội bộ + Streamlit
├── src/
│   ├── api/                          # app.py, security.py, observability.py, sync_routes.py
│   ├── core/                         # config, schemas, lexical/semantic/hybrid search,
│   │                                 # vector_store, reranker, llm_client, rag_engine,
│   │                                 # memory, recommender, cache, semantic_cache, document_sync
│   ├── data/                         # cleaner.py, chunker.py, pipeline.py
│   ├── evaluation/                   # metrics.py, benchmark.py
│   ├── ui/streamlit_app.py           # Giao diện Chat / Search / Recommendations + Inspector
│   └── main.py
├── tests/                            # conftest.py + 24 module kiểm thử Pytest
├── Dockerfile                        # Multi-stage build (non-root, hỗ trợ ${PORT})
├── Dockerfile.hf                     # Gộp 1 container FastAPI + Streamlit Demo
├── docker-compose.yml                # Điều phối api + ui kèm volumes & healthcheck
├── render.yaml                       # Blueprint triển khai 2 microservice trên Render
├── .env.example
└── requirements.txt
```

---

## 8. Lộ trình mở rộng (Scaling Roadmap)

- Chuyển Vector Store từ **ChromaDB nhúng** sang **Qdrant Cloud** / PostgreSQL (`pgvector`) khi dữ liệu tăng lên hàng chục nghìn đầu sách hoặc chạy nhiều instance API.
- Đưa `SemanticTTLLRUCache` lên **Redis** để chia sẻ cache xuyên suốt các worker/replica.
- Tối ưu suy luận mô hình bằng **ONNX Runtime / INT8 Quantization** để giảm mức RAM dưới `500 MB` và hạ độ trễ Warm `MISS` trên CPU.
- Tích hợp **CI/CD (GitHub Actions)** tự động chạy `ruff`, `pytest` và `benchmark` ở mỗi Pull Request, kèm theo dõi chất lượng truy xuất thực tế bằng **Langfuse / Prometheus + Grafana**.

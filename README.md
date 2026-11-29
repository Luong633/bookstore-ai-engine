# 📚 Bookstore AI Engine

Hệ thống tìm kiếm thông minh (**Hybrid Search Engine**) dành cho nhà sách, kết hợp tìm kiếm từ khóa truyền thống (**BM25**) với tìm kiếm ngữ nghĩa học sâu (**Dense Vector Embeddings + ChromaDB HNSW**) và hợp nhất xếp hạng bằng thuật toán **RRF**.

## 🚀 Kiến trúc & Tính năng chính
- **Data Pipeline (`src/data/`):** Thu thập dữ liệu từ CSV, làm sạch thẻ HTML, khử trùng lặp, kiểm định hợp đồng dữ liệu bằng **Pydantic** và chia nhỏ văn bản đệ quy (**Recursive Text Chunking**).
- **Lexical Search (`src/core/lexical_search.py`):** Tự cài đặt thuật toán **BM25** từ gốc, hỗ trợ lưu/nạp chỉ mục JSON để tối ưu thời gian khởi động.
- **Semantic Search & Vector DB (`src/core/semantic_search.py`, `src/core/vector_store.py`):** Mã hóa văn bản đa ngôn ngữ thành vector 384 chiều (`paraphrase-multilingual-MiniLM-L12-v2`), lưu trữ bền vững và truy vấn xấp xỉ siêu tốc qua đồ thị **HNSW** trên **ChromaDB** kèm bộ lọc metadata.
- **Hybrid Search (`src/core/hybrid_search.py`):** Hợp nhất kết quả BM25 và Vector Search bằng thuật toán **Reciprocal Rank Fusion (RRF)**, cho phép tùy chỉnh trọng số ưu tiên theo từng bài toán.
- **Quality Control (`tests/`):** Toàn bộ 20 kịch bản kiểm thử tự động với **Pytest** và chuẩn hóa mã nguồn bằng **Ruff**.

## 🛠️ Công nghệ sử dụng
- **Ngôn ngữ:** Python 3.11+
- **AI / Vector DB / Data:** PyTorch, Sentence-Transformers, ChromaDB, NumPy, Pandas, Pydantic
- **Testing & Linting:** Pytest, Ruff

## ⚙️ Hướng dẫn cài đặt & sử dụng

1. **Tạo và kích hoạt môi trường ảo:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
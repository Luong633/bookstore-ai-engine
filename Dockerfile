# Sử dụng Python 3.11 bản slim gọn nhẹ, tương thích tốt với PyTorch và ChromaDB
FROM python:3.11-slim

# Thiết lập biến môi trường chuẩn cho Python trong container
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Cài đặt công cụ hệ thống tối thiểu (curl phục vụ healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Cài PyTorch bản CPU trước để chặn tải gói GPU CUDA nặng > 2.5 GB
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

# Tận dụng Docker Layer Cache: cài thư viện trước khi chép mã nguồn
COPY requirements.txt .
RUN pip install -r requirements.txt

# Chép mã nguồn ứng dụng và dữ liệu thô ban đầu
COPY src/ ./src/
COPY data/raw/ ./data/raw/

# Tạo user thường (non-root) và cấp quyền thư mục dữ liệu + thư mục cache mô hình
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/processed /app/data/vector_db /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

EXPOSE 8000 8501

# Lệnh mặc định khởi chạy FastAPI Backend
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
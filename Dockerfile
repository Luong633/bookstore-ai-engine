# ===== Stage 1: Builder (cài thư viện & wheel CPU vào /opt/venv) =====
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Cài PyTorch bản CPU trước để chặn tải gói GPU CUDA nặng > 2.5 GB
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

# Tận dụng Docker Layer Cache: cài requirements trước khi chép mã nguồn ở stage sau
COPY requirements.txt .
RUN pip install -r requirements.txt


# ===== Stage 2: Runtime (image gọn nhẹ, không chứa compiler, chạy non-root) =====
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Chỉ cài curl để phục vụ healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Sao chép môi trường Python đã cài sẵn từ builder
COPY --from=builder /opt/venv /opt/venv

# Chép mã nguồn ứng dụng và dữ liệu thô ban đầu
COPY src/ ./src/
COPY data/raw/ ./data/raw/

# Tạo user thường (non-root) và cấp quyền thư mục ghi dữ liệu + cache model HuggingFace
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/processed /app/data/vector_db /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

EXPOSE 8000 8501

CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

FROM python:3.11-slim

# Ngăn Python tạo file .pyc rác và đẩy log ra terminal ngay lập tức
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Cài đặt curl để phục vụ cơ chế HEALTHCHECK của Docker
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Cài PyTorch bản CPU trước để tiết kiệm hơn 2GB dung lượng thư viện GPU không cần thiết
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Tận dụng Layer Caching: cài thư viện trước khi chép mã nguồn
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Sao chép mã nguồn ứng dụng và dữ liệu thô
COPY src/ ./src/
COPY data/raw/ ./data/raw/

EXPOSE 8000

# Tự động kiểm tra sức khỏe API mỗi 30 giây (cho phép 60 giây đầu để tải mô hình AI)
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Bắt buộc bind host 0.0.0.0 để nhận kết nối từ bên ngoài Container
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
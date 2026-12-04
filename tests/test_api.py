from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app


@pytest.fixture
def api_client(tmp_path: Path) -> Iterator[TestClient]:
    """Khởi tạo FastAPI TestClient trên dữ liệu tạm cô lập hoàn toàn."""
    raw_csv = tmp_path / "books_raw.csv"
    df = pd.DataFrame(
        [
            {
                "doc_id": "B01",
                "title": "Designing Data-Intensive Applications",
                "author": "Martin Kleppmann",
                "category": "System Design",
                "price": 450000,
                "content": "Kiến trúc hệ thống phân tán và xử lý dữ liệu lớn.",
                "isbn": "978-1449373320",
            },
            {
                "doc_id": "B02",
                "title": "Clean Code",
                "author": "Robert C. Martin",
                "category": "Software Engineering",
                "price": 220000,
                "content": "Kỹ thuật viết mã nguồn sạch, tái cấu trúc hàm và tổ chức phần mềm.",
                "isbn": "978-0132350884",
            },
        ]
    )
    df.to_csv(raw_csv, index=False)

    test_app = create_app(
        raw_csv_path=raw_csv,
        processed_dir=tmp_path / "processed",
        vector_db_dir=tmp_path / "vector_db",
    )
    with TestClient(test_app) as client:
        yield client


def test_health_endpoint(api_client: TestClient) -> None:
    """Kiểm tra API /health báo cáo đúng trạng thái và số lượng tài liệu."""
    response = api_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["bm25_documents"] == 2
    assert data["vector_documents"] == 2


def test_search_endpoint_returns_ranked_results(api_client: TestClient) -> None:
    """Kiểm tra POST /api/v1/search trả về đúng sách và đo được latency."""
    response = api_client.post(
        "/api/v1/search",
        json={
            "query": "cách lập trình viên viết code đẹp và dễ bảo trì",
            "top_k": 2,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_results"] >= 1
    assert body["latency_ms"] >= 0
    assert body["results"][0]["doc_id"] == "B02_chunk_0"


def test_search_endpoint_with_category_filter(api_client: TestClient) -> None:
    """Kiểm tra tham số lọc thể loại qua HTTP Request."""
    response = api_client.post(
        "/api/v1/search",
        json={
            "query": "sách công nghệ",
            "top_k": 5,
            "category": "System Design",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_results"] == 1
    assert body["results"][0]["doc_id"] == "B01_chunk_0"


def test_search_endpoint_rejects_invalid_payload(api_client: TestClient) -> None:
    """Kiểm tra FastAPI + Pydantic tự động chặn request sai hợp đồng (mã lỗi 422)."""
    response = api_client.post(
        "/api/v1/search",
        json={"query": "", "top_k": 0},
    )
    assert response.status_code == 422
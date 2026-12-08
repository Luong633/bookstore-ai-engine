from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.llm_client import LLMClientError


@pytest.fixture
def mock_llm() -> MagicMock:
    """Giả lập GeminiClient để test API /chat nhanh và không tốn quota."""
    client = MagicMock()
    client.generate.return_value = """{
      "answer": "Bạn nên đọc cuốn Clean Code [B02_chunk_0] để viết mã nguồn sạch hơn.",
      "cited_doc_ids": ["B02_chunk_0"],
      "has_sufficient_info": true
    }"""
    return client


@pytest.fixture
def mock_reranker() -> MagicMock:
    """Giả lập CrossEncoderReranker giữ nguyên thứ tự và gắn rerank_score."""
    reranker = MagicMock()

    def fake_rerank(query_text: str, candidates: list, top_k: int = 5) -> list:
        return [
            item.model_copy(update={"rerank_score": 0.95, "final_score": 0.95})
            for item in candidates[:top_k]
        ]

    reranker.rerank.side_effect = fake_rerank
    return reranker


@pytest.fixture
def api_client(
    tmp_path: Path, mock_reranker: MagicMock, mock_llm: MagicMock
) -> Iterator[TestClient]:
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
            {
                "doc_id": "B03",
                "title": "Microservices Patterns",
                "author": "Chris Richardson",
                "category": "System Design",
                "price": 390000,
                "content": "Thiết kế hệ thống phân tán microservices và giao tiếp bất đồng bộ.",
                "isbn": "978-1617294549",
            },
        ]
    )
    df.to_csv(raw_csv, index=False)

    test_app = create_app(
        raw_csv_path=raw_csv,
        processed_dir=tmp_path / "processed",
        vector_db_dir=tmp_path / "vector_db",
        reranker=mock_reranker,
        llm_client=mock_llm,
    )
    with TestClient(test_app) as client:
        yield client


def test_health_endpoint(api_client: TestClient) -> None:
    """Kiểm tra API /health báo cáo đúng trạng thái và số lượng tài liệu."""
    response = api_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["bm25_documents"] == 3
    assert data["vector_documents"] == 3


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


def test_search_endpoint_with_reranker_flag(
    api_client: TestClient, mock_reranker: MagicMock
) -> None:
    """Kiểm tra bật use_reranker=True kích hoạt tầng tinh lọc Cross-Encoder."""
    response = api_client.post(
        "/api/v1/search",
        json={
            "query": "viết mã nguồn sạch",
            "top_k": 2,
            "use_reranker": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["results"][0]["rerank_score"] == 0.95
    mock_reranker.rerank.assert_called_once()


def test_search_endpoint_with_category_filter(api_client: TestClient) -> None:
    """Kiểm tra tham số lọc thể loại qua HTTP Request."""
    response = api_client.post(
        "/api/v1/search",
        json={
            "query": "sách công nghệ",
            "top_k": 5,
            "category": "Software Engineering",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_results"] == 1
    assert body["results"][0]["doc_id"] == "B02_chunk_0"


def test_search_endpoint_rejects_invalid_payload(api_client: TestClient) -> None:
    """Kiểm tra FastAPI + Pydantic tự động chặn request sai hợp đồng (mã lỗi 422)."""
    response = api_client.post(
        "/api/v1/search",
        json={"query": "", "top_k": 0},
    )
    assert response.status_code == 422


def test_chat_endpoint_returns_rag_response(api_client: TestClient) -> None:
    """Kiểm tra POST /api/v1/chat trả về câu trả lời có trích dẫn nguồn."""
    response = api_client.post(
        "/api/v1/chat",
        json={"query": "Sách nào dạy viết code sạch?", "top_k": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["has_sufficient_info"] is True
    assert body["cited_doc_ids"] == ["B02_chunk_0"]
    assert "Clean Code" in body["answer"]
    assert len(body["sources"]) == 2


def test_chat_endpoint_handles_llm_failure_gracefully(
    api_client: TestClient, mock_llm: MagicMock
) -> None:
    """Khi Gemini API lỗi, endpoint /chat phải trả về mã 502 rõ ràng thay vì sập 500."""
    mock_llm.generate.side_effect = LLMClientError("Gemini timeout")

    response = api_client.post(
        "/api/v1/chat",
        json={"query": "Tư vấn sách giúp tôi"},
    )
    assert response.status_code == 502
    assert "LLM" in response.json()["detail"]


def test_recommendations_endpoint_similar_and_user_profile(
    api_client: TestClient,
) -> None:
    """Kiểm tra cả 2 chế độ gợi ý: sách tương tự và cá nhân hóa theo lịch sử."""
    res_similar = api_client.post(
        "/api/v1/recommendations",
        json={"book_id": "B01", "top_k": 2},
    )
    assert res_similar.status_code == 200
    body_sim = res_similar.json()
    assert body_sim["mode"] == "similar_books"
    assert all(item["book_id"] != "B01" for item in body_sim["recommendations"])

    res_user = api_client.post(
        "/api/v1/recommendations",
        json={"viewed_book_ids": ["B01", "B02"], "weights": [1.0, 1.5], "top_k": 1},
    )
    assert res_user.status_code == 200
    body_user = res_user.json()
    assert body_user["mode"] == "user_profile"
    assert body_user["recommendations"][0]["book_id"] == "B03"


def test_recommendations_endpoint_rejects_empty_target(
    api_client: TestClient,
) -> None:
    """Chặn request gợi ý nếu không truyền book_id lẫn viewed_book_ids."""
    response = api_client.post(
        "/api/v1/recommendations",
        json={"top_k": 3},
    )
    assert response.status_code == 422

def test_chat_endpoint_multi_turn_rewrites_follow_up_query(
    api_client: TestClient, mock_llm: MagicMock
) -> None:
    """Kiểm tra hội thoại 2 lượt trên cùng session_id tự động viết lại câu hỏi nối tiếp."""
    mock_llm.generate.side_effect = [
        # Lượt 1: không có lịch sử -> chỉ gọi LLM 1 lần để sinh câu trả lời RAG
        """{
          "answer": "Bạn nên đọc cuốn Clean Code [B02_chunk_0].",
          "cited_doc_ids": ["B02_chunk_0"],
          "has_sufficient_info": true
        }""",
        # Lượt 2 (lần gọi 1): viết lại câu truy vấn nối tiếp
        "Cuốn sách Clean Code giá bao nhiêu?",
        # Lượt 2 (lần gọi 2): sinh câu trả lời RAG cho câu truy vấn đã viết lại
        """{
          "answer": "Cuốn Clean Code có giá 220.000đ [B02_chunk_0].",
          "cited_doc_ids": ["B02_chunk_0"],
          "has_sufficient_info": true
        }""",
    ]

    res1 = api_client.post(
        "/api/v1/chat",
        json={"query": "Sách nào dạy viết code sạch?", "session_id": "sess_01"},
    )
    assert res1.status_code == 200
    assert res1.json()["rewritten_query"] == "Sách nào dạy viết code sạch?"

    res2 = api_client.post(
        "/api/v1/chat",
        json={"query": "Cuốn đó giá bao nhiêu?", "session_id": "sess_01"},
    )
    assert res2.status_code == 200
    body2 = res2.json()
    assert body2["query"] == "Cuốn đó giá bao nhiêu?"
    assert body2["rewritten_query"] == "Cuốn sách Clean Code giá bao nhiêu?"
    assert "220.000" in body2["answer"]
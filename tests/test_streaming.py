import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.llm_client import GeminiClient, LLMClientError
from src.core.rag_engine import BookstoreRAGEngine
from src.core.schemas import SearchResultSchema


def test_gemini_client_generate_stream_yields_chunks() -> None:
    """Kiểm tra GeminiClient.generate_stream trả về lần lượt từng mảnh văn bản."""
    llm = GeminiClient(api_key="fake-key")

    chunk1 = MagicMock(text="Cuốn sách ")
    chunk2 = MagicMock(text="")
    chunk3 = MagicMock(text="Clean Code.")

    mock_sdk = MagicMock()
    mock_sdk.models.generate_content_stream.return_value = iter([chunk1, chunk2, chunk3])
    llm._client = mock_sdk

    tokens = list(llm.generate_stream("Giới thiệu sách"))
    assert tokens == ["Cuốn sách ", "Clean Code."]


def test_gemini_client_generate_stream_wraps_error() -> None:
    """Lỗi trong luồng stream phải được bọc thành LLMClientError."""
    llm = GeminiClient(api_key="fake-key")
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content_stream.side_effect = RuntimeError("Stream broken")
    llm._client = mock_sdk

    with pytest.raises(LLMClientError, match="streaming"):
        list(llm.generate_stream("Test error"))


def test_rag_engine_ask_stream_emits_sources_tokens_and_verified_citations() -> None:
    """Kiểm tra ask_stream phát đủ 3 giai đoạn sự kiện và lọc bỏ trích dẫn ảo."""
    mock_retriever = MagicMock()
    mock_retriever.search.return_value = [
        SearchResultSchema(
            doc_id="B02_chunk_0",
            title="Clean Code",
            content="Hướng dẫn viết mã nguồn sạch.",
            final_score=0.91,
        )
    ]

    mock_llm = MagicMock()
    mock_llm.generate_stream.return_value = iter(
        ["Bạn nên đọc ", "Clean Code [B02_chunk_0] ", "và [B99_fake]."]
    )

    rag = BookstoreRAGEngine(retriever=mock_retriever, llm_client=mock_llm)
    events = list(rag.ask_stream("Sách viết code sạch?"))

    assert events[0]["type"] == "sources"
    assert len(events[0]["sources"]) == 1

    token_events = [e for e in events if e["type"] == "token"]
    assert len(token_events) == 3

    done_event = events[-1]
    assert done_event["type"] == "done"
    assert done_event["cited_doc_ids"] == ["B02_chunk_0"]
    assert done_event["has_sufficient_info"] is True


@pytest.fixture
def stream_client(tmp_path: Path) -> Iterator[TestClient]:
    """Khởi tạo TestClient kiểm thử luồng SSE /api/v1/chat/stream."""
    raw_csv = tmp_path / "books_raw.csv"
    pd.DataFrame(
        [
            {
                "doc_id": "B02",
                "title": "Clean Code",
                "author": "Robert C. Martin",
                "category": "Software Engineering",
                "price": 220000,
                "content": "Kỹ thuật viết mã nguồn sạch và tái cấu trúc hàm.",
                "isbn": "978-0132350884",
            }
        ]
    ).to_csv(raw_csv, index=False)

    mock_reranker = MagicMock()
    mock_reranker.rerank.side_effect = lambda query_text, candidates, top_k=5: candidates[:top_k]

    mock_llm = MagicMock()
    mock_llm.generate_stream.return_value = iter(["Cuốn ", "Clean Code [B02_chunk_0] ", "rất hay."])

    app = create_app(
        raw_csv_path=raw_csv,
        processed_dir=tmp_path / "processed",
        vector_db_dir=tmp_path / "vector_db",
        reranker=mock_reranker,
        llm_client=mock_llm,
    )
    with TestClient(app) as client:
        yield client


def test_chat_stream_endpoint_sse_protocol(stream_client: TestClient) -> None:
    """Kiểm tra HTTP endpoint /api/v1/chat/stream trả về đúng chuẩn SSE và lưu memory."""
    with stream_client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"query": "Sách viết code sạch?", "session_id": "stream_sess_1"},
    ) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        parsed_events = []
        for line in response.iter_lines():
            if line.startswith("data: "):
                parsed_events.append(json.loads(line[len("data: ") :]))

    event_types = [e["type"] for e in parsed_events]
    assert event_types[0] == "metadata"
    assert event_types[1] == "sources"
    assert "token" in event_types
    assert event_types[-1] == "done"
    assert parsed_events[-1]["answer"] == "Cuốn Clean Code [B02_chunk_0] rất hay."
    assert parsed_events[-1]["cited_doc_ids"] == ["B02_chunk_0"]
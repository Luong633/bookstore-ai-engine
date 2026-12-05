from unittest.mock import MagicMock
import pytest

from src.core.rag_engine import BookstoreRAGEngine
from src.core.schemas import SearchResultSchema


def _sample_sources() -> list[SearchResultSchema]:
    return [
        SearchResultSchema(
            doc_id="B01_chunk_0",
            title="Designing Data-Intensive Applications",
            content="Cuốn sách của Martin Kleppmann về kiến trúc hệ thống phân tán và dữ liệu lớn.",
            final_score=0.92,
            metadata={"parent_doc_id": "B01", "isbn": "978-1449373320"},
        ),
        SearchResultSchema(
            doc_id="B02_chunk_0",
            title="Clean Code",
            content="Kỹ thuật viết mã nguồn sạch, tái cấu trúc hàm của Robert C. Martin.",
            final_score=0.85,
            metadata={"parent_doc_id": "B02", "isbn": "978-0132350884"},
        ),
    ]


def test_rag_engine_grounded_answer_with_verified_citations() -> None:
    """Kiểm tra RAG trả về câu trả lời bám sát ngữ cảnh và chỉ giữ lại mã trích dẫn hợp lệ."""
    mock_retriever = MagicMock()
    mock_retriever.search.return_value = _sample_sources()

    mock_llm = MagicMock()
    # Giả lập LLM trả về kèm mã ảo "B99_fake" để kiểm tra lớp hậu kiểm
    mock_llm.generate.return_value = """```json
    {
      "answer": "Cuốn Designing Data-Intensive Applications [B01_chunk_0] nói về kiến trúc hệ thống phân tán.",
      "cited_doc_ids": ["B01_chunk_0", "B99_fake"],
      "has_sufficient_info": true
    }
    ```"""

    rag = BookstoreRAGEngine(retriever=mock_retriever, llm_client=mock_llm)
    result = rag.ask("Sách nào nói về hệ thống phân tán?")

    assert result.has_sufficient_info is True
    assert result.cited_doc_ids == ["B01_chunk_0"]
    assert "Designing Data-Intensive Applications" in result.answer
    assert len(result.sources) == 2


def test_rag_engine_refuses_out_of_scope_question() -> None:
    """Kiểm tra hệ thống từ chối minh bạch khi câu hỏi không có thông tin trong sách."""
    mock_retriever = MagicMock()
    mock_retriever.search.return_value = _sample_sources()

    mock_llm = MagicMock()
    mock_llm.generate.return_value = """{
      "answer": "Xin lỗi, kho sách chưa có thông tin về giá vé máy bay.",
      "cited_doc_ids": [],
      "has_sufficient_info": false
    }"""

    rag = BookstoreRAGEngine(retriever=mock_retriever, llm_client=mock_llm)
    result = rag.ask("Giá vé máy bay đi Đà Nẵng bao nhiêu?")

    assert result.has_sufficient_info is False
    assert result.cited_doc_ids == []


def test_rag_engine_early_exit_when_no_documents_found() -> None:
    """Nếu Retriever trả về rỗng thì không gọi LLM để tiết kiệm chi phí."""
    mock_retriever = MagicMock()
    mock_retriever.search.return_value = []

    mock_llm = MagicMock()
    rag = BookstoreRAGEngine(retriever=mock_retriever, llm_client=mock_llm)
    result = rag.ask("Sách hiếm không tồn tại")

    assert result.has_sufficient_info is False
    assert result.sources == []
    mock_llm.generate.assert_not_called()


def test_rag_engine_rejects_empty_query() -> None:
    """Chặn câu hỏi rỗng ngay từ đầu."""
    rag = BookstoreRAGEngine(retriever=MagicMock(), llm_client=MagicMock())
    with pytest.raises(ValueError, match="không được để trống"):
        rag.ask("   ")
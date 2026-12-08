from unittest.mock import MagicMock

import pytest

from src.core.memory import (
    ChatMessage,
    ContextualQueryRewriter,
    ConversationMemoryStore,
)


def test_memory_store_sliding_window_and_session_isolation() -> None:
    """Đảm bảo bộ nhớ giữ đúng số lượt gần nhất và tách biệt giữa các session."""
    store = ConversationMemoryStore(max_turns=2)

    store.append_turn("s1", "Câu 1", "Đáp 1")
    store.append_turn("s1", "Câu 2", "Đáp 2")
    store.append_turn("s1", "Câu 3", "Đáp 3")
    store.append_turn("s2", "Xin chào", "Chào bạn")

    s1_history = store.get_history("s1")
    assert len(s1_history) == 4
    assert s1_history[0].content == "Câu 2"
    assert s1_history[-1].content == "Đáp 3"

    assert len(store.get_history("s2")) == 2
    store.clear_session("s1")
    assert store.get_history("s1") == []


def test_query_rewriter_skips_llm_when_history_empty() -> None:
    """Lượt hỏi đầu tiên không có lịch sử thì trả về nguyên bản, không gọi LLM."""
    mock_llm = MagicMock()
    rewriter = ContextualQueryRewriter(llm_client=mock_llm)

    result = rewriter.rewrite("  Sách nào hay về Python?  ", history=[])
    assert result == "Sách nào hay về Python?"
    mock_llm.generate.assert_not_called()


def test_query_rewriter_resolves_pronouns_from_history() -> None:
    """Lượt hỏi nối tiếp phải gọi LLM khử đại từ dựa trên lịch sử hội thoại."""
    mock_llm = MagicMock()
    mock_llm.generate.return_value = "Cuốn sách Clean Code của Robert C. Martin giá bao nhiêu?"

    rewriter = ContextualQueryRewriter(llm_client=mock_llm)
    history = [
        ChatMessage(role="user", content="Sách nào dạy viết code sạch?"),
        ChatMessage(role="assistant", content="Bạn nên đọc cuốn Clean Code của Robert C. Martin."),
    ]

    rewritten = rewriter.rewrite("Cuốn đó giá bao nhiêu?", history=history)
    assert rewritten == "Cuốn sách Clean Code của Robert C. Martin giá bao nhiêu?"
    mock_llm.generate.assert_called_once()


def test_query_rewriter_rejects_empty_query() -> None:
    """Chặn câu hỏi rỗng ngay từ đầu."""
    rewriter = ContextualQueryRewriter(llm_client=MagicMock())
    with pytest.raises(ValueError, match="không được để trống"):
        rewriter.rewrite("   ", history=[])
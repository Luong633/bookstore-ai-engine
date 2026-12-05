from unittest.mock import MagicMock, patch
import pytest

from src.core.llm_client import GeminiClient, LLMClientError


def test_gemini_client_raises_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Đảm bảo báo lỗi rõ ràng khi chưa cấu hình GEMINI_API_KEY."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm = GeminiClient(api_key=None)

    with pytest.raises(LLMClientError, match="GEMINI_API_KEY"):
        llm.generate("Xin chào")


def test_gemini_client_validates_generation_parameters() -> None:
    """Kiểm tra chặn tham số temperature hoặc prompt không hợp lệ ngay từ đầu."""
    llm = GeminiClient(api_key="fake-key")

    with pytest.raises(ValueError, match="prompt"):
        llm.generate("   ")

    with pytest.raises(ValueError, match="temperature"):
        llm.generate("Xin chào", temperature=2.5)


def test_gemini_client_generate_success() -> None:
    """Kiểm tra gọi API thành công và truyền đúng system_instruction + temperature."""
    llm = GeminiClient(api_key="fake-key", model_name="gemini-3.5-flash-lite")

    mock_response = MagicMock()
    mock_response.text = "  Cuốn Clean Code do Robert C. Martin viết.  "

    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.return_value = mock_response
    llm._client = mock_sdk

    answer = llm.generate(
        prompt="Ai viết Clean Code?",
        system_instruction="Chỉ trả lời dựa trên tài liệu.",
        temperature=0.1,
    )

    assert answer == "Cuốn Clean Code do Robert C. Martin viết."
    mock_sdk.models.generate_content.assert_called_once()


def test_gemini_client_retries_on_transient_failure() -> None:
    """Kiểm tra cơ chế Retry tự phục hồi khi mạng lỗi ở 2 lần gọi đầu tiên."""
    llm = GeminiClient(api_key="fake-key", max_retries=3, base_retry_delay=0.1)

    mock_response = MagicMock()
    mock_response.text = "Phản hồi thành công ở lần thứ 3"

    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = [
        RuntimeError("503 Service Unavailable"),
        RuntimeError("Timeout"),
        mock_response,
    ]
    llm._client = mock_sdk

    with patch("src.core.llm_client.time.sleep") as mock_sleep:
        result = llm.generate("Test retry")

    assert result == "Phản hồi thành công ở lần thứ 3"
    assert mock_sdk.models.generate_content.call_count == 3
    assert mock_sleep.call_count == 2


def test_gemini_client_raises_after_exhausting_retries() -> None:
    """Kiểm tra ném ngoại lệ LLMClientError khi hết số lần thử lại."""
    llm = GeminiClient(api_key="fake-key", max_retries=2, base_retry_delay=0.05)

    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = RuntimeError("API Down")
    llm._client = mock_sdk

    with (
        patch("src.core.llm_client.time.sleep"),
        pytest.raises(LLMClientError, match="sau 2 lần thử"),
    ):
        llm.generate("Test fail")

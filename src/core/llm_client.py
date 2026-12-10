import os
import time
from collections.abc import Iterator

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class LLMClientError(Exception):
    """Ngoại lệ chuẩn hóa khi giao tiếp với dịch vụ LLM gặp sự cố."""


class GeminiClient:
    """
    Client giao tiếp với Google Gemini API.
    Tích hợp cơ chế Lazy Loading, kiểm soát tham số sinh văn bản và Retry tự động.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gemini-3.5-flash-lite",
        max_retries: int = 3,
        base_retry_delay: float = 0.5,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.model_name = model_name
        self.max_retries = max(1, max_retries)
        self.base_retry_delay = base_retry_delay
        self._client: genai.Client | None = None

    @property
    def client(self) -> genai.Client:
        """Khởi tạo kết nối SDK theo cơ chế Lazy Loading."""
        if self._client is None:
            if not self.api_key or not self.api_key.strip():
                raise LLMClientError(
                    "Thiếu GEMINI_API_KEY. Hãy cấu hình trong file .env hoặc truyền trực tiếp."
                )
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_output_tokens: int = 1024,
    ) -> str:
        """
        Gửi câu lệnh tới Gemini và nhận về văn bản phản hồi.
        Mặc định dùng temperature=0.2 để đảm bảo tính chính xác cho tác vụ RAG.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Nội dung prompt không được để trống.")
        if not (0.0 <= temperature <= 2.0):
            raise ValueError("Tham số temperature phải nằm trong khoảng [0.0, 2.0].")
        if not (0.0 < top_p <= 1.0):
            raise ValueError("Tham số top_p phải nằm trong khoảng (0.0, 1.0].")

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
        )

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                if not response.text:
                    raise LLMClientError("Mô hình không trả về nội dung văn bản.")
                return response.text.strip()
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    sleep_seconds = self.base_retry_delay * (2 ** (attempt - 1))
                    time.sleep(sleep_seconds)

        raise LLMClientError(
            f"Gọi Gemini API thất bại sau {self.max_retries} lần thử: {last_error}"
        ) from last_error

    def generate_stream(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_output_tokens: int = 1024,
    ) -> Iterator[str]:
        """
        Gửi câu lệnh tới Gemini và trả về từng mảnh văn bản (token chunks)
        theo thời gian thực thông qua Python Generator.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Nội dung prompt không được để trống.")
        if not (0.0 <= temperature <= 2.0):
            raise ValueError("Tham số temperature phải nằm trong khoảng [0.0, 2.0].")
        if not (0.0 < top_p <= 1.0):
            raise ValueError("Tham số top_p phải nằm trong khoảng (0.0, 1.0].")

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
        )

        for attempt in range(1, self.max_retries + 1):
            has_yielded = False
            try:
                stream = self.client.models.generate_content_stream(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                for chunk in stream:
                    if chunk.text:
                        has_yielded = True
                        yield chunk.text
                return
            except Exception as exc:
                if not has_yielded and attempt < self.max_retries:
                    sleep_seconds = self.base_retry_delay * (2 ** (attempt - 1))
                    time.sleep(sleep_seconds)
                    continue
                raise LLMClientError(
                    f"Lỗi trong quá trình streaming từ Gemini API: {exc}"
                ) from exc
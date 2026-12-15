import os


def pytest_configure(config: object) -> None:
    """Vô hiệu hóa BOOKSTORE_API_KEY từ .env trong suốt phiên chạy pytest."""
    os.environ["BOOKSTORE_API_KEY"] = ""
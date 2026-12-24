import os
import sys
from typing import Any

_MODEL_CACHE: dict[tuple[Any, ...], Any] = {}


def _wrap_cached_model_cls(orig_cls: Any) -> Any:
    """Bọc constructor model AI để dùng lại trọng số trong bộ nhớ suốt phiên pytest."""
    if getattr(orig_cls, "_is_pytest_cached", False):
        return orig_cls

    def _factory(*args: Any, **kwargs: Any) -> Any:
        try:
            key = (
                id(orig_cls),
                args,
                tuple(sorted(kwargs.items())),
            )
        except TypeError:
            return orig_cls(*args, **kwargs)

        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = orig_cls(*args, **kwargs)
        return _MODEL_CACHE[key]

    _factory._is_pytest_cached = True  # type: ignore[attr-defined]
    return _factory


def pytest_configure(config: object) -> None:
    """Vô hiệu hóa BOOKSTORE_API_KEY từ .env trong suốt phiên chạy pytest."""
    os.environ["BOOKSTORE_API_KEY"] = ""


def pytest_collection_finish(session: object) -> None:
    """
    Tái sử dụng instance SentenceTransformer & CrossEncoder (chỉ đọc khi suy luận)
    giữa các test trong cùng một phiên pytest để không nạp lại trọng số nhiều lần.
    """
    semantic_mod = sys.modules.get("src.core.semantic_search")
    if semantic_mod is not None and hasattr(semantic_mod, "SentenceTransformer"):
        semantic_mod.SentenceTransformer = _wrap_cached_model_cls(
            semantic_mod.SentenceTransformer
        )

    reranker_mod = sys.modules.get("src.core.reranker")
    if reranker_mod is not None and hasattr(reranker_mod, "CrossEncoder"):
        reranker_mod.CrossEncoder = _wrap_cached_model_cls(
            reranker_mod.CrossEncoder
        )

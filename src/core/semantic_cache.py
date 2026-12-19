import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from src.core.cache import build_cache_key

logger = logging.getLogger(__name__)

HitType = Literal["EXACT", "SEMANTIC", "MISS"]
VectorF32 = NDArray[np.float32]


def normalize_query(text: str) -> str:
    """Chuẩn hóa chữ thường và khoảng trắng thừa để khớp với build_cache_key."""
    return " ".join(text.strip().lower().split())


def normalize_vector(raw: Any) -> VectorF32 | None:
    """Chuẩn hóa embedding về vector 1 chiều float32 có chuẩn L2 = 1."""
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError):
        return None

    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None

    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return None
    return (arr / norm).astype(np.float32, copy=False)


@dataclass(slots=True)
class CacheLookupResult:
    """Kết quả tra cứu cache 2 tầng (Exact + Semantic)."""

    value: Any | None
    hit_type: HitType
    similarity: float = 0.0


@dataclass(slots=True)
class _CacheEntry:
    namespace: str
    query: str
    vector: VectorF32 | None
    expires_at: float
    value: Any


class SemanticTTLLRUCache:
    """
    Bộ nhớ đệm an toàn đa luồng 2 tầng (Exact SHA-256 + Semantic Cosine) kèm TTL/LRU:
    - Tầng 1: Khớp khóa chuẩn hóa O(1), bỏ qua bước tính embedding.
    - Tầng 2: So khớp Cosine Similarity (NumPy vectorized) trong cùng namespace.
    """

    def __init__(
        self,
        max_size: int = 256,
        ttl_seconds: float = 300.0,
        similarity_threshold: float = 0.95,
        embed_fn: Callable[[str], Any] | None = None,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size phải lớn hơn hoặc bằng 1.")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds phải lớn hơn 0.")
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold phải nằm trong khoảng (0, 1].")

        self.max_size = max_size
        self.ttl_seconds = float(ttl_seconds)
        self.similarity_threshold = float(similarity_threshold)
        self._embed_fn = embed_fn
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._exact_hits = 0
        self._semantic_hits = 0
        self._misses = 0
        self._evictions = 0

    def _purge_expired(self, now: float) -> None:
        """Dọn các khóa đã quá hạn TTL (yêu cầu đang giữ self._lock)."""
        expired_keys = [
            key for key, entry in self._store.items() if now >= entry.expires_at
        ]
        for key in expired_keys:
            del self._store[key]
            self._evictions += 1

    def _safe_embed(self, query: str) -> VectorF32 | None:
        """Tính vector ngoài khóa RLock; hạ cấp an toàn nếu embedder lỗi."""
        if self._embed_fn is None or not query.strip():
            return None
        try:
            return normalize_vector(self._embed_fn(query))
        except Exception as exc:
            logger.warning("Không thể sinh embedding cho SemanticCache: %s", exc)
            return None

    def get_with_meta(
        self, namespace: str, query: str
    ) -> tuple[CacheLookupResult, VectorF32 | None]:
        """Tra cứu cache 2 tầng và trả kèm vector đã tính để tái sử dụng khi MISS."""
        exact_key = build_cache_key(namespace, query=query)
        now = time.monotonic()

        with self._lock:
            entry = self._store.get(exact_key)
            if entry is not None:
                if now < entry.expires_at:
                    self._store.move_to_end(exact_key)
                    self._exact_hits += 1
                    return (
                        CacheLookupResult(
                            value=entry.value,
                            hit_type="EXACT",
                            similarity=1.0,
                        ),
                        entry.vector,
                    )
                del self._store[exact_key]
                self._evictions += 1

        # Sinh embedding ngoài khóa để không làm nghẽn các luồng tra cứu khác
        query_vec = self._safe_embed(query)
        best_score = 0.0

        with self._lock:
            self._purge_expired(time.monotonic())

            if query_vec is not None:
                candidates: list[tuple[str, _CacheEntry]] = []
                vectors: list[VectorF32] = []
                for key, cached in self._store.items():
                    if (
                        cached.namespace == namespace
                        and cached.vector is not None
                        and cached.vector.shape == query_vec.shape
                    ):
                        candidates.append((key, cached))
                        vectors.append(cached.vector)

                if vectors:
                    matrix = np.vstack(vectors)
                    scores = matrix @ query_vec
                    best_idx = int(np.argmax(scores))
                    best_score = min(1.0, max(-1.0, float(scores[best_idx])))

                    if best_score >= self.similarity_threshold:
                        best_key, best_entry = candidates[best_idx]
                        self._store.move_to_end(best_key)
                        self._semantic_hits += 1
                        return (
                            CacheLookupResult(
                                value=best_entry.value,
                                hit_type="SEMANTIC",
                                similarity=round(best_score, 4),
                            ),
                            query_vec,
                        )

            self._misses += 1
            return (
                CacheLookupResult(
                    value=None,
                    hit_type="MISS",
                    similarity=round(best_score, 4),
                ),
                query_vec,
            )

    def set(
        self,
        namespace: str,
        query: str,
        value: Any,
        vector: Any = None,
        auto_embed: bool = True,
    ) -> None:
        """Lưu bản ghi kèm vector chuẩn hóa; tự dọn mục LRU cũ nhất khi đầy."""
        exact_key = build_cache_key(namespace, query=query)
        norm_vec = normalize_vector(vector) if vector is not None else None
        if norm_vec is None and auto_embed:
            norm_vec = self._safe_embed(query)

        now = time.monotonic()
        expires_at = now + self.ttl_seconds

        with self._lock:
            existing = self._store.get(exact_key)
            if existing is not None:
                self._store.move_to_end(exact_key)
                self._store[exact_key] = _CacheEntry(
                    namespace=namespace,
                    query=normalize_query(query),
                    vector=norm_vec if norm_vec is not None else existing.vector,
                    expires_at=expires_at,
                    value=value,
                )
                return

            self._purge_expired(now)
            while len(self._store) >= self.max_size:
                self._store.popitem(last=False)
                self._evictions += 1

            self._store[exact_key] = _CacheEntry(
                namespace=namespace,
                query=normalize_query(query),
                vector=norm_vec,
                expires_at=expires_at,
                value=value,
            )

    def clear(self) -> int:
        """Xóa toàn bộ bộ nhớ đệm (gọi khi Hot-Sync cập nhật sách)."""
        with self._lock:
            removed = len(self._store)
            self._store.clear()
            return removed

    def stats(self) -> dict[str, int | float | bool]:
        """Trả về thống kê hiệu suất cả Exact Cache lẫn Semantic Cache."""
        with self._lock:
            self._purge_expired(time.monotonic())
            total_hits = self._exact_hits + self._semantic_hits
            total = total_hits + self._misses
            hit_rate = round(total_hits / total, 4) if total > 0 else 0.0
            return {
                "size": len(self._store),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "similarity_threshold": self.similarity_threshold,
                "semantic_enabled": self._embed_fn is not None,
                "exact_hits": self._exact_hits,
                "semantic_hits": self._semantic_hits,
                "hits": total_hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": hit_rate,
            }

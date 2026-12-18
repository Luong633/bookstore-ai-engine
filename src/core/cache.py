import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any


class TTLLRUCache:
    """
    Bộ nhớ đệm an toàn đa luồng (Thread-safe) kết hợp TTL và LRU.
    - TTL (Time-To-Live): tự động vô hiệu hóa bản ghi quá hạn.
    - LRU (Least Recently Used): tự động loại bỏ bản ghi ít dùng gần đây nhất khi đầy.
    """

    def __init__(self, max_size: int = 256, ttl_seconds: float = 300.0) -> None:
        if max_size < 1:
            raise ValueError("max_size phải lớn hơn hoặc bằng 1.")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds phải lớn hơn 0.")

        self.max_size = max_size
        self.ttl_seconds = float(ttl_seconds)
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _purge_expired(self, now: float) -> None:
        """Dọn các khóa đã hết hạn TTL (yêu cầu đang giữ khóa self._lock)."""
        expired_keys = [
            key for key, (expires_at, _) in self._store.items() if now >= expires_at
        ]
        for key in expired_keys:
            del self._store[key]
            self._evictions += 1

    def get(self, key: str) -> Any | None:
        """Lấy giá trị từ cache; trả về None nếu không tồn tại hoặc đã hết hạn."""
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self._evictions += 1
                self._misses += 1
                return None

            # Đưa khóa vừa truy cập xuống cuối (mới sử dụng gần đây nhất)
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        """Lưu giá trị vào cache kèm mốc hết hạn mới; tự đẩy mục cũ nhất nếu đầy."""
        now = time.monotonic()
        expires_at = now + self.ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = (expires_at, value)
                return

            self._purge_expired(now)
            while len(self._store) >= self.max_size:
                # Xóa mục ở đầu OrderedDict (ít sử dụng nhất - LRU)
                self._store.popitem(last=False)
                self._evictions += 1

            self._store[key] = (expires_at, value)

    def clear(self) -> int:
        """Xóa toàn bộ cache (thường gọi khi Hot-Sync cập nhật dữ liệu sách)."""
        with self._lock:
            removed = len(self._store)
            self._store.clear()
            return removed

    def stats(self) -> dict[str, int | float]:
        """Trả về thống kê hiệu suất vận hành của cache."""
        with self._lock:
            self._purge_expired(time.monotonic())
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total > 0 else 0.0
            return {
                "size": len(self._store),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": hit_rate,
            }


def build_cache_key(prefix: str, **params: Any) -> str:
    """Sinh khóa SHA-256 ổn định từ tiền tố và các tham số đã chuẩn hóa."""
    normalized: dict[str, Any] = {}
    for key, value in sorted(params.items()):
        if isinstance(value, str):
            normalized[key] = " ".join(value.strip().lower().split())
        else:
            normalized[key] = value
    serialized = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}:{digest}"

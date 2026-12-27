#!/bin/sh
set -eu

export HF_HOME="${HF_HOME:-/home/appuser/.cache/huggingface}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export BOOKSTORE_API_URL="${BOOKSTORE_API_URL:-http://127.0.0.1:8000}"

UI_PORT="${PORT:-7860}"
API_PID=""
UI_PID=""

cleanup() {
    if [ -n "$UI_PID" ] && kill -0 "$UI_PID" 2>/dev/null; then
        kill "$UI_PID" 2>/dev/null || true
        wait "$UI_PID" 2>/dev/null || true
    fi
    if [ -n "$API_PID" ] && kill -0 "$API_PID" 2>/dev/null; then
        kill "$API_PID" 2>/dev/null || true
        wait "$API_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "[start] Khoi dong FastAPI noi bo tai 127.0.0.1:8000..."
uvicorn src.api.app:app --host 127.0.0.1 --port 8000 &
API_PID=$!

echo "[start] Cho FastAPI /health san sang..."
READY=0
i=1
while [ "$i" -le 90 ]; do
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "[error] FastAPI da dung dot ngot trong luc khoi dong." >&2
        exit 1
    fi
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        READY=1
        echo "[start] FastAPI da san sang sau $((i * 2))s!"
        break
    fi
    sleep 2
    i=$((i + 1))
done

if [ "$READY" -ne 1 ]; then
    echo "[error] Qua thoi gian cho FastAPI /health (180s)." >&2
    exit 1
fi

echo "[start] Khoi dong Streamlit UI tai 0.0.0.0:${UI_PORT}..."
streamlit run src/ui/streamlit_app.py \
    --server.address 0.0.0.0 \
    --server.port "$UI_PORT" \
    --server.headless true \
    --browser.gatherUsageStats false &
UI_PID=$!

# Neu mot trong hai tien trinh thoat thi dung container sach se
while kill -0 "$API_PID" 2>/dev/null && kill -0 "$UI_PID" 2>/dev/null; do
    sleep 2
done

if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "[error] FastAPI da thoat." >&2
    exit 1
fi

wait "$UI_PID"

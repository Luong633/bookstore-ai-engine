import json
import os
import uuid
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("BOOKSTORE_API_URL", "http://127.0.0.1:8000")
CATEGORIES = ["Tất cả", "System Design", "Software Engineering", "Data Science", "Văn học"]


def parse_sse_line(raw_line: str) -> dict[str, Any] | None:
    """Bóc tách một dòng dữ liệu chuẩn Server-Sent Events (SSE) thành dictionary."""
    line = raw_line.strip()
    if not line.startswith("data: "):
        return None
    payload_str = line[len("data: ") :]
    if not payload_str:
        return None
    try:
        parsed = json.loads(payload_str)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def extract_parent_book_id(doc_id: str, metadata: dict[str, Any] | None = None) -> str:
    """Lấy mã đầu sách gốc từ metadata hoặc tách từ mã chunk (ví dụ: B01_chunk_0 -> B01)."""
    if metadata and metadata.get("parent_doc_id"):
        return str(metadata["parent_doc_id"])
    return doc_id.split("_chunk_")[0]


def fetch_backend_health(base_url: str = API_BASE_URL) -> dict[str, Any] | None:
    """Kiểm tra trạng thái kết nối tới FastAPI Backend."""
    try:
        response = requests.get(f"{base_url}/health", timeout=3)
        if response.status_code == 200:
            data = response.json()
            return data if isinstance(data, dict) else None
    except requests.RequestException:
        return None
    return None


def init_session_state() -> None:
    """Khởi tạo các biến trạng thái phiên làm việc trên trình duyệt."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"web_{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "viewed_books" not in st.session_state:
        # Lưu ánh xạ {book_id: title} các cuốn sách người dùng đã bấm xem
        st.session_state.viewed_books = {}


def mark_book_as_viewed(book_id: str, title: str) -> None:
    """Ghi nhận một đầu sách vào lịch sử quan tâm của người dùng."""
    st.session_state.viewed_books[book_id] = title


def render_sidebar() -> str | None:
    """Hiển thị thanh điều khiển trạng thái hệ thống, bộ lọc và lịch sử xem."""
    with st.sidebar:
        st.title("📚 Bookstore AI")
        st.caption("Hybrid Search • Reranker • Grounded RAG")

        health = fetch_backend_health()
        if health:
            st.success("API Backend: Đang hoạt động")
            col1, col2 = st.columns(2)
            col1.metric("BM25 Docs", health.get("bm25_documents", 0))
            col2.metric("Vector Docs", health.get("vector_documents", 0))
        else:
            st.error("API Backend: Mất kết nối")
            st.info("Hãy chạy lệnh: `uvicorn src.api.app:app --reload`")

        st.divider()
        selected_cat = st.selectbox("🏷️ Lọc theo thể loại sách", CATEGORIES)
        category_filter = None if selected_cat == "Tất cả" else selected_cat

        st.divider()
        st.subheader("👁️ Sách đã xem gần đây")
        viewed: dict[str, str] = st.session_state.viewed_books
        if not viewed:
            st.caption("Chưa có sách nào. Hãy bấm 'Đã xem' ở tab Tìm kiếm để cá nhân hóa gợi ý.")
        else:
            for b_id, b_title in viewed.items():
                st.markdown(f"- **{b_id}**: {b_title}")
            if st.button("🗑️ Xóa lịch sử xem", use_container_width=True):
                st.session_state.viewed_books = {}
                st.rerun()

        return category_filter


def render_chat_tab(category_filter: str | None) -> None:
    """Tab 1: Trợ lý Hỏi - Đáp RAG Streaming theo thời gian thực có nhớ ngữ cảnh."""
    header_col, btn_col = st.columns([4, 1])
    with header_col:
        st.subheader("💬 Trợ lý Tư vấn Sách AI")
        st.caption(f"Mã phiên hội thoại: `{st.session_state.session_id}` (Nhớ 5 lượt gần nhất)")
    with btn_col:
        if st.button("🔄 Hội thoại mới", use_container_width=True):
            st.session_state.session_id = f"web_{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("rewritten_query") and msg["rewritten_query"] != msg.get("raw_query"):
                st.caption(f"🔍 Truy vấn hiểu theo ngữ cảnh: *{msg['rewritten_query']}*")
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📖 Nguồn trích dẫn ({len(msg['sources'])} tài liệu)"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**[{src['doc_id']}] {src['title']}** "
                            f"(Điểm: `{src['final_score']}`)\n\n> {src['content']}"
                        )

    user_prompt = st.chat_input("Hỏi về nội dung sách, tác giả, giá bán hoặc nhờ tư vấn...")
    if not user_prompt:
        return

    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        rewrite_placeholder = st.empty()
        answer_placeholder = st.empty()
        sources_placeholder = st.empty()
        meta_placeholder = st.empty()

        accumulated_text = ""
        rewritten_query = user_prompt
        sources: list[dict[str, Any]] = []
        latency_ms: float | None = None

        try:
            with requests.post(
                f"{API_BASE_URL}/api/v1/chat/stream",
                json={
                    "query": user_prompt,
                    "session_id": st.session_state.session_id,
                    "top_k": 10,
                    "category": category_filter,
                },
                stream=True,
                timeout=(10, 180),
            ) as response:
                if response.status_code != 200:
                    st.error(f"Lỗi từ máy chủ ({response.status_code}): {response.text}")
                    return

                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    event = parse_sse_line(raw_line)
                    if not event:
                        continue

                    event_type = event.get("type")
                    if event_type == "metadata":
                        rewritten_query = str(event.get("rewritten_query", user_prompt))
                        if rewritten_query != user_prompt.strip():
                            rewrite_placeholder.caption(
                                f"🔍 Truy vấn hiểu theo ngữ cảnh: *{rewritten_query}*"
                            )
                    elif event_type == "sources":
                        sources = list(event.get("sources", []))
                        if sources:
                            with sources_placeholder.expander(
                                f"📖 Nguồn trích dẫn ({len(sources)} tài liệu)"
                            ):
                                for src in sources:
                                    st.markdown(
                                        f"**[{src['doc_id']}] {src['title']}** "
                                        f"(Điểm: `{src['final_score']}`)\n\n> {src['content']}"
                                    )
                    elif event_type == "token":
                        accumulated_text += str(event.get("content", ""))
                        answer_placeholder.markdown(accumulated_text + "▌")
                    elif event_type == "done":
                        accumulated_text = str(event.get("answer", accumulated_text))
                        latency_ms = event.get("latency_ms")
                        answer_placeholder.markdown(accumulated_text)
                    elif event_type == "error":
                        st.error(str(event.get("detail", "Lỗi xử lý luồng AI.")))
                        return

            if latency_ms is not None:
                meta_placeholder.caption(f"⚡ Hoàn tất trong {latency_ms} ms")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": accumulated_text,
                    "raw_query": user_prompt,
                    "rewritten_query": rewritten_query,
                    "sources": sources,
                }
            )
        except requests.RequestException as exc:
            st.error(f"Không thể kết nối tới API Server: {exc}")


def render_search_tab(category_filter: str | None) -> None:
    """Tab 2: Tìm kiếm Sách Lai (BM25 + Vector HNSW) kèm tinh lọc Cross-Encoder."""
    st.subheader("🔎 Tìm kiếm Sách Thông minh (Hybrid Search)")

    with st.form("hybrid_search_form"):
        query = st.text_input(
            "Nhập từ khóa hoặc mô tả chủ đề sách cần tìm:",
            placeholder="Ví dụ: kỹ thuật viết mã nguồn sạch và tái cấu trúc hàm...",
        )
        c1, c2, c3, c4 = st.columns([2, 2, 1, 1.5])
        bm25_w = c1.slider("Trọng số Từ khóa (BM25)", 0.0, 3.0, 1.0, 0.5)
        vec_w = c2.slider("Trọng số Ngữ nghĩa (Vector)", 0.0, 3.0, 1.0, 0.5)
        top_k = c3.number_input("Top K", min_value=1, max_value=20, value=5)
        use_reranker = c4.checkbox("Bật Cross-Encoder Reranker", value=True)
        submitted = st.form_submit_button("Tìm kiếm ngay", type="primary")

    if not submitted:
        return
    if not query.strip():
        st.warning("Vui lòng nhập nội dung tìm kiếm.")
        return

    try:
        res = requests.post(
            f"{API_BASE_URL}/api/v1/search",
            json={
                "query": query.strip(),
                "top_k": int(top_k),
                "category": category_filter,
                "bm25_weight": bm25_w,
                "vector_weight": vec_w,
                "use_reranker": use_reranker,
            },
            timeout=30,
        )
        if res.status_code != 200:
            st.error(f"Lỗi tìm kiếm ({res.status_code}): {res.text}")
            return

        data = res.json()
        st.caption(
            f"Tìm thấy **{data['total_results']}** kết quả trong **{data['latency_ms']} ms**"
        )

        for idx, item in enumerate(data["results"], start=1):
            meta = item.get("metadata", {})
            book_id = extract_parent_book_id(item["doc_id"], meta)
            with st.container(border=True):
                left, right = st.columns([4, 1])
                with left:
                    st.markdown(f"### #{idx}. {item['title']} (`{book_id}`)")
                    author = meta.get("author", "Không rõ tác giả")
                    price = meta.get("price", "Liên hệ")
                    st.caption(f"Tác giả: **{author}** | Giá: **{price}** | Chunk: `{item['doc_id']}`")
                    st.write(item["content"])
                    st.caption(
                        f"Final Score: `{item['final_score']}` | "
                        f"BM25: `{item.get('bm25_score')}` | "
                        f"Vector: `{item.get('vector_score')}` | "
                        f"Rerank: `{item.get('rerank_score')}`"
                    )
                with right:
                    if st.button(
                        "👁️ Đã xem",
                        key=f"view_{item['doc_id']}_{idx}",
                        use_container_width=True,
                    ):
                        mark_book_as_viewed(book_id, item["title"])
                        st.toast(f"Đã thêm '{item['title']}' vào hồ sơ đọc!")
    except requests.RequestException as exc:
        st.error(f"Không thể kết nối tới API Server: {exc}")


def render_recommendation_tab(category_filter: str | None) -> None:
    """Tab 3: Gợi ý Sách Tương tự & Cá nhân hóa theo Hồ sơ Người dùng."""
    st.subheader("✨ Hệ thống Gợi ý Sách Ngữ nghĩa")

    mode = st.radio(
        "Chọn chế độ gợi ý:",
        options=["Cá nhân hóa theo lịch sử đã xem", "Tìm sách tương tự theo mã sách"],
        horizontal=True,
    )

    top_k = st.slider("Số lượng đầu sách gợi ý:", min_value=1, max_value=10, value=3)

    if mode == "Cá nhân hóa theo lịch sử đã xem":
        viewed: dict[str, str] = st.session_state.viewed_books
        if not viewed:
            st.info(
                "Hồ sơ đọc của bạn đang trống. Hãy qua tab **Tìm kiếm Thông minh** "
                "và bấm nút **'👁️ Đã xem'** trên 1–2 cuốn sách bất kỳ trước nhé!"
            )
            return

        st.write("Dựa trên các đầu sách bạn đã quan tâm:", list(viewed.values()))
        if st.button("🎯 Tạo danh sách gợi ý dành riêng cho tôi", type="primary"):
            book_ids = list(viewed.keys())
            # Tăng dần trọng số cho những cuốn mới bấm xem gần nhất
            weights = [round(1.0 + 0.3 * i, 2) for i in range(len(book_ids))]
            _call_and_render_recommendations(
                payload={
                    "viewed_book_ids": book_ids,
                    "weights": weights,
                    "top_k": top_k,
                    "category": category_filter,
                }
            )
    else:
        target_book_id = st.text_input(
            "Nhập mã đầu sách gốc (ví dụ: B01, B02, B03):", value="B01"
        )
        if st.button("🔍 Tìm sách có nội dung tương đồng", type="primary"):
            if not target_book_id.strip():
                st.warning("Vui lòng nhập mã sách.")
                return
            _call_and_render_recommendations(
                payload={
                    "book_id": target_book_id.strip(),
                    "top_k": top_k,
                    "category": category_filter,
                }
            )


def _call_and_render_recommendations(payload: dict[str, Any]) -> None:
    """Gọi API /api/v1/recommendations và hiển thị thẻ sách gợi ý."""
    try:
        res = requests.post(
            f"{API_BASE_URL}/api/v1/recommendations",
            json=payload,
            timeout=20,
        )
        if res.status_code != 200:
            st.error(f"Lỗi gợi ý ({res.status_code}): {res.text}")
            return

        data = res.json()
        recs = data.get("recommendations", [])
        if not recs:
            st.warning("Không tìm thấy đầu sách gợi ý phù hợp trong kho.")
            return

        st.caption(
            f"Chế độ: `{data['mode']}` | Gợi ý **{data['total_results']}** sách trong **{data['latency_ms']} ms**"
        )
        for rec in recs:
            with st.container(border=True):
                st.markdown(f"#### 📘 {rec['title']} (`{rec['book_id']}`)")
                st.progress(min(1.0, max(0.0, float(rec["similarity_score"]))))
                st.caption(f"Độ tương đồng ngữ nghĩa: **{rec['similarity_score']}**")
                st.write(rec["content"])
    except requests.RequestException as exc:
        st.error(f"Không thể kết nối tới API Server: {exc}")


def main() -> None:
    """Điểm khởi chạy chính của giao diện Web Streamlit."""
    st.set_page_config(
        page_title="Bookstore AI Engine",
        page_icon="📚",
        layout="wide",
    )
    init_session_state()
    category_filter = render_sidebar()

    tab_chat, tab_search, tab_rec = st.tabs(
        [
            "💬 Trợ lý Tư vấn AI (RAG Stream)",
            "🔎 Tìm kiếm Thông minh (Hybrid)",
            "✨ Gợi ý Cá nhân hóa",
        ]
    )
    with tab_chat:
        render_chat_tab(category_filter)
    with tab_search:
        render_search_tab(category_filter)
    with tab_rec:
        render_recommendation_tab(category_filter)


if __name__ == "__main__":
    main()
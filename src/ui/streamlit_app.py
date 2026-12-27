import html
import json
import os
import uuid
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("BOOKSTORE_API_URL", "http://127.0.0.1:8000").rstrip("/")
CATEGORIES = ["Tất cả", "System Design", "Software Engineering", "Data Science", "Văn học"]

QUICK_PROMPTS = [
    "Gợi ý sách System Design hay nhất cho backend",
    "Sách nào dạy viết mã nguồn sạch và tái cấu trúc?",
    "Tư vấn sách Data Science cho người mới bắt đầu",
    "Tìm sách có giá hợp lý và đánh giá nổi bật",
]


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


def build_api_headers(api_key: str | None = None) -> dict[str, str]:
    """Tạo HTTP header X-API-Key khi BOOKSTORE_API_KEY được cấu hình."""
    raw = os.getenv("BOOKSTORE_API_KEY", "") if api_key is None else api_key
    key = raw.strip()
    return {"X-API-Key": key} if key else {}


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
    defaults: dict[str, Any] = {
        "session_id": f"web_{uuid.uuid4().hex[:8]}",
        "messages": [],
        "viewed_books": {},
        "pending_prompt": None,
        "last_search_data": None,
        "last_search_query": "",
        "theme_mode": "dark",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def toggle_theme() -> None:
    """Chuyển đổi giữa giao diện Tối (Cyber Dark) và Sáng (Clean Light)."""
    st.session_state.theme_mode = (
        "light" if st.session_state.theme_mode == "dark" else "dark"
    )


def mark_book_as_viewed(book_id: str, title: str) -> None:
    """Ghi nhận một đầu sách vào lịch sử quan tâm của người dùng."""
    st.session_state.viewed_books[book_id] = title


def remove_viewed_book(book_id: str) -> None:
    """Xóa một đầu sách khỏi lịch sử đã xem."""
    st.session_state.viewed_books.pop(book_id, None)


def inject_custom_css(theme_mode: str) -> None:
    """Nạp bộ CSS động theo chế độ Sáng/Tối với tương phản cao và hiệu ứng hover mượt."""
    if theme_mode == "light":
        theme_vars = """
            --bg-app: radial-gradient(circle at 10% 8%, rgba(14, 165, 233, 0.10), transparent 34%),
                      radial-gradient(circle at 90% 12%, rgba(99, 102, 241, 0.10), transparent 36%),
                      #F4F7FB;
            --bg-sidebar: linear-gradient(180deg, #FFFFFF 0%, #EFF4FA 100%);
            --surface-solid: #FFFFFF;
            --card-bg: linear-gradient(145deg, rgba(255, 255, 255, 0.96), rgba(248, 250, 252, 0.90));
            --chat-bg: rgba(255, 255, 255, 0.94);
            --input-bg: #FFFFFF;
            --btn-bg: #FFFFFF;
            --btn-hover-bg: #EFF6FF;
            --hover-bg: rgba(14, 165, 233, 0.10);
            --text-main: #0F172A;
            --text-secondary: #334155;
            --text-muted: #64748B;
            --border-subtle: rgba(15, 23, 42, 0.13);
            --border-glow: rgba(2, 132, 199, 0.58);
            --glow-ring: rgba(14, 165, 233, 0.20);
            --shadow-card: 0 8px 24px rgba(15, 23, 42, 0.06);
            --shadow-hover: 0 14px 32px rgba(2, 132, 199, 0.16);
            --accent-primary: #0284C7;
            --accent-secondary: #6366F1;
            --hero-gradient: linear-gradient(90deg, #0F172A 0%, #0284C7 52%, #6366F1 100%);
            --code-bg: rgba(2, 132, 199, 0.10);
            --code-text: #0369A1;
            --pill-bg: rgba(241, 245, 249, 0.95);
            --online-text: #047857;
            --offline-text: #DC2626;
            --cat-bg: rgba(2, 132, 199, 0.10);
            --cat-text: #0369A1;
            --tab-list-bg: rgba(255, 255, 255, 0.88);
            --tab-active-bg: linear-gradient(135deg, #0284C7, #6366F1);
            --tab-active-text: #FFFFFF;
            --chip-bg: rgba(241, 245, 249, 0.95);
            --chip-text: #334155;
            --chip-hl-bg: rgba(2, 132, 199, 0.12);
            --chip-hl-text: #0369A1;
            --viewed-bg: rgba(99, 102, 241, 0.10);
            --viewed-text: #4338CA;
            --running-bg: linear-gradient(135deg, rgba(224, 242, 254, 0.9), rgba(238, 242, 255, 0.9));
        """
    else:
        theme_vars = """
            --bg-app: radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.13), transparent 35%),
                      radial-gradient(circle at 88% 15%, rgba(167, 139, 250, 0.13), transparent 36%),
                      radial-gradient(circle at 50% 95%, rgba(16, 185, 129, 0.06), transparent 40%),
                      #070B14;
            --bg-sidebar: linear-gradient(180deg, #0B1120 0%, #060912 100%);
            --surface-solid: #0F172A;
            --card-bg: linear-gradient(145deg, rgba(15, 23, 42, 0.90), rgba(23, 33, 56, 0.78));
            --chat-bg: rgba(15, 23, 42, 0.86);
            --input-bg: #0F172A;
            --btn-bg: #131D33;
            --btn-hover-bg: #1B2B4B;
            --hover-bg: rgba(56, 189, 248, 0.14);
            --text-main: #F8FAFC;
            --text-secondary: #E2E8F0;
            --text-muted: #CBD5E1;
            --border-subtle: rgba(148, 163, 184, 0.24);
            --border-glow: rgba(56, 189, 248, 0.72);
            --glow-ring: rgba(56, 189, 248, 0.26);
            --shadow-card: 0 10px 30px rgba(0, 0, 0, 0.38);
            --shadow-hover: 0 16px 36px rgba(56, 189, 248, 0.22);
            --accent-primary: #38BDF8;
            --accent-secondary: #A78BFA;
            --hero-gradient: linear-gradient(90deg, #FFFFFF 0%, #38BDF8 55%, #A78BFA 100%);
            --code-bg: rgba(56, 189, 248, 0.16);
            --code-text: #7DD3FC;
            --pill-bg: rgba(15, 23, 42, 0.94);
            --online-text: #6EE7B7;
            --offline-text: #FCA5A5;
            --cat-bg: rgba(56, 189, 248, 0.14);
            --cat-text: #BAE6FD;
            --tab-list-bg: rgba(15, 23, 42, 0.88);
            --tab-active-bg: linear-gradient(135deg, rgba(56, 189, 248, 0.28), rgba(167, 139, 250, 0.28));
            --tab-active-text: #FFFFFF;
            --chip-bg: rgba(15, 23, 42, 0.92);
            --chip-text: #E2E8F0;
            --chip-hl-bg: rgba(56, 189, 248, 0.16);
            --chip-hl-text: #7DD3FC;
            --viewed-bg: rgba(167, 139, 250, 0.18);
            --viewed-text: #EDE9FE;
            --running-bg: linear-gradient(135deg, rgba(14, 165, 233, 0.14), rgba(99, 102, 241, 0.14));
        """

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {{
            {theme_vars}
        }}

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-main);
        }}

        code, pre, .mono {{
            font-family: 'JetBrains Mono', monospace !important;
        }}

        /* Ẩn thanh trang trí vàng & nút Deploy thừa trên header */
        [data-testid="stDecoration"],
        [data-testid="stAppDeployButton"],
        .stAppDeployButton {{
            display: none !important;
        }}

        /* Nền chính & Header trong suốt đồng bộ */
        [data-testid="stAppViewContainer"] {{
            background: var(--bg-app) !important;
            color: var(--text-main) !important;
            transition: background 0.35s ease, color 0.35s ease;
        }}

        header[data-testid="stHeader"],
        [data-testid="stHeader"] {{
            background: transparent !important;
            background-color: transparent !important;
            border-bottom: none !important;
        }}

        [data-testid="stHeader"] button,
        [data-testid="stHeader"] span,
        [data-testid="stHeader"] svg {{
            color: var(--text-main) !important;
            fill: var(--text-main) !important;
        }}

        [data-testid="stSidebar"] {{
            background: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-subtle);
        }}

        /* Ép màu chữ rõ nét trên toàn bộ Markdown & Chat */
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] h4,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMarkdownContainer"] em,
        [data-testid="stMarkdownContainer"] td,
        [data-testid="stMarkdownContainer"] th,
        [data-testid="stChatMessageContent"] p,
        [data-testid="stChatMessageContent"] li,
        [data-testid="stChatMessageContent"] strong,
        [data-testid="stChatMessageContent"] em,
        [data-testid="stChatMessageContent"] h1,
        [data-testid="stChatMessageContent"] h2,
        [data-testid="stChatMessageContent"] h3,
        [data-testid="stChatMessageContent"] h4,
        [data-testid="stChatMessageContent"] span {{
            color: var(--text-main) !important;
        }}

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        [data-testid="stCaptionContainer"] span {{
            color: var(--text-muted) !important;
        }}

        [data-testid="stMarkdownContainer"] a {{
            color: var(--accent-primary) !important;
        }}

        [data-testid="stMarkdownContainer"] code,
        [data-testid="stCaptionContainer"] code {{
            background: var(--code-bg) !important;
            color: var(--code-text) !important;
            border: 1px solid var(--border-subtle);
            padding: 2px 7px !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
        }}

        /* Keyframes */
        @keyframes fadeSlideUp {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes pulseBeacon {{
            0% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.65); }}
            70% {{ box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }}
        }}

        @keyframes pulseOffline {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.4; }}
        }}

        @keyframes shimmerBar {{
            0% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}

        @keyframes spinRing {{
            to {{ transform: rotate(360deg); }}
        }}

        @keyframes waveDot {{
            0%, 80%, 100% {{ transform: scale(0.55); opacity: 0.4; }}
            40% {{ transform: scale(1); opacity: 1; }}
        }}

        /* Hero Banner */
        .hero-banner {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            padding: 18px 24px;
            margin-bottom: 14px;
            border-radius: 18px;
            background: var(--card-bg);
            border: 1px solid var(--border-subtle);
            box-shadow: var(--shadow-card);
            backdrop-filter: blur(14px);
            transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.28s ease,
                        box-shadow 0.28s ease;
            animation: fadeSlideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1);
        }}

        .hero-banner:hover {{
            transform: translateY(-2px);
            border-color: var(--border-glow);
            box-shadow: var(--shadow-hover);
        }}

        .hero-title {{
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: var(--hero-gradient);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }}

        .hero-subtitle {{
            color: var(--text-muted);
            font-size: 0.88rem;
            margin-top: 4px;
        }}

        .hero-badges {{
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }}

        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 14px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            border: 1px solid var(--border-subtle);
            background: var(--pill-bg);
            transition: transform 0.22s ease, box-shadow 0.22s ease;
        }}

        .status-pill:hover {{
            transform: translateY(-1px) scale(1.02);
        }}

        .status-pill.online {{
            border-color: rgba(52, 211, 153, 0.42);
            color: var(--online-text);
        }}

        .status-pill.offline {{
            border-color: rgba(248, 113, 113, 0.42);
            color: var(--offline-text);
        }}

        .dot-online {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10B981;
            animation: pulseBeacon 2s infinite;
        }}

        .dot-offline {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #EF4444;
            animation: pulseOffline 1.5s infinite;
        }}

        .cat-pill {{
            padding: 7px 14px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--cat-text);
            background: var(--cat-bg);
            border: 1px solid rgba(56, 189, 248, 0.35);
            transition: transform 0.22s ease, border-color 0.22s ease;
        }}

        .cat-pill:hover {{
            transform: translateY(-1px);
            border-color: var(--border-glow);
        }}

        /* Tabs điều hướng */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: var(--tab-list-bg);
            padding: 6px;
            border-radius: 14px;
            border: 1px solid var(--border-subtle);
            backdrop-filter: blur(10px);
        }}

        .stTabs [data-baseweb="tab"] {{
            height: 42px;
            border-radius: 10px;
            padding: 0 18px;
            color: var(--text-muted) !important;
            font-weight: 600;
            transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
        }}

        .stTabs [data-baseweb="tab"]:hover {{
            color: var(--text-main) !important;
            background: var(--hover-bg) !important;
            transform: translateY(-1px);
        }}

        .stTabs [aria-selected="true"] {{
            background: var(--tab-active-bg) !important;
            color: var(--tab-active-text) !important;
            border: 1px solid rgba(56, 189, 248, 0.45) !important;
            box-shadow: 0 4px 16px rgba(56, 189, 248, 0.22);
        }}

        .stTabs [data-baseweb="tab-highlight"] {{
            display: none;
        }}

        /* Sửa dứt điểm toàn bộ Button (bao gồm stBaseButton-* mới của Streamlit) */
        .stButton > button,
        .stFormSubmitButton > button,
        button[data-testid^="stBaseButton"],
        button[data-testid^="baseButton"] {{
            position: relative;
            overflow: hidden;
            border-radius: 12px !important;
            border: 1px solid var(--border-subtle) !important;
            background: var(--btn-bg) !important;
            background-color: var(--btn-bg) !important;
            color: var(--text-main) !important;
            font-weight: 600 !important;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.22s ease,
                        box-shadow 0.22s ease,
                        background-color 0.22s ease !important;
        }}

        .stButton > button p,
        .stButton > button span,
        .stFormSubmitButton > button p,
        button[data-testid^="stBaseButton"] p,
        button[data-testid^="baseButton"] p {{
            color: var(--text-main) !important;
        }}

        .stButton > button::after,
        .stFormSubmitButton > button::after,
        button[data-testid^="stBaseButton"]::after {{
            content: "";
            position: absolute;
            top: 0;
            left: -100%;
            width: 60%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.16), transparent);
            transition: left 0.45s ease;
            pointer-events: none;
        }}

        .stButton > button:hover::after,
        .stFormSubmitButton > button:hover::after,
        button[data-testid^="stBaseButton"]:hover::after {{
            left: 130%;
        }}

        .stButton > button:hover,
        .stFormSubmitButton > button:hover,
        button[data-testid^="stBaseButton"]:hover,
        button[data-testid^="baseButton"]:hover {{
            transform: translateY(-2px);
            background: var(--btn-hover-bg) !important;
            background-color: var(--btn-hover-bg) !important;
            border-color: var(--border-glow) !important;
            box-shadow: 0 8px 22px var(--glow-ring) !important;
        }}

        .stButton > button:active,
        .stFormSubmitButton > button:active {{
            transform: translateY(0) scale(0.99);
        }}

        button[data-testid="stBaseButton-primary"],
        button[data-testid="baseButton-primary"],
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #0284C7 0%, #6366F1 100%) !important;
            border: 1px solid rgba(125, 211, 252, 0.5) !important;
            color: #FFFFFF !important;
        }}

        button[data-testid="stBaseButton-primary"] p,
        button[data-testid="baseButton-primary"] p,
        .stButton > button[kind="primary"] p,
        .stFormSubmitButton > button[kind="primary"] p {{
            color: #FFFFFF !important;
        }}

        button[data-testid="stBaseButton-primary"]:hover,
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {{
            box-shadow: 0 10px 26px rgba(56, 189, 248, 0.38) !important;
            filter: brightness(1.08);
        }}

        /* Khung Chat */
        [data-testid="stChatMessage"] {{
            background: var(--chat-bg) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 16px !important;
            padding: 14px 18px !important;
            margin-bottom: 12px !important;
            box-shadow: var(--shadow-card);
            backdrop-filter: blur(12px);
            transition: transform 0.24s ease, border-color 0.24s ease, box-shadow 0.24s ease;
            animation: fadeSlideUp 0.28s cubic-bezier(0.16, 1, 0.3, 1);
        }}

        [data-testid="stChatMessage"]:hover {{
            transform: translateY(-2px);
            border-color: var(--border-glow) !important;
            box-shadow: var(--shadow-hover);
        }}

        /* Thẻ báo AI đang chạy trực tiếp */
        .ai-running-card {{
            display: flex;
            align-items: flex-start;
            gap: 14px;
            padding: 14px 16px;
            margin-bottom: 12px;
            border-radius: 14px;
            background: var(--running-bg);
            border: 1px solid var(--border-glow);
            box-shadow: 0 6px 20px var(--glow-ring);
            animation: fadeSlideUp 0.25s ease-out;
        }}

        .ai-spinner {{
            width: 22px;
            height: 22px;
            min-width: 22px;
            margin-top: 2px;
            border-radius: 50%;
            border: 2.5px solid rgba(56, 189, 248, 0.22);
            border-top-color: var(--accent-primary);
            border-right-color: var(--accent-secondary);
            animation: spinRing 0.85s linear infinite;
        }}

        .ai-running-head {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            font-size: 0.88rem;
            font-weight: 700;
            color: var(--accent-primary);
        }}

        .ai-dots {{
            display: inline-flex;
            gap: 4px;
            align-items: center;
        }}

        .ai-dots span {{
            width: 5px;
            height: 5px;
            border-radius: 50%;
            background: var(--accent-primary);
            animation: waveDot 1.2s infinite ease-in-out;
        }}

        .ai-dots span:nth-child(2) {{ animation-delay: 0.2s; }}
        .ai-dots span:nth-child(3) {{ animation-delay: 0.4s; }}

        .ai-running-query {{
            margin-top: 5px;
            font-size: 0.88rem;
            color: var(--text-main);
        }}

        .ai-running-sub {{
            margin-top: 3px;
            font-size: 0.8rem;
            color: var(--text-muted);
        }}

        /* Ô nhập Chat & Form Input đồng bộ Sáng/Tối */
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {{
            background: var(--input-bg) !important;
            color: var(--text-main) !important;
            border-radius: 14px !important;
        }}

        [data-testid="stChatInput"] {{
            border: 1px solid var(--border-subtle) !important;
            box-shadow: var(--shadow-card);
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }}

        [data-testid="stChatInput"]:hover,
        [data-testid="stChatInput"]:focus-within {{
            border-color: var(--border-glow) !important;
            box-shadow: 0 0 0 3px var(--glow-ring) !important;
        }}

        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] input {{
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
            background: transparent !important;
            caret-color: var(--accent-primary) !important;
        }}

        [data-testid="stChatInput"] textarea::placeholder {{
            color: var(--text-muted) !important;
            -webkit-text-fill-color: var(--text-muted) !important;
        }}

        [data-testid="stChatInputSubmitButton"] svg {{
            fill: var(--accent-primary) !important;
        }}

        /* Selectbox, TextInput, NumberInput, Slider, Radio, Checkbox */
        [data-testid="stSelectbox"] label p,
        [data-testid="stTextInput"] label p,
        [data-testid="stNumberInput"] label p,
        [data-testid="stSlider"] label p,
        [data-testid="stRadio"] label p,
        [data-testid="stCheckbox"] label p,
        [data-testid="stRadio"] div[role="radiogroup"] label span {{
            color: var(--text-main) !important;
            font-weight: 600 !important;
        }}

        [data-baseweb="select"] > div,
        [data-testid="stTextInput"] [data-baseweb="input"],
        [data-testid="stTextInput"] [data-baseweb="base-input"],
        [data-testid="stTextInput"] [data-testid="stTextInputRootElement"],
        [data-testid="stNumberInput"] [data-baseweb="input"],
        [data-testid="stNumberInput"] [data-baseweb="base-input"],
        [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"],
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input {{
            background: var(--input-bg) !important;
            background-color: var(--input-bg) !important;
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
            caret-color: var(--accent-primary) !important;
        }}

        [data-baseweb="select"] > div,
        [data-testid="stTextInput"] [data-baseweb="input"],
        [data-testid="stNumberInput"] [data-baseweb="input"] {{
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            overflow: hidden;
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }}

        [data-baseweb="select"] > div:hover,
        [data-testid="stTextInput"] [data-baseweb="input"]:hover,
        [data-testid="stNumberInput"] [data-baseweb="input"]:hover,
        [data-baseweb="select"] > div:focus-within,
        [data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
        [data-testid="stNumberInput"] [data-baseweb="input"]:focus-within {{
            border-color: var(--border-glow) !important;
            box-shadow: 0 0 0 3px var(--glow-ring) !important;
        }}

        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] svg {{
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
            fill: var(--text-main) !important;
        }}

        [data-testid="stTextInput"] input::placeholder {{
            color: var(--text-muted) !important;
            -webkit-text-fill-color: var(--text-muted) !important;
        }}

        /* Chữ gợi ý "Press Enter to submit form", nút +/- của Top K và số trên Slider */
        [data-testid="InputInstructions"],
        [data-testid="InputInstructions"] span {{
            color: var(--text-muted) !important;
            background: transparent !important;
        }}

        [data-testid="stNumberInputStepDown"],
        [data-testid="stNumberInputStepUp"] {{
            background: var(--btn-bg) !important;
            background-color: var(--btn-bg) !important;
            color: var(--text-main) !important;
            border-left: 1px solid var(--border-subtle) !important;
            transition: background-color 0.2s ease;
        }}

        [data-testid="stNumberInputStepDown"]:hover,
        [data-testid="stNumberInputStepUp"]:hover {{
            background: var(--btn-hover-bg) !important;
            background-color: var(--btn-hover-bg) !important;
        }}

        [data-testid="stNumberInputStepDown"] svg,
        [data-testid="stNumberInputStepUp"] svg {{
            fill: var(--text-main) !important;
        }}

        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"],
        [data-testid="stSliderThumbValue"] {{
            color: var(--text-muted) !important;
        }}

        [data-baseweb="popover"],
        [data-baseweb="menu"],
        ul[role="listbox"] {{
            background: var(--surface-solid) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
        }}

        ul[role="listbox"] li,
        [data-baseweb="menu"] li {{
            color: var(--text-main) !important;
            background: transparent !important;
            transition: background 0.18s ease;
        }}

        ul[role="listbox"] li:hover,
        [data-baseweb="menu"] li:hover {{
            background: var(--hover-bg) !important;
        }}

        /* Form & Expander */
        [data-testid="stForm"],
        [data-testid="stExpander"] {{
            background: var(--card-bg) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 16px !important;
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }}

        [data-testid="stForm"]:hover,
        [data-testid="stExpander"]:hover {{
            border-color: var(--border-glow) !important;
        }}

        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary svg {{
            color: var(--text-main) !important;
            fill: var(--text-main) !important;
        }}

        /* Welcome Box */
        .welcome-panel {{
            padding: 24px 26px;
            border-radius: 18px;
            background: var(--card-bg);
            border: 1px solid var(--border-subtle);
            box-shadow: var(--shadow-card);
            margin: 10px 0 16px 0;
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
            animation: fadeSlideUp 0.35s ease-out;
        }}

        .welcome-panel:hover {{
            transform: translateY(-2px);
            border-color: var(--border-glow);
            box-shadow: var(--shadow-hover);
        }}

        .welcome-panel h3 {{
            margin: 0 0 8px 0;
            font-size: 1.18rem;
            color: var(--text-main);
        }}

        .welcome-panel p {{
            margin: 0;
            color: var(--text-secondary);
            font-size: 0.94rem;
            line-height: 1.6;
        }}

        /* Thẻ sách & Thẻ gợi ý */
        .book-card, .rec-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 12px;
            box-shadow: var(--shadow-card);
            backdrop-filter: blur(12px);
            transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.26s ease,
                        box-shadow 0.26s ease;
            animation: fadeSlideUp 0.35s cubic-bezier(0.16, 1, 0.3, 1) both;
        }}

        .book-card:hover, .rec-card:hover {{
            transform: translateY(-3px);
            border-color: var(--border-glow);
            box-shadow: var(--shadow-hover);
        }}

        .book-card-header {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px;
            margin-bottom: 8px;
        }}

        .rank-badge {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 3px 10px;
            border-radius: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 700;
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(167, 139, 250, 0.22));
            border: 1px solid rgba(56, 189, 248, 0.4);
            color: var(--text-main);
        }}

        .book-title {{
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--text-main);
        }}

        .id-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            padding: 2px 8px;
            border-radius: 6px;
            background: var(--chip-bg);
            color: var(--text-secondary);
            border: 1px solid var(--border-subtle);
        }}

        .book-meta {{
            color: var(--text-muted);
            font-size: 0.86rem;
            margin-bottom: 10px;
        }}

        .book-meta strong {{
            color: var(--text-main);
        }}

        .book-content {{
            color: var(--text-secondary);
            font-size: 0.94rem;
            line-height: 1.62;
            margin-bottom: 12px;
        }}

        .score-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}

        .score-chip {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            padding: 4px 10px;
            border-radius: 8px;
            background: var(--chip-bg);
            border: 1px solid var(--border-subtle);
            color: var(--chip-text);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}

        .score-chip:hover {{
            transform: translateY(-1px);
            border-color: var(--border-glow);
        }}

        .score-chip.highlight {{
            border-color: rgba(56, 189, 248, 0.45);
            color: var(--chip-hl-text);
            background: var(--chip-hl-bg);
            font-weight: 600;
        }}

        .sim-track {{
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: var(--chip-bg);
            border: 1px solid var(--border-subtle);
            overflow: hidden;
            margin: 10px 0 12px 0;
        }}

        .sim-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #38BDF8, #818CF8, #34D399);
            background-size: 200% 200%;
            animation: shimmerBar 3s ease infinite;
            box-shadow: 0 0 12px rgba(56, 189, 248, 0.5);
            transition: width 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }}

        .chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 8px 0 14px 0;
        }}

        .viewed-chip {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 13px;
            border-radius: 999px;
            font-size: 0.83rem;
            font-weight: 600;
            background: var(--viewed-bg);
            border: 1px solid rgba(167, 139, 250, 0.38);
            color: var(--viewed-text);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}

        .viewed-chip:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(139, 92, 246, 0.22);
        }}

        /* Sidebar Metric */
        .sidebar-metric-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-top: 10px;
        }}

        .sidebar-metric-box {{
            padding: 10px 12px;
            border-radius: 12px;
            background: var(--card-bg);
            border: 1px solid var(--border-subtle);
            transition: transform 0.22s ease, border-color 0.22s ease;
        }}

        .sidebar-metric-box:hover {{
            transform: translateY(-2px);
            border-color: var(--border-glow);
        }}

        .sidebar-metric-label {{
            font-size: 0.72rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}

        .sidebar-metric-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.18rem;
            font-weight: 700;
            color: var(--accent-primary);
            margin-top: 2px;
        }}

        /* Thanh cuộn */
        ::-webkit-scrollbar {{ width: 7px; height: 7px; }}
        ::-webkit-scrollbar-track {{ background: transparent; }}
        ::-webkit-scrollbar-thumb {{ background: rgba(148, 163, 184, 0.3); border-radius: 999px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: var(--accent-primary); }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(health: dict[str, Any] | None, category_filter: str | None) -> None:
    """Hiển thị thanh tiêu đề công nghệ toàn chiều ngang gọn gàng."""
    is_online = health is not None
    status_cls = "online" if is_online else "offline"
    dot_cls = "dot-online" if is_online else "dot-offline"
    status_text = "Neural API Online" if is_online else "API Disconnected"
    cat_label = category_filter if category_filter else "Tất cả thể loại"

    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <div class="hero-title">⚡ Bookstore AI Intelligence</div>
                <div class="hero-subtitle">
                    Hybrid Search (BM25 + Vector HNSW) • Cross-Encoder Reranker • Grounded RAG Streaming
                </div>
            </div>
            <div class="hero-badges">
                <span class="cat-pill">🏷️ {html.escape(cat_label)}</span>
                <span class="status-pill {status_cls}">
                    <span class="{dot_cls}"></span>
                    {status_text}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str | None, dict[str, Any] | None]:
    """Hiển thị thanh điều khiển trạng thái hệ thống, nút Sáng/Tối, bộ lọc và lịch sử xem."""
    with st.sidebar:
        st.markdown("### 📚 Control Center")
        st.caption("Giao diện, bộ lọc & chỉ mục tri thức")

        is_dark = st.session_state.theme_mode == "dark"
        st.button(
            "☀️ Chuyển sang Nền Sáng" if is_dark else "🌙 Chuyển sang Nền Tối",
            key="sidebar_theme_toggle",
            use_container_width=True,
            on_click=toggle_theme,
        )

        st.divider()

        health = fetch_backend_health()
        if health:
            bm25_count = int(health.get("bm25_documents", 0))
            vec_count = int(health.get("vector_documents", 0))
            st.markdown(
                f"""
                <div class="status-pill online" style="width: 100%; justify-content: center;">
                    <span class="dot-online"></span>
                    FastAPI Backend: Hoạt động
                </div>
                <div class="sidebar-metric-grid">
                    <div class="sidebar-metric-box">
                        <div class="sidebar-metric-label">BM25 Docs</div>
                        <div class="sidebar-metric-value">{bm25_count:,}</div>
                    </div>
                    <div class="sidebar-metric-box">
                        <div class="sidebar-metric-label">Vector Docs</div>
                        <div class="sidebar-metric-value">{vec_count:,}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="status-pill offline" style="width: 100%; justify-content: center;">
                    <span class="dot-offline"></span>
                    API Backend: Mất kết nối
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info("Khởi động backend bằng lệnh:\n`uvicorn src.api.app:app --reload`")

        st.divider()
        selected_cat = st.selectbox("🏷️ Lọc theo thể loại sách", CATEGORIES)
        category_filter = None if selected_cat == "Tất cả" else selected_cat

        st.divider()
        viewed: dict[str, str] = st.session_state.viewed_books
        st.markdown(f"### 👁️ Hồ sơ đọc ({len(viewed)})")
        if not viewed:
            st.caption("Chưa có sách nào. Bấm **'👁️ Đã xem'** ở tab Tìm kiếm để cá nhân hóa gợi ý.")
        else:
            for b_id, b_title in list(viewed.items()):
                col_item, col_del = st.columns([5, 1])
                with col_item:
                    st.markdown(f"**`{b_id}`** · {b_title}")
                with col_del:
                    st.button(
                        "✕",
                        key=f"rm_{b_id}",
                        help=f"Bỏ {b_title}",
                        on_click=remove_viewed_book,
                        args=(b_id,),
                    )

            if st.button("🗑️ Xóa toàn bộ lịch sử", use_container_width=True):
                st.session_state.viewed_books = {}
                st.rerun()

        return category_filter, health


def _render_ai_running_html(
    query: str,
    stage: str,
    rewritten_query: str | None = None,
) -> str:
    """Tạo thẻ trạng thái cho khách hàng thấy câu hỏi đang chạy và AI đang xử lý."""
    query_safe = html.escape(query.strip()).replace("\n", " ")
    stage_safe = html.escape(stage)
    sub_html = ""
    if rewritten_query and rewritten_query.strip() != query.strip():
        sub_html = (
            '<div class="ai-running-sub">'
            f'🔍 Ngữ cảnh mở rộng: <em>{html.escape(rewritten_query.strip())}</em>'
            "</div>"
        )

    return "".join(
        [
            '<div class="ai-running-card">',
            '<div class="ai-spinner"></div>',
            "<div>",
            '<div class="ai-running-head">',
            f"<span>🤖 {stage_safe}</span>",
            '<span class="ai-dots"><span></span><span></span><span></span></span>',
            "</div>",
            '<div class="ai-running-query">',
            f'Câu hỏi đang chạy: <strong>"{query_safe}"</strong>',
            "</div>",
            sub_html,
            "</div>",
            "</div>",
        ]
    )


def _render_sources_expander(sources: list[dict[str, Any]], container: Any = st) -> None:
    """Hiển thị nguồn trích dẫn dạng thẻ gọn đẹp."""
    if not sources:
        return
    with container.expander(f"📖 Nguồn trích dẫn xác thực ({len(sources)} tài liệu)"):
        for src in sources:
            doc_id = html.escape(str(src.get("doc_id", "")))
            title = html.escape(str(src.get("title", "")))
            score = html.escape(str(src.get("final_score", "")))
            content = html.escape(str(src.get("content", ""))).replace("\n", "<br>")
            st.markdown(
                "".join(
                    [
                        '<div class="book-card" style="padding: 12px 14px; margin-bottom: 8px;">',
                        '<div class="book-card-header" style="margin-bottom: 4px;">',
                        f'<span class="id-pill">{doc_id}</span>',
                        f'<span class="book-title" style="font-size: 0.96rem;">{title}</span>',
                        f'<span class="score-chip highlight">Score: {score}</span>',
                        "</div>",
                        f'<div class="book-content" style="margin-bottom: 0; font-size: 0.87rem;">{content}</div>',
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )


def render_chat_tab(category_filter: str | None) -> None:
    """Tab 1: Trợ lý Hỏi - Đáp RAG Streaming theo thời gian thực có nhớ ngữ cảnh."""
    header_col, btn_col = st.columns([4, 1.2])
    with header_col:
        st.markdown("#### 💬 Trợ lý Tư vấn Sách AI")
        st.caption(f"Phiên hội thoại: `{st.session_state.session_id}` • Ghi nhớ ngữ cảnh 5 lượt gần nhất")
    with btn_col:
        if st.button("🔄 Hội thoại mới", use_container_width=True):
            st.session_state.session_id = f"web_{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

    chat_container = st.container()

    with chat_container:
        if not st.session_state.messages and not st.session_state.pending_prompt:
            st.markdown(
                """
                <div class="welcome-panel">
                    <h3>👋 Xin chào! Tôi là Trợ lý Bookstore AI</h3>
                    <p>
                        Hãy hỏi tôi về nội dung sách, tác giả, giá bán, so sánh các đầu sách hoặc nhờ tư vấn lộ trình đọc phù hợp.
                        Bạn có thể chọn nhanh một câu hỏi mẫu bên dưới để bắt đầu ngay:
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            q_cols = st.columns(2)
            for idx, sample in enumerate(QUICK_PROMPTS):
                with q_cols[idx % 2]:
                    if st.button(f"✨ {sample}", key=f"quick_prompt_{idx}", use_container_width=True):
                        st.session_state.pending_prompt = sample
                        st.rerun()

        for msg in st.session_state.messages:
            avatar = "🧑‍💻" if msg["role"] == "user" else "🤖"
            with st.chat_message(msg["role"], avatar=avatar):
                if msg.get("rewritten_query") and msg["rewritten_query"] != msg.get("raw_query"):
                    st.caption(f"🔍 Truy vấn hiểu theo ngữ cảnh: *{msg['rewritten_query']}*")
                st.markdown(msg["content"])
                if msg.get("latency_ms") is not None:
                    st.caption(f"⚡ Phản hồi trong {msg['latency_ms']} ms")
                if msg.get("sources"):
                    _render_sources_expander(msg["sources"])

    chat_input_prompt = st.chat_input("Hỏi về nội dung sách, tác giả, giá bán hoặc nhờ tư vấn...")
    user_prompt = st.session_state.pending_prompt or chat_input_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if not user_prompt:
        return

    with chat_container:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_prompt)

        with st.chat_message("assistant", avatar="🤖"):
            status_placeholder = st.empty()
            answer_placeholder = st.empty()
            meta_placeholder = st.empty()
            sources_placeholder = st.empty()

            status_placeholder.markdown(
                _render_ai_running_html(
                    query=user_prompt,
                    stage="AI đang phân tích ngữ cảnh câu hỏi",
                ),
                unsafe_allow_html=True,
            )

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
                        "top_k": 5,
                        "category": category_filter,
                    },
                    headers=build_api_headers(),
                    stream=True,
                    timeout=(10, 180),
                ) as response:
                    if response.status_code != 200:
                        status_placeholder.empty()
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
                            status_placeholder.markdown(
                                _render_ai_running_html(
                                    query=user_prompt,
                                    stage="AI đang tìm kiếm Hybrid Search & Rerank tài liệu",
                                    rewritten_query=rewritten_query,
                                ),
                                unsafe_allow_html=True,
                            )
                        elif event_type == "sources":
                            sources = list(event.get("sources", []))
                            status_placeholder.markdown(
                                _render_ai_running_html(
                                    query=user_prompt,
                                    stage=f"Đã tìm thấy {len(sources)} tài liệu — AI đang tổng hợp trả lời",
                                    rewritten_query=rewritten_query,
                                ),
                                unsafe_allow_html=True,
                            )
                            _render_sources_expander(sources, container=sources_placeholder)
                        elif event_type == "token":
                            if not accumulated_text:
                                status_placeholder.markdown(
                                    _render_ai_running_html(
                                        query=user_prompt,
                                        stage="AI đang phản hồi trực tiếp",
                                        rewritten_query=rewritten_query,
                                    ),
                                    unsafe_allow_html=True,
                                )
                            accumulated_text += str(event.get("content", ""))
                            answer_placeholder.markdown(accumulated_text + " ▌")
                        elif event_type == "done":
                            status_placeholder.empty()
                            accumulated_text = str(event.get("answer", accumulated_text))
                            latency_ms = event.get("latency_ms")
                            cited_ids = set(event.get("cited_doc_ids", []))
                            sources = (
                                [s for s in sources if s.get("doc_id") in cited_ids]
                                if cited_ids
                                else []
                            )
                            sources_placeholder.empty()
                            if sources:
                                _render_sources_expander(
                                    sources, container=sources_placeholder
                                )
                            if rewritten_query.strip() != user_prompt.strip():
                                status_placeholder.caption(
                                    f"🔍 Truy vấn hiểu theo ngữ cảnh: *{rewritten_query}*"
                                )
                            answer_placeholder.markdown(accumulated_text)
                        elif event_type == "error":
                            status_placeholder.empty()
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
                        "latency_ms": latency_ms,
                    }
                )
            except requests.RequestException as exc:
                status_placeholder.empty()
                st.error(f"Không thể kết nối tới API Server: {exc}")


def render_search_tab(category_filter: str | None) -> None:
    """Tab 2: Tìm kiếm Sách Lai (BM25 + Vector HNSW) kèm tinh lọc Cross-Encoder."""
    st.markdown("#### 🔎 Tìm kiếm Sách Thông minh (Hybrid Search)")
    st.caption("Kết hợp tìm kiếm từ khóa chính xác (BM25) và hiểu ngữ nghĩa sâu (Vector HNSW)")

    with st.form("hybrid_search_form"):
        col_input, col_submit = st.columns([5, 1.3])
        with col_input:
            query = st.text_input(
                "Từ khóa hoặc mô tả chủ đề sách:",
                value=st.session_state.last_search_query,
                placeholder="Ví dụ: kỹ thuật viết mã nguồn sạch và tái cấu trúc hàm...",
                label_visibility="collapsed",
            )
        with col_submit:
            submitted = st.form_submit_button("🚀 Tìm kiếm", type="primary", use_container_width=True)

        with st.expander("⚙️ Tinh chỉnh thuật toán Hybrid Search & Reranker", expanded=False):
            c1, c2, c3, c4 = st.columns([2, 2, 1.2, 1.8])
            bm25_w = c1.slider("Trọng số Từ khóa (BM25)", 0.0, 3.0, 1.0, 0.5)
            vec_w = c2.slider("Trọng số Ngữ nghĩa (Vector)", 0.0, 3.0, 1.0, 0.5)
            top_k = c3.number_input("Top K", min_value=1, max_value=20, value=5)
            use_reranker = c4.checkbox("Bật Cross-Encoder Reranker", value=True)

    if submitted:
        if not query.strip():
            st.warning("Vui lòng nhập nội dung tìm kiếm.")
            return
        with st.spinner("⚡ Đang truy vấn Hybrid Index & tinh lọc bằng Cross-Encoder..."):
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
                    headers=build_api_headers(),
                    timeout=30,
                )
                if res.status_code != 200:
                    st.error(f"Lỗi tìm kiếm ({res.status_code}): {res.text}")
                    return

                st.session_state.last_search_data = res.json()
                st.session_state.last_search_query = query.strip()
            except requests.RequestException as exc:
                st.error(f"Không thể kết nối tới API Server: {exc}")
                return

    data = st.session_state.last_search_data
    if not data:
        return

    results = data.get("results", [])
    st.caption(
        f"Tìm thấy **{data.get('total_results', len(results))}** kết quả "
        f"trong **{data.get('latency_ms', 0)} ms**"
    )

    if not results:
        st.info("Không tìm thấy đầu sách phù hợp. Hãy thử mô tả rộng hơn hoặc tắt bộ lọc thể loại.")
        return

    for idx, item in enumerate(results, start=1):
        meta = item.get("metadata", {})
        book_id = extract_parent_book_id(item["doc_id"], meta)
        is_viewed = book_id in st.session_state.viewed_books

        title_safe = html.escape(str(item.get("title", "")))
        book_id_safe = html.escape(book_id)
        doc_id_safe = html.escape(str(item.get("doc_id", "")))
        author_safe = html.escape(str(meta.get("author", "Không rõ tác giả")))
        price_safe = html.escape(str(meta.get("price", "Liên hệ")))
        content_safe = html.escape(str(item.get("content", ""))).replace("\n", "<br>")

        left, right = st.columns([5, 1.2])
        with left:
            st.markdown(
                "".join(
                    [
                        f'<div class="book-card" style="animation-delay: {min(idx * 0.05, 0.35):.2f}s;">',
                        '<div class="book-card-header">',
                        f'<span class="rank-badge">#{idx}</span>',
                        f'<span class="book-title">{title_safe}</span>',
                        f'<span class="id-pill">{book_id_safe}</span>',
                        "</div>",
                        '<div class="book-meta">',
                        f"Tác giả: <strong>{author_safe}</strong> &nbsp;•&nbsp; ",
                        f"Giá: <strong>{price_safe}</strong> &nbsp;•&nbsp; ",
                        f'Chunk: <span class="mono">{doc_id_safe}</span>',
                        "</div>",
                        f'<div class="book-content">{content_safe}</div>',
                        '<div class="score-row">',
                        f'<span class="score-chip highlight">Final: {item.get("final_score")}</span>',
                        f'<span class="score-chip">BM25: {item.get("bm25_score")}</span>',
                        f'<span class="score-chip">Vector: {item.get("vector_score")}</span>',
                        f'<span class="score-chip">Rerank: {item.get("rerank_score")}</span>',
                        "</div>",
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )
        with right:
            st.write("")
            btn_label = "✅ Đã lưu" if is_viewed else "👁️ Đã xem"
            if st.button(
                btn_label,
                key=f"view_{item['doc_id']}_{idx}",
                use_container_width=True,
                on_click=mark_book_as_viewed,
                args=(book_id, item["title"]),
            ):
                st.toast(f"Đã thêm '{item['title']}' vào hồ sơ đọc!")


def render_recommendation_tab(category_filter: str | None) -> None:
    """Tab 3: Gợi ý Sách Tương tự & Cá nhân hóa theo Hồ sơ Người dùng."""
    st.markdown("#### ✨ Hệ thống Gợi ý Sách Ngữ nghĩa")
    st.caption("Khám phá các đầu sách tương đồng dựa trên embedding ngữ nghĩa và lịch sử quan tâm")

    c_mode, c_topk = st.columns([2.5, 1.5])
    with c_mode:
        mode = st.radio(
            "Chế độ gợi ý:",
            options=["Cá nhân hóa theo lịch sử đã xem", "Tìm sách tương tự theo mã sách"],
            horizontal=True,
        )
    with c_topk:
        top_k = st.slider("Số lượng đầu sách gợi ý:", min_value=1, max_value=10, value=3)

    if mode == "Cá nhân hóa theo lịch sử đã xem":
        viewed: dict[str, str] = st.session_state.viewed_books
        if not viewed:
            st.info(
                "Hồ sơ đọc của bạn đang trống. Hãy qua tab **🔎 Tìm kiếm Thông minh** "
                "và bấm nút **'👁️ Đã xem'** trên 1–2 cuốn sách bất kỳ trước nhé!"
            )
            return

        chips_html = "".join(
            f'<span class="viewed-chip">📘 {html.escape(b_id)}: {html.escape(b_title)}</span>'
            for b_id, b_title in viewed.items()
        )
        st.markdown(f'<div class="chip-row">{chips_html}</div>', unsafe_allow_html=True)

        if st.button("🎯 Tạo danh sách gợi ý dành riêng cho tôi", type="primary"):
            book_ids = list(viewed.keys())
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
        viewed = st.session_state.viewed_books
        col_id, col_quick = st.columns([2, 2])
        with col_quick:
            if viewed:
                quick_options = ["(Nhập thủ công)"] + [
                    f"{b_id} — {b_title}" for b_id, b_title in viewed.items()
                ]
                picked = st.selectbox("Chọn nhanh từ sách đã xem:", quick_options)
                default_id = picked.split(" — ")[0] if picked != "(Nhập thủ công)" else "B01"
            else:
                default_id = "B01"
        with col_id:
            target_book_id = st.text_input(
                "Nhập mã đầu sách gốc (ví dụ: B01, B02, B03):", value=default_id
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
    with st.spinner("✨ Đang tính toán vector tương đồng ngữ nghĩa..."):
        try:
            res = requests.post(
                f"{API_BASE_URL}/api/v1/recommendations",
                json=payload,
                headers=build_api_headers(),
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
                f"Chế độ: `{data.get('mode')}` • Gợi ý **{data.get('total_results')}** sách "
                f"trong **{data.get('latency_ms')} ms**"
            )
            for idx, rec in enumerate(recs, start=1):
                score = min(1.0, max(0.0, float(rec.get("similarity_score", 0.0))))
                pct = round(score * 100, 1)
                title_safe = html.escape(str(rec.get("title", "")))
                book_id_safe = html.escape(str(rec.get("book_id", "")))
                content_safe = html.escape(str(rec.get("content", ""))).replace("\n", "<br>")

                st.markdown(
                    "".join(
                        [
                            f'<div class="rec-card" style="animation-delay: {min(idx * 0.06, 0.35):.2f}s;">',
                            '<div class="book-card-header" style="justify-content: space-between;">',
                            '<div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">',
                            f'<span class="rank-badge">#{idx}</span>',
                            f'<span class="book-title">📘 {title_safe}</span>',
                            f'<span class="id-pill">{book_id_safe}</span>',
                            "</div>",
                            f'<span class="score-chip highlight">Match: {pct}% ({score:.4f})</span>',
                            "</div>",
                            '<div class="sim-track">',
                            f'<div class="sim-fill" style="width: {pct}%;"></div>',
                            "</div>",
                            f'<div class="book-content" style="margin-bottom: 0;">{content_safe}</div>',
                            "</div>",
                        ]
                    ),
                    unsafe_allow_html=True,
                )
        except requests.RequestException as exc:
            st.error(f"Không thể kết nối tới API Server: {exc}")


def main() -> None:
    """Điểm khởi chạy chính của giao diện Web Streamlit."""
    st.set_page_config(
        page_title="Bookstore AI Engine",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    inject_custom_css(st.session_state.theme_mode)

    category_filter, health = render_sidebar()
    render_hero_header(health, category_filter)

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
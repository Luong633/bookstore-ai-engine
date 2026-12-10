from src.ui.streamlit_app import extract_parent_book_id, parse_sse_line


def test_parse_sse_line_valid_and_invalid_inputs() -> None:
    """Kiểm tra bóc tách dòng SSE chuẩn và bỏ qua dòng rỗng hoặc sai định dạng."""
    valid_line = 'data: {"type": "token", "content": "Clean Code"}'
    parsed = parse_sse_line(valid_line)
    assert parsed == {"type": "token", "content": "Clean Code"}

    assert parse_sse_line("") is None
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("data: {invalid-json") is None


def test_extract_parent_book_id_from_metadata_and_chunk_id() -> None:
    """Ưu tiên lấy parent_doc_id trong metadata, dự phòng tách từ chuỗi doc_id."""
    assert extract_parent_book_id("B01_chunk_2", {"parent_doc_id": "B01"}) == "B01"
    assert extract_parent_book_id("B02_chunk_0", {}) == "B02"
    assert extract_parent_book_id("B03", None) == "B03"
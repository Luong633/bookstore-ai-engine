from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field, model_validator

router = APIRouter(prefix="/api/v1/documents", tags=["Microservice Data Sync"])


class DocumentSyncRequest(BaseModel):
    """Schema chuẩn cho yêu cầu đồng bộ sách từ Core Backend sang AI Service."""

    book_id: str = Field(..., min_length=1, max_length=64, examples=["B99"])
    action: Literal["upsert", "delete"] = Field(
        default="upsert",
        description="Thao tác đồng bộ: 'upsert' (thêm/cập nhật) hoặc 'delete' (xóa sách).",
    )
    title: str = Field(default="", max_length=255, examples=["Clean Architecture"])
    author: str = Field(default="", max_length=150, examples=["Robert C. Martin"])
    category: str = Field(default="", max_length=100, examples=["Software Engineering"])
    price: str = Field(default="", max_length=50, examples=["320.000đ"])
    content: str = Field(
        default="",
        description="Mô tả chi tiết và nội dung tóm tắt của cuốn sách.",
        examples=["Cuốn sách kinh điển về nguyên lý thiết kế kiến trúc phần mềm bền vững."],
    )

    @model_validator(mode="after")
    def validate_upsert_fields(self) -> "DocumentSyncRequest":
        if self.action == "upsert":
            if not self.title.strip():
                raise ValueError("Trường 'title' không được để trống khi action='upsert'.")
            if not self.content.strip():
                raise ValueError("Trường 'content' không được để trống khi action='upsert'.")
        return self


class DocumentSyncResponse(BaseModel):
    """Phản hồi kết quả đồng bộ chỉ mục AI."""

    status: str
    book_id: str
    action: str
    chunks_synced: int
    latency_ms: float


@router.post(
    "/sync",
    response_model=DocumentSyncResponse,
    status_code=status.HTTP_200_OK,
    summary="Đồng bộ nóng dữ liệu sách vào Hybrid Search (BM25 + Vector DB)",
)
def sync_document(payload: DocumentSyncRequest, request: Request) -> DocumentSyncResponse:
    """Nhận sự kiện thêm/sửa/xóa sách từ Backend chính và cập nhật chỉ mục AI ngay lập tức."""
    sync_service = getattr(request.app.state, "sync_service", None)
    if sync_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dịch vụ đồng bộ dữ liệu (DocumentSyncService) chưa được khởi tạo.",
        )

    result = sync_service.sync_book(
        book_id=payload.book_id,
        action=payload.action,
        title=payload.title,
        author=payload.author,
        category=payload.category,
        price=payload.price,
        content=payload.content,
    )
    return DocumentSyncResponse(**result)
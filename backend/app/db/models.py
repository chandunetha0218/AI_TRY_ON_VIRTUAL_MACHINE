"""
MongoDB Data Models (Pydantic Schemas)
Defines the document schema for the tasks and users collections.
"""
from pydantic import BaseModel, Field
from typing import Optional, Literal
from datetime import datetime, timezone
import uuid


def utc_now():
    return datetime.now(timezone.utc)


class TaskDocument(BaseModel):
    """
    Represents a single VTON generation job stored in MongoDB.
    Tracks lifecycle from 'pending' → 'processing' → 'done' | 'failed'.
    """
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: Literal["pending", "processing", "done", "failed"] = "pending"
    error_message: Optional[str] = None

    # ── S3 Input URLs ──────────────────────────────────────────────────────────
    person_image_url: str                    # S3 URL of uploaded body photo
    face_image_url: Optional[str] = None     # S3 URL of uploaded face photo
    garment_image_url: str                   # S3 URL of flat garment image

    # ── S3 Output URLs ─────────────────────────────────────────────────────────
    result_image_url: Optional[str] = None   # Final try-on PNG (1024×1024)
    result_video_url: Optional[str] = None   # 360° MP4 video

    # ── User Preference Inputs (for Size Recommender) ──────────────────────────
    user_height_cm: Optional[float] = None
    user_weight_kg: Optional[float] = None

    # ── Timestamps ─────────────────────────────────────────────────────────────
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    class Config:
        # Allow arbitrary types (like ObjectId if we add it later)
        arbitrary_types_allowed = True


class TaskStatusResponse(BaseModel):
    """
    DTO (Data Transfer Object) returned by the GET /task/{task_id}/status endpoint.
    Only exposes what the frontend needs to know.
    """
    task_id: str
    status: str
    result_image_url: Optional[str] = None
    result_video_url: Optional[str] = None
    error_message: Optional[str] = None

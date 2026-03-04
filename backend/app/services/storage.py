"""
Storage Service — Dual Mode
============================
MODE 1 (Local Development): Saves images to local disk. No S3/R2 needed.
MODE 2 (Production):        Uploads to AWS S3 or Cloudflare R2.

The mode is controlled by the .env file:
  - If AWS_ACCESS_KEY_ID is empty  → uses LOCAL storage automatically
  - If AWS_ACCESS_KEY_ID is filled → uses S3/R2 cloud storage

This way you can develop and test the full pipeline locally
without any cloud account, then switch to cloud just by filling the .env.
"""
import os
import uuid
import shutil
import boto3
from botocore.client import Config
from fastapi import UploadFile, HTTPException
from app.core.config import get_settings

settings = get_settings()

# ── Local storage folder (created automatically if it doesn't exist) ──────────
LOCAL_STORAGE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),   # backend/app/services/
    "..", "..", "local_storage"                    # backend/local_storage/
)
LOCAL_STORAGE_DIR = os.path.normpath(LOCAL_STORAGE_DIR)
os.makedirs(os.path.join(LOCAL_STORAGE_DIR, "inputs", "person"),  exist_ok=True)
os.makedirs(os.path.join(LOCAL_STORAGE_DIR, "inputs", "garment"), exist_ok=True)
os.makedirs(os.path.join(LOCAL_STORAGE_DIR, "results", "images"), exist_ok=True)
os.makedirs(os.path.join(LOCAL_STORAGE_DIR, "results", "videos"), exist_ok=True)


def _is_local_mode() -> bool:
    """Returns True if no S3 credentials are configured → use local storage."""
    return not bool(settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY)


def _get_s3_client():
    kwargs = {
        "aws_access_key_id":     settings.AWS_ACCESS_KEY_ID,
        "aws_secret_access_key": settings.AWS_SECRET_ACCESS_KEY,
        "region_name":           settings.S3_REGION,
        "config":                Config(signature_version="s3v4"),
    }
    if settings.S3_ENDPOINT_URL:
        kwargs["endpoint_url"] = settings.S3_ENDPOINT_URL
    return boto3.client("s3", **kwargs)


# ── ASYNC: Used by FastAPI routes ─────────────────────────────────────────────

async def upload_image_to_s3(
    file: UploadFile,
    folder: str = "uploads",
    content_type: str = "image/png"
) -> str:
    """
    Uploads an image and returns its URL.
    Local mode  → saves to backend/local_storage/ and returns a /static/ URL
    Cloud mode  → uploads to S3/R2 and returns HTTPS URL
    """
    ext = os.path.splitext(file.filename or "file.png")[-1] or ".png"
    filename = f"{uuid.uuid4().hex}{ext}"
    contents = await file.read()

    if _is_local_mode():
        # ── LOCAL: save to disk ────────────────────────────────────────────────
        save_path = os.path.join(LOCAL_STORAGE_DIR, folder, filename)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(contents)
        # Return a path the FastAPI static file server can serve
        url = f"/static/{folder}/{filename}"
        print(f"[LOCAL STORAGE] Saved: {save_path}")
        return url

    else:
        # ── CLOUD: upload to S3/R2 ─────────────────────────────────────────────
        s3 = _get_s3_client()
        key = f"{folder}/{filename}"
        try:
            s3.put_object(
                Bucket=settings.S3_BUCKET_NAME,
                Key=key,
                Body=contents,
                ContentType=content_type,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"S3 upload failed: {e}")

        if settings.S3_ENDPOINT_URL:
            return f"{settings.S3_ENDPOINT_URL}/{settings.S3_BUCKET_NAME}/{key}"
        return f"https://{settings.S3_BUCKET_NAME}.s3.{settings.S3_REGION}.amazonaws.com/{key}"


# ── SYNC: Used by Celery workers ──────────────────────────────────────────────

def upload_bytes_to_s3(data: bytes, key: str, content_type: str = "image/png") -> str:
    """
    Synchronous upload for Celery workers.
    Local mode  → saves bytes to disk, returns /static/ URL
    Cloud mode  → uploads to S3/R2
    """
    if _is_local_mode():
        save_path = os.path.join(LOCAL_STORAGE_DIR, key)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(data)
        url = f"/static/{key}"
        print(f"[LOCAL STORAGE] Saved: {save_path}")
        return url

    else:
        s3 = _get_s3_client()
        try:
            s3.put_object(
                Bucket=settings.S3_BUCKET_NAME,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
        except Exception as e:
            raise RuntimeError(f"S3 upload failed for key '{key}': {e}")

        if settings.S3_ENDPOINT_URL:
            return f"{settings.S3_ENDPOINT_URL}/{settings.S3_BUCKET_NAME}/{key}"
        return f"https://{settings.S3_BUCKET_NAME}.s3.{settings.S3_REGION}.amazonaws.com/{key}"

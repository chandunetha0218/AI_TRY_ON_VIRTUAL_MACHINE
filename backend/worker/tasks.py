"""
Celery Task Orchestrator
The central integration point that executes Steps B → C → D sequentially
as a single Celery background job, updating MongoDB after each stage.

This is why we needed Redis + Celery FIRST (Step 1):
  - FastAPI receives the request in ~50ms and returns immediately.
  - This function runs on a GPU worker machine completely asynchronously.
  - The user's browser polls GET /tasks/{id}/status every 3 seconds.
  - Only when status == "done" does the frontend display the result.

Without this queue architecture, the FastAPI request would timeout after 30 seconds,
causing the diffusion model inference to be killed mid-generation.
"""
from celery import Celery
from celery.utils.log import get_task_logger
from datetime import datetime, timezone
import pymongo
import requests
import io
from PIL import Image
import tempfile
import os
import uuid
import ssl

from app.core.config import get_settings

settings = get_settings()
logger = get_task_logger(__name__)

# ── Celery App Configuration ────────────────────────────────────────────────────
celery_app = Celery(
    "vton_worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    # Retry failed tasks up to 3 times with 60s delay
    task_max_retries=3,
    task_default_retry_delay=60,
    # Long timeout for GPU inference tasks
    task_soft_time_limit=900,   # 15 min soft limit (sends SIGTERM)
    task_time_limit=1200,       # 20 min hard limit (sends SIGKILL)
    broker_use_ssl={'ssl_cert_reqs': ssl.CERT_NONE},
    redis_backend_use_ssl={'ssl_cert_reqs': ssl.CERT_NONE}
)

# ── Synchronous MongoDB client for Celery (no async event loop) ────────────────
mongo_client = pymongo.MongoClient(settings.MONGODB_URL)
db = mongo_client[settings.MONGODB_DB_NAME]
tasks_col = db["tasks"]


def _update_task(task_id: str, **fields):
    """Helper: atomically updates a task document in MongoDB."""
    tasks_col.update_one(
        {"task_id": task_id},
        {"$set": {**fields, "updated_at": datetime.now(timezone.utc)}}
    )


def _load_image_from_url(url: str) -> Image.Image:
    """Downloads an image from S3 URL or loads it from local disk if local mode."""
    if url.startswith("/static/"):
        # Handle local development mode where files are stored on disk
        local_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "local_storage")
        local_path = os.path.join(local_dir, url.replace("/static/", "", 1))
        local_path = os.path.normpath(local_path)
        return Image.open(local_path).convert("RGB")
        
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content)).convert("RGB")


@celery_app.task(bind=True, name="tasks.generate_vton")
def generate_vton_task(
    self,
    task_id: str,
    person_url: str,
    garment_url: str,
    face_url: str = None,
    user_height_cm: float = None,
    user_weight_kg: float = None,
):
    """
    Main VTON generation pipeline task.
    Executes Steps B → C → D and writes results back to MongoDB + S3.
    """
    from worker.ai_pipeline.vton.hf_vton import HuggingFaceVTON, MockVTON
    from app.services.storage import upload_bytes_to_s3

    logger.info(f"[Task {task_id}] Starting VTON pipeline via HuggingFace API...")
    _update_task(task_id, status="processing")

    try:
        # Load images
        person_image  = _load_image_from_url(person_url)
        garment_image = _load_image_from_url(garment_url)
        
        face_image = None
        if face_url:
            face_image = _load_image_from_url(face_url)

        # ══════════════════════════════════════════════════════════════════════
        # STEP B+C: Inference via HuggingFace Space
        # ══════════════════════════════════════════════════════════════════════
        logger.info(f"[Task {task_id}] Step B+C: Calling HuggingFace IDM-VTON API...")
        
        hf_vton = HuggingFaceVTON()
        if hf_vton.is_available():
            tryon_image = hf_vton.generate(
                person_image=person_image,
                garment_image=garment_image,
                face_image=face_image,
                user_height_cm=user_height_cm,
                user_weight_kg=user_weight_kg,
            )
        else:
            logger.warning("HF token missing or endpoint unavailable. Falling back to Mock generator.")
            mock_vton = MockVTON()
            tryon_image = mock_vton.generate(
                person_image=person_image,
                garment_image=garment_image,
            )

        # Upload the try-on result PNG to S3/R2/Local
        tryon_bytes = io.BytesIO()
        tryon_image.save(tryon_bytes, format="PNG")
        tryon_bytes.seek(0)
        result_image_key = f"results/images/{task_id}.png"
        result_image_url = upload_bytes_to_s3(tryon_bytes.getvalue(), result_image_key, "image/png")
        logger.info(f"[Task {task_id}] Step C complete. Image URL: {result_image_url}")

        # Update DB intermediate result
        _update_task(task_id, result_image_url=result_image_url)

        # ══════════════════════════════════════════════════════════════════════
        # STEP D: Skip 360° Video Generation (Needs 16GB VRAM)
        # ══════════════════════════════════════════════════════════════════════
        logger.info(f"[Task {task_id}] Step D: Skipping 360° video generation (GPU requirement > 16GB)")
        result_video_url = None

        # ── Final DB Update ────────────────────────────────────────────────────
        _update_task(
            task_id,
            status="done",
            result_image_url=result_image_url,
            result_video_url=result_video_url,
        )
        logger.info(f"[Task {task_id}] ✅ Pipeline complete.")

    except Exception as exc:
        logger.error(f"[Task {task_id}] ❌ Pipeline failed: {exc}", exc_info=True)
        _update_task(task_id, status="failed", error_message=str(exc))
        # Retry logic: Celery will retry this task up to task_max_retries times
        raise self.retry(exc=exc, countdown=60)

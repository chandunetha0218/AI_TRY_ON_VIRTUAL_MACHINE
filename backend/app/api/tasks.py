"""
FastAPI Router: Task Management
Handles Step A of the data flow:
  POST /api/v1/tasks/generate  → Accept images → Upload to S3 → Create DB record → Dispatch Celery task
  GET  /api/v1/tasks/{task_id}/status → Poll the task state from MongoDB
"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional
from datetime import datetime, timezone

from app.db.database import tasks_collection
from app.db.models import TaskDocument, TaskStatusResponse
from app.services.storage import upload_image_to_s3

# The Celery task is imported lazily (string-based) to avoid circular imports
# between the FastAPI app and the Celery worker process.
from worker.tasks import generate_vton_task

router = APIRouter(prefix="/api/v1/tasks", tags=["VTON Tasks"])


@router.post("/generate", response_model=TaskStatusResponse, status_code=202)
async def generate_vton(
    person_image: UploadFile = File(..., description="Photo of the user's full body."),
    face_image: UploadFile = File(None, description="Close-up photo of the user's face for accuracy."),
    garment_image: UploadFile = File(..., description="Flat-lay / product image of the target garment."),
    user_height_cm: Optional[float] = Form(None, description="User height in cm for size adjustment."),
    user_weight_kg: Optional[float] = Form(None, description="User weight in kg for size adjustment."),
):
    """
    ## Step A: Frontend & User Intake

    This endpoint is the entry point for the entire VTON pipeline.
    
    **Data Flow:**
    1. Receives two images via multipart form upload.
    2. Validates MIME types (only image/* accepted).
    3. Uploads both images to S3/R2 (decoupled blob storage).
    4. Creates a `TaskDocument` in MongoDB with status `"pending"`.
    5. Dispatches a Celery background job using the returned `task_id`.
    6. Immediately returns HTTP 202 (Accepted) + `task_id` to the frontend.

    The frontend then polls `GET /status` with the `task_id` to check progress.
    This non-blocking pattern is critical because GPU inference takes 10–90 seconds.
    """
    # ── 1. Validate file types ─────────────────────────────────────────────────
    images_to_check = [(person_image, "person_image"), (garment_image, "garment_image")]
    if face_image:
        images_to_check.append((face_image, "face_image"))

    for f, name in images_to_check:
        if not f.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail=f"'{name}' must be an image file. Got: {f.content_type}"
            )

    # ── 2. Upload to S3/R2 ─────────────────────────────────────────────────────
    person_url = await upload_image_to_s3(person_image, folder="inputs/person")
    garment_url = await upload_image_to_s3(garment_image, folder="inputs/garment")
    
    face_url = None
    if face_image:
        face_url = await upload_image_to_s3(face_image, folder="inputs/face")

    # ── 3. Create MongoDB task document ────────────────────────────────────────
    task = TaskDocument(
        person_image_url=person_url,
        face_image_url=face_url,
        garment_image_url=garment_url,
        user_height_cm=user_height_cm,
        user_weight_kg=user_weight_kg,
    )
    await tasks_collection.insert_one(task.dict())

    # ── 4. Dispatch async Celery job ───────────────────────────────────────────
    # .delay() sends the job to the Redis queue without blocking.
    # The Celery worker running on a GPU machine picks it up independently.
    generate_vton_task.delay(
        task_id=task.task_id,
        person_url=person_url,
        face_url=face_url,
        garment_url=garment_url,
        user_height_cm=user_height_cm,
        user_weight_kg=user_weight_kg,
    )

    return TaskStatusResponse(task_id=task.task_id, status="pending")


@router.get("/{task_id}/status", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """
    ## Step A: Status Polling Endpoint
    
    The frontend calls this every 3 seconds after submission.
    Returns the current status and result URLs once processing completes.
    """
    doc = await tasks_collection.find_one({"task_id": task_id})
    if not doc:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

    return TaskStatusResponse(
        task_id=doc["task_id"],
        status=doc["status"],
        result_image_url=doc.get("result_image_url"),
        result_video_url=doc.get("result_video_url"),
        error_message=doc.get("error_message"),
    )

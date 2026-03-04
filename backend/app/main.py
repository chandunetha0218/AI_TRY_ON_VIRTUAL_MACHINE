"""
FastAPI Application Entry Point

Assembles all routers, configures CORS for the Next.js frontend,
and manages the MongoDB connection lifecycle via lifespan events.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from app.core.config import get_settings
from app.db.database import ping_db
from app.api import tasks

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages startup and shutdown events for the FastAPI application.
    Ping the DB on startup to fail hard and early if misconfigured.
    """
    print("🚀 AI Virtual Try-On API starting up...")
    await ping_db()
    yield
    print("🛑 Shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
## AI Virtual Try-On API 

A state-of-the-art VTON backend implementing:
- **IDM-VTON** for high-fidelity garment warping and texture transfer
- **DensePose** for precise 3D body surface estimation
- **SCHP** for semantic human parsing and agnostic mask generation
- **Stable Video Diffusion (SVD-XT)** for temporally consistent 360° video

All heavy AI workloads are offloaded to GPU workers via **Celery + Redis**.
Images are stored in **S3/Cloudflare R2** for scalable blob storage.
""",
    lifespan=lifespan,
)

# ── CORS Configuration ─────────────────────────────────────────────────────────
# Allow the frontend (running on localhost:3000) to call the API.
# In production, replace "*" with your actual frontend domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5500", "http://127.0.0.1:5500", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Routers ───────────────────────────────────────────────────────────
app.include_router(tasks.router)

# ── Serve local storage as static files (only used in local dev mode) ─────────
LOCAL_STORAGE = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "local_storage")
)
os.makedirs(LOCAL_STORAGE, exist_ok=True)
app.mount("/static", StaticFiles(directory=LOCAL_STORAGE), name="static")


@app.get("/", tags=["Health"])
async def health_check():
    """Root health check endpoint for Docker & load balancer liveness probes."""
    return {
        "status": "online",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }

"""
Core Configuration Module
Loads all environment variables from .env file using Pydantic BaseSettings.
This is the single source of truth for all credentials.
"""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # ── Application ────────────────────────────────────────────────────────────
    APP_NAME: str = "AI Virtual Try-On API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # ── MongoDB ────────────────────────────────────────────────────────────────
    MONGODB_URL: str = "mongodb://mongo:27017"
    MONGODB_DB_NAME: str = "vton_db"

    # ── Redis / Celery ─────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://redis:6379/0"
    CELERY_BROKER_URL: str = "redis://redis:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://redis:6379/1"

    # ── Object Storage (AWS S3 / Cloudflare R2) ────────────────────────────────
    S3_BUCKET_NAME: str = "vton-assets"
    S3_REGION: str = "us-east-1"
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    # For Cloudflare R2, set this to the R2 endpoint URL
    S3_ENDPOINT_URL: str = ""

    # ── AI Model Paths ─────────────────────────────────────────────────────────
    # These are local paths inside the Docker container where model weights live
    DENSEPOSE_CONFIG: str = "/models/densepose/densepose_rcnn_R_50_FPN_s1x.yaml"
    DENSEPOSE_WEIGHTS: str = "/models/densepose/model_final_162be9.pkl"
    SCHP_MODEL_PATH: str = "/models/schp/exp-schp-201908301523-atr.pth"
    VTON_MODEL_PATH: str = "/models/idm_vton"
    HF_TOKEN: str = ""

    # ── Video Generation ────────────────────────────────────────────────────────
    SVD_MODEL_PATH: str = "/models/svd_xt"
    KLING_API_KEY: str = ""   # Optional: Kling AI cloud API key

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Returns a cached singleton of the settings object."""
    return Settings()

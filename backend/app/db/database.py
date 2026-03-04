"""
Async MongoDB Database Module
Uses the Motor driver for non-blocking database access in FastAPI's async context.
The `db` object is a globally accessible client instantiated on startup.
"""
import motor.motor_asyncio
from app.core.config import get_settings

settings = get_settings()

# Motor creates a new async event loop compatible client
client = motor.motor_asyncio.AsyncIOMotorClient(settings.MONGODB_URL)
db = client[settings.MONGODB_DB_NAME]

# ── Collections ───────────────────────────────────────────────────────────────
# tasks_collection: stores VTON generation jobs with their states and image URLs
tasks_collection = db["tasks"]
# users_collection: optional user auth layer for a future feature
users_collection = db["users"]


async def ping_db():
    """Health check: pings MongoDB to verify connectivity."""
    try:
        await client.admin.command("ping")
        print("✅ MongoDB connection established.")
        return True
    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}")
        return False

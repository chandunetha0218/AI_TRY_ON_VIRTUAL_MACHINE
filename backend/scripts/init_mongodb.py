"""
MongoDB Initialization Script
==============================
Run this ONCE after creating your MongoDB Atlas cluster.
It will:
  1. Connect to your MongoDB
  2. Create the `vton_db` database
  3. Create the `tasks` collection with schema validation
  4. Create all required indexes
  5. Insert a sample task document to verify everything works

HOW TO RUN:
-----------
1. Install pymongo:
      pip install pymongo python-dotenv

2. Make sure your .env file has MONGODB_URL set:
      MONGODB_URL=mongodb+srv://<user>:<pass>@cluster0.xxxxx.mongodb.net/

3. Run this script:
      python scripts/init_mongodb.py
"""

import sys
import os
from datetime import datetime, timezone
from dotenv import load_dotenv

# Load .env from the backend folder
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

try:
    import pymongo
    from pymongo import MongoClient, ASCENDING, DESCENDING
    from pymongo.errors import CollectionInvalid, ConnectionFailure
except ImportError:
    print("❌ pymongo not installed. Run:  pip install pymongo python-dotenv")
    sys.exit(1)

# ── Config ─────────────────────────────────────────────────────────────────────
MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
DB_NAME     = os.getenv("MONGODB_DB_NAME", "vton_db")


def connect():
    print(f"🔗 Connecting to MongoDB...")
    client = MongoClient(MONGODB_URL, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        print("✅ Connected successfully!\n")
        return client
    except ConnectionFailure as e:
        print(f"❌ Connection failed: {e}")
        print("   Check your MONGODB_URL in the .env file.")
        sys.exit(1)


def create_tasks_collection(db):
    """
    Creates the `tasks` collection with JSON Schema validation.
    If it already exists, skips creation gracefully.
    """
    print("📦 Setting up `tasks` collection...")

    # JSON Schema Validation
    validator = {
        "$jsonSchema": {
            "bsonType": "object",
            "required": [
                "task_id",
                "status",
                "person_image_url",
                "garment_image_url",
                "created_at"
            ],
            "properties": {
                "task_id": {
                    "bsonType": "string",
                    "description": "Unique UUID for this try-on job — required"
                },
                "status": {
                    "bsonType": "string",
                    "enum": ["pending", "processing", "done", "failed"],
                    "description": "Pipeline status — must be: pending | processing | done | failed"
                },
                "person_image_url": {
                    "bsonType": "string",
                    "description": "S3/R2 URL of the uploaded person photo — required"
                },
                "garment_image_url": {
                    "bsonType": "string",
                    "description": "S3/R2 URL of the uploaded garment image — required"
                },
                "result_image_url": {
                    "bsonType": ["string", "null"],
                    "description": "S3/R2 URL of the final try-on PNG — filled after Step C"
                },
                "result_video_url": {
                    "bsonType": ["string", "null"],
                    "description": "S3/R2 URL of the 360 degree MP4 video — filled after Step D"
                },
                "error_message": {
                    "bsonType": ["string", "null"],
                    "description": "Error detail if status is failed"
                },
                "user_height_cm": {
                    "bsonType": ["double", "int", "null"],
                    "description": "Optional user height in cm for Smart Fit"
                },
                "user_weight_kg": {
                    "bsonType": ["double", "int", "null"],
                    "description": "Optional user weight in kg for Smart Fit"
                },
                "created_at": {
                    "bsonType": "date",
                    "description": "UTC timestamp when task was created"
                },
                "updated_at": {
                    "bsonType": ["date", "null"],
                    "description": "UTC timestamp of last status update"
                }
            }
        }
    }

    try:
        db.create_collection(
            "tasks",
            validator=validator,
            validationLevel="warn",    # "warn" = log bad docs but don't reject (safer for dev)
            validationAction="warn"
        )
        print("   ✅ `tasks` collection created with schema validation.")
    except CollectionInvalid:
        print("   ℹ️  `tasks` collection already exists — skipping creation.")

        # Update validation on existing collection
        db.command({
            "collMod": "tasks",
            "validator": validator,
            "validationLevel": "warn",
            "validationAction": "warn"
        })
        print("   ✅ Schema validation updated on existing collection.")


def create_indexes(db):
    """
    Creates performance indexes on the `tasks` collection.
    """
    print("\n📑 Creating indexes...")

    tasks = db["tasks"]

    # Index 1: task_id — unique, used by every status poll (GET /tasks/{id}/status)
    tasks.create_index(
        [("task_id", ASCENDING)],
        unique=True,
        name="idx_task_id_unique"
    )
    print("   ✅ Index 1: task_id (unique) — fast single-task lookups")

    # Index 2: status + created_at — used by the Celery worker to find pending tasks
    tasks.create_index(
        [("status", ASCENDING), ("created_at", DESCENDING)],
        name="idx_status_created"
    )
    print("   ✅ Index 2: status + created_at — fast queue monitoring")

    # Index 3: created_at TTL — auto-delete tasks older than 30 days (optional cleanup)
    tasks.create_index(
        [("created_at", ASCENDING)],
        expireAfterSeconds=30 * 24 * 60 * 60,   # 30 days in seconds
        name="idx_ttl_30days"
    )
    print("   ✅ Index 3: TTL on created_at — auto-deletes tasks after 30 days")

    print("\n   All indexes created successfully.")


def insert_sample_document(db):
    """
    Inserts one sample/test document so you can verify the collection
    works correctly by viewing it in the Atlas UI.
    """
    print("\n🧪 Inserting sample test document...")

    sample = {
        "task_id":           "SAMPLE-TEST-DOCUMENT-001",
        "status":            "done",
        "person_image_url":  "https://example.com/sample/person.jpg",
        "garment_image_url": "https://example.com/sample/garment.jpg",
        "result_image_url":  "https://example.com/sample/result.png",
        "result_video_url":  "https://example.com/sample/result_360.mp4",
        "error_message":     None,
        "user_height_cm":    175.0,
        "user_weight_kg":    68.0,
        "created_at":        datetime.now(timezone.utc),
        "updated_at":        datetime.now(timezone.utc),
    }

    try:
        result = db["tasks"].insert_one(sample)
        print(f"   ✅ Sample document inserted. MongoDB _id: {result.inserted_id}")
        print("   👉 Go to Atlas UI → Browse Collections → vton_db → tasks to see it!")
    except Exception as e:
        print(f"   ⚠️  Could not insert sample (it may already exist): {e}")


def print_summary(db):
    """Prints a final summary of what was created."""
    print("\n" + "="*55)
    print("  ✅  MongoDB Setup Complete!")
    print("="*55)

    tasks_count = db["tasks"].count_documents({})
    print(f"  Database    :  {DB_NAME}")
    print(f"  Collection  :  tasks")
    print(f"  Documents   :  {tasks_count}")
    print(f"  Indexes     :  {len(list(db['tasks'].list_indexes()))}")
    print("="*55)
    print("\n  Next Step: Paste your MONGODB_URL into backend/.env")
    print(f"  Connection  :  {MONGODB_URL[:40]}...")
    print()


def main():
    print("\n" + "="*55)
    print("  AI Virtual Try-On — MongoDB Initializer")
    print("="*55 + "\n")

    client = connect()
    db = client[DB_NAME]

    create_tasks_collection(db)
    create_indexes(db)
    insert_sample_document(db)
    print_summary(db)

    client.close()


if __name__ == "__main__":
    main()

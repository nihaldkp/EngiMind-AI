import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

AI_PROVIDER = os.getenv("AI_PROVIDER", "gemini").strip().lower()
if AI_PROVIDER != "gemini":
    raise ValueError("This application uses Gemini as its only AI provider.")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
AI_TIMEOUT_SECONDS = int(os.getenv("AI_TIMEOUT_SECONDS", "30"))
DATABASE_PATH = ROOT_DIR / "data" / "engimind.db"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))

if AI_TIMEOUT_SECONDS <= 0:
    raise ValueError("AI_TIMEOUT_SECONDS must be a positive number.")
if MAX_UPLOAD_MB <= 0:
    raise ValueError("MAX_UPLOAD_MB must be a positive number.")
if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL must not be empty.")

"""Centralized project paths for data and generated artifacts."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DOCUMENTS_DIR = DATA_DIR / "processed"
SQLITE_DB_PATH = DATA_DIR / "india_tourism.db"
CHROMA_DB_PATH = DATA_DIR / "chroma_db"


def ensure_data_dir() -> Path:
    """Create the project data directory if needed and return it."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR

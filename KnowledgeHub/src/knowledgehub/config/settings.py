"""Day 32 project paths and Gemini configuration."""

from os import getenv
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
STORAGE_DIR = PROJECT_ROOT / "storage"


load_dotenv(PROJECT_ROOT / ".env")
CHAT_MODEL = getenv("GEMINI_CHAT_MODEL") or getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
CHUNK_SIZE = int(getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(getenv("TOP_K", "5"))
CANDIDATES = int(getenv("RETRIEVAL_CANDIDATES", "8"))
RRF_K = int(getenv("RRF_K", "60"))
SEARCH_MODE = getenv("SEARCH_MODE", "hybrid")
if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("Overlap must be smaller than chunk size.")
if not 1 <= TOP_K <= CANDIDATES <= 100 or RRF_K < 1:
    raise ValueError("Check Top-K, candidate count and RRF settings.")
if SEARCH_MODE not in {"dense", "bm25", "hybrid"}:
    raise ValueError("Unknown SEARCH_MODE.")


def get_gemini_api_key() -> str:
    key = getenv("GEMINI_API_KEY")
    if not key or not key.strip():
        raise ValueError("Set GEMINI_API_KEY in the environment or the project's .env file.")
    return key.strip()

"""Central configuration for FlashContext.

Every tunable lives here so the API, the Celery worker, the CLI scripts and the
eval harness all read the same values from the same place.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# ── Infrastructure ───────────────────────────────────────────────────

REDIS_BROKER_URL = os.getenv("REDIS_BROKER_URL", "redis://localhost:6379/0")
REDIS_BACKEND_URL = os.getenv("REDIS_BACKEND_URL", "redis://localhost:6379/1")

QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_PATH = ROOT_DIR / "qdrant_storage"
COLLECTION_PREFIX = os.getenv("COLLECTION_PREFIX", "papers")

PDF_DIR = ROOT_DIR / "downloaded_papers"

# ── LLM (Ollama) ─────────────────────────────────────────────────────

OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "glm-5.2:cloud")
KEYWORD_MODEL = os.getenv("KEYWORD_MODEL", LLM_MODEL)
LLM_TIMEOUT = _env_int("LLM_TIMEOUT", 300)

# ── Embeddings ───────────────────────────────────────────────────────

# "auto"   → Hugging Face Inference API when HF_TOKEN is set, else local
# "hf"     → always the Hugging Face Inference API (requires HF_TOKEN)
# "ollama" → Ollama's /api/embed endpoint (uses OLLAMA_BASE)
# "local"  → always a local sentence-transformers model (requires torch)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_MAX_CHARS = _env_int("EMBED_MAX_CHARS", 8000)
EMBED_RETRIES = _env_int("EMBED_RETRIES", 5)

# ── Retrieval + reranking ────────────────────────────────────────────

# Stage 1: how many candidates the vector search pulls back.
RETRIEVE_TOP_K = _env_int("RETRIEVE_TOP_K", 30)
# Stage 2: how many survive reranking and are shown to the LLM.
RERANK_TOP_N = _env_int("RERANK_TOP_N", 5)

RERANK_ENABLED = _env_bool("RERANK_ENABLED", True)
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# "auto" lets torch pick cuda → mps → cpu.
RERANK_DEVICE = os.getenv("RERANK_DEVICE", "auto").strip().lower()
RERANK_BATCH_SIZE = _env_int("RERANK_BATCH_SIZE", 32)
RERANK_MAX_CHARS = _env_int("RERANK_MAX_CHARS", 2000)

# Diversity: stop a single paper from monopolising the context window.
MAX_CHUNKS_PER_PAPER = _env_int("MAX_CHUNKS_PER_PAPER", 2)

# Topic-shift detection threshold, applied to the post-rerank relevance signal.
TOPIC_SHIFT_THRESHOLD = _env_float("TOPIC_SHIFT_THRESHOLD", 0.25)

# ── Indexing pipeline ────────────────────────────────────────────────

TOTAL_PAPERS = _env_int("TOTAL_PAPERS", 25)
TOP_RELEVANT_RATIO = _env_float("TOP_RELEVANT_RATIO", 0.8)
RECENT_RATIO = _env_float("RECENT_RATIO", 0.2)

# Chunk sizes are measured in CHARACTERS everywhere.
CHUNK_SIZE = _env_int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 200)
MIN_CHUNK_CHARS = _env_int("MIN_CHUNK_CHARS", 50)

HEADING_FONT_THRESHOLD = _env_float("HEADING_FONT_THRESHOLD", 1.15)
MIN_SECTIONS_FOR_LAYOUT = _env_int("MIN_SECTIONS_FOR_LAYOUT", 3)
MIN_CHARS_FOR_LAYOUT_CHECK = _env_int("MIN_CHARS_FOR_LAYOUT_CHECK", 5000)
ARXIV_RATE_LIMIT_INTERVAL = _env_float("ARXIV_RATE_LIMIT_INTERVAL", 3.0)


def collection_name(session_id: str) -> str:
    return f"{COLLECTION_PREFIX}_{session_id}"

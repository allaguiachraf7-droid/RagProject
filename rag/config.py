"""Central configuration (all pipeline parameters live here)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "corpus"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "rag_corpus"

# Chunking (unit: characters)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 30

# Embeddings (multilingual: French questions over English documents work)
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"  # 384-dim

# Retrieval
TOP_K = 4
# Optional similarity gate (cosine similarity). 0.0 = disabled, the LLM decides.
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.0"))

# Generation
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TEMPERATURE = 0.1
MAX_TOKENS = 700

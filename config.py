"""Central configuration. All paths and model names live here."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project root
ROOT = Path(__file__).parent.resolve()

# Paths
PDF_DIR = Path(os.getenv("PDF_DIR", ROOT / "data" / "pdfs"))
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", ROOT / "data" / "chroma"))
COLLECTION_NAME = "papers"

# Models
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Chunking
CHUNK_SIZE = 500       # tokens
CHUNK_OVERLAP = 75     # tokens
TOP_K = 5              # retrieved chunks per query

# Ensure paths exist
PDF_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PATH.mkdir(parents=True, exist_ok=True)

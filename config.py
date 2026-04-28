"""
config.py — Central configuration for RAG Profile Matching System
"""
import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
RESUMES_DIR     = BASE_DIR / "resumes"
JD_DIR          = BASE_DIR / "job_descriptions"
VECTOR_DB_DIR   = BASE_DIR / "vector_db"
OUTPUTS_DIR     = BASE_DIR / "outputs"

for d in [RESUMES_DIR, JD_DIR, VECTOR_DB_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Embedding Model ────────────────────────────────────────────────────────────
# Local TF-IDF + SVD (LSA) — zero internet, zero API key
EMBEDDING_MODEL = "local-tfidf-svd"
EMBEDDING_DIM   = 256   # SVD components

# ── ChromaDB ──────────────────────────────────────────────────────────────────
CHROMA_COLLECTION = "resumes"
CHROMA_PATH       = str(VECTOR_DB_DIR)

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 400   # characters per chunk
CHUNK_OVERLAP = 80    # overlap between chunks

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K          = 10   # candidates to retrieve
BM25_WEIGHT    = 0.3  # weight for keyword score in hybrid search
SEMANTIC_WEIGHT = 0.7  # weight for semantic score

# ── Scoring ───────────────────────────────────────────────────────────────────
SCORE_SCALE = 100     # output scores on 0-100

# ── Section headers to detect in resumes ──────────────────────────────────────
RESUME_SECTIONS = [
    "summary", "objective", "profile",
    "experience", "work experience", "employment",
    "education", "academic",
    "skills", "technical skills", "core competencies",
    "projects", "certifications", "awards",
    "languages", "publications", "interests",
]

# ── Metadata fields extracted per resume ──────────────────────────────────────
METADATA_FIELDS = ["name", "email", "phone", "skills", "experience_years",
                   "education", "resume_path", "file_type"]

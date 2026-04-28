"""
resume_rag.py — Part A: RAG Document Processing Pipeline
=========================================================
Handles:
  1. Loading resumes (PDF / DOCX / TXT)
  2. Intelligent section-aware chunking
  3. Metadata extraction (Name, Skills, Experience Years, Education)
  4. Embedding via local TF-IDF + SVD (no internet / API key needed)
  5. Vector storage in ChromaDB with metadata filtering support
"""

import re
import json
import time
from pathlib import Path
from typing import Any

import pdfplumber
import chromadb
from tqdm import tqdm
from rich.console import Console
from rich.table import Table

from config import (
    RESUMES_DIR, CHROMA_COLLECTION, CHUNK_SIZE, CHUNK_OVERLAP,
    RESUME_SECTIONS, CHROMA_PATH,
)
from local_embedder import LocalEmbedder

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# 1. DOCUMENT LOADERS
# ─────────────────────────────────────────────────────────────────────────────

def load_pdf(path: str) -> str:
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text.strip()


def load_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def load_txt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_resume(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":              return load_pdf(path)
    elif ext in (".docx", ".doc"): return load_docx(path)
    elif ext == ".txt":            return load_txt(path)
    raise ValueError(f"Unsupported file type: {ext}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. METADATA EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

KNOWN_SKILLS = [
    "python","java","javascript","typescript","c++","c#","go","rust","kotlin","swift",
    "react","angular","vue","node.js","django","flask","fastapi","spring","express",
    "sql","postgresql","mysql","mongodb","redis","elasticsearch","cassandra",
    "docker","kubernetes","terraform","ansible","jenkins","git","linux","bash",
    "aws","gcp","azure","machine learning","deep learning","nlp","tensorflow",
    "pytorch","scikit-learn","pandas","numpy","spark","kafka","airflow","dbt",
    "flutter","react native","android","ios","firebase","figma","jira","agile","scrum",
    "penetration testing","owasp","siem","cryptography","devops","mlops","ci/cd",
]


def extract_email(text: str) -> str:
    m = re.search(r"[\w.\-]+@[\w.\-]+\.\w{2,}", text)
    return m.group(0) if m else ""


def extract_name(text: str) -> str:
    for line in text.split("\n")[:8]:
        line = line.strip()
        words = line.split()
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w):
            if not any(c.isdigit() for c in line):
                return line
    return "Unknown"


def extract_experience_years(text: str) -> int:
    patterns = [
        r"(\d+)\+?\s*years?\s+of\s+experience",
        r"(\d+)\+?\s*years?\s+experience",
        r"experience\s+of\s+(\d+)\+?\s*years?",
        r"(\d+)\+?\s*yrs?\s+of\s+experience",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return int(m.group(1))
    years_found = re.findall(r"\b(20\d{2})\b", text)
    if len(years_found) >= 2:
        yr_ints = sorted(set(int(y) for y in years_found))
        return max(0, yr_ints[-1] - yr_ints[0] - 2)
    return 0


def extract_skills(text: str) -> list[str]:
    text_lower = text.lower()
    found = []
    for skill in KNOWN_SKILLS:
        if re.search(r"\b" + re.escape(skill) + r"\b", text_lower):
            found.append(skill.title() if " " not in skill else skill.title())
    return list(dict.fromkeys(found))


def extract_education(text: str) -> str:
    degrees = ["b.tech","b.e.","m.tech","m.s.","m.sc","b.sc","mba","phd","bachelor","master"]
    for line in text.split("\n"):
        if any(d in line.lower() for d in degrees):
            return line.strip()[:120]
    return ""


def extract_metadata(text: str, file_path: str) -> dict[str, Any]:
    skills = extract_skills(text)
    return {
        "name":             extract_name(text),
        "email":            extract_email(text),
        "skills":           json.dumps(skills),
        "skills_list":      ", ".join(skills),
        "experience_years": extract_experience_years(text),
        "education":        extract_education(text),
        "resume_path":      str(file_path),
        "file_type":        Path(file_path).suffix.lower(),
        "num_skills":       len(skills),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. SECTION-AWARE CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def detect_section(line: str) -> str | None:
    clean = line.strip().lower().rstrip(":")
    for s in RESUME_SECTIONS:
        if clean == s or clean.startswith(s):
            return s
    return None


def _split_chunk(text: str, metadata: dict, section: str,
                  chunk_size: int, overlap: int) -> list[dict]:
    result, start = [], 0
    while start < len(text):
        piece = text[start:start + chunk_size]
        result.append({"text": piece, "metadata": {**metadata, "section": section}})
        start += chunk_size - overlap
    return result


def chunk_document(text: str, metadata: dict,
                   chunk_size: int = CHUNK_SIZE,
                   overlap: int = CHUNK_OVERLAP) -> list[dict]:
    lines, chunks = text.split("\n"), []
    current_section, current_text = "general", ""

    for line in lines:
        sec = detect_section(line)
        if sec:
            if current_text.strip():
                chunks.extend(_split_chunk(current_text.strip(), metadata,
                                           current_section, chunk_size, overlap))
            current_section, current_text = sec, line + "\n"
        else:
            current_text += line + "\n"
            if len(current_text) > chunk_size * 2:
                chunks.extend(_split_chunk(current_text.strip(), metadata,
                                           current_section, chunk_size, overlap))
                current_text = ""

    if current_text.strip():
        chunks.extend(_split_chunk(current_text.strip(), metadata,
                                   current_section, chunk_size, overlap))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 4. RESUME RAG — MAIN CLASS
# ─────────────────────────────────────────────────────────────────────────────

class ResumeRAG:
    """
    Two-phase pipeline:
      Phase 1 — Load all resumes → extract text + chunks
      Phase 2 — Fit TF-IDF+SVD on full corpus → embed all → upsert into ChromaDB
    """

    def __init__(self, reset: bool = False):
        console.rule("[bold blue]Initializing Resume RAG System")

        self.embedder = LocalEmbedder()
        console.print("[cyan]Embedder:[/] Local TF-IDF + SVD (fully offline, zero API keys)")

        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        if reset:
            try:
                self.client.delete_collection(CHROMA_COLLECTION)
                console.print("[yellow]⚠ Existing collection deleted (reset=True)[/]")
            except Exception:
                pass

        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        console.print(f"[green]✓ ChromaDB ready.[/] Collection: [bold]{CHROMA_COLLECTION}[/] "
                      f"| Chunks: {self.collection.count()}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.encode(texts).tolist()

    # ── Directory Indexing ────────────────────────────────────────────────────

    def index_directory(self, directory: str | None = None) -> dict:
        directory = Path(directory or RESUMES_DIR)
        files = [f for f in directory.iterdir()
                 if f.suffix.lower() in (".pdf", ".docx", ".txt")]

        console.print(f"\n[bold]Phase 1/2 — Loading & chunking {len(files)} resumes[/]")
        all_chunks: list[dict] = []
        stats = {"total": len(files), "indexed": 0, "failed": 0, "chunks": 0}

        for f in tqdm(files, desc="Loading", unit="file"):
            try:
                text   = load_resume(str(f))
                meta   = extract_metadata(text, str(f))
                chunks = chunk_document(text, meta)
                all_chunks.extend(chunks)
                stats["indexed"] += 1
            except Exception as e:
                console.print(f"[red]✗ {f.name}:[/] {e}")
                stats["failed"] += 1

        if not all_chunks:
            console.print("[red]No chunks to index![/]")
            return stats

        # Phase 2: Fit embedder on all text, then embed + upsert
        console.print(f"\n[bold]Phase 2/2 — Fitting embedder & upserting {len(all_chunks)} chunks[/]")
        texts = [c["text"] for c in all_chunks]

        if not self.embedder._fitted:
            console.print("[cyan]Fitting TF-IDF + SVD on full corpus...[/]")
            self.embedder.fit(texts)

        batch_size = 500
        for i in tqdm(range(0, len(all_chunks), batch_size),
                      desc="Embedding & upserting", unit="batch"):
            batch   = all_chunks[i:i + batch_size]
            b_texts = [c["text"] for c in batch]
            b_embs  = self.embed(b_texts)
            b_ids   = [f"chunk_{i + j:06d}" for j in range(len(batch))]
            b_metas = []
            for c in batch:
                m = {}
                for k, v in c["metadata"].items():
                    m[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
                b_metas.append(m)

            self.collection.upsert(
                ids=b_ids,
                embeddings=b_embs,
                documents=b_texts,
                metadatas=b_metas,
            )

        stats["chunks"] = len(all_chunks)
        self._print_stats(stats)
        return stats

    def _print_stats(self, stats: dict):
        table = Table(title="Indexing Summary", show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value",  style="bold green")
        table.add_row("Total Resumes",        str(stats["total"]))
        table.add_row("Successfully Indexed", str(stats["indexed"]))
        table.add_row("Failed",               str(stats["failed"]))
        table.add_row("Total Chunks",         str(stats["chunks"]))
        table.add_row("Docs in ChromaDB",     str(self.collection.count()))
        console.print(table)

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(self, query_text: str, top_k: int = 10,
              min_experience: int | None = None) -> dict:
        if not self.embedder._fitted:
            raise RuntimeError("Embedder not fitted. Run index_directory() first.")

        embedding = self.embed([query_text])[0]
        where = None
        if min_experience and min_experience > 0:
            where = {"experience_years": {"$gte": min_experience}}

        n = min(top_k, self.collection.count())
        return self.collection.query(
            query_embeddings=[embedding],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    def get_collection_stats(self) -> dict:
        count  = self.collection.count()
        sample = self.collection.get(limit=min(5, count), include=["metadatas"])
        return {"total_chunks": count, "sample_metadata": sample.get("metadatas", [])}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Resume RAG Indexer")
    parser.add_argument("--dir",   default=str(RESUMES_DIR))
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args()

    rag = ResumeRAG(reset=args.reset)

    if args.stats:
        s = rag.get_collection_stats()
        console.print(f"\n[bold]Total chunks:[/] {s['total_chunks']}")
        for m in s["sample_metadata"]:
            console.print(f"  • {m.get('name','?')} | {m.get('experience_years','?')} yrs "
                          f"| {m.get('section','?')}")
    else:
        t0 = time.time()
        rag.index_directory(args.dir)
        console.print(f"\n⏱  Indexing time: [bold]{time.time()-t0:.1f}s[/]")

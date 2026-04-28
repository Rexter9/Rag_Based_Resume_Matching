# RAG Profile Matching System

A production-grade **Retrieval-Augmented Generation (RAG)** system for matching
job descriptions to resumes using semantic + keyword hybrid search.

---

## Architecture

```
Resumes (PDF/DOCX/TXT)
        │
        ▼
┌─────────────────────────────────────┐
│         resume_rag.py               │
│  ┌──────────┐  ┌────────────────┐   │
│  │  Loader  │→ │ Section Chunker│   │
│  └──────────┘  └───────┬────────┘   │
│                        │            │
│  ┌─────────────────────▼──────────┐ │
│  │  Metadata Extractor            │ │
│  │  (Name, Skills, Exp, Edu)      │ │
│  └─────────────────────┬──────────┘ │
│                        │            │
│  ┌─────────────────────▼──────────┐ │
│  │  SentenceTransformer Embedder  │ │
│  │  (all-MiniLM-L6-v2, local)     │ │
│  └─────────────────────┬──────────┘ │
│                        │            │
│  ┌─────────────────────▼──────────┐ │
│  │  ChromaDB Vector Store         │ │
│  │  (cosine similarity, HNSW)     │ │
│  └────────────────────────────────┘ │
└─────────────────────────────────────┘
        │
        ▼
Job Description Input
        │
        ▼
┌─────────────────────────────────────┐
│         job_matcher.py              │
│                                     │
│  ┌──────────────────────────────┐   │
│  │  Requirement Parser          │   │
│  │  (min_exp, required_skills)  │   │
│  └──────────────┬───────────────┘   │
│                 │                   │
│  ┌──────────────▼───────────────┐   │
│  │  Hybrid Retrieval            │   │
│  │  ┌─────────┐  ┌───────────┐  │   │
│  │  │Semantic │  │ BM25 KW   │  │   │
│  │  │(0.70)   │  │ (0.30)    │  │   │
│  │  └─────────┘  └───────────┘  │   │
│  └──────────────┬───────────────┘   │
│                 │                   │
│  ┌──────────────▼───────────────┐   │
│  │  Scoring & Ranking (0-100)   │   │
│  │  + Match Reasoning           │   │
│  └──────────────┬───────────────┘   │
│                 │                   │
│         JSON Output                 │
└─────────────────────────────────────┘
```

---

## Quick Start

```bash
# 1. Setup everything (install deps + generate data)
bash setup.sh

# 2. Index all 35 resumes into ChromaDB
python3 resume_rag.py

# 3. Run matching demo on all 7 job descriptions
python3 job_matcher.py --demo --save

# 4. Match a specific job description
python3 job_matcher.py --jd job_descriptions/jd_senior_data_scientist.txt

# 5. Custom inline query
python3 job_matcher.py --query "We need a Python ML engineer with 5+ years exp, PyTorch, NLP"

# 6. Interactive mode
python3 job_matcher.py
```

---

## File Structure

```
rag_profile_matching/
├── config.py                  # Central configuration
├── resume_rag.py              # Part A: RAG indexing pipeline
├── job_matcher.py             # Part B: Matching engine
├── generate_sample_data.py    # Generates 35 resumes + 7 JDs
├── setup.sh                   # One-command setup
├── requirements.txt
├── resumes/                   # PDF resumes (auto-generated or your own)
├── job_descriptions/          # .txt job descriptions
├── vector_db/                 # ChromaDB persistent storage
├── outputs/                   # JSON match results + charts
└── notebooks/
    └── analysis.ipynb         # Experimentation & metrics
```

---

## Output Format

```json
{
  "job_description": "...",
  "requirements": {
    "min_experience": 5,
    "required_skills": ["Python", "Machine Learning", "TensorFlow"]
  },
  "top_matches": [
    {
      "candidate_name": "Aarav Sharma",
      "resume_path": "resumes/aarav_sharma_001.pdf",
      "match_score": 87.4,
      "matched_skills": ["Python", "Machine Learning", "TensorFlow"],
      "all_candidate_skills": ["Python", "Machine Learning", "TensorFlow", "NLP", "SQL"],
      "relevant_excerpts": ["Led ML pipeline development..."],
      "sections_matched": ["experience", "skills", "education"],
      "experience_years": 6,
      "education": "M.Tech in Computer Science from IIT Delhi",
      "reasoning": "Strong semantic relevance | Covers 3/3 required skills | Meets exp. requirement"
    }
  ],
  "retrieval_latency_s": 0.412,
  "total_candidates_in_db": 35
}
```

---

## Tech Stack

| Component        | Technology                              |
|------------------|-----------------------------------------|
| Embeddings       | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB        | ChromaDB (HNSW cosine similarity)       |
| Keyword Search   | BM25Okapi (rank-bm25)                   |
| PDF Parsing      | pdfplumber                              |
| Sample PDF Gen   | reportlab                               |
| DOCX Support     | python-docx                             |
| CLI / Output     | rich, tabulate                          |

---

## Key Design Decisions

- **No API keys required** — Uses free local HuggingFace models
- **Hybrid retrieval** — Combines dense semantic search (0.7) with BM25 keyword (0.3)
- **Section-aware chunking** — Preserves Education/Experience/Skills sections
- **Metadata filtering** — Filter by minimum experience before vector search
- **Scoring formula** — `0.65×hybrid + 0.25×skill_coverage + 0.10×exp_bonus`

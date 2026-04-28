"""
job_matcher.py — Part B: Job Matching Engine
=============================================
Features:
  - Semantic search via ChromaDB + SentenceTransformers
  - BM25 keyword search for must-have skill matching
  - Hybrid scoring (semantic × 0.7 + keyword × 0.3)
  - Ranking on 0-100 scale with match reasoning
  - Must-have requirement filtering ("5+ years Python")
  - JSON output format
"""

import re
import json
import time
from pathlib import Path
from typing import Any
from collections import defaultdict

import numpy as np
from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from resume_rag import ResumeRAG, extract_skills, KNOWN_SKILLS
from config import (
    TOP_K, BM25_WEIGHT, SEMANTIC_WEIGHT, SCORE_SCALE,
    JD_DIR, OUTPUTS_DIR
)

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# 1. REQUIREMENT PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_must_haves(jd_text: str) -> dict[str, Any]:
    """
    Extract structured must-have requirements from a job description.
    Returns:
      - min_experience:  int (minimum years required)
      - required_skills: list[str]
    """
    # Min experience: "5+ years", "at least 3 years", "minimum 4 years"
    min_exp = 0
    patterns = [
        r"(\d+)\+?\s*years?\s+of\s+(?:experience|exp)",
        r"(\d+)\+?\s*years?\s+(?:experience|exp)",
        r"minimum\s+(\d+)\s+years?",
        r"at\s+least\s+(\d+)\s+years?",
    ]
    for pat in patterns:
        m = re.search(pat, jd_text, re.IGNORECASE)
        if m:
            min_exp = int(m.group(1))
            break

    required_skills = extract_skills(jd_text)
    return {"min_experience": min_exp, "required_skills": required_skills}


# ─────────────────────────────────────────────────────────────────────────────
# 2. BM25 KEYWORD SCORER
# ─────────────────────────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer."""
    return re.findall(r"[a-zA-Z0-9#+._-]+", text.lower())


class BM25Scorer:
    """Wraps BM25Okapi for scoring a fixed corpus of resume chunks."""

    def __init__(self, documents: list[str]):
        tokenized = [tokenize(d) for d in documents]
        self.bm25 = BM25Okapi(tokenized)
        self.docs  = documents

    def score(self, query: str) -> np.ndarray:
        """Return raw BM25 scores for query against all documents."""
        return np.array(self.bm25.get_scores(tokenize(query)))

    def normalized_score(self, query: str) -> np.ndarray:
        """Normalize BM25 scores to [0, 1]."""
        scores = self.score(query)
        max_s  = scores.max()
        if max_s == 0:
            return scores
        return scores / max_s


# ─────────────────────────────────────────────────────────────────────────────
# 3. HYBRID RETRIEVAL + SCORING
# ─────────────────────────────────────────────────────────────────────────────

def cosine_distance_to_score(distance: float) -> float:
    """ChromaDB cosine distance [0,2] → similarity [0,1]."""
    return max(0.0, 1.0 - distance / 2.0)


def aggregate_chunks_to_candidates(
    results: dict,
    bm25_scores: np.ndarray | None,
    chunk_idx_map: dict[str, int],
) -> dict[str, dict]:
    """
    Group retrieved chunks by candidate (resume_path).
    For each candidate keep: best semantic score, avg BM25, sections matched,
    relevant excerpts, and metadata.
    """
    candidates: dict[str, dict] = {}

    ids        = results["ids"][0]
    documents  = results["documents"][0]
    metadatas  = results["metadatas"][0]
    distances  = results["distances"][0]

    for i, (chunk_id, doc, meta, dist) in enumerate(
            zip(ids, documents, metadatas, distances)):

        path = meta.get("resume_path", chunk_id)
        sem_score = cosine_distance_to_score(dist)

        # BM25 score for this chunk (if available)
        bm25_s = 0.0
        if bm25_scores is not None and chunk_id in chunk_idx_map:
            bm25_s = float(bm25_scores[chunk_idx_map[chunk_id]])

        hybrid_s = SEMANTIC_WEIGHT * sem_score + BM25_WEIGHT * bm25_s

        if path not in candidates:
            candidates[path] = {
                "resume_path":      path,
                "candidate_name":   meta.get("name", "Unknown"),
                "email":            meta.get("email", ""),
                "experience_years": meta.get("experience_years", 0),
                "education":        meta.get("education", ""),
                "skills_raw":       meta.get("skills", "[]"),
                "best_hybrid":      hybrid_s,
                "best_semantic":    sem_score,
                "best_bm25":        bm25_s,
                "sections_matched": set(),
                "excerpts":         [],
                "chunk_count":      0,
            }
        c = candidates[path]
        c["chunk_count"] += 1
        c["best_hybrid"]   = max(c["best_hybrid"],   hybrid_s)
        c["best_semantic"] = max(c["best_semantic"],  sem_score)
        c["best_bm25"]     = max(c["best_bm25"],      bm25_s)

        section = meta.get("section", "general")
        c["sections_matched"].add(section)

        # Keep top-3 excerpts per candidate
        if len(c["excerpts"]) < 3:
            c["excerpts"].append(doc.strip()[:200])

    return candidates


def score_candidate(cand: dict, required_skills: list[str],
                    min_experience: int) -> dict:
    """
    Final scoring: hybrid_score × 0.7 + skill_coverage × 0.2 + exp_bonus × 0.1
    """
    # Skill coverage
    try:
        cand_skills = json.loads(cand["skills_raw"]) if cand["skills_raw"] else []
    except json.JSONDecodeError:
        cand_skills = []

    cand_skill_lower = {s.lower() for s in cand_skills}
    req_lower        = {s.lower() for s in required_skills}
    matched_skills   = [s for s in required_skills
                        if s.lower() in cand_skill_lower]
    skill_coverage   = len(matched_skills) / max(len(required_skills), 1)

    # Experience bonus (1.0 if meets minimum, partial otherwise)
    exp_years = cand.get("experience_years", 0)
    if min_experience == 0:
        exp_bonus = 1.0
    elif exp_years >= min_experience:
        exp_bonus = 1.0
    else:
        exp_bonus = exp_years / max(min_experience, 1)

    final_score = (
        0.65 * cand["best_hybrid"] +
        0.25 * skill_coverage      +
        0.10 * exp_bonus
    ) * SCORE_SCALE

    # Build reasoning string
    reasons = []
    if cand["best_semantic"] > 0.7:
        reasons.append("Strong semantic relevance to job description")
    elif cand["best_semantic"] > 0.4:
        reasons.append("Moderate semantic match to job description")
    if skill_coverage > 0.6:
        reasons.append(f"Covers {len(matched_skills)}/{len(required_skills)} required skills")
    elif matched_skills:
        reasons.append(f"Partial skill match: {', '.join(matched_skills[:3])}")
    if exp_years >= min_experience and min_experience > 0:
        reasons.append(f"Meets experience requirement ({exp_years} yrs ≥ {min_experience} yrs)")
    if "experience" in cand["sections_matched"] or "work experience" in cand["sections_matched"]:
        reasons.append("Relevant work experience section found")

    return {
        "candidate_name":     cand["candidate_name"],
        "resume_path":        cand["resume_path"],
        "match_score":        round(min(final_score, 100), 1),
        "matched_skills":     matched_skills,
        "all_candidate_skills": cand_skills,
        "relevant_excerpts":  cand["excerpts"],
        "sections_matched":   sorted(cand["sections_matched"]),
        "experience_years":   exp_years,
        "education":          cand["education"],
        "reasoning":          " | ".join(reasons) if reasons else "General profile match",
        "_debug": {
            "semantic_score": round(cand["best_semantic"], 4),
            "bm25_score":     round(cand["best_bm25"], 4),
            "hybrid_score":   round(cand["best_hybrid"], 4),
            "skill_coverage": round(skill_coverage, 4),
            "exp_bonus":      round(exp_bonus, 4),
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. JOB MATCHER CLASS
# ─────────────────────────────────────────────────────────────────────────────

class JobMatcher:
    """
    Full matching engine:
      1. Accept a job description (text or file path)
      2. Parse must-haves
      3. Retrieve candidates via hybrid search (semantic + BM25)
      4. Score and rank results
      5. Return structured JSON output
    """

    def __init__(self):
        console.rule("[bold blue]Initializing Job Matcher")
        self.rag = ResumeRAG(reset=False)

        # Pre-load all chunks for BM25 (needed for keyword scoring)
        console.print("[cyan]Loading all resume chunks for BM25 index...[/]")
        all_data = self.rag.collection.get(include=["documents", "metadatas"])
        self._all_ids   = all_data["ids"]
        self._all_docs  = all_data["documents"]
        self._all_metas = all_data["metadatas"]
        self._chunk_idx = {cid: i for i, cid in enumerate(self._all_ids)}

        if self._all_docs:
            self._bm25 = BM25Scorer(self._all_docs)
            console.print(f"[green]✓ BM25 index ready[/] ({len(self._all_docs)} chunks)")
        else:
            self._bm25 = None
            console.print("[yellow]⚠ No documents in DB — run resume_rag.py first[/]")

    def match(self, jd_text: str, top_k: int = TOP_K,
              verbose: bool = True) -> dict:
        """Main matching method."""
        t0 = time.time()
        requirements = parse_must_haves(jd_text)
        min_exp      = requirements["min_experience"]
        req_skills   = requirements["required_skills"]

        if verbose:
            console.print(Panel(
                f"[bold]Parsed Requirements[/]\n"
                f"Min Experience : {min_exp} years\n"
                f"Required Skills: {', '.join(req_skills[:8]) or 'None detected'}",
                title="Job Description Analysis", border_style="cyan"
            ))

        # ── Semantic retrieval ─────────────────────────────────────────────
        retrieve_n = min(top_k * 4, self.rag.collection.count())
        results = self.rag.query(jd_text, top_k=retrieve_n,
                                  min_experience=min_exp if min_exp > 0 else None)

        if not results["ids"][0]:
            return {"job_description": jd_text[:200], "top_matches": [],
                    "error": "No candidates found in database. Index resumes first."}

        # ── BM25 keyword scores for retrieved chunks ───────────────────────
        bm25_scores = None
        if self._bm25 is not None:
            bm25_scores = self._bm25.normalized_score(jd_text)

        # ── Aggregate chunks → candidates ──────────────────────────────────
        candidates = aggregate_chunks_to_candidates(results, bm25_scores,
                                                    self._chunk_idx)

        # ── Score each candidate ───────────────────────────────────────────
        scored = [score_candidate(c, req_skills, min_exp)
                  for c in candidates.values()]
        scored.sort(key=lambda x: x["match_score"], reverse=True)
        top_matches = scored[:top_k]

        output = {
            "job_description":     jd_text[:500] + "..." if len(jd_text) > 500 else jd_text,
            "requirements":        requirements,
            "top_matches":         top_matches,
            "retrieval_latency_s": round(time.time() - t0, 3),
            "total_candidates_in_db": self.rag.collection.count(),
        }

        if verbose:
            self._print_results(output)

        return output

    def match_from_file(self, jd_path: str, **kwargs) -> dict:
        """Load a job description from a .txt file and match."""
        jd_text = Path(jd_path).read_text(encoding="utf-8", errors="ignore")
        return self.match(jd_text, **kwargs)

    def _print_results(self, output: dict):
        console.print()
        table = Table(title=f"Top {len(output['top_matches'])} Candidates",
                      show_header=True, header_style="bold magenta")
        table.add_column("#",              width=3,  justify="right")
        table.add_column("Name",           width=22)
        table.add_column("Score",          width=8,  justify="center")
        table.add_column("Experience",     width=12, justify="center")
        table.add_column("Matched Skills", width=30)
        table.add_column("Reasoning",      width=40)

        for i, m in enumerate(output["top_matches"], 1):
            score = m["match_score"]
            score_str = (
                f"[bold green]{score}[/]" if score >= 75 else
                f"[yellow]{score}[/]"     if score >= 50 else
                f"[red]{score}[/]"
            )
            skills_str = ", ".join(m["matched_skills"][:4])
            table.add_row(
                str(i),
                m["candidate_name"],
                score_str,
                f"{m['experience_years']} yrs",
                skills_str or "—",
                m["reasoning"][:60] + "..." if len(m["reasoning"]) > 60 else m["reasoning"],
            )
        console.print(table)
        console.print(f"\n⏱  Latency: [bold]{output['retrieval_latency_s']}s[/]")


# ─────────────────────────────────────────────────────────────────────────────
# 5. CLI + DEMO
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Job ↔ Resume Matcher")
    parser.add_argument("--jd",     help="Path to job description .txt file")
    parser.add_argument("--query",  help="Job description text (inline)")
    parser.add_argument("--top-k",  type=int, default=TOP_K, help="Number of matches")
    parser.add_argument("--save",   action="store_true", help="Save output JSON")
    parser.add_argument("--demo",   action="store_true", help="Run all JDs as demo")
    args = parser.parse_args()

    matcher = JobMatcher()

    if args.demo:
        # Run all job descriptions
        jd_files = list(JD_DIR.glob("*.txt"))
        console.print(f"\n[bold]Running demo on {len(jd_files)} job descriptions...[/]\n")
        all_outputs = []
        for jdf in jd_files:
            console.rule(f"[bold cyan]{jdf.stem}")
            out = matcher.match_from_file(str(jdf), top_k=5)
            all_outputs.append(out)
            if args.save:
                save_path = OUTPUTS_DIR / f"match_{jdf.stem}.json"
                save_path.write_text(json.dumps(out, indent=2))
                console.print(f"[green]Saved → {save_path}[/]")
        console.print("\n[bold green]✅ Demo complete![/]")

    elif args.jd:
        out = matcher.match_from_file(args.jd, top_k=args.top_k)
        if args.save:
            save_path = OUTPUTS_DIR / f"match_{Path(args.jd).stem}.json"
            save_path.write_text(json.dumps(out, indent=2))
            console.print(f"[green]Saved → {save_path}[/]")

    elif args.query:
        out = matcher.match(args.query, top_k=args.top_k)
        if args.save:
            save_path = OUTPUTS_DIR / "match_custom_query.json"
            save_path.write_text(json.dumps(out, indent=2))
            console.print(f"[green]Saved → {save_path}[/]")

    else:
        # Interactive mode
        console.print("\n[bold cyan]Interactive Job Matcher[/] (type 'quit' to exit)\n")
        while True:
            console.print("[bold]Paste your job description (end with '---' on a new line):[/]")
            lines = []
            while True:
                line = input()
                if line.strip() == "---" or line.strip().lower() == "quit":
                    break
                lines.append(line)
            if not lines:
                break
            jd_text = "\n".join(lines)
            k = int(input(f"How many top matches? [{TOP_K}]: ") or TOP_K)
            out = matcher.match(jd_text, top_k=k)
            save = input("Save output JSON? [y/N]: ").strip().lower()
            if save == "y":
                save_path = OUTPUTS_DIR / f"match_{int(time.time())}.json"
                save_path.write_text(json.dumps(out, indent=2))
                console.print(f"[green]Saved → {save_path}[/]")

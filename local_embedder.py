"""
local_embedder.py
-----------------
Drop-in SentenceTransformer replacement using TF-IDF + Truncated SVD (LSA).
Works 100% offline — no HuggingFace / OpenAI keys needed.

API mirrors SentenceTransformer:
    embedder = LocalEmbedder()
    embedder.fit(corpus_texts)      # train on all resume chunks
    vecs = embedder.encode(texts)   # → np.ndarray (n, dim)
"""

import pickle
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


MODEL_CACHE = Path(__file__).parent / "vector_db" / "tfidf_svd_model.pkl"
SVD_COMPONENTS = 256


class LocalEmbedder:
    """
    TF-IDF vectoriser → Truncated SVD (Latent Semantic Analysis) pipeline.
    Produces L2-normalised dense vectors ideal for cosine similarity.
    """

    def __init__(self, n_components: int = SVD_COMPONENTS):
        self.n_components = n_components
        self.tfidf: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self._fitted = False

        # Try loading a pre-trained model from disk
        if MODEL_CACHE.exists():
            self._load()

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, texts: list[str]) -> "LocalEmbedder":
        """Fit TF-IDF + SVD on a corpus of texts."""
        self.tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w[\w.#+\-]*\b",
        )
        tfidf_matrix = self.tfidf.fit_transform(texts)

        n_comp = min(self.n_components, tfidf_matrix.shape[1] - 1,
                     tfidf_matrix.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd.fit(tfidf_matrix)

        self._fitted = True
        self._save()
        return self

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        self.fit(texts)
        return self.encode(texts)

    # ── Inference ─────────────────────────────────────────────────────────────

    def encode(self, texts: list[str],
               show_progress_bar: bool = False) -> np.ndarray:
        """Return L2-normalised SVD embeddings, shape (N, n_components)."""
        if not self._fitted:
            raise RuntimeError("Call .fit(corpus) before .encode()")
        tfidf_vecs = self.tfidf.transform(texts)
        svd_vecs   = self.svd.transform(tfidf_vecs)
        return normalize(svd_vecs, norm="l2")

    def encode_single(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self):
        MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_CACHE, "wb") as f:
            pickle.dump({"tfidf": self.tfidf, "svd": self.svd,
                         "n_components": self.n_components}, f)

    def _load(self):
        with open(MODEL_CACHE, "rb") as f:
            data = pickle.load(f)
        self.tfidf      = data["tfidf"]
        self.svd        = data["svd"]
        self.n_components = data.get("n_components", SVD_COMPONENTS)
        self._fitted    = True

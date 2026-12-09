"""Sentence embeddings.

Primary: sentence-transformers all-MiniLM-L6-v2 (384-d).
Fallback (no network / no torch): TF-IDF (1-2 grams) -> TruncatedSVD (LSA), L2-normalised.
The backend used is recorded in models/embedder_meta.json so train and inference always match.
"""
import json
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from .preprocessing import remove_stopwords
from .config import EMBED_BACKEND, MINILM_NAME, MODELS, SEED

META = MODELS / "embedder_meta.json"
TFIDF_PKL = MODELS / "tfidf_svd.joblib"


class Embedder:
    def __init__(self, backend: str = EMBED_BACKEND):
        self.backend = backend
        self._st = None
        self._lsa = None

    # ---- MiniLM -------------------------------------------------------
    def _load_minilm(self):
        from sentence_transformers import SentenceTransformer
        self._st = SentenceTransformer(MINILM_NAME)
        self.backend = "minilm"

    # ---- TF-IDF + SVD -------------------------------------------------
    def _fit_lsa(self, texts, dim=128):
        n_comp = max(8, min(dim, len(texts) - 1))
        self._lsa = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
            TruncatedSVD(n_components=n_comp, random_state=SEED),
            Normalizer(copy=False),
        )
        self._lsa.fit([remove_stopwords(t) for t in texts])
        self.backend = "tfidf"

    def fit(self, texts):
        """Prepare the embedder. MiniLM needs no fitting; the fallback is fitted on `texts`."""
        if self.backend in ("auto", "minilm"):
            try:
                self._load_minilm()
                return self
            except Exception as e:  # offline, torch missing, ...
                if self.backend == "minilm":
                    raise
                print(f"[embeddings] MiniLM unavailable ({type(e).__name__}); using TF-IDF+SVD fallback")
        self._fit_lsa(list(texts))
        return self

    def encode(self, texts) -> np.ndarray:
        texts = list(texts)
        if self.backend == "minilm":
            v = self._st.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            v = self._lsa.transform([remove_stopwords(t) for t in texts])  # bag-of-words model: stopwords are noise
        return np.asarray(v, dtype="float32")

    # ---- persistence --------------------------------------------------
    def save(self):
        META.write_text(json.dumps({"backend": self.backend, "minilm": MINILM_NAME}))
        if self.backend == "tfidf":
            joblib.dump(self._lsa, TFIDF_PKL)

    @classmethod
    def load(cls):
        meta = json.loads(META.read_text())
        e = cls(meta["backend"])
        if meta["backend"] == "minilm":
            e._load_minilm()
        else:
            e._lsa = joblib.load(TFIDF_PKL)
            e.backend = "tfidf"
        return e

    @property
    def description(self):
        return "all-MiniLM-L6-v2 (384-d)" if self.backend == "minilm" else "TF-IDF + SVD/LSA (fallback)"

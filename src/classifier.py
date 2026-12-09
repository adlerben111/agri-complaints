"""ANN complaint classifier (multi-layer perceptron on sentence embeddings)."""
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from .config import MODELS, SEED
from .embeddings import Embedder
from .preprocessing import normalize, make_label_encoder

ANN_PKL = MODELS / "ann_classifier.joblib"


def build_ann(hidden=(256, 128), alpha=1e-3, lr=1e-3):
    return MLPClassifier(
        hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=alpha,
        learning_rate_init=lr, batch_size=32, max_iter=400, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=20, random_state=SEED,
    )


class ComplaintClassifier:
    """Inference wrapper: raw text -> (category, confidence, per-class probabilities)."""

    def __init__(self, embedder=None, model=None, label_encoder=None):
        self.embedder = embedder or Embedder.load()
        bundle = joblib.load(ANN_PKL) if model is None else {"model": model, "temperature": 1.0}
        self.model, self.T = bundle["model"], bundle["temperature"]
        self.ref, self.sim_thr = bundle.get("ref"), bundle.get("sim_threshold", 0.0)
        self.le = label_encoder or make_label_encoder()

    def _embed(self, texts):
        return self.embedder.encode([normalize(t) for t in texts])

    def _proba(self, X):
        P = np.clip(self.model.predict_proba(X), 1e-9, 1) ** (1 / self.T)
        return P / P.sum(axis=1, keepdims=True)

    def predict_proba(self, texts):
        return self._proba(self._embed(texts))

    def predict(self, texts):
        """Returns category, confidence, probabilities and a novelty check.

        `similarity` is the cosine similarity to the closest training complaint; below the threshold learnt in
        training the text looks unlike anything seen, so confidence is capped (0.35) and `out_of_domain` is True.
        """
        X = self._embed(texts); P = self._proba(X)
        sims = (X @ self.ref.T).max(axis=1) if self.ref is not None else np.ones(len(X))
        out = []
        for p, sim in zip(P, sims):
            order = np.argsort(p)[::-1]; ood = bool(sim < self.sim_thr)
            names = self.le.inverse_transform(self.model.classes_[order])
            out.append({"category": names[0], "confidence": float(min(p[order[0]], 0.35) if ood else p[order[0]]),
                        "raw_confidence": float(p[order[0]]), "similarity": float(sim), "out_of_domain": ood,
                        "probabilities": {n: float(p[i]) for n, i in zip(names, order)}})
        return out

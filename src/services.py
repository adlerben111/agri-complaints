"""Shared service layer: loads models once; apps use it in-process or via the FastAPI backend (API_URL)."""
import functools
import pandas as pd
from .config import API_URL, TRAIN_CSV


@functools.lru_cache(maxsize=1)
def _local():
    from .classifier import ComplaintClassifier
    from .embeddings import Embedder
    from .rag import KnowledgeBase
    emb = Embedder.load()
    return ComplaintClassifier(embedder=emb), KnowledgeBase(emb)


@functools.lru_cache(maxsize=1)
def history():
    df = pd.read_csv(TRAIN_CSV)
    return {"customer": df.customer_id.value_counts().to_dict(), "supplier": df.supplier_id.value_counts().to_dict()}


def classify(text):
    if API_URL:
        import httpx
        return httpx.post(f"{API_URL}/classify", json={"text": text}, timeout=60).json()
    return _local()[0].predict([text])[0]


def search(query, k=5, doc_types=None, category=None):
    if API_URL:
        import httpx
        return httpx.post(f"{API_URL}/search", json={"query": query, "k": k, "doc_types": doc_types, "category": category}, timeout=60).json()["results"]
    return _local()[1].search(query, k=k, doc_types=doc_types, category=category)


def resolve(text, metadata=None):
    if API_URL:
        import httpx
        return httpx.post(f"{API_URL}/resolve", json={"text": text, "metadata": metadata or {}}, timeout=120).json()
    from .agents.graph import run_complaint
    return run_complaint(text, metadata or {})

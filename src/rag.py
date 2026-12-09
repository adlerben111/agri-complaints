"""FAISS-backed RAG knowledge base over SOPs, resolution guides and supplier profiles."""
import json
import re
import faiss
import numpy as np
from .config import KB_JSON, VSTORE
from .embeddings import Embedder

INDEX_FILE = VSTORE / "kb.faiss"
DOCS_FILE = VSTORE / "kb_docs.json"
SUP_RE = re.compile(r"SUP-\d+")


def load_kb_documents():
    """Load the KB and collapse exact-duplicate documents.

    The supplied KB repeats each of its 5 SOP/policy texts 10 times; left in, they would fill
    the top-k with copies of the same passage. Duplicates are merged and their ids kept in `merged_ids`.
    """
    raw = json.loads(KB_JSON.read_text())
    seen, docs = {}, []
    for d in raw:
        key = (d["doc_type"], d["content"])
        if key in seen:
            seen[key]["merged_ids"].append(d["doc_id"])
            continue
        d = dict(d, merged_ids=[d["doc_id"]])
        if d["doc_type"] == "supplier_info":
            m = SUP_RE.search(d["content"])
            d["supplier_id"] = m.group() if m else None
        seen[key] = d
        docs.append(d)
    return raw, docs


def doc_text(d):
    """Text that gets embedded: label the type/category so queries can match on it."""
    return f"{d['doc_type'].replace('_', ' ')} {d['category']}: {d['content']}"


def build_index(embedder: Embedder):
    raw, docs = load_kb_documents()
    X = embedder.encode([doc_text(d) for d in docs])
    index = faiss.IndexFlatIP(X.shape[1])  # cosine similarity (vectors are L2-normalised)
    index.add(X)
    faiss.write_index(index, str(INDEX_FILE))
    DOCS_FILE.write_text(json.dumps(docs))
    return {"raw_docs": len(raw), "indexed_docs": len(docs), "dim": int(X.shape[1])}


class KnowledgeBase:
    def __init__(self, embedder=None):
        self.embedder = embedder or Embedder.load()
        self.index = faiss.read_index(str(INDEX_FILE))
        self.docs = json.loads(DOCS_FILE.read_text())
        self._supplier = {d["supplier_id"]: d for d in self.docs if d.get("supplier_id")}

    def search(self, query, k=5, doc_types=None, category=None, min_score=-1.0):
        """Semantic search with optional metadata filters (post-filter over a wide candidate pool)."""
        pool = len(self.docs) if (doc_types or category) else k
        q = self.embedder.encode([query])
        scores, ids = self.index.search(q, pool)
        hits = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0 or s < min_score:
                continue
            d = self.docs[i]
            if doc_types and d["doc_type"] not in doc_types:
                continue
            if category and d["category"] not in (category, "General"):
                continue
            hits.append({**d, "score": float(s)})
            if len(hits) == k:
                break
        return hits

    def supplier_profile(self, supplier_id):
        """Exact lookup (IDs are not semantic, so don't rely on vector search for them)."""
        return self._supplier.get(supplier_id)

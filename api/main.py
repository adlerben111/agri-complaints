"""FastAPI backend: /classify, /search, /resolve, /health."""
from typing import Any, Dict, List, Optional
from fastapi import FastAPI
from pydantic import BaseModel
from src import services
from src.agents.graph import run_complaint

app = FastAPI(title="Agri Complaint Management API", version="1.0")


class ClassifyIn(BaseModel):
    text: str

class SearchIn(BaseModel):
    query: str
    k: int = 5
    doc_types: Optional[List[str]] = None
    category: Optional[str] = None

class ResolveIn(BaseModel):
    text: str
    metadata: Dict[str, Any] = {}


@app.get("/health")
def health():
    clf, kb = services._local()
    return {"status": "ok", "embedder": clf.embedder.description, "kb_docs": len(kb.docs)}

@app.post("/classify")
def classify(body: ClassifyIn):
    return services._local()[0].predict([body.text])[0]

@app.post("/search")
def search(body: SearchIn):
    return {"results": services._local()[1].search(body.query, k=body.k, doc_types=body.doc_types, category=body.category)}

@app.post("/resolve")
def resolve(body: ResolveIn):
    return run_complaint(body.text, body.metadata)

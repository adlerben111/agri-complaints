import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, pytest
from src.config import PROCESSED, REPORTS
from src.preprocessing import normalize, clean
from src.agents.extract import extract_entities

def test_normalize_masks_ids():
    assert normalize("Order ORD-123 delayed 10 days, $50") == "order ordid delayed numtok days moneytok"
    assert "the" not in clean("the order is late").split() and "not" in clean("it is not here").split()

def test_entities():
    e = extract_entities("Order ORD-898100 missing items. Expected 199 but received only 57 pineapples.")
    assert e["order_id"] == "ORD-898100" and e["units_missing"] == 142 and e["product"] == "pineapples"
    assert extract_entities("quoted $1370 but charged $1532")["price_diff_pct"] == 11.8

def test_balanced_set():
    b = pd.read_csv(PROCESSED / "train_balanced.csv"); assert b.category.value_counts().nunique() == 1

def test_ann_meets_target():
    m = json.loads((REPORTS / "model_metrics.json").read_text())
    assert m["test_accuracy"] > 0.85 and len(m["per_class"]) >= 8

def test_classifier_and_ood():
    from src.classifier import ComplaintClassifier
    c = ComplaintClassifier()
    assert c.predict(["Invoice ORD-202170 shows incorrect pricing. We were quoted $1370 but charged $1532."])[0]["category"] == "Pricing Error"
    assert c.predict(["My tractor keeps making a weird noise"])[0]["out_of_domain"]

def test_rag_filters_and_dedup():
    from src.services import _local
    kb = _local()[1]
    assert len(kb.docs) < 274                                  # duplicate SOPs merged
    hits = kb.search("late delivery", k=3, doc_types=["resolution_guide"], category="Delivery Delay")
    assert hits and all(h["category"] == "Delivery Delay" for h in hits)
    assert kb.supplier_profile("SUP-5224")["supplier_id"] == "SUP-5224"

def test_graph_end_to_end():
    from src.agents.graph import run_complaint
    r = run_complaint("Quality control failure on order ORD-370804. raspberries are contaminated and cannot be sold.", {})
    assert r["severity"] == "critical" and r["escalation"]["level"] == "operations_manager"
    assert "ORD-370804" in r["customer_reply"]["body"]
    assert [t["agent"] for t in r["agent_trace"]][1:6] == ["Analyzer", "Investigator", "Planner", "Escalation Manager", "Communicator"]

def test_graph_unresolved_branch(monkeypatch):
    import src.agents.nodes as n
    from src.agents.graph import run_complaint
    orig = n._local
    class NoGuideKB:  # knowledge base that has no resolution guides
        def __init__(s, kb): s.kb = kb
        def search(s, q, k=5, doc_types=None, category=None):
            return [] if doc_types == ["resolution_guide"] else s.kb.search(q, k, doc_types, category)
        def supplier_profile(s, x): return s.kb.supplier_profile(x)
    monkeypatch.setattr(n, "_local", lambda: (orig()[0], NoGuideKB(orig()[1])))
    r = run_complaint("Order ORD-1 is late by 2 days", {})
    agents = [t["agent"] for t in r["agent_trace"]]
    assert "Planner" not in agents and "Planner (fallback)" in agents
    assert r["escalation"]["escalate"] and r["escalation"]["unresolved_by_kb"]

def test_api():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.post("/classify", json={"text": "Shipment ORD-865179 stuck in transit for 10 days. This is causing major disruptions to our supply chain."}).json()["category"] == "Delivery Delay"
    assert c.post("/search", json={"query": "escalation", "k": 2}).json()["results"]
    assert c.post("/resolve", json={"text": "Shipment ORD-865179 stuck in transit for 10 days. This is causing major disruptions to our supply chain.", "metadata": {}}).json()["category"] == "Delivery Delay"

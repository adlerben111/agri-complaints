"""Task 3: run the multi-agent graph on the sample (test) complaints and write structured reports."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.config import TEST_CSV, REPORTS
from src.agents.graph import run_complaint, mermaid

te = pd.read_csv(TEST_CSV); rows, reports = [], []
t0 = time.perf_counter()
for _, r in te.iterrows():
    md = {k: r[k] for k in ("customer_id", "supplier_id", "region", "channel", "priority", "product_category", "order_id")}
    rep = run_complaint(r.complaint_text, md); rep["complaint_id"] = r.complaint_id; reports.append(rep)
    rows.append({"complaint_id": r.complaint_id, "true_category": r.category, "pred_category": rep["category"], "confidence": rep["confidence"],
                 "stated_priority": r.priority, "agent_severity": rep["severity"], "severity_score": rep["severity_score"],
                 "escalate": rep["escalation"]["escalate"], "escalation_level": rep["escalation"]["level"],
                 "plan_steps": len(rep["plan"]), "reply_words": len(rep["customer_reply"]["body"].split()),
                 "has_order_id_in_reply": rep["entities"].get("order_id", "") in rep["customer_reply"]["body"]})
df = pd.DataFrame(rows); dt = time.perf_counter() - t0
rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
df["sev_rank_diff"] = df.agent_severity.map(rank) - df.stated_priority.map(rank)
summary = {"complaints": len(df), "seconds_total": round(dt, 2), "seconds_per_complaint": round(dt / len(df), 3),
           "category_accuracy": float((df.true_category == df.pred_category).mean()),
           "severity_distribution": df.agent_severity.value_counts().to_dict(), "stated_priority_distribution": df.stated_priority.value_counts().to_dict(),
           "escalation_rate": float(df.escalate.mean()), "escalation_levels": df.escalation_level.value_counts().to_dict(),
           "severity_vs_stated_priority_spearman": float(df.severity_score.corr(df.stated_priority.map(rank), method="spearman")),
           "agent_severity_matches_stated_priority": float((df.sev_rank_diff == 0).mean()),
           "agent_within_one_level_of_stated": float((df.sev_rank_diff.abs() <= 1).mean()),
           "all_replies_mention_order_id": bool(df.has_order_id_in_reply.all()),
           "graph_mermaid": mermaid()}
df.to_csv(REPORTS / "agent_test_results.csv", index=False)
(REPORTS / "agent_test_summary.json").write_text(json.dumps(summary, indent=2))
(REPORTS / "agent_sample_reports.json").write_text(json.dumps(reports[:10], indent=2, default=str))
print(json.dumps({k: v for k, v in summary.items() if k != "graph_mermaid"}, indent=1))

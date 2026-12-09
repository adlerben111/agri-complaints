"""App 2 (port 8502): real-time complaint classifier."""
import pandas as pd, plotly.express as px, streamlit as st
from common import page, SAMPLES, badge, GREEN, AMBER, RED
from src import services
from src.config import REPORTS
import json

page("Complaint Classifier", "🏷️")
m = REPORTS / "model_metrics.json"
if m.exists():
    mm = json.loads(m.read_text()); c = st.columns(4)
    c[0].metric("Test accuracy", f"{mm['test_accuracy']:.1%}"); c[1].metric("Test macro F1", f"{mm['test_macro_f1']:.2f}")
    c[2].metric("Leakage-free CV accuracy", f"{mm['grouped_cv_accuracy_mean']:.0%}", help="5-fold CV with identical (masked) texts held out together - a pessimistic estimate.")
    c[3].metric("Embeddings", mm["embedder"].split(" (")[0])
choice = st.selectbox("Load a sample", ["(type your own)"] + list(SAMPLES), index=1)
text = st.text_area("Complaint text", SAMPLES.get(choice, ""), height=110, placeholder="e.g. Order ORD-123456 arrived 5 days late...")
if st.button("Classify", type="primary") and text.strip():
    r = services.classify(text)
    col = GREEN if r["confidence"] >= .7 else AMBER if r["confidence"] >= .5 else RED
    a, b = st.columns([1, 2])
    with a:
        st.markdown(badge(r["category"], col), unsafe_allow_html=True); st.metric("Confidence", f"{r['confidence']:.0%}")
        if r.get("out_of_domain"): st.warning("This text looks unlike any known complaint (similarity %.2f). Route to a human." % r["similarity"])
        elif r["confidence"] < .5: st.warning("Low confidence - suggest human review.")
    with b:
        p = pd.DataFrame(r["probabilities"].items(), columns=["category", "probability"])
        st.plotly_chart(px.bar(p, x="probability", y="category", orientation="h", color_discrete_sequence=[GREEN], range_x=[0, 1]).update_yaxes(categoryorder="total ascending"), width="stretch")
st.divider(); st.subheader("Batch classification")
up = st.file_uploader("CSV with a `complaint_text` column", type="csv")
if up:
    d = pd.read_csv(up)
    if "complaint_text" in d:
        res = [services.classify(t) for t in d.complaint_text]
        d["predicted_category"] = [r["category"] for r in res]; d["confidence"] = [round(r["confidence"], 3) for r in res]
        st.dataframe(d, width="stretch"); st.download_button("Download results", d.to_csv(index=False), "classified.csv")
        if "category" in d: st.metric("Accuracy vs `category` column", f"{(d.category == d.predicted_category).mean():.1%}")
    else: st.error("Missing `complaint_text` column")
if (REPORTS / "figures" / "07_confusion_matrix.png").exists():
    with st.expander("Model evaluation (test set)"):
        st.image(str(REPORTS / "figures" / "07_confusion_matrix.png"))
        if m.exists(): st.dataframe(pd.DataFrame(mm["per_class"]).T.round(3))

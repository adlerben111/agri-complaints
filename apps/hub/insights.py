"""Insights page: complaint trends (EDA) + how well the models and agents perform."""
import json
import pandas as pd, plotly.express as px, streamlit as st
from src.config import PROCESSED, REPORTS, FIGS, PRIORITY_ORDER

G = ["#3fb97a"]; PCOL = {"low": "#5b9a6b", "medium": "#d1a437", "high": "#e08a3c", "critical": "#d9493e"}
st.title("📊 Insights")
if not (PROCESSED / "train_processed.csv").exists(): st.error("Run `python scripts/01_data_prep_eda.py` first."); st.stop()
df = pd.read_csv(PROCESSED / "train_processed.csv", parse_dates=["timestamp"]); summ = json.loads((REPORTS / "eda_summary.json").read_text())
t_trend, t_model, t_agents, t_dq = st.tabs(["Complaint trends", "Classifier & knowledge base", "Agent results", "Data quality"])

with t_trend:
    f1, f2, f3 = st.columns(3)
    regions = f1.multiselect("Region", sorted(df.region.unique()), default=sorted(df.region.unique()))
    channels = f2.multiselect("Channel", sorted(df.channel.unique()), default=sorted(df.channel.unique()))
    cats = f3.multiselect("Category", sorted(df.category.unique()), default=sorted(df.category.unique()))
    f = df[df.region.isin(regions) & df.channel.isin(channels) & df.category.isin(cats)]
    m = st.columns(4); m[0].metric("Complaints", len(f)); m[1].metric("Top category", f.category.mode().iat[0] if len(f) else "-")
    m[2].metric("High / critical", f"{f.priority.isin(['high', 'critical']).mean():.0%}" if len(f) else "-"); m[3].metric("Class imbalance", f"{summ['imbalance_ratio_max_min']:.1f}x")
    a, b = st.columns(2)
    vc = f.category.value_counts().reset_index(); vc.columns = ["category", "count"]
    a.plotly_chart(px.bar(vc, x="count", y="category", orientation="h", color_discrete_sequence=G, title="By category").update_yaxes(categoryorder="total ascending"), width="stretch")
    ct = pd.crosstab(f.category, f.priority).reindex(columns=PRIORITY_ORDER, fill_value=0).reset_index().melt("category", var_name="priority", value_name="count")
    b.plotly_chart(px.bar(ct, x="count", y="category", color="priority", orientation="h", barmode="stack", category_orders={"priority": PRIORITY_ORDER}, color_discrete_map=PCOL, title="Priority mix"), width="stretch")
    per = st.radio("Trend period", ["Week", "Month"], horizontal=True, index=1)
    g = f.groupby([f.timestamp.dt.to_period("W" if per == "Week" else "M").dt.start_time, "category"]).size().reset_index(name="count"); g.columns = ["period", "category", "count"]
    st.plotly_chart(px.line(g, x="period", y="count", color="category", markers=True, title=f"Complaints per {per.lower()}"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.imshow(pd.crosstab(f.category, f.region), text_auto=True, color_continuous_scale="Greens", title="Category x region"), width="stretch")
    b.plotly_chart(px.imshow(pd.crosstab(f.category, f.channel), text_auto=True, color_continuous_scale="Blues", title="Category x channel"), width="stretch")
    with st.expander("Class balancing used for training"):
        bal = pd.read_csv(PROCESSED / "train_balanced.csv"); sp = pd.read_csv(PROCESSED / "train_split.csv")
        x = pd.concat([sp.category.value_counts().rename("before"), bal.category.value_counts().rename("after")], axis=1).reset_index().melt("category", var_name="set", value_name="count")
        st.plotly_chart(px.bar(x, x="category", y="count", color="set", barmode="group"), width="stretch")
        st.caption("Random oversampling, applied to the training split only so no duplicates leak into validation.")

with t_model:
    mp = REPORTS / "model_metrics.json"
    if mp.exists():
        mm = json.loads(mp.read_text()); rg = mm["rag"]; m = st.columns(4)
        m[0].metric("Test accuracy", f"{mm['test_accuracy']:.0%}"); m[1].metric("Test macro-F1", f"{mm['test_macro_f1']:.2f}")
        m[2].metric("Stricter CV accuracy", f"{mm['grouped_cv_accuracy_mean']:.0%}", help="Whole complaint templates held out together - a pessimistic estimate.")
        m[3].metric("Right guide in top 3", f"{rg['guide_retrieval_true_category']['hit_at_3']:.0%}")
        st.info(f"Embeddings: **{mm['embedder']}**. The test set shares most of its wording with the training data ({mm['test_n_text_seen_in_train']}/{mm['test_n']} texts also appear in training), so the test score is optimistic; the stricter CV figure is the safer guide for new wording.")
        a, b = st.columns(2)
        a.image(str(FIGS / "07_confusion_matrix.png"), caption="Confusion matrix (test set)")
        b.dataframe(pd.DataFrame(mm["per_class"]).T.round(2), width="stretch")
        st.dataframe(pd.DataFrame(rg["semantic_queries"])[["query", "expected", "hit_top3"]], hide_index=True, width="stretch")

with t_agents:
    p, s = REPORTS / "agent_test_results.csv", REPORTS / "agent_test_summary.json"
    if p.exists():
        d, sm = pd.read_csv(p), json.loads(s.read_text()); m = st.columns(4)
        m[0].metric("Complaints processed", sm["complaints"]); m[1].metric("Category match", f"{sm['category_accuracy']:.0%}")
        m[2].metric("Escalated", f"{sm['escalation_rate']:.0%}"); m[3].metric("Time per complaint", f"{sm['seconds_per_complaint'] * 1000:.0f} ms")
        order = ["low", "medium", "high", "critical"]
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(d, x="agent_severity", color="agent_severity", category_orders={"agent_severity": order}, color_discrete_map=PCOL, title="Severity assigned by the agents"), width="stretch")
        b.plotly_chart(px.density_heatmap(d, x="stated_priority", y="agent_severity", category_orders={"stated_priority": order, "agent_severity": order}, text_auto=True, title="Stated priority vs agent severity"), width="stretch")
        st.caption(f"Agreement with stated priority: {sm['agent_severity_matches_stated_priority']:.0%} exact, {sm['agent_within_one_level_of_stated']:.0%} within one level.")
        with st.expander("Workflow graph"): st.code(sm["graph_mermaid"], language="text")
        st.dataframe(d, width="stretch")

with t_dq:
    st.write(f"- **{summ['train_unique_normalized_texts']}** distinct texts in {summ['train_rows']} training complaints (after masking ids, dates and numbers): the data is highly templated.")
    st.write(f"- **{summ['text_product_mismatch_rate']:.0%}** of rows have a `product_category` that disagrees with the product named in the text, so that column is not used.")
    st.write(f"- {summ['text_dates_after_2024']} complaints cite 2025 delivery dates although every timestamp is in 2024.")
    st.write(f"- {summ['note_resolution_outcomes']}")
    st.json(summ["preprocessing_example"])

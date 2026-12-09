"""App 1 (port 8501): EDA dashboard."""
import json
import pandas as pd, plotly.express as px, streamlit as st
from common import page, GREEN
from src.config import PROCESSED, REPORTS, FIGS, PRIORITY_ORDER

page("EDA Dashboard", "📊")
if not (PROCESSED / "train_processed.csv").exists():
    st.error("Run `python scripts/01_data_prep_eda.py` first."); st.stop()
df = pd.read_csv(PROCESSED / "train_processed.csv", parse_dates=["timestamp"]); summ = json.loads((REPORTS / "eda_summary.json").read_text())

with st.sidebar:
    st.header("Filters")
    regions = st.multiselect("Region", sorted(df.region.unique()), default=sorted(df.region.unique()))
    channels = st.multiselect("Channel", sorted(df.channel.unique()), default=sorted(df.channel.unique()))
    cats = st.multiselect("Category", sorted(df.category.unique()), default=sorted(df.category.unique()))
    d0, d1 = st.date_input("Date range", (df.timestamp.min().date(), df.timestamp.max().date()))
f = df[df.region.isin(regions) & df.channel.isin(channels) & df.category.isin(cats) & df.timestamp.dt.date.between(d0, d1)]

c = st.columns(4)
c[0].metric("Complaints", len(f)); c[1].metric("Top category", f.category.mode().iat[0] if len(f) else "-")
c[2].metric("High/critical share", f"{f.priority.isin(['high','critical']).mean():.0%}" if len(f) else "-")
c[3].metric("Imbalance ratio (max/min)", f"{summ['imbalance_ratio_max_min']:.1f}x")

t1, t2, t3, t4, t5 = st.tabs(["Categories & priority", "Trends", "Region & channel", "Imbalance & balancing", "Data quality"])
with t1:
    a, b = st.columns(2)
    vc = f.category.value_counts().reset_index(); vc.columns = ["category", "count"]
    a.plotly_chart(px.bar(vc, x="count", y="category", orientation="h", color_discrete_sequence=[GREEN], title="Complaints by category").update_yaxes(categoryorder="total ascending"), width="stretch")
    ct = pd.crosstab(f.category, f.priority).reindex(columns=PRIORITY_ORDER, fill_value=0)
    b.plotly_chart(px.bar(ct.reset_index().melt("category", var_name="priority", value_name="count"), x="count", y="category", color="priority", orientation="h", barmode="stack",
                          category_orders={"priority": PRIORITY_ORDER}, color_discrete_map={"low": "#5b9a6b", "medium": "#d1a437", "high": "#c0792b", "critical": "#b3392f"}, title="Priority mix"), width="stretch")
    st.caption(summ["note_resolution_outcomes"])
with t2:
    freq = st.radio("Period", ["Week", "Month"], horizontal=True)
    g = f.groupby([f.timestamp.dt.to_period("W" if freq == "Week" else "M").dt.start_time, "category"]).size().reset_index(name="count"); g.columns = ["period", "category", "count"]
    st.plotly_chart(px.line(g, x="period", y="count", color="category", markers=True, title=f"Complaints per {freq.lower()}"), width="stretch")
    a, b = st.columns(2)
    dow = f.timestamp.dt.day_name().value_counts().reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).reset_index(); dow.columns = ["day", "count"]
    a.plotly_chart(px.bar(dow, x="day", y="count", color_discrete_sequence=[GREEN], title="By weekday"), width="stretch")
    hr = f.timestamp.dt.hour.value_counts().sort_index().reset_index(); hr.columns = ["hour", "count"]
    b.plotly_chart(px.bar(hr, x="hour", y="count", color_discrete_sequence=[GREEN], title="By hour of day"), width="stretch")
with t3:
    a, b = st.columns(2)
    a.plotly_chart(px.imshow(pd.crosstab(f.category, f.region), text_auto=True, color_continuous_scale="Greens", title="Category x region"), width="stretch")
    b.plotly_chart(px.imshow(pd.crosstab(f.category, f.channel), text_auto=True, color_continuous_scale="Blues", title="Category x channel"), width="stretch")
    rm = f.groupby([f.timestamp.dt.to_period("M").dt.start_time, "region"]).size().reset_index(name="count"); rm.columns = ["month", "region", "count"]
    st.plotly_chart(px.line(rm, x="month", y="count", color="region", markers=True, title="Monthly complaints by region"), width="stretch")
with t4:
    bal = pd.read_csv(PROCESSED / "train_balanced.csv"); split = pd.read_csv(PROCESSED / "train_split.csv")
    st.write(f"**Minority categories** (< 75% of mean class size): {', '.join(summ['minority_categories'])}. **Majority:** {', '.join(summ['majority_categories'])}.")
    x = pd.concat([split.category.value_counts().rename("before"), bal.category.value_counts().rename("after")], axis=1).reset_index().melt("category", var_name="set", value_name="count")
    st.plotly_chart(px.bar(x, x="category", y="count", color="set", barmode="group", title="Training set before / after random oversampling"), width="stretch")
    st.caption("Oversampling is applied to the training split only, after the train/validation split, so no duplicate rows leak into validation.")
with t5:
    st.write(f"Unique masked texts: **{summ['train_unique_normalized_texts']}** of {summ['train_rows']} rows - the complaints are highly templated.")
    st.write(f"Test complaints whose masked text also occurs in training: **{summ['test_texts_seen_in_train']}/{summ['test_rows']}**.")
    st.write(f"`product_category` disagrees with the product named in the complaint text in **{summ['text_product_mismatch_rate']:.0%}** of rows - treat that column as unreliable.")
    st.write(f"{summ['text_dates_after_2024']} complaints mention a delivery date in 2025 although all timestamps are in 2024.")
    st.json(summ["preprocessing_example"])
    st.image(str(FIGS / "06_balancing.png"))

"""Task 1: load, preprocess, explore, visualise, balance."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from src.config import *
from src.preprocessing import add_text_columns, make_label_encoder

sns.set_theme(style="whitegrid", context="notebook")
def save(name): plt.tight_layout(); plt.savefig(FIGS / f"{name}.png", dpi=130); plt.close()

train = pd.read_csv(TRAIN_CSV, parse_dates=["timestamp"]); test = pd.read_csv(TEST_CSV, parse_dates=["timestamp"])
print("train", train.shape, "test", test.shape)
summary = {"train_rows": len(train), "test_rows": len(test),
           "missing_values": int(train.isna().sum().sum()), "duplicate_ids": int(train.complaint_id.duplicated().sum()),
           "date_range": [str(train.timestamp.min()), str(train.timestamp.max())]}

# ---------- preprocessing ----------
train = add_text_columns(train); test = add_text_columns(test)
le = make_label_encoder()
train["label"] = le.transform(train.category); test["label"] = le.transform(test.category)
summary["label_mapping"] = {c: int(i) for i, c in enumerate(le.classes_)}
summary["vocab_after_cleaning"] = len({w for t in train.text_clean for w in t.split()})
ex = train.iloc[2]
summary["preprocessing_example"] = {"raw": ex.complaint_text, "normalized": ex.text_norm, "stopwords_removed": ex.text_clean}
# near-duplicate (template) check -> tells us how much to trust accuracy on this data
summary["train_unique_normalized_texts"] = int(train.text_norm.nunique())
summary["test_texts_seen_in_train"] = int(test.text_norm.isin(set(train.text_norm)).sum())

# ---------- data-quality observations ----------
prod_cols = sorted(train.product_category.unique())
def mentioned(r):
    t = r.complaint_text.lower(); return any(p in t for p in prod_cols)
txt_prod = train.apply(lambda r: next((p for p in prod_cols if p in r.complaint_text.lower()), None), axis=1)
has = txt_prod.notna()
summary["text_product_mismatch_rate"] = float((txt_prod[has] != train.product_category[has]).mean())
dates_in_text = train.complaint_text.str.extract(r"(\d{4}-\d{2}-\d{2})")[0].dropna()
summary["text_dates_after_2024"] = int((pd.to_datetime(dates_in_text) > "2024-12-31").sum())

# ---------- complaint types & resolution/severity ----------
cat_counts = train.category.value_counts()
summary["category_counts"] = cat_counts.to_dict()
summary["priority_counts"] = train.priority.value_counts().to_dict()
summary["channel_counts"] = train.channel.value_counts().to_dict()
summary["region_counts"] = train.region.value_counts().to_dict()
ct = pd.crosstab(train.category, train.priority)[PRIORITY_ORDER]
summary["category_priority_share"] = (ct.div(ct.sum(axis=1), axis=0).round(3)).to_dict("index")
summary["note_resolution_outcomes"] = ("The datasets contain no resolution-outcome/status column; 'priority' is the only "
    "outcome-like field, so severity mix per category is analysed instead. Historical resolutions come from the KB resolution guides.")

fig, ax = plt.subplots(figsize=(8, 4.5)); sns.barplot(y=cat_counts.index, x=cat_counts.values, ax=ax, color="#2f7d4f")
for i, v in enumerate(cat_counts.values): ax.text(v + 1, i, str(v), va="center")
ax.set_title("Complaints by category (train)"); ax.set_xlabel("count"); save("01_category_counts")

fig, ax = plt.subplots(figsize=(8, 4.8)); (ct.div(ct.sum(axis=1), axis=0)*100).loc[cat_counts.index].plot(kind="barh", stacked=True, ax=ax, colormap="RdYlGn_r")
ax.set_xlabel("% of category"); ax.set_title("Priority mix per category"); ax.legend(title="priority", bbox_to_anchor=(1, 1)); save("02_priority_by_category")

# ---------- trends: region / channel / time ----------
fig, ax = plt.subplots(figsize=(8, 3.8)); sns.heatmap(pd.crosstab(train.category, train.region), annot=True, fmt="d", cmap="Greens", ax=ax)
ax.set_title("Category x region"); save("03_category_region")
fig, ax = plt.subplots(figsize=(8, 3.8)); sns.heatmap(pd.crosstab(train.category, train.channel), annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_title("Category x channel"); save("04_category_channel")

train["month"] = train.timestamp.dt.to_period("M").dt.to_timestamp()
m = train.groupby(["month", "category"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(10, 4.5)); m.plot(ax=ax, marker="o", linewidth=1.5); ax.set_title("Monthly complaints by category")
ax.legend(bbox_to_anchor=(1, 1), fontsize=8); save("05_monthly_trend")
summary["monthly_total"] = {str(k.date()): int(v) for k, v in m.sum(axis=1).items()}
dow = train.timestamp.dt.day_name().value_counts(); summary["weekday_counts"] = dow.to_dict()

# ---------- imbalance ----------
mean_n = cat_counts.mean()
summary["imbalance_ratio_max_min"] = float(cat_counts.max() / cat_counts.min())
summary["minority_categories"] = [c for c, n in cat_counts.items() if n < 0.75 * mean_n]
summary["majority_categories"] = [c for c, n in cat_counts.items() if n > 1.25 * mean_n]
print("imbalance ratio", summary["imbalance_ratio_max_min"], "minority:", summary["minority_categories"])

# split FIRST, balance only the training part (no duplicated rows leak into validation)
tr_split, val_split = train_test_split(train, test_size=0.2, stratify=train.label, random_state=SEED)
def oversample(df):
    n = df.label.value_counts().max()
    parts = [resample(g, replace=True, n_samples=n, random_state=SEED) if len(g) < n else g for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
bal = oversample(tr_split)
summary["balanced_counts"] = bal.category.value_counts().to_dict()
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
tr_split.category.value_counts().plot(kind="barh", ax=axs[0], color="#c0792b", title="Before (train split)")
bal.category.value_counts().plot(kind="barh", ax=axs[1], color="#2f7d4f", title="After random oversampling"); save("06_balancing")

cols_drop = ["month"]
train.drop(columns=cols_drop).to_csv(PROCESSED / "train_processed.csv", index=False)
test.to_csv(PROCESSED / "test_processed.csv", index=False)
tr_split.drop(columns=cols_drop).to_csv(PROCESSED / "train_split.csv", index=False)
val_split.drop(columns=cols_drop).to_csv(PROCESSED / "val_split.csv", index=False)
bal.drop(columns=cols_drop).to_csv(PROCESSED / "train_balanced.csv", index=False)
summary["splits"] = {"train_split": len(tr_split), "val_split": len(val_split), "train_balanced": len(bal)}
(REPORTS / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps({k: summary[k] for k in ["train_unique_normalized_texts", "test_texts_seen_in_train", "text_product_mismatch_rate", "text_dates_after_2024", "splits"]}, indent=1))

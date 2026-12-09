"""Task 2: embeddings -> ANN classifier -> evaluation -> FAISS RAG index -> retrieval tests."""
import itertools, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.utils import resample
from src.config import *
from src.classifier import build_ann, ANN_PKL
from src.embeddings import Embedder
from src.preprocessing import make_label_encoder
from src import rag

le = make_label_encoder()
tr = pd.read_csv(PROCESSED / "train_split.csv"); va = pd.read_csv(PROCESSED / "val_split.csv")
full = pd.read_csv(PROCESSED / "train_processed.csv"); te = pd.read_csv(PROCESSED / "test_processed.csv")
bal = pd.read_csv(PROCESSED / "train_balanced.csv")

def oversample(df):
    n = df.label.value_counts().max()
    parts = [resample(g, replace=True, n_samples=n, random_state=SEED) if len(g) < n else g for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=SEED)

# ---- embeddings (fit fallback on train text + KB text; MiniLM needs no fit) ----
_, kb_docs = rag.load_kb_documents()
emb = Embedder().fit(list(full.text_norm) + [rag.doc_text(d) for d in kb_docs])
emb.save(); print("embedder:", emb.description)
E = lambda df: emb.encode(df.text_norm)

# ---- hyper-parameter search + honest generalisation estimate ----
# The data is templated (see eda_summary.json): a random split leaks near-identical texts into
# validation, so every config looks like 100%. Model selection therefore uses 5-fold CV grouped by
# identical masked text (whole templates held out) - a deliberately pessimistic, leakage-free estimate.
Xb, yb, Xv, yv = E(bal), bal.label.values, E(va), va.label.values
Xfull = E(full); gkf = list(GroupKFold(n_splits=5).split(full, full.label, groups=full.text_norm))
def grouped_cv(h, a):
    oof = np.zeros((len(full), 8)); accs = []
    for tri, tei in gkf:
        d = oversample(full.iloc[tri]); m = build_ann(h, a).fit(E(d), d.label.values)
        oof[tei] = m.predict_proba(Xfull[tei]); accs.append(accuracy_score(full.label.values[tei], oof[tei].argmax(1)))
    return oof, accs
res, oofs = [], {}
for h, a in itertools.product([(128,), (256, 128), (512, 256)], [1e-4, 1e-3, 1e-2]):
    m = build_ann(h, a).fit(Xb, yb); p = m.predict(Xv)
    oof, accs = grouped_cv(h, a); oofs[(h, a)] = (oof, accs)
    res.append({"hidden": list(h), "alpha": a, "val_acc": accuracy_score(yv, p), "val_macro_f1": f1_score(yv, p, average="macro"),
                "grouped_cv_acc": float(np.mean(accs)), "grouped_cv_macro_f1": f1_score(full.label.values, oof.argmax(1), average="macro")})
res_df = pd.DataFrame(res).sort_values(["grouped_cv_macro_f1", "val_macro_f1"], ascending=False); print(res_df.head())
best = res_df.iloc[0]; H, A = tuple(best.hidden), best.alpha
oof, accs = oofs[(H, A)]
f1s = [f1_score(full.label.values[t], oof[t].argmax(1), average="macro") for _, t in gkf]
# temperature (sharpening) calibration on out-of-fold probabilities: p^(1/T) renormalised
def sharpen(P, T): Q = np.clip(P, 1e-9, 1) ** (1 / T); return Q / Q.sum(1, keepdims=True)
Ts = np.round(np.arange(0.05, 2.0, 0.025), 3)
nll = [-np.log(sharpen(oof, T)[np.arange(len(oof)), full.label.values]).mean() for T in Ts]
T_best = float(Ts[int(np.argmin(nll))]); print("temperature", T_best)
# novelty guard: similarity of a held-out template to its nearest training example (5th percentile = threshold)
sims = np.concatenate([(Xfull[tei] @ Xfull[tri].T).max(axis=1) for tri, tei in gkf]); SIM_THR = float(np.percentile(sims, 5)); print("similarity threshold", SIM_THR)

# ---- final model: balanced(train+val), evaluate on held-out test ----
final = oversample(full); ann = build_ann(H, A).fit(E(final), final.label.values)
joblib.dump({'model': ann, 'temperature': T_best, 'ref': Xfull.astype('float32'), 'sim_threshold': SIM_THR}, ANN_PKL)
Xt, yt = E(te), te.label.values; P = sharpen(ann.predict_proba(Xt), T_best); pred = P.argmax(1)
seen = te.text_norm.isin(set(full.text_norm)).values
metrics = {
    "embedder": emb.description, "ann_hidden_layers": list(H), "alpha": A, "calibration_temperature": T_best, "novelty_similarity_threshold": SIM_THR,
    "test_accuracy": accuracy_score(yt, pred), "test_macro_f1": f1_score(yt, pred, average="macro"),
    "test_weighted_f1": f1_score(yt, pred, average="weighted"),
    "test_n": len(te), "test_n_text_seen_in_train": int(seen.sum()), "test_n_unseen_text": int((~seen).sum()),
    "test_accuracy_unseen_text": accuracy_score(yt[~seen], pred[~seen]) if (~seen).any() else None,
    "grouped_cv_accuracy_mean": float(np.mean(accs)), "grouped_cv_accuracy_std": float(np.std(accs)),
    "grouped_cv_macro_f1_mean": float(np.mean(f1s)),
    "mean_confidence_correct": float(P.max(1)[pred == yt].mean()),
    "mean_confidence_wrong": float(P.max(1)[pred != yt].mean()) if (pred != yt).any() else None,
}
lr = LogisticRegression(max_iter=2000).fit(E(final), final.label.values)
metrics["baseline_logreg_test_accuracy"] = accuracy_score(yt, lr.predict(Xt))
rep = classification_report(yt, pred, labels=range(len(le.classes_)), target_names=le.classes_, output_dict=True, zero_division=0)
metrics["per_class"] = rep
cm = confusion_matrix(yt, pred, labels=range(len(le.classes_)))
fig, ax = plt.subplots(figsize=(8.5, 6.5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"ANN confusion matrix (test, acc={metrics['test_accuracy']:.1%})")
plt.xticks(rotation=40, ha="right"); plt.tight_layout(); plt.savefig(FIGS / "07_confusion_matrix.png", dpi=130); plt.close()
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.plot(ann.loss_curve_); ax.set_title("ANN training loss"); ax.set_xlabel("epoch"); plt.tight_layout(); plt.savefig(FIGS / "08_training_loss.png", dpi=130); plt.close()
res_df.to_csv(REPORTS / "ann_hyperparam_search.csv", index=False)
print(classification_report(yt, pred, target_names=le.classes_, zero_division=0))

# ---- FAISS RAG ----
info = rag.build_index(emb); kb = rag.KnowledgeBase(emb)
ev = {"index": info}
guides_idx = [i for i, d in enumerate(kb.docs) if d["doc_type"] == "resolution_guide"]
h1 = h3 = h5 = rr = 0; sup_ok = sup_n = 0
for _, r in te.iterrows():
    hits = kb.search(r.complaint_text, k=5, doc_types=["resolution_guide"])
    cats = [h["category"] for h in hits]
    h1 += cats[0] == r.category; h3 += r.category in cats[:3]; h5 += r.category in cats
    rr += next((1 / (i + 1) for i, c in enumerate(cats) if c == r.category), 0)
    s = kb.supplier_profile(r.supplier_id)
    if s: sup_n += 1
n = len(te)
ev["guide_retrieval_true_category"] = {"top1_precision": h1 / n, "hit_at_3": h3 / n, "hit_at_5": h5 / n, "mrr": rr / n, "queries": n}
# unfiltered, all doc types: does the true-category guide surface in top 5?
u = sum(any(h["doc_type"] == "resolution_guide" and h["category"] == r.category for h in kb.search(r.complaint_text, k=5)) for _, r in te.iterrows())
ev["unfiltered_hit_at_5"] = u / n
# hand-written semantic queries with an expected document family
sem = [("How fast must a critical complaint be escalated?", "Escalation Policy"), ("What compensation can we offer a customer?", "Compensation Guidelines"),
       ("How quickly do we have to acknowledge a complaint?", "Standard Operating Procedure"), ("How should we write to unhappy customers?", "Customer Communication Standards"),
       ("temperature logs for perishable goods during transit", "Quality Assurance Protocol"), ("check the carrier and give the customer a new ETA", "Delivery Delay"),
       ("customer was charged more than the quote", "Pricing Error"), ("staff member was rude to the client", "Service Complaint"),
       ("refund processing deadline", "Compensation Guidelines"), ("photos as evidence of broken crates", "Damaged Goods")]
ok = 0; rows = []
for q, want in sem:
    hits = kb.search(q, k=3, doc_types=["sop", "resolution_guide"]); hit = any(want in h["content"][:60] or want == h["category"] for h in hits); ok += hit
    rows.append({"query": q, "expected": want, "hit_top3": bool(hit), "top1": hits[0]["content"][:90]})
ev["semantic_queries_hit_at_3"] = ok / len(sem); ev["semantic_queries"] = rows
ev["test_supplier_profile_coverage"] = f"{sup_n}/{n} test complaints have a supplier profile in the KB"
metrics["rag"] = ev
(REPORTS / "model_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=1, default=float))

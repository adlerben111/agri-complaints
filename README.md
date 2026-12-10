# Agri Complaint Management Platform

This is an AI-assisted complaint resolution for an agricultural supply chain, part of my final capstone project.
The workflow setup is as follows: ANN classifier -> FAISS RAG knowledge base -> LangGraph multi-agent workflow -> Streamlit dashboards + FastAPI, packaged with Docker.

```
complaint -> ANN classifier -> Analyzer -> Investigator (FAISS RAG) -> Planner -> Escalation Manager -> Communicator -> resolution report
                                                   \-- no guide found -> manual-triage plan -/
```

**Live demo:** https://agri-complaints.streamlit.app · **Code:** https://github.com/adlerben111/agri-complaints

**Tech:** Python · scikit-learn (MLP) · FAISS · LangGraph / LangChain · Streamlit · FastAPI · Docker

## To Deploy on Streamlit:
1. Push this repo to GitHub (public).
2. On [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch `main`, main file `apps/platform_app.py`.
3. Under **Advanced settings** choose **Python 3.12**. (scikit-learn is pinned to 1.9.1 because the saved models were trained with it.)
4. Optional — LLM-written customer replies: add secrets `LLM_PROVIDER = "anthropic"` and `ANTHROPIC_API_KEY = "..."` and add `langchain-anthropic` to `requirements.txt`. Without them the app uses deterministic templates.

The trained models and FAISS index are committed, so the cloud app starts without retraining.

## Quick start

**Docker (ports 8501-8504 + API on 8000)**
```bash
docker compose up --build          # trains everything at build time
# optional LLM-written replies:  LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... docker compose up
# skip the MiniLM/torch download (use fallback embeddings):  WITH_MINILM=false docker compose up --build
```
| URL | App |
|---|---|
| **http://localhost:8500** | **Unified dark-theme app (start here): Workspace + Insights** |
| http://localhost:8501 | EDA dashboard |
| http://localhost:8502 | Complaint classifier |
| http://localhost:8503 | RAG knowledge assistant |
| http://localhost:8504 | LangGraph multi-agent system |
| http://localhost:8000/docs | FastAPI (`/classify`, `/search`, `/resolve`, `/health`) |

**Without Docker**
```bash
pip install -r requirements.txt            # + requirements-minilm.txt for real MiniLM embeddings
bash scripts/run_pipeline.sh               # Task 1-3: prep/EDA, train ANN + FAISS, test agents
bash scripts/run_local.sh                  # API + 4 apps
pytest tests
```

## Layout
`data/raw` (input) · `data/processed` (cleaned, split, balanced) · `models/` (embedder, ANN) · `vectorstore/` (FAISS index) · `reports/` (metrics JSON, figures, agent results) · `src/` (library) · `src/agents/` (LangGraph) · `apps/` (Streamlit) · `api/` (FastAPI)

## Results (measured on the supplied data)

| | |
|---|---|
| Training data | 500 complaints, 8 categories, imbalance 5.5x (Delivery Delay 138 vs Documentation Error 25) |
| ANN test accuracy | **100%** (50 complaints), macro-F1 1.00, every class P/R/F1 = 1.00 |
| Leakage-free CV accuracy | **67%** (5-fold, identical texts held out together) |
| RAG (true-category guide in top-k, 50 queries) | top-1 70%, top-3 80%, top-5 84%, MRR 0.76 |
| RAG, 10 hand-written semantic queries | 6/10 hit in top-3 |
| Agents on 50 test complaints | 100% category match, 42% escalated, ~20 ms each |
| Agent severity vs stated priority | 54% exact, 94% within one level |

### PLEASE NOTE:
1. **The data is heavily templated.** The 500 training complaints contain only 230 distinct texts once order ids, dates, amounts and counts are masked; 37 of the 50 also occur in training. The 100% test accuracy therefore mostly measures template recall. The 67% grouped-CV figure (whole templates held out) is the pessimistic bound; real-world accuracy on freely worded complaints will fall between the two. Some classes have only 5 distinct templates.
2. **Embeddings.** The target model is `all-MiniLM-L6-v2`. The build environment used had no access to Hugging Face, so all figures above were produced with the built-in fallback (TF-IDF + SVD, 128-d) tool. The code switches to MiniLM automatically when `sentence-transformers` and the model are available (the Dockerfile installs both), and records which backend each artifact used. **MiniLM results have not been measured**; expect better semantic retrieval and paraphrase robustness, but re-run `scripts/run_pipeline.sh` and check `reports/model_metrics.json`.
3. **Docker was not built here** (no Docker daemon in the development sandbox). `docker compose config` validates; the app stack itself was verified by running uvicorn + the four Streamlit servers on ports 8000/8501-8504.
4. **No resolution-outcome column exists** in the data, so "resolution outcomes" are analysed through priority mix; historical resolutions come from the KB guides.
5. `product_category` disagrees with the product named in the complaint text in 97% of rows; 70 texts cite 2025 delivery dates although all timestamps are in 2024. The pipeline does not use `product_category`.
6. The KB repeats each of its 5 SOP/policy texts 10 times; they are merged to 1 each before indexing (274 -> 229 documents) so duplicates don't crowd the top-k. Only 15 of 487 training supplier ids have a supplier profile in the KB (0 of 50 in the test set), so supplier-based checks rarely fire.

## Design notes
- **Preprocessing:** order ids/dates/amounts/numbers masked, lowercased; stopwords removed (negations like "no", "not", "only" kept). Transformer embeddings get the un-stopworded text.
- **Balancing:** random oversampling of the training split only, after the train/validation split.
- **ANN:** scikit-learn MLP on sentence embeddings; hyper-parameters chosen by leakage-free grouped CV; output probabilities are temperature-calibrated on out-of-fold predictions. A novelty guard (nearest-training-example similarity) caps confidence and flags out-of-domain text, which the Escalation Manager routes to human triage.
- **Agents:** Analyzer (explainable additive severity score), Investigator (guide retrieval filtered by predicted category, SOP retrieval, exact supplier lookup, complaint history), Planner (steps parsed from the retrieved guide, SLAs and credit range parsed from SOP text), Escalation Manager (policy rules with reasons), Communicator (LangChain prompt chain if an LLM is configured, otherwise a template; internal reasons are never put in customer replies).
- **Severity weights, thresholds and compensation tiers are heuristics I chose**, not values from your policies (except where the SOP text states them). Review them with operations before production use.

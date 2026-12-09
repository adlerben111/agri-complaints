"""Central configuration: paths, constants, environment switches."""
from pathlib import Path
import os

ROOT = Path(os.getenv("APP_ROOT", Path(__file__).resolve().parents[1]))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
VSTORE = ROOT / "vectorstore"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"

TRAIN_CSV = RAW / "complaints_train.csv"
TEST_CSV = RAW / "complaints_test.csv"
KB_JSON = RAW / "knowledge_base.json"

CATEGORIES = [
    "Damaged Goods", "Delivery Delay", "Documentation Error", "Missing Items",
    "Poor Communication", "Pricing Error", "Quality Issues", "Service Complaint",
]
PRIORITY_ORDER = ["low", "medium", "high", "critical"]
SEED = 42

# Embedding backend: "auto" (MiniLM if it can be loaded, else TF-IDF+SVD), "minilm", "tfidf"
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "auto")
MINILM_NAME = os.getenv("MINILM_NAME", "sentence-transformers/all-MiniLM-L6-v2")

# Optional LLM for the Communicator agent. Unset => deterministic template drafting.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").lower()   # "anthropic" | "openai" | ""
LLM_MODEL = os.getenv("LLM_MODEL", "")

# Services
API_URL = os.getenv("API_URL", "")   # if set, Streamlit apps call FastAPI instead of loading models in-process

for p in (PROCESSED, MODELS, VSTORE, FIGS):
    p.mkdir(parents=True, exist_ok=True)

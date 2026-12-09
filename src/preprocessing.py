"""Text normalization, stopword removal, category encoding."""
import re
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import LabelEncoder
from .config import CATEGORIES

# Negations / quantity cues carry the complaint's meaning ("no response", "only 57"), keep them.
KEEP = {"not", "no", "nor", "never", "only", "cannot", "without", "none", "more", "less", "still", "very"}
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) - KEEP

ORDER_RE = re.compile(r"#?\bORD-\d+\b", re.I)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
MONEY_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def normalize(text: str) -> str:
    """Mask identifiers (order ids, dates, money, numbers) and lowercase.

    Masking stops the model memorising random ids and lets 'delayed 10 days' and
    'delayed 3 days' look alike. Stopwords are NOT removed here so transformer
    embeddings keep sentence structure.
    """
    t = str(text)
    t = ORDER_RE.sub(" ordid ", t)
    t = DATE_RE.sub(" datetok ", t)
    t = MONEY_RE.sub(" moneytok ", t)
    t = NUM_RE.sub(" numtok ", t)
    t = t.lower()
    t = re.sub(r"[^a-z\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def remove_stopwords(text: str) -> str:
    return " ".join(w for w in text.split() if w not in STOPWORDS)


def clean(text: str) -> str:
    return remove_stopwords(normalize(text))


def add_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text_norm"] = df["complaint_text"].map(normalize)
    df["text_clean"] = df["text_norm"].map(remove_stopwords)
    return df


def make_label_encoder() -> LabelEncoder:
    le = LabelEncoder()
    le.fit(CATEGORIES)
    return le

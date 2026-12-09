"""Unified app (port 8500): one place for resolve / ask / insights. Dark theme comes from .streamlit/config.toml."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st

st.set_page_config(page_title="Agri Complaint Platform", page_icon="🌿", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1180px}
div[data-testid="stMetric"]{background:#16211b;border:1px solid #25382d;padding:.7rem 1rem;border-radius:12px}
div[data-testid="stMetricValue"]{font-size:1.45rem}
.badge{display:inline-block;padding:.15rem .7rem;border-radius:999px;color:#fff;font-weight:600;font-size:.85rem}
.card{background:#16211b;border:1px solid #25382d;border-radius:12px;padding:1rem 1.2rem;margin-bottom:.8rem}
.step{color:#3fb97a;font-weight:700;letter-spacing:.04em;font-size:.8rem;text-transform:uppercase}
</style>""", unsafe_allow_html=True)

nav = st.navigation([
    st.Page("hub/workspace.py", title="Workspace", icon="🌿", default=True),
    st.Page("hub/insights.py", title="Insights", icon="📊"),
])
nav.run()

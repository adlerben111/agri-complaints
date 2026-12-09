"""Shared Streamlit styling + helpers."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st

GREEN, AMBER, RED = "#2f7d4f", "#c0792b", "#b3392f"
SEV_COLOR = {"low": "#5b9a6b", "medium": "#d1a437", "high": "#c0792b", "critical": "#b3392f"}


def page(title, icon):
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    st.markdown("""<style>.block-container{padding-top:1.6rem;max-width:1200px}
    div[data-testid="stMetric"]{background:rgba(47,125,79,.08);border:1px solid rgba(47,125,79,.25);padding:.6rem .9rem;border-radius:10px}
    .badge{display:inline-block;padding:.15rem .65rem;border-radius:999px;color:#fff;font-weight:600;font-size:.85rem}</style>""", unsafe_allow_html=True)
    st.title(f"{icon} {title}")


def badge(text, color):
    return f'<span class="badge" style="background:{color}">{text}</span>'


SAMPLES = {
    "Delivery delay (10 days)": "Shipment ORD-865179 stuck in transit for 10 days. This is causing major disruptions to our supply chain.",
    "Contaminated produce": "Quality control failure on order ORD-370804. raspberries are contaminated and cannot be sold.",
    "Missing units": "Order ORD-898100 missing items. Expected 199 but received only 57 pineapples.",
    "Pricing discrepancy": "Invoice ORD-202170 shows incorrect pricing. We were quoted $1370 but charged $1532.",
    "No response from support": "No response to my emails about order ORD-824161. I've been trying to reach support for 6 days.",
    "Unrelated (out-of-domain)": "My tractor keeps making a weird noise",
}

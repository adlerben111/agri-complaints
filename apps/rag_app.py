"""App 3 (port 8503): RAG knowledge assistant (semantic search chatbot)."""
import streamlit as st
from common import page
from src import services
from src.config import CATEGORIES

page("RAG Knowledge Assistant", "📚")
with st.sidebar:
    st.header("Retrieval settings")
    k = st.slider("Results (k)", 1, 8, 4)
    types = st.multiselect("Document types", ["resolution_guide", "sop", "supplier_info"], default=["resolution_guide", "sop"])
    cat = st.selectbox("Category filter", ["(any)"] + CATEGORIES)
    st.caption("Search is semantic (FAISS inner-product over normalised embeddings).")
if "chat" not in st.session_state: st.session_state.chat = []
for m in st.session_state.chat:
    with st.chat_message(m["role"]): st.markdown(m["content"])
q = st.chat_input("Ask about a policy, SOP or how to resolve a complaint...")
if q:
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"): st.markdown(q)
    hits = services.search(q, k=k, doc_types=types or None, category=None if cat == "(any)" else cat)
    with st.chat_message("assistant"):
        if not hits: ans = "No matching documents found."
        else:
            ans = f"**Best match** ({hits[0]['doc_type'].replace('_', ' ')}, {hits[0]['category']}, similarity {hits[0]['score']:.2f}):\n\n> {hits[0]['content']}\n\n"
            if len(hits) > 1:
                ans += "**Also relevant:**\n" + "\n".join(f"- `{h['doc_id']}` *{h['category']}* ({h['score']:.2f}): {h['content'][:160]}..." for h in hits[1:])
        st.markdown(ans)
        with st.expander("Retrieved passages"):
            for h in hits: st.markdown(f"**{h['doc_id']}** - {h['doc_type']} / {h['category']} - score {h['score']:.3f} - updated {h['last_updated']}" + (f" - also {len(h.get('merged_ids', [])) - 1} duplicate copies merged" if len(h.get('merged_ids', [])) > 1 else "")); st.write(h["content"])
    st.session_state.chat.append({"role": "assistant", "content": ans})

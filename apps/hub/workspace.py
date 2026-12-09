"""Workspace page: resolve a complaint end-to-end, ask the knowledge base, or classify a batch."""
import json
import pandas as pd, plotly.express as px, streamlit as st
from src import services
from src.config import CATEGORIES

SEV = {"low": "#5b9a6b", "medium": "#d1a437", "high": "#e08a3c", "critical": "#d9493e"}
SAMPLES = {
    "Delivery delay (10 days)": "Shipment ORD-865179 stuck in transit for 10 days. This is causing major disruptions to our supply chain.",
    "Contaminated produce": "Quality control failure on order ORD-370804. raspberries are contaminated and cannot be sold.",
    "Missing units": "Order ORD-898100 missing items. Expected 199 but received only 57 pineapples.",
    "Pricing discrepancy": "Invoice ORD-202170 shows incorrect pricing. We were quoted $1370 but charged $1532.",
    "No response from support": "No response to my emails about order ORD-824161. I've been trying to reach support for 6 days.",
    "Unrelated text (out-of-domain test)": "My tractor keeps making a weird noise",
}
badge = lambda t, c: f'<span class="badge" style="background:{c}">{t}</span>'

st.title("🌿 Complaint Workspace")
st.caption("Paste a complaint, get a category, severity, resolution plan, escalation decision and a ready-to-send reply - in one pass.")
t_resolve, t_ask, t_batch = st.tabs(["Resolve a complaint", "Ask the knowledge base", "Batch classify"])

# ------------------------------------------------------------------ resolve
with t_resolve:
    c1, c2 = st.columns([3, 1])
    choice = c2.selectbox("Try a sample", ["(write your own)"] + list(SAMPLES), index=1)
    text = c1.text_area("Complaint", SAMPLES.get(choice, ""), height=100, placeholder="Paste the customer's complaint here...")
    with st.expander("Add customer / supplier details (optional)"):
        a, b, c = st.columns(3)
        md = {"customer_id": a.text_input("Customer ID"), "supplier_id": b.text_input("Supplier ID (e.g. SUP-8460)"),
              "priority": c.selectbox("Priority stated by customer/agent", ["", "low", "medium", "high", "critical"])}
        md = {k: v for k, v in md.items() if v}
    if st.button("Resolve complaint", type="primary", disabled=not text.strip()):
        with st.spinner("Classifying, investigating, planning..."):
            st.session_state.rep = services.resolve(text, md)
    r = st.session_state.get("rep")
    if r:
        e, cl = r["escalation"], r["category"]
        st.markdown("---")
        m = st.columns(4)
        m[0].metric("Category", cl); m[1].metric("Severity", f"{r['severity'].upper()} ({r['severity_score']})")
        m[2].metric("Escalation", {"operations_manager": "Ops manager", "supervisor": "Supervisor"}.get(e["level"], "None"))
        res_h = [x["due_hours"] for x in r["plan"] if x["phase"] == "Resolve"]; m[3].metric("Resolution starts within", f"{min(res_h) if res_h else r['plan'][0]['due_hours']}h")
        if r["confidence"] < 0.5: st.warning(f"Low classification confidence ({r['confidence']:.0%}) - please confirm the category manually.")
        if e["escalate"]:
            st.error(f"**Escalate to {e['level'].replace('_', ' ')}**" + (f" within {e['deadline_hours']}h" if e["deadline_hours"] else " immediately") + f" - notify {', '.join(e['notify'])}\n\n" + "\n".join(f"- {x}" for x in e["reasons"]))
        left, right = st.columns([1, 1])
        with left:
            st.markdown('<div class="step">Step 1 - Reply to the customer</div>', unsafe_allow_html=True)
            st.text_input("Subject", r["customer_reply"]["subject"])
            st.text_area("Body (editable)", r["customer_reply"]["body"], height=330)
            st.caption(f"Drafted by {r['customer_reply']['generated_by']} - {r['customer_reply']['tone']} tone")
        with right:
            st.markdown('<div class="step">Step 2 - Resolution plan</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(r["plan"])[["phase", "action", "owner", "due_hours"]].rename(columns={"due_hours": "due (h)"}), hide_index=True, width="stretch", height=330, column_config={"action": st.column_config.TextColumn("action", width="large"), "phase": st.column_config.TextColumn("phase", width="small"), "owner": st.column_config.TextColumn("owner", width="small"), "due (h)": st.column_config.NumberColumn("due (h)", width="small")})
            st.markdown('<div class="step">Why this severity</div>', unsafe_allow_html=True)
            st.markdown(badge(r["severity"], SEV[r["severity"]]) + f" &nbsp; {r['severity_rationale']}", unsafe_allow_html=True)
        with st.expander("Policies and guides used (retrieved from the knowledge base)"):
            st.dataframe(pd.DataFrame(r["sources"]), hide_index=True, width="stretch")
            if r["supplier_profile"]: st.info(r["supplier_profile"])
        with st.expander("What each agent did"):
            st.dataframe(pd.DataFrame(r["agent_trace"]), hide_index=True, width="stretch")
        st.markdown('<div class="step">Recommended next actions</div>', unsafe_allow_html=True)
        for x in r["recommendations"]: st.write("- " + x)
        st.download_button("Download full report (JSON)", json.dumps(r, indent=2, default=str), f"resolution_{r['entities'].get('order_id', 'report')}.json")
        with st.expander("Classifier detail"):
            cls = services.classify(r["complaint"]); p = pd.DataFrame(cls["probabilities"].items(), columns=["category", "probability"])
            st.plotly_chart(px.bar(p, x="probability", y="category", orientation="h", range_x=[0, 1], color_discrete_sequence=["#3fb97a"]).update_yaxes(categoryorder="total ascending"), width="stretch")
            if cls.get("out_of_domain"): st.warning("This text is unlike any known complaint; treat the category as a guess.")

# ------------------------------------------------------------------ ask
with t_ask:
    st.caption("Search SOPs, escalation and compensation policies, and past resolution guides in plain English.")
    f1, f2, f3 = st.columns([2, 2, 1])
    types = f1.multiselect("Look in", ["resolution_guide", "sop", "supplier_info"], default=["resolution_guide", "sop"], format_func=lambda x: x.replace("_", " "))
    cat = f2.selectbox("Category", ["(any)"] + CATEGORIES); k = f3.slider("Results", 1, 8, 4)
    if "chat" not in st.session_state: st.session_state.chat = []
    for m in st.session_state.chat:
        with st.chat_message(m["role"]): st.markdown(m["content"])
    q = st.chat_input("e.g. How fast must a critical complaint be escalated?")
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        hits = services.search(q, k=k, doc_types=types or None, category=None if cat == "(any)" else cat)
        if not hits: ans = "No matching documents found."
        else:
            ans = f"**{hits[0]['category']} - {hits[0]['doc_type'].replace('_', ' ')}** (match {hits[0]['score']:.2f})\n\n> {hits[0]['content']}"
            if len(hits) > 1: ans += "\n\n**Also relevant**\n" + "\n".join(f"- *{h['category']}* ({h['score']:.2f}): {h['content'][:170]}..." for h in hits[1:])
        st.session_state.chat.append({"role": "assistant", "content": ans}); st.rerun()

# ------------------------------------------------------------------ batch
with t_batch:
    st.caption("Upload a CSV with a `complaint_text` column to categorise many complaints at once.")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        d = pd.read_csv(up)
        if "complaint_text" not in d: st.error("The file needs a `complaint_text` column.")
        else:
            res = [services.classify(t) for t in d.complaint_text]
            d["predicted_category"] = [x["category"] for x in res]; d["confidence"] = [round(x["confidence"], 3) for x in res]
            st.dataframe(d, width="stretch"); st.download_button("Download results", d.to_csv(index=False), "classified.csv")
            if "category" in d: st.metric("Agreement with your `category` column", f"{(d.category == d.predicted_category).mean():.1%}")

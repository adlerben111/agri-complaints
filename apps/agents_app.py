"""App 4 (port 8504): LangGraph multi-agent system, end-to-end view."""
import json
import pandas as pd, plotly.express as px, streamlit as st
from common import page, SAMPLES, badge, SEV_COLOR, RED, GREEN
from src import services
from src.config import REPORTS

page("Multi-Agent Complaint Resolution", "🤖")
tab1, tab2, tab3 = st.tabs(["Resolve a complaint", "Workflow", "Batch results (50 sample complaints)"])
with tab1:
    choice = st.selectbox("Sample", ["(type your own)"] + list(SAMPLES), index=1)
    text = st.text_area("Complaint", SAMPLES.get(choice, ""), height=90)
    with st.expander("Optional metadata"):
        a, b, c = st.columns(3)
        md = {"customer_id": a.text_input("Customer ID"), "supplier_id": b.text_input("Supplier ID (e.g. SUP-8460)"), "priority": c.selectbox("Stated priority", ["", "low", "medium", "high", "critical"])}
        md = {k: v for k, v in md.items() if v}
    if st.button("Run agents", type="primary") and text.strip():
        with st.spinner("Agents working..."): st.session_state.rep = services.resolve(text, md)
    r = st.session_state.get("rep")
    if r:
        e = r["escalation"]; c = st.columns(4)
        c[0].metric("Category", r["category"], help=f"ANN confidence {r['confidence']:.0%}"); c[1].metric("Severity", f"{r['severity'].upper()} ({r['severity_score']})")
        c[2].metric("Escalation", {"operations_manager": "Ops manager", "supervisor": "Supervisor"}.get(e["level"], "None")); res_h = [x["due_hours"] for x in r["plan"] if x["phase"] == "Resolve"]; c[3].metric("Resolution starts within", f"{min(res_h) if res_h else r['plan'][0]['due_hours']}h")
        st.subheader("Agent trace")
        tr = pd.DataFrame(r["agent_trace"]); st.dataframe(tr, hide_index=True, width="stretch")
        l, rt = st.columns(2)
        with l:
            st.subheader("1. Analyzer - severity"); st.markdown(badge(r["severity"], SEV_COLOR[r["severity"]]) + f" &nbsp; {r['severity_rationale']}", unsafe_allow_html=True)
            st.subheader("2. Investigator - sources")
            st.dataframe(pd.DataFrame(r["sources"]), hide_index=True, width="stretch")
            if r["supplier_profile"]: st.info(r["supplier_profile"])
            st.subheader("3. Planner - resolution plan")
            st.dataframe(pd.DataFrame(r["plan"])[["phase", "action", "owner", "due_hours", "source"]], hide_index=True, width="stretch")
        with rt:
            st.subheader("4. Escalation Manager")
            if e["escalate"]:
                st.error(f"Escalate to **{e['level'].replace('_', ' ')}**" + (f" within {e['deadline_hours']}h" if e["deadline_hours"] else " immediately") + f" - notify: {', '.join(e['notify'])}")
                for x in e["reasons"]: st.write("- " + x)
            else: st.success("No escalation required"); st.caption(e["auto_follow_up"])
            st.subheader("5. Communicator - customer reply"); st.caption(f"{r['customer_reply']['generated_by']} - tone: {r['customer_reply']['tone']}")
            st.text_input("Subject", r["customer_reply"]["subject"], disabled=True); st.text_area("Body", r["customer_reply"]["body"], height=300)
        st.subheader("Recommendations"); [st.write(f"- {x}") for x in r["recommendations"]]
        st.download_button("Download report (JSON)", json.dumps(r, indent=2, default=str), f"resolution_{r['entities'].get('order_id', 'report')}.json")
with tab2:
    st.markdown("""```
START -> classify (ANN) -> Analyzer -> Investigator (RAG/FAISS) --guide found--> Planner -> Escalation Manager -> Communicator -> report -> END
                                                    \\--no guide--------------------------^
```""")
    p = REPORTS / "agent_test_summary.json"
    if p.exists(): st.code(json.loads(p.read_text())["graph_mermaid"], language="text")
with tab3:
    p, s = REPORTS / "agent_test_results.csv", REPORTS / "agent_test_summary.json"
    if p.exists():
        d, sm = pd.read_csv(p), json.loads(s.read_text()); c = st.columns(4)
        c[0].metric("Complaints processed", sm["complaints"]); c[1].metric("Category accuracy", f"{sm['category_accuracy']:.0%}")
        c[2].metric("Escalation rate", f"{sm['escalation_rate']:.0%}"); c[3].metric("Avg time / complaint", f"{sm['seconds_per_complaint']*1000:.0f} ms")
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(d, x="agent_severity", color="agent_severity", category_orders={"agent_severity": ["low", "medium", "high", "critical"]}, color_discrete_map=SEV_COLOR, title="Agent severity"), width="stretch")
        b.plotly_chart(px.density_heatmap(d, x="stated_priority", y="agent_severity", category_orders={"stated_priority": ["low", "medium", "high", "critical"], "agent_severity": ["low", "medium", "high", "critical"]}, text_auto=True, title="Stated priority vs agent severity"), width="stretch")
        st.caption(f"Agreement with the stated priority: {sm['agent_severity_matches_stated_priority']:.0%} exact, {sm['agent_within_one_level_of_stated']:.0%} within one level.")
        st.dataframe(d, width="stretch")

"""LangGraph workflow: classify -> Analyzer -> Investigator -> (Planner) -> Escalation Manager -> Communicator -> report.

Conditional edge: if the Investigator finds no applicable resolution guide, the Planner is replaced by a manual-triage
plan and the Escalation Manager flags the case as 'unresolved by knowledge base'.
"""
from __future__ import annotations
import functools
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from . import nodes
from .state import ComplaintState


def _route_after_investigation(state):
    return "planner" if state["investigation"]["resolved_by_kb"] else "triage_plan"


@functools.lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(ComplaintState)
    for name, fn in [("classify", nodes.classify_node), ("analyzer", nodes.analyzer_node), ("investigator", nodes.investigator_node),
                     ("planner", nodes.planner_node), ("triage_plan", nodes.triage_plan_node), ("escalation", nodes.escalation_node), ("communicator", nodes.communicator_node),
                     ("report", nodes.report_node)]:
        g.add_node(name, RunnableLambda(fn))
    g.add_edge(START, "classify"); g.add_edge("classify", "analyzer"); g.add_edge("analyzer", "investigator")
    g.add_conditional_edges("investigator", _route_after_investigation, {"planner": "planner", "triage_plan": "triage_plan"})
    g.add_edge("planner", "escalation"); g.add_edge("triage_plan", "escalation"); g.add_edge("escalation", "communicator")
    g.add_edge("communicator", "report"); g.add_edge("report", END)
    return g.compile()


def run_complaint(text: str, metadata: dict | None = None) -> dict:
    """Run one complaint end to end and return the structured resolution report."""
    out = build_graph().invoke({"complaint_text": text, "metadata": metadata or {}, "trace": []})
    return out["report"]


def mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()

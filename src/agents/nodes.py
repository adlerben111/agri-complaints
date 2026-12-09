"""The five specialised agents (+ classification and report nodes).

Every agent is a plain function  state -> partial state  so it is unit-testable; graph.py wraps them
as LangChain Runnables and wires them into a LangGraph StateGraph.
"""
import re
import time
from functools import wraps

from ..services import _local, history
from .extract import extract_entities
from .llm import get_llm
from .state import ComplaintState

CATEGORY_BASE = {"Quality Issues": 45, "Damaged Goods": 40, "Missing Items": 35, "Delivery Delay": 30,
                 "Pricing Error": 25, "Service Complaint": 25, "Poor Communication": 20, "Documentation Error": 15}
PRIORITY_BONUS = {"critical": 25, "high": 15, "medium": 5, "low": 0}
FOOD_SAFETY = re.compile(r"contaminat|spoil|rotten|mold|mould|unsafe|recall|illness|pathogen|infest", re.I)
URGENT = re.compile(r"critical|urgent|time-sensitive|unusable|cannot be sold|can't be sold|immediately|perishable", re.I)
FRUSTRATED = re.compile(r"frustrat|unacceptable|furious|angry|cancel|legal|disappointed|dismissive|unhelpful|rude", re.I)
LEVELS = [(70, "critical"), (50, "high"), (30, "medium"), (0, "low")]


def traced(name):
    """Record agent name, duration and a one-line summary in state['trace']."""
    def deco(fn):
        @wraps(fn)
        def wrapper(state: ComplaintState):
            t0 = time.perf_counter(); out = fn(state)
            summary = out.pop("_summary", "")
            out["trace"] = list(state.get("trace", [])) + [{"agent": name, "seconds": round(time.perf_counter() - t0, 4), "summary": summary}]
            return out
        return wrapper
    return deco


# ---------------------------------------------------------------- classification (ANN)
@traced("Classifier (ANN)")
def classify_node(state):
    clf, _ = _local()
    res = clf.predict([state["complaint_text"]])[0]
    ent = extract_entities(state["complaint_text"])
    return {"classification": res, "entities": ent, "_summary": f"{res['category']} ({res['confidence']:.0%})"}


# ---------------------------------------------------------------- 1. Analyzer
@traced("Analyzer")
def analyzer_node(state):
    text, ent, md = state["complaint_text"], state.get("entities", {}), state.get("metadata", {})
    cat = state["classification"]["category"]
    score, factors = CATEGORY_BASE.get(cat, 25), [(f"Category '{cat}' baseline", CATEGORY_BASE.get(cat, 25))]
    def add(label, pts):
        nonlocal score
        if pts: score += pts; factors.append((label, pts))
    if FOOD_SAFETY.search(text): add("Food-safety / spoilage language", 30)
    if URGENT.search(text): add("Urgency / perishability language", 12)
    if FRUSTRATED.search(text): add("Customer frustration expressed", 8)
    d = ent.get("days")
    if d and cat in ("Delivery Delay", "Poor Communication"):
        add(f"{d} days delay / no response", 20 if d >= 7 else 10 if d >= 3 else 0)
    if ent.get("missing_pct") is not None: add(f"{ent['missing_pct']}% of ordered units missing", 20 if ent["missing_pct"] >= 50 else 10 if ent["missing_pct"] >= 20 else 0)
    if ent.get("price_diff_pct") is not None: add(f"Price discrepancy {ent['price_diff_pct']}%", 10 if abs(ent["price_diff_pct"]) >= 10 else 0)
    prio = (md.get("priority") or "").lower()
    if prio in PRIORITY_BONUS: add(f"Stated priority '{prio}'", PRIORITY_BONUS[prio])
    h = history()["customer"].get(md.get("customer_id"), 0)
    if h >= 2: add(f"Repeat customer ({h} prior complaints on file)", 8)
    score = max(0, min(100, score))
    level = next(l for t, l in LEVELS if score >= t)
    drivers = sorted(factors, key=lambda x: -x[1])[:3]
    return {"severity": {"score": score, "level": level, "factors": [{"factor": f, "points": p} for f, p in factors],
                         "rationale": "; ".join(f for f, _ in drivers)},
            "_summary": f"{level} (score {score})"}


# ---------------------------------------------------------------- 2. Investigator (RAG)
@traced("Investigator")
def investigator_node(state):
    _, kb = _local()
    text, md = state["complaint_text"], state.get("metadata", {})
    cat, sev = state["classification"]["category"], state["severity"]["level"]
    guides = kb.search(text, k=3, doc_types=["resolution_guide"], category=cat)
    policies, seen = [], set()
    for q in (f"escalation timelines for {sev} priority complaints", f"compensation credits refunds discounts for {cat}",
              "acknowledge classify and start resolution within hours", "customer communication standards empathy timeline follow up"):
        for h in kb.search(q, k=2, doc_types=["sop"]):
            if h["doc_id"] not in seen: seen.add(h["doc_id"]); policies.append(h)
    sup = kb.supplier_profile(md.get("supplier_id")) if md.get("supplier_id") else None
    hist = history()
    context = {
        "customer_prior_complaints": hist["customer"].get(md.get("customer_id"), 0) if md.get("customer_id") else None,
        "supplier_prior_complaints": hist["supplier"].get(md.get("supplier_id"), 0) if md.get("supplier_id") else None,
    }
    rel = guides[0]["score"] if guides else 0.0
    return {"investigation": {"guides": guides, "policies": policies, "supplier_profile": sup, "context": context,
                              "top_guide_score": rel, "resolved_by_kb": bool(guides)},
            "_summary": f"{len(guides)} guides, {len(policies)} policies, supplier profile {'found' if sup else 'not in KB'}"}


# ---------------------------------------------------------------- 3. Planner
def _steps_from(text):
    """Split a guide into action steps: numbered list > 'Label: a, b, c' > sentences."""
    if re.search(r"\b1\)", text):
        body = text.split(":", 1)[1] if ":" in text else text
        parts = [p for p in re.split(r"\s*\d\)\s*", body) if p.strip()]
    elif ":" in text.split(".")[0]:
        parts = re.split(r",\s*(?![^()]*\))", text.split(":", 1)[1])
    else:
        parts = re.split(r"(?<=[a-z0-9\)])\.\s+", re.sub(r"^for [^,]+,\s*", "", text, flags=re.I))
    parts = [p.strip(" .,;") for p in parts if len(p.strip(" .,;")) > 8]
    parts = [re.sub(r"^(?:and\s+)", "", p) for p in parts]
    return [p[0].upper() + p[1:] for p in parts]


def _parse_sla(policies):
    sla = {"acknowledge_hours": 2, "start_resolution_hours": 24, "start_resolution_critical_hours": 4, "follow_up_hours": 24, "credit_range": (25, 500)}
    blob = " ".join(p["content"] for p in policies)
    if m := re.search(r"acknowledged within (\d+) hours", blob): sla["acknowledge_hours"] = int(m.group(1))
    if m := re.search(r"within 24 hours for non-critical issues and within (\d+) hours for critical", blob): sla["start_resolution_critical_hours"] = int(m.group(1))
    if m := re.search(r"\$(\d+)-\$(\d+)", blob): sla["credit_range"] = (int(m.group(1)), int(m.group(2)))
    return sla


@traced("Planner")
def planner_node(state):
    inv, sev, cat = state["investigation"], state["severity"]["level"], state["classification"]["category"]
    ent = state.get("entities", {})
    sla = _parse_sla(inv["policies"])
    start = sla["start_resolution_critical_hours"] if sev == "critical" else sla["start_resolution_hours"]
    lo, hi = sla["credit_range"]
    credit = {"low": (lo, lo * 2), "medium": (lo * 2, lo * 4), "high": (lo * 4, hi // 2), "critical": (hi // 2, hi)}[sev]
    discount = "a 10% discount on your next order" if sev in ("low", "medium") else "a 20-30% discount on your next order"
    steps, guide = [], inv["guides"][0]
    steps.append({"phase": "Acknowledge", "action": f"Acknowledge the complaint{' for ' + ent['order_id'] if 'order_id' in ent else ''} and confirm ownership",
                  "owner": "Customer Service", "due_hours": sla["acknowledge_hours"], "source": "SOP"})
    for i, s in enumerate(_steps_from(guide["content"])[:6]):
        steps.append({"phase": "Resolve", "action": s, "owner": "Operations" if i else "Customer Service", "due_hours": start, "source": guide["doc_id"]})
    steps.append({"phase": "Compensate", "action": f"Propose goodwill within policy: service credit ${credit[0]}-${credit[1]} or {discount} (final amount depends on order value)",
                  "owner": "Account Manager", "due_hours": start, "source": "Compensation Guidelines"})
    if inv.get("supplier_profile"):
        steps.append({"phase": "Prevent", "action": f"Notify QA/supplier team about {inv['supplier_profile']['supplier_id']} and log for the monthly supplier quality score",
                      "owner": "Supplier QA", "due_hours": 72, "source": "Quality Assurance Protocol"})
    elif cat in ("Quality Issues", "Damaged Goods", "Missing Items"):
        steps.append({"phase": "Prevent", "action": "Record the incident against the supplier for the monthly quality score review", "owner": "Supplier QA", "due_hours": 72, "source": "Quality Assurance Protocol"})
    steps.append({"phase": "Follow up", "action": "Follow up with the customer to confirm satisfaction after resolution", "owner": "Customer Service",
                  "due_hours": start + sla["follow_up_hours"], "source": "Customer Communication Standards"})
    return {"plan": {"steps": steps, "sla": {k: v for k, v in sla.items() if k != "credit_range"}, "proposed_credit_usd": list(credit),
                     "proposed_discount": discount, "primary_guide": guide["doc_id"], "resolution_deadline_hours": start},
            "_summary": f"{len(steps)} steps, resolution starts within {start}h"}


@traced("Planner (fallback)")
def triage_plan_node(state):
    """Used when the KB has no applicable guide: a manual-triage plan so downstream agents still work."""
    sla = _parse_sla(state["investigation"]["policies"])
    return {"plan": {"steps": [
        {"phase": "Acknowledge", "action": "Acknowledge the complaint and confirm ownership", "owner": "Customer Service", "due_hours": sla["acknowledge_hours"], "source": "SOP"},
        {"phase": "Resolve", "action": "Manual triage by a supervisor: no applicable resolution guide found", "owner": "Supervisor", "due_hours": 4, "source": "Escalation Policy"}],
        "sla": {k: v for k, v in sla.items() if k != "credit_range"}, "proposed_credit_usd": [sla["credit_range"][0], sla["credit_range"][0] * 2],
        "proposed_discount": "a 10% discount on your next order", "primary_guide": "none", "resolution_deadline_hours": 4},
        "_summary": "no guide found -> manual triage plan"}


# ---------------------------------------------------------------- 4. Escalation Manager
@traced("Escalation Manager")
def escalation_node(state):
    sev, conf = state["severity"], state["classification"]["confidence"]
    inv, ent, text = state["investigation"], state.get("entities", {}), state["complaint_text"]
    reasons, level, hours, notify = [], "none", None, []
    def esc(new_level, why, h, who):
        nonlocal level, hours
        rank = {"none": 0, "supervisor": 1, "operations_manager": 2}
        reasons.append(why)
        if rank[new_level] > rank[level]: level = new_level
        hours = h if hours is None else min(hours, h)
        if who not in notify: notify.append(who)
    if sev["level"] == "critical": esc("operations_manager", "Critical severity: Escalation Policy requires operations manager immediately", 0, "Operations Manager")
    elif sev["level"] == "high": esc("supervisor", "High severity: Escalation Policy requires supervisor notification within 1 hour", 1, "Supervisor")
    if ent.get("days", 0) > 7 and state["classification"]["category"] == "Delivery Delay": esc("operations_manager", f"Delay of {ent['days']} days exceeds the 7-day operations-manager threshold (KB-00001)", 0, "Operations Manager")
    if FOOD_SAFETY.search(text): esc("operations_manager", "Possible food-safety issue: involve QA before any resale/disposal decision", 1, "QA / Food Safety")
    sp = inv.get("supplier_profile")
    if sp:
        m = re.search(r"Reliability rating: ([\d.]+)", sp["content"])
        if m and float(m.group(1)) < 3.5: esc("supervisor", f"Supplier {sp['supplier_id']} has a low reliability rating ({m.group(1)}/5)", 24, "Supplier QA")
    ctx = inv["context"]
    if (ctx.get("customer_prior_complaints") or 0) >= 3: esc("supervisor", f"Repeat customer: {ctx['customer_prior_complaints']} complaints on file", 4, "Account Manager")
    if (ctx.get("supplier_prior_complaints") or 0) >= 3: esc("supervisor", f"Supplier has {ctx['supplier_prior_complaints']} complaints on file", 24, "Supplier QA")
    if state["classification"].get("out_of_domain"): esc("supervisor", "Complaint text is unlike any known complaint (out-of-domain): human triage needed", 4, "Triage Lead")
    elif conf < 0.5: esc("supervisor", f"Low classification confidence ({conf:.0%}): human triage needed", 4, "Triage Lead")
    unresolved = not inv["resolved_by_kb"]
    if unresolved: esc("supervisor", "No matching resolution guide in the knowledge base: unresolved by SOP", 4, "Triage Lead")
    return {"escalation": {"escalate": level != "none", "level": level, "deadline_hours": hours, "notify": notify, "reasons": reasons,
                           "unresolved_by_kb": unresolved,
                           "auto_follow_up": "Escalate automatically if unresolved after 48 hours (Escalation Policy)"},
            "_summary": f"{'ESCALATE -> ' + level if level != 'none' else 'no escalation'} ({len(reasons)} reason(s))"}


# ---------------------------------------------------------------- 5. Communicator
COMM_PROMPT = ("You write customer emails for an agricultural supply-chain company. Be professional, empathetic and solution-focused, "
               "give specific timelines, never blame the customer, never reveal internal scoring, supplier ratings or escalation reasons, "
               "and do not promise more than the plan allows.\nComplaint: {complaint}\nCategory: {category}\nSeverity: {severity}\n"
               "Plan steps: {steps}\nProposed goodwill: {goodwill}\nSenior review: {senior}\nWrite subject and body (max 170 words), sign as 'Customer Resolution Team'.")

OPENERS = {"Delivery Delay": "I'm sorry your order has been delayed - we know how time-sensitive perishable produce is.",
           "Damaged Goods": "I'm sorry your order arrived damaged.", "Missing Items": "I'm sorry your order arrived incomplete.",
           "Pricing Error": "Thank you for flagging the pricing discrepancy, and I apologise for the error.",
           "Quality Issues": "I'm sorry the produce did not meet the quality you expect from us.",
           "Poor Communication": "I apologise that you have not received the responses you should have.",
           "Service Complaint": "I sincerely apologise for the experience you had with our team.",
           "Documentation Error": "Thank you for letting us know about the documentation error, and I apologise for the inconvenience."}
ASKS = {"Damaged Goods": "To speed things up, please reply with photos of the damaged goods and packaging.",
        "Quality Issues": "If you can, please send photos of the affected produce so our quality team can trace the batch.",
        "Missing Items": "Please confirm the received quantity against your delivery note so we can ship the balance."}


@traced("Communicator")
def communicator_node(state):
    cat, sev = state["classification"]["category"], state["severity"]["level"]
    ent, plan, esc = state.get("entities", {}), state["plan"], state["escalation"]
    order = f" (order {ent['order_id']})" if "order_id" in ent else ""
    product = f" of {ent['product']}" if "product" in ent else ""
    hrs = plan["resolution_deadline_hours"]
    senior = esc["level"] != "none"
    lo, hi = plan["proposed_credit_usd"]
    llm = get_llm(); used_llm = False; body = None
    if llm:
        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate
            chain = ChatPromptTemplate.from_template(COMM_PROMPT) | llm | StrOutputParser()
            body = chain.invoke({"complaint": state["complaint_text"], "category": cat, "severity": sev,
                                 "steps": "; ".join(s["action"] for s in plan["steps"]), "goodwill": f"${lo}-${hi} credit or {plan['proposed_discount']}",
                                 "senior": "yes" if senior else "no"}); used_llm = True
        except Exception as e:
            print(f"[communicator] LLM failed ({e}); using template")
    subject = f"Your complaint{order} - we're on it"
    if body is None:
        lines = ["Dear Customer,", "", f"{OPENERS.get(cat, 'Thank you for contacting us.')} We have received your complaint{order} about your delivery{product} and it is being handled as a {sev}-priority case."]
        lines.append(f"Here is what happens next: our team will start work on this within {hrs} hour{'s' if hrs != 1 else ''}, and you will receive an update from us by then.")
        INTERNAL = re.compile(r"escalat|supplier|audit|scorecard|\bqa\b|root cause|coach|train|staff|employee|document|internal|flag|master data|billing system|carrier|claim|log", re.I)
        key = [s["action"] for s in plan["steps"] if s["phase"] == "Resolve" and not INTERNAL.search(s["action"])][:2]
        if key: lines.append("Our planned steps: " + "; ".join(a[0].lower() + a[1:] for a in key) + ".")
        if cat in ASKS: lines.append(ASKS[cat])
        lines.append(f"As a goodwill gesture we expect to offer a service credit or {plan['proposed_discount']}; we will confirm the final amount once we have verified the details.")
        if senior: lines.append("Because of the nature of this issue, a senior manager is also reviewing your case and will contact you directly.")
        lines += [f"We will follow up within {plan['sla']['follow_up_hours']} hours of resolution to make sure you are satisfied.", "", "Kind regards,", "Customer Resolution Team"]
        body = "\n".join(lines)
    return {"response": {"subject": subject, "body": body, "generated_by": "LLM (LangChain)" if used_llm else "template", "tone": "urgent-empathetic" if sev in ("high", "critical") else "empathetic"},
            "_summary": f"drafted reply ({'LLM' if used_llm else 'template'}, {len(body.split())} words)"}


# ---------------------------------------------------------------- report
@traced("Report Builder")
def report_node(state):
    c, s, inv, p, e, r = (state[k] for k in ("classification", "severity", "investigation", "plan", "escalation", "response"))
    md = state.get("metadata", {})
    rec = []
    if e["escalate"]: rec.append(f"Escalate to {e['level'].replace('_', ' ')}" + (f" within {e['deadline_hours']}h" if e["deadline_hours"] else " immediately"))
    rec.append(f"Start resolution within {p['resolution_deadline_hours']}h following {p['primary_guide']}")
    rec.append(f"Offer goodwill within ${p['proposed_credit_usd'][0]}-${p['proposed_credit_usd'][1]} credit or {p['proposed_discount']}")
    if c["confidence"] < 0.5: rec.append("Have a human confirm the category (low model confidence)")
    report = {"complaint": state["complaint_text"], "metadata": md, "entities": state.get("entities", {}),
              "category": c["category"], "confidence": round(c["confidence"], 3), "severity": s["level"], "severity_score": s["score"],
              "severity_rationale": s["rationale"], "escalation": e, "plan": p["steps"], "sla": p["sla"],
              "sources": [{"doc_id": g["doc_id"], "type": g["doc_type"], "category": g["category"], "score": round(g["score"], 3)} for g in inv["guides"] + inv["policies"]],
              "supplier_profile": inv["supplier_profile"]["content"] if inv["supplier_profile"] else None,
              "customer_reply": r, "recommendations": rec, "agent_trace": state.get("trace", [])}
    return {"report": report, "_summary": f"{len(rec)} recommendations"}

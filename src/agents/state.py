from typing import Any, Dict, List, Optional, TypedDict


class ComplaintState(TypedDict, total=False):
    # input
    complaint_text: str
    metadata: Dict[str, Any]        # customer_id, supplier_id, region, channel, priority, ...
    # classification
    classification: Dict[str, Any]
    entities: Dict[str, Any]
    # agent outputs
    severity: Dict[str, Any]        # Analyzer
    investigation: Dict[str, Any]   # Investigator
    plan: Dict[str, Any]            # Planner
    escalation: Dict[str, Any]      # Escalation Manager
    response: Dict[str, Any]        # Communicator
    report: Dict[str, Any]
    trace: List[Dict[str, Any]]

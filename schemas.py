"""
schemas.py — all data types used in the system.

Pydantic models define the SHAPE of data at each stage:
  - IncomingEmail    : the raw email that arrives
  - ClassificationResult : what the triage agent decides
  - OrchestratorPlan : which workers to run
  - EmailSummary     : output of the summarize worker
  - ScheduleSuggestion : output of the schedule worker

TriageState is the shared state that flows through every LangGraph node.
Each node reads from it and writes its results back into it.
"""

from enum import Enum
from typing import TypedDict, Annotated, Optional
from pydantic import BaseModel, field_validator
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# Enums — fixed lists of allowed values
# ---------------------------------------------------------------------------

class EmailCategory(str, Enum):
    BILLING   = "billing"
    TECHNICAL = "technical"
    ACCOUNT   = "account"
    COMPLAINT = "complaint"
    GENERAL   = "general"

class Urgency(str, Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


# ---------------------------------------------------------------------------
# Pydantic models — validated data objects
# ---------------------------------------------------------------------------

class IncomingEmail(BaseModel):
    id:          str
    from_address: str
    to_address:  str
    subject:     str
    body:        str
    timestamp:   str
    customer_id: Optional[str] = None

class ClassificationResult(BaseModel):
    category:             EmailCategory
    urgency:              Urgency
    confidence:           float   # 0.0 (unsure) → 1.0 (certain)
    summary:              str     # 1–2 sentences
    suggested_department: str     # e.g. "billing team"
    requires_escalation:  bool

    @field_validator("confidence")
    @classmethod
    def must_be_0_to_1(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"confidence must be 0–1, got {v}")
        return v

class OrchestratorPlan(BaseModel):
    workers_to_run: list[str]  # e.g. ["triage","summarize","draft_reply","schedule"]
    priority:       str        # "critical" | "high" | "medium" | "low"
    reasoning:      str        # plain English explanation

class EmailSummary(BaseModel):
    summary:    str        # 2–3 sentence summary
    key_points: list[str]  # bullet points
    sentiment:  str        # "positive" | "neutral" | "negative" | "urgent"

class ScheduleSuggestion(BaseModel):
    follow_up_needed: bool
    suggested_time:   Optional[str]  # ISO 8601 datetime, or None
    reason:           str


# ---------------------------------------------------------------------------
# LangGraph state — the shared dictionary flowing through every node
#
# Note the difference:
#   - The models above are Pydantic BaseModels — they VALIDATE their data
#     (e.g. confidence must be 0–1, category must be a known enum value).
#   - TriageState below is a plain TypedDict — it's just a dictionary with
#     named, typed keys. LangGraph requires the state to be a TypedDict.
#     It is NOT validated; it's only a shape hint for editors and readers.
# ---------------------------------------------------------------------------

class TriageState(TypedDict):
    # Input
    raw_email:          dict

    # Long-term memory about the sender (from the ContactStore in memory.py).
    # Filled in by mail_adapter; used by draft_reply to personalise the reply.
    contact_profile:    Optional[dict]

    # Named entities pulled from the email by spaCy (money, orgs, dates).
    # Filled in by mail_adapter; used by draft_reply as extra context.
    entities:           Optional[dict]

    # Inbound guardrail warnings (prompt-injection / PII / responsible-gambling
    # distress). Filled in by mail_adapter; a distress flag forces escalation.
    inbound_flags:      Optional[list]

    # Orchestrator — plan + intent classification from text_analysis.py
    orchestrator_plan:  Optional[dict]
    intent_result:      Optional[dict]  # IntentResult from Classifier, stored as dict

    # Triage worker — stored as a plain dict (ClassificationResult.model_dump), not the
    # Pydantic object, so the checkpointer can serialize it without custom-type warnings.
    classification:     Optional[dict]
    routing_decision:   Optional[str]

    # Summarize worker
    email_summary:      Optional[dict]

    # Long-term memory (ChromaDB)
    similar_cases:      list

    # Draft reply worker
    draft_response:     Optional[str]

    # Schedule worker
    schedule_suggestion: Optional[dict]

    # Action plan — tool calls the LLM proposes (filled BEFORE the pause, so the
    # human approves the actual outgoing actions, not just the reply text).
    planned_actions:    Optional[list]

    # Human approval
    human_decision:     Optional[str]   # "approve" | "edit" | "reject"
    human_approved:     bool
    final_response:     Optional[str]

    # Execution
    escalated:          bool
    action_executed:    bool

    # Short-term memory: the running conversation history.
    #
    # Annotated[list[BaseMessage], add_messages] is special. The second part,
    # `add_messages`, is a "reducer" — it tells LangGraph HOW to combine the
    # new value a node returns with the value already in the state.
    # Normally a returned field OVERWRITES the old one. With add_messages,
    # returned messages are APPENDED instead, so history is never lost.
    messages:           Annotated[list[BaseMessage], add_messages]

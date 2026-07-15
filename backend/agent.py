"""
agent.py
--------
LangGraph orchestration layer for the AI-First CRM HCP Module.

Pipeline:
    START -> classify_intent -> (conditional edge) -> one of:
        log_interaction        -> search_hcp_directory -> compliance_check_materials -> END
        edit_interaction       -> END
        search_hcp_directory   -> END   (when invoked standalone, e.g. "look up Dr. Smith")
        compliance_check_materials -> END (when invoked standalone)
        fetch_historical_context   -> END
        general_chat (fallback) -> END

Primary inference: Groq `gemma2-9b-it`.
Fallback / delegation: Groq `llama-3.3-70b-versatile` is used automatically whenever
gemma2-9b-it returns output that fails JSON validation, giving the harder
extraction/classification work to the larger model.
"""

import os
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv

load_dotenv()  # reads backend/.env so GROQ_API_KEY is available before the client is built

from groq import Groq
from pydantic import BaseModel, Field, ValidationError
from langgraph.graph import StateGraph, END
from sqlalchemy.orm import Session

from database import HCP, Material, Interaction

# ---------------------------------------------------------------------------
# Groq client + model routing
# ---------------------------------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not set. Create backend/.env (copy from .env.example) "
        "and put your real Groq key in it, then restart the server."
    )
groq_client = Groq(api_key=GROQ_API_KEY)

# NOTE on model choice:
# The assignment brief specifies `gemma2-9b-it` (primary) and `llama-3.3-70b-versatile`
# (fallback/delegation). Groq deprecated gemma2-9b-it in August 2025, and announced on
# June 17, 2026 that llama-3.3-70b-versatile is being retired too — both return
# `model_decommissioned` errors on current accounts. Groq's own migration guidance
# (https://console.groq.com/docs/deprecations) recommends openai/gpt-oss-20b and
# openai/gpt-oss-120b as their direct replacements, so this app uses those instead,
# preserving the same "small model first, escalate to a bigger model on failure"
# architecture the brief asks for.
PRIMARY_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"


def _call_groq(system_prompt: str, user_prompt: str, model: str) -> str:
    completion = groq_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt
                + "\n\nRespond with the JSON object ONLY. No preamble, no explanation, "
                "no questions back to the user — if information is missing, use null "
                "or an empty list for that field and return the JSON immediately.",
            },
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=800,
        response_format={"type": "json_object"},
    )
    return completion.choices[0].message.content or ""


def _extract_json(raw: str) -> Dict[str, Any]:
    """Pull the first {...} JSON object out of a model response."""
    raw = raw.strip()
    raw = re.sub(r"^```(json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output: {raw!r}")
    return json.loads(match.group(0))


def call_llm_for_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """
    Calls the primary model (gemma2-9b-it) first. If the response is not
    parseable JSON, delegates the same prompt to llama-3.3-70b-versatile.
    """
    try:
        raw = _call_groq(system_prompt, user_prompt, PRIMARY_MODEL)
        return _extract_json(raw)
    except Exception:
        raw = _call_groq(system_prompt, user_prompt, FALLBACK_MODEL)
        return _extract_json(raw)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class InteractionExtraction(BaseModel):
    """Structured fields parsed out of a free-text interaction description."""

    hcp_name: Optional[str] = None
    interaction_type: Optional[str] = Field(default="Meeting")
    interaction_date: Optional[str] = None  # ISO yyyy-mm-dd
    interaction_time: Optional[str] = None  # HH:MM 24h
    attendees: List[str] = Field(default_factory=list)
    topics_discussed: Optional[str] = None
    materials_shared: List[str] = Field(default_factory=list)  # brochures / datasheets
    samples_distributed: List[str] = Field(default_factory=list)  # physical drug samples
    customer_sentiment: Optional[Literal["positive", "neutral", "negative"]] = None
    outcomes: Optional[str] = None  # key outcomes or agreements reached
    follow_up_actions: List[str] = Field(default_factory=list)  # next steps / commitments


class InteractionEdit(BaseModel):
    """Only the keys the user explicitly asked to change are non-null."""

    hcp_name: Optional[str] = None
    interaction_type: Optional[str] = None
    interaction_date: Optional[str] = None
    interaction_time: Optional[str] = None
    attendees: Optional[List[str]] = None
    topics_discussed: Optional[str] = None
    materials_shared: Optional[List[str]] = None
    samples_distributed: Optional[List[str]] = None
    customer_sentiment: Optional[Literal["positive", "neutral", "negative"]] = None
    outcomes: Optional[str] = None
    follow_up_actions: Optional[List[str]] = None


class IntentClassification(BaseModel):
    intent: Literal[
        "log_interaction",
        "edit_interaction",
        "search_hcp_directory",
        "compliance_check_materials",
        "fetch_historical_context",
        "general_chat",
    ]


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class FormState(TypedDict, total=False):
    hcp_name: Optional[str]
    interaction_type: Optional[str]
    interaction_date: Optional[str]
    interaction_time: Optional[str]
    attendees: List[str]
    topics_discussed: Optional[str]
    materials_shared: List[str]
    samples_distributed: List[str]
    customer_sentiment: Optional[str]
    outcomes: Optional[str]
    follow_up_actions: List[str]


class AgentState(TypedDict, total=False):
    session_id: str
    user_message: str
    intent: str
    form_state: FormState
    assistant_reply: str
    tool_trace: List[str]
    hcp_lookup: Optional[Dict[str, Any]]
    compliance_results: List[Dict[str, Any]]
    history: Optional[Dict[str, Any]]


def _empty_form_state() -> FormState:
    return FormState(
        hcp_name=None,
        interaction_type="Meeting",
        interaction_date=None,
        interaction_time=None,
        attendees=[],
        topics_discussed=None,
        materials_shared=[],
        samples_distributed=[],
        customer_sentiment=None,
        outcomes=None,
        follow_up_actions=[],
    )


# ---------------------------------------------------------------------------
# Node: classify_intent
# ---------------------------------------------------------------------------

INTENT_SYSTEM_PROMPT = """You are an intent router for a pharma CRM assistant.
Classify the user's message into exactly one of:
- "log_interaction": a brand new interaction is being described for the first time
- "edit_interaction": the user is correcting/amending a field already logged (e.g. "actually change...", "the name was wrong", "no it was negative")
- "search_hcp_directory": user explicitly asks to look up / verify / validate a doctor's identity or NPI
- "compliance_check_materials": user explicitly asks whether a material/sample/brochure is approved/compliant/legal
- "fetch_historical_context": user asks about past/previous/last interaction with a doctor
- "general_chat": anything else (greetings, unrelated questions)

Respond with ONLY JSON: {"intent": "<one_of_the_above>"}"""


def classify_intent_node(state: AgentState) -> AgentState:
    result = call_llm_for_json(INTENT_SYSTEM_PROMPT, state["user_message"])
    try:
        parsed = IntentClassification(**result)
        intent = parsed.intent
    except ValidationError:
        intent = "general_chat"
    state["intent"] = intent
    state.setdefault("tool_trace", []).append(f"classify_intent -> {intent}")
    return state


def route_after_classification(state: AgentState) -> str:
    return state["intent"]


# ---------------------------------------------------------------------------
# Tool 1: log_interaction
# ---------------------------------------------------------------------------

LOG_SYSTEM_PROMPT = """You extract structured HCP (Healthcare Professional) interaction
data from a field representative's free-text note. Today's date is {today}.
Return ONLY JSON matching this shape (use null for unknown fields, [] for unknown lists):
{{
  "hcp_name": string|null,
  "interaction_type": one of ["Meeting","Call","Conference","Email","Virtual Meeting"] or null,
  "interaction_date": "YYYY-MM-DD"|null (resolve words like "today"/"yesterday" using today's date),
  "interaction_time": "HH:MM" 24-hour|null,
  "attendees": [string],
  "topics_discussed": string|null (a concise summary of what was discussed),
  "materials_shared": [string] (printed materials only: brochures, datasheets, flyers),
  "samples_distributed": [string] (physical drug/product samples handed over, distinct from printed materials),
  "customer_sentiment": one of ["positive","neutral","negative"]|null,
  "outcomes": string|null (key outcomes or agreements reached, e.g. "agreed to review trial data"),
  "follow_up_actions": [string] (concrete next steps mentioned, e.g. "send updated dosing chart")
}}"""


def log_interaction_node(state: AgentState) -> AgentState:
    today = datetime.utcnow().strftime("%Y-%m-%d")
    system_prompt = LOG_SYSTEM_PROMPT.format(today=today)
    raw = call_llm_for_json(system_prompt, state["user_message"])
    try:
        extraction = InteractionExtraction(**raw)
    except ValidationError:
        extraction = InteractionExtraction()

    # IMPORTANT: merge into the existing form state rather than starting from a
    # blank form. Any follow-up message the classifier tags as "log_interaction"
    # (as opposed to "edit_interaction") would otherwise wipe out everything
    # already collected in this session — a user adding "also shared a sample"
    # should not lose the HCP name, date, and topics captured earlier.
    form_state = dict(state.get("form_state") or _empty_form_state())
    for field, value in extraction.model_dump().items():
        if value not in (None, [], ""):
            form_state[field] = value

    state["form_state"] = form_state
    state.setdefault("tool_trace", []).append("log_interaction: parsed and merged into form")
    state["assistant_reply"] = (
        "Got it — I've logged this interaction and filled in the form on the left. "
        "I'll also verify the HCP identity and check any materials for compliance."
    )
    return state


# ---------------------------------------------------------------------------
# Tool 2: edit_interaction
# ---------------------------------------------------------------------------

EDIT_SYSTEM_PROMPT = """The user is correcting fields on an already-logged HCP interaction.
Current form state (JSON): {current_state}

Return ONLY JSON with the SAME shape as the current form state, but set a key ONLY if the
user's message explicitly asks to change it. Leave every other key as null (for scalars) or
omit it, so we know not to touch it:
{{
  "hcp_name": string|null,
  "interaction_type": string|null,
  "interaction_date": "YYYY-MM-DD"|null,
  "interaction_time": "HH:MM"|null,
  "attendees": [string]|null,
  "topics_discussed": string|null,
  "materials_shared": [string]|null,
  "samples_distributed": [string]|null,
  "customer_sentiment": one of ["positive","neutral","negative"]|null,
  "outcomes": string|null,
  "follow_up_actions": [string]|null
}}"""


def edit_interaction_node(state: AgentState) -> AgentState:
    current = state.get("form_state") or _empty_form_state()
    system_prompt = EDIT_SYSTEM_PROMPT.format(current_state=json.dumps(current))
    raw = call_llm_for_json(system_prompt, state["user_message"])
    try:
        edits = InteractionEdit(**raw)
    except ValidationError:
        edits = InteractionEdit()

    changed_fields = []
    updated = dict(current)
    for field, value in edits.model_dump().items():
        if value not in (None, [], ""):
            updated[field] = value
            changed_fields.append(field)

    state["form_state"] = updated  # type: ignore[assignment]
    state.setdefault("tool_trace", []).append(
        f"edit_interaction: updated fields {changed_fields}" if changed_fields
        else "edit_interaction: no recognizable field changes found"
    )
    if changed_fields:
        pretty = ", ".join(changed_fields)
        state["assistant_reply"] = f"Updated {pretty} on the form — everything else stays as-is."
    else:
        state["assistant_reply"] = (
            "I couldn't find a specific field to change in that message — could you name the "
            "field, e.g. \"change the sentiment to negative\"?"
        )
    return state


# ---------------------------------------------------------------------------
# Tool 3: search_hcp_directory
# ---------------------------------------------------------------------------

# Matches things like "Dr. John Reyes" or "Dr Smith" inside a full sentence, so
# that when the form doesn't yet have an hcp_name we can pull a plausible name
# out of a free-text message instead of naively using the whole sentence.
_DR_NAME_PATTERN = re.compile(r"Dr\.?\s+[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){0,2}")


def _guess_name_from_text(text: str) -> Optional[str]:
    match = _DR_NAME_PATTERN.search(text)
    return match.group(0) if match else None


def _do_hcp_search(db: Session, name: Optional[str]) -> Dict[str, Any]:
    if not name:
        return {"matched": False, "reason": "no_name_provided"}

    # Try the full provided name first (handles "Dr. John Reyes" directly).
    candidate = db.query(HCP).filter(HCP.name.ilike(f"%{name}%")).first()
    if not candidate:
        # Fall back to matching on just the last token (e.g. a surname).
        last_token = name.split()[-1]
        candidate = db.query(HCP).filter(HCP.name.ilike(f"%{last_token}%")).first()

    if candidate:
        return {
            "matched": True,
            "canonical_name": candidate.name,
            "npi_number": candidate.npi_number,
            "specialty": candidate.specialty,
            "institution": candidate.institution,
            "verified": candidate.verified,
        }
    return {"matched": False, "reason": "not_found_in_directory", "queried_name": name}


def make_search_hcp_directory_node(db: Session):
    def node(state: AgentState) -> AgentState:
        fs = state.get("form_state") or {}
        name = fs.get("hcp_name") or _guess_name_from_text(state["user_message"]) or state["user_message"]
        result = _do_hcp_search(db, name)
        state["hcp_lookup"] = result
        state.setdefault("tool_trace", []).append(f"search_hcp_directory: {result}")

        prior_reply = state.get("assistant_reply", "")
        if result.get("matched"):
            note = (
                f"Verified {result['canonical_name']} against the clinical directory "
                f"(NPI {result['npi_number']}, {result['specialty']}, {result['institution']})."
            )
            fs = state.get("form_state") or _empty_form_state()
            fs["hcp_name"] = result["canonical_name"]
            state["form_state"] = fs
        else:
            note = "I couldn't find that HCP in the directory yet — you may want to double-check the spelling."
        state["assistant_reply"] = (prior_reply + " " + note).strip()
        return state

    return node


# ---------------------------------------------------------------------------
# Tool 4: compliance_check_materials
# ---------------------------------------------------------------------------

def _do_compliance_check(db: Session, materials: List[str]) -> List[Dict[str, Any]]:
    results = []
    for mat_name in materials:
        record = db.query(Material).filter(Material.name.ilike(f"%{mat_name}%")).first()
        if record:
            results.append(
                {
                    "material": record.name,
                    "status": record.is_approved,
                    "notes": record.notes,
                }
            )
        else:
            results.append(
                {
                    "material": mat_name,
                    "status": "unknown",
                    "notes": "Not found in the approved materials catalog — flag for MLR review.",
                }
            )
    return results


def make_compliance_check_materials_node(db: Session):
    def node(state: AgentState) -> AgentState:
        fs = state.get("form_state") or {}
        materials = list(fs.get("materials_shared") or []) + list(fs.get("samples_distributed") or [])
        if not materials:
            state["compliance_results"] = []
            state.setdefault("tool_trace", []).append("compliance_check_materials: no materials to check")
            return state

        results = _do_compliance_check(db, materials)
        state["compliance_results"] = results
        state.setdefault("tool_trace", []).append(f"compliance_check_materials: {results}")

        flagged = [r for r in results if r["status"] != "approved"]
        prior_reply = state.get("assistant_reply", "")
        if flagged:
            names = ", ".join(f"{r['material']} ({r['status']})" for r in flagged)
            note = f"Heads up — these materials need review before distribution: {names}."
        else:
            note = "All shared materials are approved for field distribution."
        state["assistant_reply"] = (prior_reply + " " + note).strip()
        return state

    return node


# ---------------------------------------------------------------------------
# Tool 5: fetch_historical_context
# ---------------------------------------------------------------------------

def _do_fetch_history(db: Session, name: Optional[str]) -> Optional[Dict[str, Any]]:
    if not name:
        return None
    # Try the full provided name first, then fall back to the last token.
    last = (
        db.query(Interaction)
        .filter(Interaction.hcp_name.ilike(f"%{name}%"))
        .order_by(Interaction.created_at.desc())
        .first()
    )
    if not last:
        last_token = name.split()[-1]
        last = (
            db.query(Interaction)
            .filter(Interaction.hcp_name.ilike(f"%{last_token}%"))
            .order_by(Interaction.created_at.desc())
            .first()
        )
    if not last:
        return None
    return {
        "hcp_name": last.hcp_name,
        "interaction_date": last.interaction_date,
        "topics_discussed": last.topics_discussed,
        "customer_sentiment": last.customer_sentiment,
        "materials_shared": last.materials_shared,
        "samples_distributed": last.samples_distributed,
        "outcomes": last.outcomes,
        "follow_up_actions": last.follow_up_actions,
    }


def make_fetch_historical_context_node(db: Session):
    def node(state: AgentState) -> AgentState:
        fs = state.get("form_state") or {}
        name = fs.get("hcp_name") or _guess_name_from_text(state["user_message"]) or state["user_message"]
        history = _do_fetch_history(db, name)
        state["history"] = history
        state.setdefault("tool_trace", []).append(f"fetch_historical_context: {history}")

        if history:
            state["assistant_reply"] = (
                f"Last time, on {history['interaction_date']}, you discussed "
                f"\"{history['topics_discussed']}\" with {history['hcp_name']} — sentiment was "
                f"{history['customer_sentiment']}."
            )
        else:
            state["assistant_reply"] = "I don't see any prior logged interactions with that HCP yet."
        return state

    return node


# ---------------------------------------------------------------------------
# Fallback: general_chat
# ---------------------------------------------------------------------------

CHAT_SYSTEM_PROMPT = """You are a concise assistant embedded in a pharma field rep's CRM.
Answer briefly and steer the user back toward logging or editing an HCP interaction if relevant.
Respond with ONLY JSON: {"reply": "<your short reply>"}"""


def general_chat_node(state: AgentState) -> AgentState:
    try:
        raw = call_llm_for_json(CHAT_SYSTEM_PROMPT, state["user_message"])
        reply = raw.get("reply", "How can I help you log or edit an HCP interaction?")
    except Exception:
        reply = "How can I help you log or edit an HCP interaction?"
    state["assistant_reply"] = reply
    state.setdefault("tool_trace", []).append("general_chat: fallback response")
    return state


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph(db: Session):
    """
    Builds a fresh compiled StateGraph bound to the given DB session, so every
    tool node has direct access to persistence without global state.
    """
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent_node)
    graph.add_node("log_interaction", log_interaction_node)
    graph.add_node("edit_interaction", edit_interaction_node)
    graph.add_node("search_hcp_directory", make_search_hcp_directory_node(db))
    graph.add_node("compliance_check_materials", make_compliance_check_materials_node(db))
    graph.add_node("fetch_historical_context", make_fetch_historical_context_node(db))
    graph.add_node("general_chat", general_chat_node)

    graph.set_entry_point("classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_after_classification,
        {
            "log_interaction": "log_interaction",
            "edit_interaction": "edit_interaction",
            "search_hcp_directory": "search_hcp_directory",
            "compliance_check_materials": "compliance_check_materials",
            "fetch_historical_context": "fetch_historical_context",
            "general_chat": "general_chat",
        },
    )

    # After a fresh log, automatically pipeline into verification + compliance.
    graph.add_edge("log_interaction", "search_hcp_directory")
    graph.add_edge("search_hcp_directory", "compliance_check_materials")
    graph.add_edge("compliance_check_materials", END)

    graph.add_edge("edit_interaction", END)
    graph.add_edge("fetch_historical_context", END)
    graph.add_edge("general_chat", END)

    return graph.compile()


def run_agent_turn(db: Session, session_id: str, user_message: str, current_form_state: Optional[FormState]) -> AgentState:
    """Convenience entry point used by main.py for a single chat turn."""
    compiled = build_graph(db)
    initial_state: AgentState = {
        "session_id": session_id,
        "user_message": user_message,
        "form_state": current_form_state or _empty_form_state(),
        "tool_trace": [],
    }
    final_state = compiled.invoke(initial_state)
    return final_state

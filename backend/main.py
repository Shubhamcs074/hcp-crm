"""
main.py
-------
FastAPI application exposing the AI-First CRM HCP Module backend.

Endpoints:
    POST /api/chat                 -> run one LangGraph agent turn, returns updated form state
    POST /api/interactions         -> persist the current form state as a saved Interaction
    GET  /api/interactions/{hcp}   -> fetch prior interactions for a given HCP name
    GET  /api/chat/{session_id}    -> fetch chat history for a session
    GET  /health                   -> liveness check
"""

from typing import List, Optional

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import init_db, get_db, Interaction, ChatMessage
from agent import run_agent_turn, FormState, _empty_form_state

app = FastAPI(title="AI-First CRM — HCP Module API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str
    message: str
    current_form_state: Optional[dict] = None


class ChatResponse(BaseModel):
    session_id: str
    assistant_reply: str
    form_state: dict
    intent: str
    tool_trace: List[str]
    hcp_lookup: Optional[dict] = None
    compliance_results: Optional[list] = None
    history: Optional[dict] = None


class SaveInteractionRequest(BaseModel):
    session_id: str
    form_state: dict


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, db: Session = Depends(get_db)):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    db.add(ChatMessage(session_id=payload.session_id, role="user", content=payload.message))
    db.commit()

    result = run_agent_turn(
        db=db,
        session_id=payload.session_id,
        user_message=payload.message,
        current_form_state=payload.current_form_state or _empty_form_state(),
    )

    db.add(
        ChatMessage(
            session_id=payload.session_id,
            role="assistant",
            content=result.get("assistant_reply", ""),
            tool_name=result.get("intent"),
        )
    )
    db.commit()

    return ChatResponse(
        session_id=payload.session_id,
        assistant_reply=result.get("assistant_reply", ""),
        form_state=result.get("form_state", _empty_form_state()),
        intent=result.get("intent", "general_chat"),
        tool_trace=result.get("tool_trace", []),
        hcp_lookup=result.get("hcp_lookup"),
        compliance_results=result.get("compliance_results"),
        history=result.get("history"),
    )


@app.post("/api/interactions")
def save_interaction(payload: SaveInteractionRequest, db: Session = Depends(get_db)):
    fs = payload.form_state
    if not fs.get("hcp_name"):
        raise HTTPException(status_code=400, detail="hcp_name is required before logging")

    record = Interaction(
        hcp_name=fs.get("hcp_name"),
        interaction_type=fs.get("interaction_type") or "Meeting",
        interaction_date=fs.get("interaction_date"),
        interaction_time=fs.get("interaction_time"),
        attendees=fs.get("attendees") or [],
        topics_discussed=fs.get("topics_discussed"),
        materials_shared=fs.get("materials_shared") or [],
        samples_distributed=fs.get("samples_distributed") or [],
        customer_sentiment=fs.get("customer_sentiment"),
        outcomes=fs.get("outcomes"),
        follow_up_actions=fs.get("follow_up_actions") or [],
        session_id=payload.session_id,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {"id": record.id, "status": "saved"}


@app.get("/api/interactions/{hcp_name}")
def get_interactions(hcp_name: str, db: Session = Depends(get_db)):
    records = (
        db.query(Interaction)
        .filter(Interaction.hcp_name.ilike(f"%{hcp_name}%"))
        .order_by(Interaction.created_at.desc())
        .all()
    )
    return [
        {
            "id": r.id,
            "hcp_name": r.hcp_name,
            "interaction_type": r.interaction_type,
            "interaction_date": r.interaction_date,
            "interaction_time": r.interaction_time,
            "attendees": r.attendees,
            "topics_discussed": r.topics_discussed,
            "materials_shared": r.materials_shared,
            "samples_distributed": r.samples_distributed,
            "customer_sentiment": r.customer_sentiment,
            "outcomes": r.outcomes,
            "follow_up_actions": r.follow_up_actions,
        }
        for r in records
    ]


@app.get("/api/chat/{session_id}")
def get_chat_history(session_id: str, db: Session = Depends(get_db)):
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )
    return [
        {"role": m.role, "content": m.content, "tool_name": m.tool_name, "created_at": m.created_at.isoformat()}
        for m in messages
    ]

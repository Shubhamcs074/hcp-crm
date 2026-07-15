"""
database.py
-----------
SQLAlchemy models + engine/session setup for the AI-First CRM HCP Module.

Uses PostgreSQL by default (falls back to a local SQLite file if DATABASE_URL
is not set, purely so the project runs out-of-the-box during review without
requiring a running Postgres instance). Swap DATABASE_URL for MySQL/Postgres
in production, e.g.:

    postgresql+psycopg2://user:password@localhost:5432/hcp_crm
    mysql+pymysql://user:password@localhost:3306/hcp_crm
"""

import os
import uuid
from datetime import datetime

from sqlalchemy import (
    create_engine,
    Column,
    String,
    DateTime,
    Text,
    Enum as SAEnum,
    ForeignKey,
    JSON,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./hcp_crm.db")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)

Base = declarative_base()


def _uuid() -> str:
    return str(uuid.uuid4())


class HCP(Base):
    """Healthcare Professional master record (mimics a validated directory row)."""

    __tablename__ = "hcps"

    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False, index=True)
    npi_number = Column(String, nullable=True)
    specialty = Column(String, nullable=True)
    institution = Column(String, nullable=True)
    verified = Column(String, default="unverified")  # unverified | verified | not_found
    created_at = Column(DateTime, default=datetime.utcnow)

    interactions = relationship("Interaction", back_populates="hcp")


class Material(Base):
    """Approved (or disapproved) promotional materials / samples catalog."""

    __tablename__ = "materials"

    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False, unique=True, index=True)
    category = Column(String, nullable=True)  # brochure | sample | datasheet
    is_approved = Column(String, default="approved")  # approved | restricted | expired
    notes = Column(Text, nullable=True)


class Interaction(Base):
    """A single logged HCP interaction (the record the left-hand form represents)."""

    __tablename__ = "interactions"

    id = Column(String, primary_key=True, default=_uuid)
    hcp_id = Column(String, ForeignKey("hcps.id"), nullable=True)
    hcp_name = Column(String, nullable=False)
    interaction_type = Column(String, default="Meeting")
    interaction_date = Column(String, nullable=True)  # ISO date, e.g. 2026-07-15
    interaction_time = Column(String, nullable=True)  # e.g. 19:36
    attendees = Column(JSON, default=list)
    topics_discussed = Column(Text, nullable=True)
    materials_shared = Column(JSON, default=list)
    samples_distributed = Column(JSON, default=list)
    customer_sentiment = Column(String, nullable=True)  # positive | neutral | negative
    outcomes = Column(Text, nullable=True)
    follow_up_actions = Column(JSON, default=list)
    session_id = Column(String, index=True, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    hcp = relationship("HCP", back_populates="interactions")


class ChatMessage(Base):
    """Persisted chat turns per session, so history survives a page refresh."""

    __tablename__ = "chat_messages"

    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, index=True, nullable=False)
    role = Column(SAEnum("user", "assistant", "tool", name="chat_role"), nullable=False)
    content = Column(Text, nullable=False)
    tool_name = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db() -> None:
    """Create all tables and seed a small reference dataset."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        if db.query(HCP).count() == 0:
            db.add_all(
                [
                    HCP(
                        name="Dr. Sarah Smith",
                        npi_number="1234567890",
                        specialty="Cardiology",
                        institution="Metro General Hospital",
                        verified="verified",
                    ),
                    HCP(
                        name="Dr. John Reyes",
                        npi_number="9876543210",
                        specialty="Endocrinology",
                        institution="Lakeside Medical Center",
                        verified="verified",
                    ),
                ]
            )
        if db.query(Material).count() == 0:
            db.add_all(
                [
                    Material(name="Prodo-X Efficacy Brochure", category="brochure", is_approved="approved"),
                    Material(name="Prodo-X Sample Pack", category="sample", is_approved="approved"),
                    Material(name="CardioPlus Datasheet", category="datasheet", is_approved="approved"),
                    Material(name="CardioPlus Trial Samples (Expired Batch)", category="sample", is_approved="expired"),
                    Material(name="Off-Label Usage Flyer", category="brochure", is_approved="restricted"),
                ]
            )
        db.commit()
    finally:
        db.close()


def get_db():
    """FastAPI dependency: yields a request-scoped session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

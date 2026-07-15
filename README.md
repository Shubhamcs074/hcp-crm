# AI-First CRM — HCP Module: Log Interaction Screen

A split-screen CRM tool for pharma field representatives. The **left panel** is a
read-only "Log HCP Interaction" form; the **right panel** is a conversational AI
assistant. The rep never types into the form directly — every field is populated
by a LangGraph agent that parses natural language and dispatches the result into
the app's Redux store.

```
┌───────────────────────────┬───────────────────────────┐
│  Log HCP Interaction      │   🤖 AI Assistant          │
│  (read-only form fields)  │   (chat: "Describe          │
│  populated only by chat → │    Interaction...")        │
└───────────────────────────┴───────────────────────────┘
```

## Architecture

| Layer        | Tech                                                   |
|--------------|---------------------------------------------------------|
| Frontend     | React + Redux Toolkit + styled-components (Inter font)  |
| Backend      | Python 3.11 + FastAPI                                    |
| Orchestration| LangGraph (`StateGraph`, conditional edges)              |
| LLM          | Groq `gemma2-9b-it` (primary), `llama-3.3-70b-versatile` (fallback for delegation) |
| Database     | PostgreSQL/MySQL via SQLAlchemy (SQLite by default for zero-setup local runs) |

### Data flow

1. User types a message in the chat panel → `POST /api/chat`.
2. FastAPI hands the message + current form state to `run_agent_turn` in `agent.py`.
3. The LangGraph graph classifies **intent** with Groq, then routes via a
   conditional edge to the matching tool node.
4. The tool node mutates `form_state` (and/or reads the DB) and produces an
   `assistant_reply`.
5. FastAPI returns the updated form state; the Redux slice (`crmSlice.js`)
   writes it into the store, and React re-renders the (still read-only) form.

### The 5 LangGraph tools

| # | Tool | Trigger | What it does |
|---|------|---------|---------------|
| 1 | `log_interaction` | New interaction described | Groq extracts HCP name, type, date/time, attendees, topics, materials, and sentiment into a Pydantic schema (`InteractionExtraction`), which becomes the new form state. |
| 2 | `edit_interaction` | User corrects a prior field ("actually, change the name to Dr. John and sentiment to negative") | Groq diffs the instruction against the current form state (`InteractionEdit`), returning **only** the changed keys so everything else is preserved. |
| 3 | `search_hcp_directory` | Fires automatically after `log_interaction`, or on demand ("look up Dr. Smith") | Looks up the HCP name against a clinical directory table, resolving a canonical name + NPI number, and corrects the form field if a match is found. |
| 4 | `compliance_check_materials` | Fires automatically after `search_hcp_directory`, or on demand ("is the off-label flyer compliant?") | Cross-checks each shared material against an approved-materials catalog (`approved` / `restricted` / `expired` / `unknown`) and surfaces anything that needs MLR review. |
| 5 | `fetch_historical_context` | "What did we discuss with Dr. Smith last time?" | Pulls the most recent prior `Interaction` row for that HCP so the rep has context walking into the call. |

The graph pipeline for a brand-new log looks like:

```
classify_intent --(log_interaction)--> log_interaction
                                             │
                                             ▼
                                  search_hcp_directory
                                             │
                                             ▼
                                compliance_check_materials
                                             │
                                             ▼
                                            END
```

`edit_interaction`, standalone `search_hcp_directory` / `compliance_check_materials`
calls, and `fetch_historical_context` each route directly from `classify_intent` to
their own node and then to `END`. A `general_chat` fallback node handles anything
that isn't a CRM action.

### Why Groq's two models

`gemma2-9b-it` is used for every extraction/classification call because it's fast
and cheap. If its JSON output ever fails validation (`_extract_json` /
`ValidationError`), `call_llm_for_json` automatically re-issues the same prompt to
`llama-3.3-70b-versatile` — a simple delegation strategy that trades latency for
reliability only when needed.

### Form fields

The left panel mirrors the reference design exactly: HCP Name, Interaction Type,
Date, Time, Attendees, Topics Discussed, **Materials Shared** (brochures/datasheets)
and **Samples Distributed** (physical drug samples) as two separate lists,
**Observed/Inferred HCP Sentiment** as a positive/neutral/negative radio row with
emojis, **Outcomes** (key outcomes or agreements), and **Follow-up Actions**. All
of these are extracted by `log_interaction` / amended by `edit_interaction` and
persisted on `Interaction` in `database.py`.

## Project structure

```
backend/
  database.py     # SQLAlchemy models: HCP, Material, Interaction, ChatMessage
  agent.py         # TypedDict state, Pydantic schemas, 5 tools, compiled StateGraph
  main.py          # FastAPI routes: /api/chat, /api/interactions, /api/chat/{id}
  requirements.txt
  .env.example
frontend/
  src/
    store/
      crmSlice.js  # Redux Toolkit slice + async thunks calling the backend
      store.js
    App.jsx        # Split-screen UI: read-only form + chat panel
    main.jsx
  index.html
  package.json
  vite.config.js
  .env.example
```

## Running locally

### Backend

```bash
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your real GROQ_API_KEY
uvicorn main:app --reload --port 8000
```

By default this uses a local `hcp_crm.db` SQLite file so you can run it with zero
external services. To use Postgres or MySQL instead, set `DATABASE_URL` in `.env`
(examples are in `.env.example`) — the SQLAlchemy models work unchanged against
either engine.

### Frontend

```bash
cd frontend
npm install
cp .env.example .env        # points VITE_API_BASE at the backend
npm run dev
```

Open `http://localhost:5173`. Type something like:

> "Met with Dr. Smith today, discussed Prodo-X efficacy, sentiment was positive, shared the Prodo-X brochure and sample pack."

The form on the left fills in automatically, the HCP gets verified against the
directory, and the materials get a compliance badge. Then try:

> "Actually, the sentiment was negative and the name was Dr. John."

Only those two fields change — the rest of the form stays intact.

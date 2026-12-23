# SayItRight

**SayItRight** is a full-stack AI speech intelligence and closed-loop TTS verification platform built around Gradium voice APIs. It detects domains, scores token-level mispronunciation risk, normalizes messy structured text (currencies, dates, prescriptions, math, IDs, CLI code), enriches terminology with a Hybrid BM25 + TF-IDF RAG glossary, synthesizes speech through Gradium, verifies round-trip ASR fidelity (WER, Normalized WER, CER, Critical Entity Preservation), and self-corrects when critical entities drop.

---

## Key Features

- **ML Domain & Token Risk Engine (`src/ml_domain_classifier.py`, `src/ml_risk_scorer.py`)**
  - Supervised domain classification across 7 domains (`finance_bank`, `medical_rx`, `travel_booking`, `names_places`, `math_ml_paper`, `code_cli_api`, `general_mixed`) with confidence & top-k probabilities.
  - Logistic regression + contextual feature scoring per token (`high`, `medium`, `low` risk + human-readable reasons).
- **Locale-Aware NLP Normalizer (`src/nlp_normalizer.py`)**
  - Handles `en-IN` and `en-US` date formats (`DD/MM/YYYY` vs. `MM/DD/YYYY`), Indian & US currencies (`₹12,500 Dr.`, `$40.70`), medical shorthand (`Tab.`, `mg`, `BD`), IDs/codes, inline math (`L(θ)`), and CLI/code tokens.
  - Produces normalized spoken scripts, SSML with domain-profile breaks/prosody, phonetic TTS scripts, and tracked `critical_entities`.
- **Hybrid RAG Pronunciation Glossary (`src/rag_glossary.py`)**
  - Combines BM25 + character/word TF-IDF retrieval over built-in domain glossaries (`data/glossaries.json`) and persistent user-defined custom entries stored in SQLite.
  - Automatic index rebuild whenever custom entries are added, edited, or deleted. Built-in entries are protected (`403 Forbidden`), and duplicate custom terms are rejected (`409 Conflict`).
- **Closed-Loop Gradium Voice & Evaluation Studio (`src/gradium_pipeline.py`, `src/ml_evaluator.py`)**
  - Optional Raw-vs-Enhanced A/B TTS + ASR round-trip comparison via Gradium REST endpoints (`us` / `eu`).
  - Computes Raw WER, Normalized WER, CER, Entity Preservation, and Failed Entities, with automatic retry (`synthesize_with_retry_detailed`) selecting the stronger attempt.
  - Strict server-side key isolation: `GRADIUM_API_KEY` is never exposed to the browser, and live API calls only execute when explicitly triggered by the user.
- **Persistent SQLite History & Modern Web UI (`backend/`, `frontend/`)**
  - React + TypeScript + Vite + Tailwind CSS interface with 4 simple views (**Home**, **My Pronunciations**, **History**, and **Help**) plus collapsible advanced details.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite + Tailwind UI<br/>(frontend/src)"] -->|"/api/* proxy / CORS"| API["FastAPI Backend<br/>(backend/routes.py)"]
    API -->|"Singleton Lifespan"| PS["PipelineService<br/>(ML + NLP + Hybrid RAG)"]
    API -->|"Live Speech Only"| GS["GradiumService<br/>(TTS + ASR + Retry + Eval)"]
    PS --> CORE["Existing ML/NLP Core<br/>(src/*)"]
    GS --> GRAD["Gradium REST API<br/>(Server-Side GRADIUM_API_KEY)"]
    PS --> DB[("SQLite Database<br/>(artifacts/sayitright.db)")]
    GS --> DB
    GS --> WAV[("WAV Storage<br/>(artifacts/audio_runs/)")]
```

### Repository Structure

```text
SayItRight/
├── backend/                    # FastAPI modular backend
│   ├── config.py               # Environment & path configuration
│   ├── database.py             # SQLite manager (custom glossary & history)
│   ├── main.py                 # App factory + single-startup lifespan
│   ├── models.py               # Typed persistence dataclasses
│   ├── routes.py               # /api/* REST endpoints
│   ├── schemas.py              # Pydantic v2 request/response schemas
│   └── services/
│       ├── pipeline_service.py # Singleton SayItRightPipeline + RAG sync
│       └── gradium_service.py  # Gradium TTS/ASR + round-trip eval + WAV store
├── frontend/                   # React + TypeScript + Vite + Tailwind frontend
│   ├── src/api/client.ts       # Centralized typed HTTP client
│   ├── src/types/sayitright.ts # Shared API TypeScript interfaces
│   ├── src/pages/              # Home, PronunciationsPage, HistoryPage, HelpPage
│   └── vite.config.ts          # Dev server + /api proxy to 127.0.0.1:8000
├── src/                        # Core ML, NLP, Hybrid RAG, Evaluator & Gradium pipeline
├── data/                       # Training corpus, glossaries.json, passages.jsonl
├── notebooks/                  # Part 1, Part 2, and Part 3 interactive notebooks
├── tests/                      # Automated unit & API integration tests (pytest)
├── sayitright_main.py          # Standalone CLI runner
├── .env.example                # Environment variable template (safe to commit)
└── requirements.txt            # Python dependencies
```

---

## Screenshots

> Add captured screenshots to `docs/screenshots/` and replace the placeholders below before publishing.

| Home (Text Input & Results) | Optional Expandable Details |
| --- | --- |
| `![Home](docs/screenshots/home.png)` | `![More Details](docs/screenshots/details.png)` |

| My Pronunciations | History |
| --- | --- |
| `![My Pronunciations](docs/screenshots/pronunciations.png)` | `![History](docs/screenshots/history.png)` |

| Help & Examples | |
| --- | --- |
| `![Help](docs/screenshots/help.png)` | |

---

## Setup Instructions

### Prerequisites

- **Python** `3.10+` (verified on Python `3.14.5`)
- **Node.js** `18+` and **npm**
- A **Gradium API key** (optional for ML/NLP text analysis & glossary CRUD; required only for live speech synthesis & ASR verification)

### 1. Environment Configuration

Copy `.env.example` to `.env` in the repository root and set your server-side API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GRADIUM_API_KEY=your_real_gradium_key_here
SAYITRIGHT_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

> `.env`, `artifacts/`, `*.db`, and `*.wav` are excluded in `.gitignore` so credentials, local databases, and generated audio are never committed.

### 2. Backend Setup (from Repository Root)

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Frontend Setup

```bash
cd frontend
npm install
cd ..
```

---

## Running Locally

Open two terminals from the repository root:

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**

```powershell
# Windows
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

```bash
# macOS / Linux
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`):**

```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000`, so opening `http://127.0.0.1:5173` connects the entire application cleanly.

---

## Running Tests & Builds

**Backend & Core ML/NLP/Gradium Tests (Gradium HTTP calls are mocked):**

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

**Frontend TypeScript Check & Production Build:**

```bash
cd frontend
npm run typecheck
npm run build
```

---

## Deployment Configuration

- **Backend (FastAPI + Uvicorn):**
  - Serve `backend.main:app` with multiple workers only if SQLite is mounted safely, or run a single worker (`uvicorn backend.main:app --host 0.0.0.0 --port 8000`) since `SayItRightPipeline` initializes once in process memory during lifespan startup and `artifacts/sayitright.db` uses an in-process thread lock.
  - Inject `GRADIUM_API_KEY` and `SAYITRIGHT_CORS_ORIGINS` as platform environment secrets (never prefixed with `VITE_`).
  - Mount a persistent volume at `artifacts/` if deploying inside containers so `sayitright.db` and `audio_runs/*.wav` survive container restarts.
- **Frontend (Static Bundle):**
  - Build static assets via `cd frontend && npm run build` (outputs to `frontend/dist/`).
  - Configure your reverse proxy (Nginx, Caddy, etc.) to serve `frontend/dist/` and forward `/api/*` to the FastAPI backend so all API requests remain same-origin without exposing backend secrets.

---

## API Documentation

Interactive OpenAPI docs are available when running the backend at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health, pipeline readiness, Gradium key status (boolean only), and domain/glossary counts. |
| `POST` | `/api/analyze` | Run ML domain classification, token risk scoring, NLP normalization, Hybrid RAG hints, SSML/TTS script generation; persists history when `save_history=true`. |
| `GET` | `/api/examples` | Return benchmark passages and sample conversation turns from `data/`. |
| `GET` | `/api/glossary` | List glossary entries (`?domain=`, `?source=built_in\|user_custom`, `?q=`). |
| `POST` | `/api/glossary` | Create a persistent custom pronunciation entry and rebuild RAG indexes (`409` on duplicate term). |
| `PUT` | `/api/glossary/{entry_id}` | Update a custom pronunciation entry (`403` on built-in entries, `409` on term collision). |
| `DELETE` | `/api/glossary/{entry_id}` | Delete a custom pronunciation entry (`403` on built-in entries). |
| `POST` | `/api/synthesize` | Run live Gradium TTS/ASR round-trip (optional raw A/B + retry) and save WAVs & metrics (`503` if no API key). |
| `GET` | `/api/history` | List persisted `analyze` and `synthesize` sessions (`?limit=`, `?mode=`). |
| `GET` | `/api/history/{run_id}` | Fetch details for a single persisted session. |
| `DELETE` | `/api/history/{run_id}` | Delete a persisted session and any stored WAV files. |
| `GET` | `/api/runs` | List synthesis/analysis runs (`?limit=`, `?mode=`). |
| `GET` | `/api/audio/{run_id}/{kind}` | Stream stored WAV audio (`kind` = `enhanced` or `raw`). |

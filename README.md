# Devashish Bose — Portfolio AI Chatbot

A production-oriented RAG chatbot that answers questions about Devashish Bose using a curated portfolio knowledge base. Built with FastAPI, LangChain, ChromaDB, and FastEmbed, with dual-provider LLM support (Groq + OpenRouter) and automatic failover.

## Overview

This is the backend API for [Devashish Bose's portfolio chatbot](https://devashishportfolio-steel.vercel.app). It retrieves relevant context from a 41-chunk knowledge base using semantic search, then generates grounded responses via LLM with Server-Sent Events (SSE) streaming.

Key capabilities:
- **RAG pipeline** with section-aware chunking and deterministic document IDs
- **Dual LLM providers** — Groq (primary) with OpenRouter failover
- **SSE streaming** for real-time response delivery
- **Response caching** with version-safe cache keys
- **Production security** — rate limiting, input validation, CORS, security headers, sanitized errors

## Architecture

```
Next.js Frontend (Vercel)
        ↓
FastAPI Backend (Render)
        ↓
Input Validation + Rate Limiting
        ↓
ChromaDB Retrieval (k=4)
        ↓
Relevant Context (41 chunks, FastEmbed)
        ↓
Primary LLM (Groq)
        ↓
On failure → OpenRouter Failover
        ↓
SSE Streaming Response
        ↓
Frontend
```

## Tech Stack

### Backend
- **Framework**: [FastAPI](https://fastapi.tiangolo.com/) with Starlette middleware
- **Orchestration**: [LangChain](https://www.langchain.com/) (LCEL pipeline)
- **Embeddings**: [FastEmbed](https://github.com/qdrant/fastembed) — `BAAI/bge-small-en-v1.5` (ONNX, 384-dim)
- **Vector Store**: [ChromaDB](https://www.trychroma.com/) (local persistent)
- **Validation**: Pydantic v2

### LLM Providers
- **Primary**: Groq — `openai/gpt-oss-20b`
- **Failover**: OpenRouter — `qwen/qwen-2.5-7b-instruct`

### Frontend (separate repository)
- Next.js, React, TypeScript, Tailwind CSS
- Deployed on Vercel

## Knowledge Base

Source files in `data/`:

| File | Description |
|------|-------------|
| `data/background.txt` | About Devashish, career transition, certifications, leadership |
| `data/projects.txt` | Overview + 15 projects with descriptions, tech stacks, architecture |
| `data/resume.txt` | Professional summary, education, work experience, skills |

The ingestion pipeline (`ingest.py`) uses section-aware chunking to produce **41 semantic chunks** with:
- Deterministic IDs (content hash + source + section)
- Rich metadata (source, section, topic, project name)
- No empty or header-only chunks
- FastEmbed `BAAI/bge-small-en-v1.5` embeddings (384-dim ONNX)

Current knowledge base version: `41_e16b7902`

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` / `HEAD` | `/` | Health check — returns status, provider, model |
| `POST` | `/chat` | Send a message, get a complete RAG response |
| `POST` | `/chat/stream` | Send a message, receive SSE streaming response |

### POST /chat

**Request:**
```json
{
  "message": "What projects has Devashish built?"
}
```

**Response:**
```json
{
  "response": "Devashish has built 10+ projects spanning AI, data science, full-stack development, and IoT..."
}
```

### POST /chat/stream

Uses **Server-Sent Events (SSE)** for real-time streaming. Events:

| Event | Description |
|-------|-------------|
| `start` | Stream metadata (provider, model, request_id, attempt) |
| `chunk` | Text fragment of the response |
| `done` | Stream complete with timing metrics |
| `error` | Error with sanitized message |

## Local Setup

### Prerequisites
- Python 3.10+
- A Groq API key and/or OpenRouter API key

### Windows

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment
copy .env.example .env
# Edit .env and add your API keys

# 4. Start the server
uvicorn main:app --reload
```

### macOS / Linux

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment
cp .env.example .env
# Edit .env and add your API keys

# 4. Start the server
uvicorn main:app --reload
```

Server runs at `http://localhost:8000`. Test with:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Who is Devashish?"}'
```

> **Note:** The `chroma_db/` directory is pre-built and committed. You do NOT need to run `python ingest.py` unless you modify the knowledge base source files in `data/`. Running `ingest.py` will back up the existing database before rebuilding.

## Environment Variables

Copy `.env.example` to `.env` and fill in your API keys:

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | Primary LLM provider (`groq` or `openrouter`) | `openrouter` |
| `GROQ_API_KEY` | Groq API key | — |
| `GROQ_MODEL` | Groq model name | `openai/gpt-oss-20b` |
| `OPENROUTER_API_KEY` | OpenRouter API key | — |
| `OPENROUTER_MODEL` | OpenRouter model name | `qwen/qwen-2.5-7b-instruct` |
| `MAX_QUERY_LENGTH` | Maximum input characters | `4000` |
| `RATE_LIMIT_REQUESTS` | Requests per window | `100` |
| `RATE_LIMIT_WINDOW_SECONDS` | Rate limit window (seconds) | `60` |
| `ENV` | Environment (`production` / `development`) | `production` |
| `ENABLE_DOCS` | Enable `/docs` in production | `false` |

> **⚠️ Security:**
> - `.env` must **never** be committed to git
> - API keys must be stored in environment variables
> - For Render deployment, set secrets in Render's Environment Variables dashboard

## Render Deployment

This application is deployed on [Render](https://render.com) as a Web Service.

### Configuration

| Setting | Value |
|---------|-------|
| **Repository** | `devashish588/devashish-portfolio-backend` |
| **Branch** | `main` |
| **Runtime** | Python |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `uvicorn main:app --host 0.0.0.0 --port $PORT` |

### Required Environment Variables on Render

Set these in the Render dashboard (Environment → Environment Variables):
- `LLM_PROVIDER`
- `GROQ_API_KEY`
- `GROQ_MODEL`
- `OPENROUTER_API_KEY` (for failover)
- `OPENROUTER_MODEL` (for failover)

> **Note:** The `chroma_db/` directory is committed to git so the Render deployment has access to the pre-built vector store without needing to run ingestion at deploy time.

## Security

| Feature | Implementation |
|---------|---------------|
| **Secret protection** | `.env` gitignored, no secrets in source code |
| **CORS** | Restricted to `localhost:3000`, `devashishportfolio-steel.vercel.app`, and the legacy `devashish-bose.netlify.app` |
| **Rate limiting** | In-memory, configurable requests per window |
| **Input validation** | Pydantic validators + explicit length checks |
| **Request-size protection** | 16KB body size limit via Starlette middleware |
| **Security headers** | `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy` |
| **Sanitized errors** | No stack traces or internal details exposed to clients |
| **Docs disabled** | `/docs`, `/redoc`, `/openapi.json` disabled in production |
| **Frontend secrets** | No backend API keys exposed via `NEXT_PUBLIC_*` variables |

## Performance

Validated approximate measurements (not guaranteed production SLAs):

| Metric | Value |
|--------|-------|
| Recall@4 | 100% |
| Zero-relevant@4 | 0% |
| Typical Groq response | ~640–700ms |
| TTFB (streaming) | ~238–250ms |
| Knowledge base | 41 chunks, KB `41_e16b7902` |

## Project Structure

```
devashish-portfolio-backend/
├── data/                          # Knowledge base source files
│   ├── background.txt             # About, career, certifications
│   ├── projects.txt               # Overview + 15 projects
│   └── resume.txt                 # Professional resume
├── chroma_db/                     # Pre-built ChromaDB vector store (tracked)
├── main.py                        # FastAPI server — RAG pipeline, endpoints, security
├── ingest.py                      # Knowledge base ingestion with section-aware chunking
├── validate_knowledge_base.py     # Pre-ingestion data validation
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── .gitignore
└── README.md
```

## License

Private repository.

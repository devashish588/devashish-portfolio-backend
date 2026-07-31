# Devashish Bose — Portfolio Chatbot Backend

RAG-powered chatbot backend for [Devashish Bose's portfolio](https://devashish-bose.netlify.app). Uses Groq (llama-3.1-8b-instant) for fast, free LLM generation and HuggingFace (sentence-transformers/all-MiniLM-L6-v2) for free embeddings. Zero OpenAI costs.

## Tech Stack

- **Framework**: FastAPI
- **LLM**: Groq (llama-3.1-8b-instant)
- **Embeddings**: HuggingFace (all-MiniLM-L6-v2)
- **Vector Store**: ChromaDB (local)
- **Orchestration**: LangChain

## Local Setup

```bash
# 1. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# 4. Ingest knowledge base (run once)
python ingest.py

# 5. Start the server
uvicorn main:app --reload
```

Server runs at `http://localhost:8000`. Test with:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Who is Devashish?"}'
```

## Deploy to Render

1. Push this repo to GitHub (including the `chroma_db/` folder)
2. Create a **Web Service** on [Render](https://render.com)
3. Connect your GitHub repo
4. Settings:
   - **Runtime**: Python
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add environment variable: `GROQ_API_KEY` = your key
6. Deploy!

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| POST | `/chat` | Send a message, get a RAG-powered response |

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
  "response": "Devashish has built 12+ projects spanning AI, data science, full-stack development, and IoT..."
}
```

## Knowledge Base

Add or edit `.txt` files in the `./data/` folder, then re-run `python ingest.py` to update the vector store.

## Project Structure

```
devashish-portfolio-backend/
├── data/                    # Knowledge base .txt files
│   ├── resume.txt
│   ├── projects.txt
│   └── background.txt
├── chroma_db/               # Generated vector store (after ingestion)
├── ingest.py                # One-time ingestion script
├── main.py                  # FastAPI server
├── requirements.txt
├── .env                     # Your API keys (gitignored)
├── .env.example
├── .gitignore
└── README.md
```

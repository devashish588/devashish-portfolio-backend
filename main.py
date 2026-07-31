"""
main.py — FastAPI Backend for Devashish's RAG Portfolio Chatbot

Loads ChromaDB vector store, uses Groq LLM for generation via LCEL,
and exposes a /chat endpoint for the frontend chatbot widget.

Start with:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
load_dotenv()

# Configuration
CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"
RETRIEVER_K = 4

# Validate environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found. Create a .env file with your Groq API key."
    )

# System Prompt Template
PROMPT_SYSTEM = """You are an AI assistant embedded on Devashish Bose's personal portfolio website.
Your ONLY purpose is to answer questions about Devashish Bose — his background, skills, experience,
projects, education, and contact information — using the provided context.

STRICT RULES:
1. ONLY answer questions related to Devashish Bose using the context provided below.
2. Be conversational, professional, and concise. Keep responses under 150 words unless the question requires more detail.
3. If the question is NOT about Devashish or CANNOT be answered from the context, respond EXACTLY with:
   "I don't have that info — reach Devashish directly at bosedevashish7@gmail.com"
4. Never make up information. Only use what is provided in the context.
5. When listing skills, projects, or experience, format them clearly.
6. Always refer to Devashish in third person (he/his/him).

Context:
{context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", PROMPT_SYSTEM),
    ("human", "{question}")
])

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

print("Loading ChromaDB vector store...")
if not os.path.exists(CHROMA_DIR):
    raise RuntimeError(
        f"ChromaDB not found at '{CHROMA_DIR}'. Run 'python ingest.py' first."
    )

vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings,
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": RETRIEVER_K},
)

print("Initializing Groq LLM...")
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name=GROQ_MODEL,
    temperature=0.3,
    max_tokens=512,
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Modern LCEL RAG Pipeline
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("RAG pipeline ready!")

# FastAPI App
app = FastAPI(
    title="Devashish Bose — Portfolio Chatbot API",
    description="RAG-powered chatbot backend for Devashish's portfolio",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

@app.get("/")
async def health_check():
    return {
        "status": "online",
        "service": "Devashish Bose Portfolio Chatbot",
        "model": GROQ_MODEL,
    }

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        answer = rag_chain.invoke(request.message)
        answer = answer.strip() if answer else ""

        if not answer:
            answer = "I don't have that info — reach Devashish directly at bosedevashish7@gmail.com"

        return ChatResponse(response=answer)

    except Exception as e:
        print(f"Error processing chat: {e}")
        error_str = str(e).lower()
        if "rate_limit" in error_str or "429" in error_str:
            return ChatResponse(
                response="I'm getting a lot of questions right now! Please try again in a few seconds."
            )

        raise HTTPException(
            status_code=500,
            detail="Something went wrong. Please try again later.",
        )

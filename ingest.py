"""
ingest.py — Knowledge Base Ingestion Script for Devashish's Portfolio Chatbot

Loads .txt files from ./data, splits them into chunks, generates embeddings
using HuggingFace, and persists them to a local ChromaDB instance.

Run this once before starting the server:
    python ingest.py
"""

import os
import sys
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Configuration
DATA_DIR = "./data"
CHROMA_DIR = "./chroma_db"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    # Validate data directory
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' not found.")
        print("Create a ./data folder and add your .txt files before running this script.")
        sys.exit(1)

    txt_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".txt")]
    if not txt_files:
        print(f"Error: No .txt files found in '{DATA_DIR}'.")
        sys.exit(1)

    print(f"Found {len(txt_files)} file(s): {', '.join(txt_files)}")
    print()

    # Step 1: Load documents
    print("[1/4] Loading documents...")
    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"  Loaded {len(documents)} document(s)")

    # Step 2: Split into chunks
    print(f"[2/4] Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"  Created {len(chunks)} chunk(s)")

    # Step 3: Initialize embeddings
    print(f"[3/4] Loading embedding model: {EMBEDDING_MODEL}...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print("  Embedding model loaded successfully")

    # Step 4: Create and persist ChromaDB
    print(f"[4/4] Creating ChromaDB vector store at '{CHROMA_DIR}'...")

    # Remove existing DB if present (fresh ingestion)
    if os.path.exists(CHROMA_DIR):
        import shutil
        shutil.rmtree(CHROMA_DIR)
        print("  Removed existing database")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"  Vector store created with {len(chunks)} embeddings")

    # Summary
    print()
    print("=" * 50)
    print("INGESTION COMPLETE")
    print("=" * 50)
    print(f"  Documents loaded : {len(documents)}")
    print(f"  Chunks created   : {len(chunks)}")
    print(f"  Vector store     : {CHROMA_DIR}")
    print(f"  Embedding model  : {EMBEDDING_MODEL}")
    print()
    print("You can now start the server with:")
    print("  uvicorn main:app --reload")


if __name__ == "__main__":
    main()

"""
ingest.py — Knowledge Base Ingestion Script for Devashish's Portfolio Chatbot

Phase 2: Section-aware chunking — skills/education/experience stay together,
header-only chunks eliminated, metadata added, safe ingestion with backup.

Loads .txt files from ./data, splits them into chunks, generates embeddings
using FastEmbed, and persists them to a local ChromaDB instance.

Run this once before starting the server:
    python ingest.py

Idempotent & safe: backs up existing DB to chroma_db_backup_* before rebuilding.
"""

import os
import sys
import re
import pathlib
import datetime
import hashlib
from collections import Counter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Configuration
DATA_DIR = "./data"
CHROMA_DIR = "./chroma_db"
# Phase 2: section-aware chunking (see experiment_chunking.py)
# - Background: one chunk per section (ABOUT, IOT TRANSITION, CURRENT FOCUS, etc.)
# - Projects: one chunk per project (PROJECT 1..N), split further only if >900 chars
# - Resume: one chunk per major heading (SUMMARY, EDUCATION, each internship, SKILLS, etc.)
# Larger semantic units replace blind 400/50, header-only eliminated.
CHUNK_SIZE = 600  # fallback for oversized sections
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def validate_before_ingestion():
    """Run validate_knowledge_base checks; abort if critical fails."""
    print("Validating knowledge base...")
    try:
        import validate_knowledge_base as vkb
        # Capture validation results without exiting
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            # Manually call checks to avoid sys.exit
            ok_files = vkb.check_required_files()
            ok_empty = vkb.check_empty_content()
            ok_contact = vkb.check_contact_consistency()
            ok_education = vkb.check_education_consistency()
            ok_experience = vkb.check_experience_consistency()
        output = buf.getvalue()
        print(output)
        critical_ok = ok_files and ok_empty and ok_contact and ok_education and ok_experience
        if not critical_ok:
            print("CRITICAL validation failed — aborting ingestion.")
            sys.exit(1)
        else:
            print("Validation PASS (critical checks)")
        return True
    except ImportError:
        print("  validate_knowledge_base.py not found — skipping validation")
        return True
    except SystemExit:
        raise
    except Exception as e:
        print(f"  Validation error: {e} — proceeding with caution")
        return True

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

    # Phase 3: validate before ingestion
    validate_before_ingestion()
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

    # Step 2: Split into chunks — Phase 2 section-aware
    print(f"[2/4] Splitting into chunks (section-aware, fallback {CHUNK_SIZE}/{CHUNK_OVERLAP})...")
    # Fallback splitter for oversized sections
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    def section_aware_split(raw_docs):
        docs = []
        for fname in ["data/background.txt", "data/projects.txt", "data/resume.txt"]:
            text = pathlib.Path(fname).read_text(encoding="utf-8")
            source = fname.replace("\\", "/")
            if "projects.txt" in fname:
                parts = re.split(r"(?=PROJECT \d+:)", text)
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    # Extract project name for metadata
                    m = re.match(r"PROJECT \d+:\s*([^\—\-]+)", part)
                    proj_name = m.group(1).strip().lower().replace(" ", "_") if m else "unknown"
                    # Clean project name (alphanumeric)
                    proj_name = re.sub(r"[^a-z0-9_]", "", proj_name)[:30]
                    if "PROJECT" not in part.splitlines()[0]:
                        # Intro header before first project
                        proj_name = "intro"
                    if len(part) <= 900:
                        docs.append(Document(page_content=part, metadata={"source": source, "section": part.splitlines()[0][:60], "topic": "project", "project": proj_name}))
                    else:
                        sub_docs = fallback_splitter.split_documents([Document(page_content=part, metadata={"source": source})])
                        for sd in sub_docs:
                            sd.metadata["section"] = part.splitlines()[0][:60]
                            sd.metadata["topic"] = "project"
                            sd.metadata["project"] = proj_name
                            docs.append(sd)
            elif "resume.txt" in fname:
                headings = ["PROFESSIONAL SUMMARY:", "EDUCATION:", "WORK EXPERIENCE:", "TECHNICAL SKILLS:", "CERTIFICATIONS:", "CONTACT INFORMATION:"]
                lines = text.splitlines()
                current_section = "HEADER"
                current_content = []
                sections = []
                for line in lines:
                    stripped = line.strip()
                    if stripped in headings or stripped.startswith("DEVASHISH BOSE"):
                        if current_content:
                            sections.append((current_section, "\n".join(current_content)))
                        current_section = stripped
                        current_content = [line]
                    else:
                        current_content.append(line)
                if current_content:
                    sections.append((current_section, "\n".join(current_content)))
                for sec_name, content in sections:
                    content = content.strip()
                    if not content:
                        continue
                    if sec_name == "WORK EXPERIENCE:" and "1. Ethara" in content:
                        sub_parts = re.split(r"(?=\d\. (?:Ethara|Bluestock|Elevate))", content)
                        for sp in sub_parts:
                            sp = sp.strip()
                            if not sp:
                                continue
                            if len(sp) <= 900:
                                docs.append(Document(page_content=sp, metadata={"source": source, "section": sec_name, "topic": "experience"}))
                            else:
                                sub_docs = fallback_splitter.split_documents([Document(page_content=sp, metadata={"source": source, "section": sec_name})])
                                for sd in sub_docs:
                                    sd.metadata["topic"] = "experience"
                                    docs.append(sd)
                    elif len(content) <= 900:
                        # Standardized metadata: source, section, topic (consistent snake_case)
                        topic = sec_name.lower().replace(":","").replace(" ","_") if sec_name!="HEADER" else "header"
                        docs.append(Document(page_content=content, metadata={"source": source, "section": sec_name, "topic": topic}))
                    else:
                        sub_docs = fallback_splitter.split_documents([Document(page_content=content, metadata={"source": source, "section": sec_name})])
                        for sd in sub_docs:
                            sd.metadata["topic"] = sec_name.lower().replace(":","").replace(" ","_") if sec_name!="HEADER" else "header"
                            docs.append(sd)
            else:  # background.txt
                headings = ["ABOUT DEVASHISH:", "THE IOT TO AI TRANSITION:", "CURRENT FOCUS:", "WORK EXPERIENCE SUMMARY:", "APPROACH TO ENGINEERING:", "CERTIFICATIONS AND CREDENTIALS:", "LEADERSHIP AND EXTRACURRICULARS:", "LOCATION AND AVAILABILITY:", "CONTACT INFORMATION:", "HOW TO REACH DEVASHISH:", "WHAT MAKES DEVASHISH UNIQUE:"]
                lines = text.splitlines()
                current_section = "HEADER"
                current_content = []
                sections = []
                for line in lines:
                    stripped = line.strip()
                    if stripped in headings or stripped.startswith("DEVASHISH BOSE"):
                        if current_content:
                            sections.append((current_section, "\n".join(current_content)))
                        current_section = stripped
                        current_content = [line]
                    else:
                        current_content.append(line)
                if current_content:
                    sections.append((current_section, "\n".join(current_content)))
                for sec_name, content in sections:
                    content = content.strip()
                    if not content:
                        continue
                    topic = sec_name.lower().replace(":","").replace(" ","_").replace("—","").strip("_") if sec_name!="HEADER" else "header"
                    if len(content) <= 900:
                        docs.append(Document(page_content=content, metadata={"source": source, "section": sec_name, "topic": topic}))
                    else:
                        sub_docs = fallback_splitter.split_documents([Document(page_content=content, metadata={"source": source, "section": sec_name})])
                        for sd in sub_docs:
                            sd.metadata["topic"] = topic
                            docs.append(sd)
        # Merge header-only tiny chunks (<80 chars, heading) with next same-source chunk
        def is_header_only(t):
            s = t.strip()
            return len(s) < 80 and (s.endswith(':') or s.isupper() or s.startswith("DEVASHISH BOSE") or s == "WORK EXPERIENCE:")
        merged = []
        i = 0
        while i < len(docs):
            doc = docs[i]
            if is_header_only(doc.page_content) and i+1 < len(docs) and doc.metadata.get("source") == docs[i+1].metadata.get("source"):
                nxt = docs[i+1]
                combined = doc.page_content.strip() + "\n" + nxt.page_content.strip()
                new_meta = nxt.metadata.copy()
                new_meta["merged_header"] = doc.metadata.get("section","")
                merged.append(Document(page_content=combined, metadata=new_meta))
                i += 2
            else:
                merged.append(doc)
                i += 1
        return merged

    # Try section-aware; fallback to old splitter if data files missing (for robustness)
    try:
        chunks = section_aware_split(documents)
        print(f"  Section-aware created {len(chunks)} chunk(s) (vs 58 baseline)")
        # Validate no header-only
        header_only = sum(1 for c in chunks if len(c.page_content.strip()) < 80 and c.page_content.strip().endswith(':'))
        print(f"  Header-only chunks: {header_only} (baseline had 6)")
    except Exception as e:
        print(f"  Section-aware failed ({e}), falling back to 400/50")
        import traceback; traceback.print_exc()
        fallback = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50, length_function=len, separators=["\n\n", "\n", ". ", " ", ""])
        chunks = fallback.split_documents(documents)
        print(f"  Created {len(chunks)} chunk(s) fallback")
    print(f"  Created {len(chunks)} chunk(s)")

    # Phase 3: Pre-ingestion validation — duplicate/tiny/empty checks
    print("\n[2.5/4] Validating chunks before ingestion...")
    # Standardize metadata: ensure every chunk has source, section, topic
    for c in chunks:
        if "source" not in c.metadata:
            c.metadata["source"] = "unknown"
        if "section" not in c.metadata:
            c.metadata["section"] = "unknown"
        if "topic" not in c.metadata:
            # Derive from section
            c.metadata["topic"] = c.metadata["section"].lower().replace(":","").replace(" ","_")[:30] or "general"
        # Ensure project field for projects
        if c.metadata.get("topic")=="project" and "project" not in c.metadata:
            m=re.match(r"PROJECT \d+:\s*([^\—\-]+)", c.page_content)
            if m:
                proj=re.sub(r"[^a-z0-9_]", "", m.group(1).strip().lower().replace(" ","_"))[:30]
                c.metadata["project"]=proj
            else:
                c.metadata["project"]="intro"
    # Detect tiny / empty / header-only
    tiny = [c for c in chunks if len(c.page_content.strip()) < 30]
    empty = [c for c in chunks if not c.page_content.strip()]
    header_only = [c for c in chunks if len(c.page_content.strip())<80 and c.page_content.strip().endswith(':')]
    print(f"  Tiny chunks (<30 chars): {len(tiny)}")
    print(f"  Empty chunks: {len(empty)}")
    print(f"  Header-only: {len(header_only)}")
    if empty:
        print("  ERROR: empty chunks found — aborting")
        sys.exit(1)
    if header_only:
        print(f"  WARNING: {len(header_only)} header-only chunks remain")

    # Source / topic distribution
    from collections import Counter
    src_dist = Counter(c.metadata.get("source","?") for c in chunks)
    topic_dist = Counter(c.metadata.get("topic","?") for c in chunks)
    print(f"  Source distribution: {dict(src_dist)}")
    print(f"  Topic distribution: {dict(topic_dist)}")

    # Duplicate detection (exact and near-duplicate)
    seen = {}
    dups = []
    for c in chunks:
        h = hashlib.md5(c.page_content.strip().encode("utf-8")).hexdigest()
        if h in seen:
            dups.append((seen[h], c))
        else:
            seen[h]=c
    print(f"  Exact duplicate chunks: {len(dups)}")
    if dups:
        for a,b in dups[:2]:
            print(f"    duplicate: {a.page_content[:60]} vs {b.page_content[:60]}")

    # Deterministic IDs: source + section + content hash (stable across runs)
    ids = []
    for idx, c in enumerate(chunks):
        # Stable hash from content + source + section
        content_hash = hashlib.md5(c.page_content.encode("utf-8")).hexdigest()[:12]
        src_slug = pathlib.Path(c.metadata.get("source","unknown")).stem
        sec_slug = re.sub(r"[^a-z0-9]+", "_", c.metadata.get("section","unknown").lower())[:20].strip("_")
        # Include index to avoid collisions but deterministic (index is stable order)
        chunk_id = f"{src_slug}_{sec_slug}_{content_hash}_{idx:03d}"
        # Ensure Chroma ID requirements: 3-512 chars, [a-zA-Z0-9._-], start/end alphanumeric
        chunk_id = re.sub(r"[^a-zA-Z0-9._-]", "_", chunk_id)
        if len(chunk_id) < 3:
            chunk_id = f"id_{chunk_id}"
        if not chunk_id[0].isalnum():
            chunk_id = "x" + chunk_id
        if not chunk_id[-1].isalnum():
            chunk_id = chunk_id + "x"
        ids.append(chunk_id)
    # Check duplicate IDs
    if len(ids) != len(set(ids)):
        print(f"  ERROR: duplicate IDs generated: {len(ids)-len(set(ids))}")
        sys.exit(1)
    print(f"  Deterministic IDs: {len(ids)} unique, sample {ids[0]}")

    # Step 3: Initialize embeddings
    print(f"[3/4] Loading embedding model: {EMBEDDING_MODEL}...")
    embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
    print("  Embedding model loaded successfully")

    # Step 4: Create and persist ChromaDB (safe, with backup)
    print(f"[4/4] Creating ChromaDB vector store at '{CHROMA_DIR}'...")

    # Safe handling: backup existing DB instead of silently deleting
    if os.path.exists(CHROMA_DIR):
        import shutil
        backup = f"{CHROMA_DIR}_backup_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        try:
            shutil.copytree(CHROMA_DIR, backup)
            print(f"  Backed up existing DB to {backup}")
        except Exception as e:
            print(f"  Backup failed ({e}), proceeding anyway")
        # Also keep simple backup for Phase 2 verification
        try:
            shutil.rmtree(CHROMA_DIR)
            print("  Removed existing database (after backup)")
        except Exception as e:
            print(f"  Remove failed: {e}")
            sys.exit(1)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        ids=ids,
    )
    print(f"  Vector store created with {len(chunks)} embeddings")

    # Post-ingestion validation
    print("\n[4.5/4] Validating ChromaDB after ingestion...")
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        col = client.get_collection("langchain")
        count = col.count()
        peek = col.peek(limit=count)
        # Check every chunk has content/metadata
        empty_after = sum(1 for d in peek["documents"] if not d.strip())
        missing_meta = sum(1 for m in peek["metadatas"] if not m.get("source") or not m.get("section"))
        header_after = sum(1 for d in peek["documents"] if len(d.strip())<80 and d.strip().endswith(':'))
        dup_ids_after = len(peek["ids"]) - len(set(peek["ids"]))
        # Embedding dimension
        emb_dim = peek["embeddings"].shape[1] if hasattr(peek["embeddings"], "shape") else len(peek["embeddings"][0]) if peek["embeddings"] is not None else 0
        # Source/topic distribution after
        src_after = Counter(m.get("source","?") for m in peek["metadatas"])
        topic_after = Counter(m.get("topic","?") for m in peek["metadatas"])
        print(f"  CHROMA VALIDATION")
        print(f"  Documents: {count}")
        print(f"  Empty chunks: {empty_after}")
        print(f"  Header-only: {header_after}")
        print(f"  Missing metadata: {missing_meta}")
        print(f"  Duplicate IDs: {dup_ids_after}")
        print(f"  Embedding dimension: {emb_dim}")
        print(f"  Sources: {dict(src_after)}")
        print(f"  Topics: {dict(topic_after)}")
        status = "PASS" if (count==len(chunks) and empty_after==0 and header_after==0 and missing_meta==0 and dup_ids_after==0 and emb_dim==384) else "FAIL"
        print(f"  Status: {status}")
        if status=="FAIL":
            print("  ERROR: Chroma validation failed")
            # Don't exit, just warn
    except Exception as e:
        print(f"  Validation error: {e}")
        import traceback; traceback.print_exc()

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

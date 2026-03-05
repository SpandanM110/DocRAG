"""
DocRAG ETL Pipeline
Extracts text and tables from PDF, transforms into structured chunks with metadata,
and loads into FAISS vector store (fully local, no external services).
"""

import json
import os
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PDF_PATH = DATA_DIR / "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"
FAISS_INDEX_PATH = PROJECT_ROOT / "faiss_index"
CHUNKS_PATH = DATA_DIR / "processed_chunks.json"

# PDF URL for download
PDF_URL = "https://cyberireland.ie/wp-content/uploads/2022/05/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"


def ensure_data_dir():
    """Create data directory and download PDF if needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not PDF_PATH.exists():
        import urllib.request
        req = urllib.request.Request(PDF_URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
        print(f"Downloading PDF from {PDF_URL}...")
        with urllib.request.urlopen(req, timeout=60) as resp:
            PDF_PATH.write_bytes(resp.read())
        print("Download complete.")
    return PDF_PATH


def extract_text_with_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract text from PDF with page numbers using PyMuPDF (preserves structure)."""
    doc = pymupdf.open(pdf_path)
    pages_data = []
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        if text.strip():
            pages_data.append({
                "page_number": page_num + 1,
                "text": text.strip(),
                "source": "pdf_text"
            })
    
    doc.close()
    return pages_data


def extract_tables(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract tables from PDF using pdfplumber."""
    tables_data = []
    
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()
            if tables:
                for i, table in enumerate(tables):
                    if table and any(any(cell for cell in row) for row in table):
                        # Convert to DataFrame for structured parsing
                        df = pd.DataFrame(table[1:], columns=table[0] if table[0] else None)
                        table_str = df.to_string(index=False) if not df.empty else str(table)
                        tables_data.append({
                            "page_number": page_num,
                            "table_index": i,
                            "table_data": table,
                            "table_text": table_str,
                            "source": "pdf_table"
                        })
    
    return tables_data


def create_chunks(pages_data: list, tables_data: list, chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    """Create overlapping chunks with metadata for retrieval."""
    chunks = []
    chunk_id = 0
    
    # Process text pages
    for page in pages_data:
        text = page["text"]
        page_num = page["page_number"]
        
        if len(text.strip()) < 50:
            continue
            
        words = text.split()
        if len(words) <= chunk_size:
            chunks.append({
                "id": f"chunk_{chunk_id}",
                "text": text,
                "metadata": {"page_number": page_num, "source": "pdf_text", "chunk_index": 0}
            })
            chunk_id += 1
        else:
            for i in range(0, len(words), chunk_size - overlap):
                chunk_words = words[i:i + chunk_size]
                chunk_text = " ".join(chunk_words)
                if len(chunk_text.strip()) < 50:
                    continue
                chunks.append({
                    "id": f"chunk_{chunk_id}",
                    "text": chunk_text,
                    "metadata": {
                        "page_number": page_num,
                        "source": "pdf_text",
                        "chunk_index": i // (chunk_size - overlap)
                    }
                })
                chunk_id += 1
    
    # Process tables as dedicated chunks (critical for data synthesis)
    for table in tables_data:
        table_text = f"{table['table_text']}\n\n[Table from page {table['page_number']}]"
        chunks.append({
            "id": f"chunk_{chunk_id}",
            "text": table_text,
            "metadata": {
                "page_number": table["page_number"],
                "source": "pdf_table",
                "table_index": table.get("table_index", 0)
            }
        })
        chunk_id += 1
    
    return chunks


def load_faiss(chunks: list[dict], embeddings):
    """Load chunks into FAISS vector store (fully local)."""
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

    docs = [
        Document(page_content=c["text"], metadata=c["metadata"])
        for c in chunks
    ]
    vectorstore = FAISS.from_documents(docs, embeddings)
    FAISS_INDEX_PATH.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(FAISS_INDEX_PATH))
    return vectorstore


def run_etl_pipeline(use_local_embeddings: bool = True):
    """Execute full ETL pipeline."""
    pdf_path = ensure_data_dir()
    
    print("Extracting text from PDF...")
    pages_data = extract_text_with_pages(pdf_path)
    print(f"  Extracted {len(pages_data)} pages")
    
    print("Extracting tables from PDF...")
    tables_data = extract_tables(pdf_path)
    print(f"  Extracted {len(tables_data)} tables")
    
    print("Creating chunks...")
    chunks = create_chunks(pages_data, tables_data)
    print(f"  Created {len(chunks)} chunks")
    
    # Save chunks for debugging
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump([{"id": c["id"], "text": c["text"][:200] + "...", "metadata": c["metadata"]} for c in chunks[:20]], f, indent=2)
    
    # Embeddings (always local for FAISS)
    from langchain_community.embeddings import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )

    print("Loading into FAISS...")
    load_faiss(chunks, embeddings)
    print(f"  Stored in {FAISS_INDEX_PATH}")
    
    return {"chunks": len(chunks), "pages": len(pages_data), "tables": len(tables_data)}


if __name__ == "__main__":
    run_etl_pipeline()

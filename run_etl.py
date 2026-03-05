"""
Run the DocRAG ETL pipeline to ingest the PDF.
Downloads the PDF if not present, extracts text and tables, loads into ChromaDB.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.etl.pipeline import run_etl_pipeline

if __name__ == "__main__":
    stats = run_etl_pipeline()
    print(f"\nETL complete: {stats['chunks']} chunks from {stats['pages']} pages and {stats['tables']} tables")

"""
DocRAG Tools
- Retrieval: Semantic search over document chunks (FAISS, fully local)
- Math: CAGR and other calculations (LLMs are unreliable at math)
- Full-text search: Keyword fallback for exact matches
"""

import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FAISS_INDEX_PATH = PROJECT_ROOT / "faiss_index"

_FAISS_STORE = None


def _get_faiss_store():
    """Load FAISS vector store (lazy, cached)."""
    global _FAISS_STORE
    if _FAISS_STORE is None:
        from langchain_community.vectorstores import FAISS
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )
        _FAISS_STORE = FAISS.load_local(str(FAISS_INDEX_PATH), embeddings, allow_dangerous_deserialization=True)
    return _FAISS_STORE


# Max chars per chunk to stay under LLM token limits (Groq 8b has ~6k TPM)
_MAX_CHUNK_CHARS = 500


def retrieval_tool(query: str, n_results: int = 5, filter_source: str | None = None) -> str:
    """
    Semantic search over the loaded document.
    Returns relevant chunks with page numbers for citation.
    """
    try:
        store = _get_faiss_store()
        results = store.similarity_search_with_score(query, k=n_results)
        
        if not results:
            return json.dumps({"error": "No results found", "query": query})
        
        chunks = []
        for i, (doc, score) in enumerate(results):
            if filter_source and doc.metadata.get("source") != filter_source:
                continue
            content = doc.page_content
            if len(content) > _MAX_CHUNK_CHARS:
                content = content[: _MAX_CHUNK_CHARS] + "..."
            chunks.append({
                "content": content,
                "page_number": doc.metadata.get("page_number", "unknown"),
                "source": doc.metadata.get("source", "pdf_text"),
                "relevance_rank": len(chunks) + 1,
                "score": float(score),
            })
            if len(chunks) >= n_results:
                break
        
        if not chunks:
            chunks = [{"content": (doc.page_content[: _MAX_CHUNK_CHARS] + "..." if len(doc.page_content) > _MAX_CHUNK_CHARS else doc.page_content), "page_number": doc.metadata.get("page_number", "unknown"), "source": doc.metadata.get("source", "pdf_text"), "relevance_rank": i + 1} for i, (doc, _) in enumerate(results[:n_results])]
        
        return json.dumps({"chunks": chunks, "query": query}, indent=2)
    
    except Exception as e:
        return json.dumps({"error": str(e), "query": query})


def math_tool(operation: str, **kwargs) -> str:
    """
    Execute mathematical operations. Use for CAGR, percentages, comparisons.
    LLMs should delegate all math to this tool.
    
    Supported operations:
    - cagr: compound_annual_growth_rate(start_value, end_value, years)
    - percentage: (part, whole) -> part/whole * 100
    - compare_percentages: (value_a, value_b, label_a, label_b)
    """
    try:
        if operation == "cagr":
            start = float(kwargs.get("start_value", 0))
            end = float(kwargs.get("end_value", 0))
            years = float(kwargs.get("years", 0))
            if start <= 0 or years <= 0:
                return json.dumps({"error": "start_value and years must be positive"})
            cagr = (math.pow(end / start, 1 / years) - 1) * 100
            return json.dumps({
                "operation": "CAGR",
                "start_value": start,
                "end_value": end,
                "years": years,
                "cagr_percent": round(cagr, 2),
                "formula": f"(({end}/{start})^(1/{years}) - 1) * 100"
            }, indent=2)
        
        elif operation == "percentage":
            part = float(kwargs.get("part", 0))
            whole = float(kwargs.get("whole", 1))
            if whole == 0:
                return json.dumps({"error": "whole cannot be zero"})
            pct = (part / whole) * 100
            return json.dumps({
                "operation": "percentage",
                "part": part,
                "whole": whole,
                "percentage": round(pct, 2)
            }, indent=2)
        
        elif operation == "compare_percentages":
            a = float(kwargs.get("value_a", 0))
            b = float(kwargs.get("value_b", 0))
            label_a = kwargs.get("label_a", "A")
            label_b = kwargs.get("label_b", "B")
            diff = a - b
            return json.dumps({
                "operation": "compare_percentages",
                label_a: f"{a}%",
                label_b: f"{b}%",
                "difference_percentage_points": round(diff, 2),
                "interpretation": f"{label_a} is {abs(diff):.2f} percentage points {'higher' if diff > 0 else 'lower'} than {label_b}"
            }, indent=2)
        
        else:
            return json.dumps({"error": f"Unknown operation: {operation}. Use: cagr, percentage, compare_percentages"})
    
    except Exception as e:
        return json.dumps({"error": str(e), "operation": operation, "kwargs": kwargs})


def keyword_search_tool(keywords: list[str], n_results: int = 10) -> str:
    """
    Brute-force search over all documents for exact keyword matches.
    Use when a specific number or phrase must be found (e.g. "17,000", "2030").
    """
    try:
        store = _get_faiss_store()
        matches = []
        seen_ids = set()
        for idx, doc_id in store.index_to_docstore_id.items():
            if len(matches) >= n_results:
                break
            try:
                doc = store.docstore.search(doc_id)
                if doc is None or doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)
                content = doc.page_content
                for kw in keywords:
                    if kw in content:
                        c = content[: _MAX_CHUNK_CHARS] + "..." if len(content) > _MAX_CHUNK_CHARS else content
                        matches.append({
                            "content": c,
                            "page_number": doc.metadata.get("page_number"),
                            "source": doc.metadata.get("source"),
                        })
                        break
            except Exception:
                continue
        return json.dumps({"chunks": matches, "keywords": keywords}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "keywords": keywords})


def full_text_search_tool(query: str, n_results: int = 5) -> str:
    """
    Keyword-based search for exact phrase matching (e.g. "7,351", "17,000").
    Use when semantic search might miss specific numbers.
    """
    try:
        store = _get_faiss_store()
        # Semantic search first, then filter by keyword presence
        results = store.similarity_search_with_score(query, k=n_results * 3)
        
        if not results:
            return json.dumps({"chunks": [], "query": query})
        
        query_lower = query.lower()
        query_terms = query.split()
        filtered = []
        for doc, _ in results:
            content = doc.page_content
            if query_lower in content.lower() or any(term in content for term in query_terms):
                c = content[: _MAX_CHUNK_CHARS] + "..." if len(content) > _MAX_CHUNK_CHARS else content
                filtered.append({"content": c, "page_number": doc.metadata.get("page_number"), "source": doc.metadata.get("source")})
            if len(filtered) >= n_results:
                break
        
        if not filtered:
            for doc, _ in results[:n_results]:
                c = doc.page_content[: _MAX_CHUNK_CHARS] + "..." if len(doc.page_content) > _MAX_CHUNK_CHARS else doc.page_content
                filtered.append({"content": c, "page_number": doc.metadata.get("page_number"), "source": doc.metadata.get("source")})
        
        return json.dumps({"chunks": filtered, "query": query}, indent=2)
    
    except Exception as e:
        return json.dumps({"error": str(e), "query": query})

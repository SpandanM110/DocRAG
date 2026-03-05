"""
FastAPI Backend - /chat endpoint for DocRAG
"""

import json
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agent.orchestrator import run_query

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOGS_DIR = PROJECT_ROOT / "execution_logs"

app = FastAPI(
    title="DocRAG API",
    description="RAG pipeline for querying PDF documents",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str
    include_trace: bool = True


class ChatResponse(BaseModel):
    answer: str
    trace: list | None = None
    query: str
    timestamp: str


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process a query through the agentic RAG system.
    Returns the answer and optional execution trace.
    """
    try:
        trace_log = []
        result = run_query(request.query, trace_log=trace_log)
        
        # Persist execution log
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOGS_DIR / f"query_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump({
                "query": request.query,
                "answer": result["answer"],
                "trace": result["trace"],
                "timestamp": datetime.now().isoformat()
            }, f, indent=2)
        
        return ChatResponse(
            answer=result["answer"],
            trace=result["trace"] if request.include_trace else None,
            query=request.query,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok", "service": "docrag"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

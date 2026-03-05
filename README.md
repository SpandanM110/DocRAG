# DocRAG

A headless Python backend that ingests PDFs, processes them into queryable knowledge, and answers complex, multi-step queries with factual accuracy and verifiable citations.

---

## Quick Start

### 1. Setup

```powershell
cd "c:\Users\HP\Desktop\Task to work on"
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` — you do NOT need OpenAI. Choose one:

| Provider | Env vars | Get key |
|----------|----------|---------|
| **Ollama** | `LLM_PROVIDER=ollama` | No key — install [ollama.ai](https://ollama.ai), run `ollama pull llama3.2` |
| **Gemini** | `LLM_PROVIDER=gemini` + `GOOGLE_API_KEY=...` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| **Groq** | `LLM_PROVIDER=groq` + `GROQ_API_KEY=...` | [console.groq.com](https://console.groq.com) |
| **OpenAI** | `OPENAI_API_KEY=...` | [platform.openai.com](https://platform.openai.com) |

### 2. Run ETL Pipeline

```powershell
python run_etl.py
```

Downloads the PDF (if not present), extracts text and tables, chunks and embeds into FAISS.

### 3. Run Evaluation (3 Test Queries)

```powershell
python run_evaluation.py
```

Saves logs to `execution_logs/`.

### 4. Start API Server (optional)

```powershell
uvicorn src.api.main:app --reload --port 8000
```

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d "{\"query\": \"What is the total number of jobs reported?\", \"include_trace\": true}"
```

---

## Project Structure

```
├── src/
│   ├── etl/pipeline.py       # ETL: PDF extraction, chunking, FAISS load
│   ├── agent/
│   │   ├── tools.py          # Retrieval, math, keyword search
│   │   └── orchestrator.py   # Deterministic RAG pipeline
│   └── api/main.py           # FastAPI /chat endpoint
├── data/                     # PDF storage
├── faiss_index/              # FAISS vector store (created by ETL)
├── execution_logs/           # Traces (created by evaluation)
├── run_etl.py
├── run_evaluation.py
└── requirements.txt
```

---

## Evaluation Scenarios

| Test | Query | Expected Outcome |
|------|-------|------------------|
| **1. Verification** | "What is the total number of jobs reported, and where exactly is this stated?" | 7,351, page number, citation |
| **2. Data Synthesis** | "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average." | Regional table extraction, 28.7% vs 26.0% |
| **3. Forecasting** | "Based on our 2022 baseline and the stated 2030 job target, what is the required CAGR to hit that goal?" | ~11% CAGR (7,351 → 17,000 over 8 years) |

### Sample Test Output

**Test 1 — Verification**

```
(1) The total number of jobs reported is 7,351.
(2) The exact page numbers where this is stated are [Page 19] and [Page 27].
(3) The verifiable citations are:
- "Total: 489 NaN 7,351 NaN" ([Page 19])
- "2021 ... 7,351 (current estimate)" ([Page 27])
```

**Test 2 — Data Synthesis**

```
(1) The concentration of 'Pure-Play' cybersecurity firms in the South-West (Cork) is 28.7% compared to the National Average of 26.0%, which is 2.66 percentage points higher.
(2) The exact page numbers are [Page 15 - Table 3.2 regional data] for the data and [Page 13] for the context of pure-play cybersecurity firms.
(3) The verifiable citation is: "Figure 3.3 provides further detail on the company size by dedicated and diversified status. It is found that pure-play cyber security firms are typically smaller in scope..." (Page 13). Additionally, the calculation is based on the data from "Table 3.2, page 15".
```

**Test 3 — Forecasting**

```
(1) The required compound annual growth rate (CAGR) to hit the 2030 job target is 11.05%.
(2) The exact page numbers for the baseline source are [Page 19], [Page 20], and [Page 27].
(3) The verifiable citation for the baseline is: "Total: 489 NaN 7,351 NaN" on [Page 19] and "2021 €1,075,523,670 (current estimate) 7,351 (current estimate)" on [Page 27], which confirms the baseline of 7,351 jobs. The CAGR calculation is based on this baseline and the stated 2030 target of 17,000 jobs.
```

---

## Architecture

### ETL Strategy

- **PyMuPDF**: Fast text extraction with structure preservation.
- **pdfplumber**: Table detection and extraction (critical for regional data).
- **Chunking**: 800 tokens with 150 overlap; tables as dedicated chunks.
- **FAISS**: Fully local vector store, no external services.
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2 (local, no API cost).

### Query Pipeline (Deterministic)

We use a **deterministic pipeline** instead of LLM tool calling to avoid Groq's `tool_use_failed` errors:

1. **Retrieve** — Semantic search over FAISS.
2. **Enrich** — For CAGR: keyword search → `calculate_cagr`. For Pure-Play: keyword search → `compare_percentages`.
3. **Synthesize** — LLM receives context + math results, generates answer. No tools passed to the LLM.

### Data Flow

```
PDF → PyMuPDF + pdfplumber → Chunking → Embeddings → FAISS
User Query → Retrieve → (optional) Math tool → LLM synthesis → Answer + trace
```

---

## Limitations

- **Table extraction**: pdfplumber can miss complex tables; consider Camelot/Tabula for lattice tables.
- **South-West**: Report uses "Cork"; we map Cork = South-West.
- **Single-document**: Tuned for one report; multi-document would need refactoring.
- **Embeddings**: all-MiniLM-L6-v2 is adequate but not state-of-the-art.
- **No streaming**: Response returned after full run.

### Scaling for Production

- Multi-document ingestion with document IDs.
- Incremental ETL for new reports.
- Migrate to Qdrant/Pinecone for scale.
- Add LangSmith/Langfuse for observability.

---

## PDF Source

If ETL download fails (403), manually save the PDF to `data/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf`:

https://cyberireland.ie/wp-content/uploads/2022/05/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf

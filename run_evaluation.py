"""
Run the three evaluation scenarios and export execution logs.
Execute after ETL pipeline and with OPENAI_API_KEY set.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

# LLM is configured in .env - orchestrator will raise a clear error if none set

from src.agent.orchestrator import run_query

TEST_QUERIES = [
    {
        "id": "test_1_verification",
        "query": "What is the total number of jobs reported, and where exactly is this stated?",
        "expected_behavior": "Exact integer + page number + verifiable citation"
    },
    {
        "id": "test_2_data_synthesis",
        "query": "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average.",
        "expected_behavior": "Regional table extraction + comparative metrics + mathematically accurate response"
    },
    {
        "id": "test_3_forecasting",
        "query": "Based on our 2022 baseline and the stated 2030 job target, what is the required compound annual growth rate (CAGR) to hit that goal?",
        "expected_behavior": "Baseline + target extraction + CAGR calculation via tool"
    }
]


def main():
    results_dir = Path(__file__).parent / "execution_logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    for test in TEST_QUERIES:
        print(f"\n{'='*60}")
        print(f"Running: {test['id']}")
        print(f"Query: {test['query']}")
        print(f"{'='*60}")
        
        trace_log = []
        try:
            result = run_query(test["query"], trace_log=trace_log)
            answer = result["answer"]
            trace = result.get("trace", [])
            
            print(f"\nAnswer:\n{answer}\n")
            
            output = {
                "test_id": test["id"],
                "query": test["query"],
                "expected_behavior": test["expected_behavior"],
                "answer": answer,
                "trace": trace,
                "timestamp": datetime.now().isoformat(),
                "status": "success"
            }
        except Exception as e:
            print(f"ERROR: {e}")
            output = {
                "test_id": test["id"],
                "query": test["query"],
                "expected_behavior": test["expected_behavior"],
                "error": str(e),
                "trace": trace_log,
                "timestamp": datetime.now().isoformat(),
                "status": "error"
            }
        
        all_results.append(output)
        
        # Save individual test log
        with open(results_dir / f"{test['id']}.json", "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
    
    # Save combined log
    with open(results_dir / "evaluation_all.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Evaluation complete. Logs saved to {results_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

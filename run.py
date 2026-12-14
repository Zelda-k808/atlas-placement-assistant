"""CLI entrypoint for the Atlas Placement & Internship Cell Assistant.
Run: python run.py --queries queries.json --out results.json
"""
import argparse
import json
from typing import Optional

from agent import PlacementAssistant

_ASSISTANT: Optional[PlacementAssistant] = None


def _get_assistant() -> PlacementAssistant:
    global _ASSISTANT
    if _ASSISTANT is None:
        _ASSISTANT = PlacementAssistant()
    return _ASSISTANT


def answer_query(query: str) -> dict:
    assistant = _get_assistant()
    return assistant.answer_query(query)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.queries, encoding="utf-8") as f:
        queries = json.load(f)
    results = []
    for q in queries:
        try:
            results.append(answer_query(q))
        except Exception as e:  # one bad query must never crash the whole run
            results.append({
                "query": q,
                "answer": "System error while answering.",
                "source": "none",
                "confidence_or_reasoning": f"exception: {e}",
            })
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

"""Starter template - fill in answer_query(). Do not change the CLI or the output JSON shape.
Run:  python run.py --queries queries.json --out results.json
queries.json is a JSON list of query strings."""
import argparse, json

def answer_query(query: str) -> dict:
    # TODO: your RAG / agent / hybrid logic. Import tools from tools_stub.py and policy text from docs/.
    return {
        "query": query,
        "answer": "",
        "source": "none",   # "document: <file>" | "tool: <function>" | "document: <file> + tool: <function>" | "model: fine-tuned" | "none"
        "confidence_or_reasoning": "",
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    queries = json.load(open(args.queries, encoding="utf-8"))
    results = []
    for q in queries:
        try:
            results.append(answer_query(q))
        except Exception as e:  # one bad query must never crash the whole run
            results.append({"query": q, "answer": "System error while answering.", "source": "none",
                            "confidence_or_reasoning": f"exception: {e}"})
    json.dump(results, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()

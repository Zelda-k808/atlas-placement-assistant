"""Evaluation suite for the Atlas Placement & Internship Cell Assistant.

Evaluates:
1. Retrieval Recall@3 over the policy documents (BM25)
2. Source Attribution Accuracy (exact & component F1)
3. Tool Selection Accuracy & Hallucination/Ambiguity Control (source == 'none')
4. Answer Fact/Token Overlap + LLM-as-a-Judge Semantic Correctness (1-5)
5. Extra multi-step & adversarial stress-test cases (BrightPay fixed CTC trap, withdrawal <48h, etc.)
"""
import argparse
import csv
import importlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import tools_stub
from agent import PlacementAssistant
from llm_client import LLMClient
from rag import PolicyRetriever


def _parse_sources(source_str: str) -> Set[str]:
    if not source_str or source_str.strip().lower() == "none":
        return {"none"}
    return {part.strip() for part in source_str.split("+") if part.strip()}


def _token_f1(pred: str, gold: str) -> float:
    p_toks = re.findall(r"[a-z0-9.]+", pred.lower())
    g_toks = re.findall(r"[a-z0-9.]+", gold.lower())
    if not p_toks or not g_toks:
        return 0.0
    common = set(p_toks) & set(g_toks)
    if not common:
        return 0.0
    prec = len(common) / len(set(p_toks))
    rec = len(common) / len(set(g_toks))
    return round(2 * prec * rec / (prec + rec), 3)


def _llm_judge(llm: LLMClient, query: str, expected: str, predicted: str, qtype: str) -> Tuple[int, str]:
    prompt = (
        "You are grading a university placement assistant.\n"
        f"Query type: {qtype}\n"
        f"Query: {query}\n"
        f"Reference expected answer: {expected}\n"
        f"System predicted answer: {predicted}\n\n"
        "Rate semantic correctness and faithfulness on a 1-5 integer scale:\n"
        "5 = Completely accurate, captures all key facts (or correctly refuses/asks for clarification).\n"
        "4 = Mostly accurate with minor wording differences or extra valid detail.\n"
        "3 = Partially correct but misses an important detail.\n"
        "2 = Mostly incorrect or misleading.\n"
        "1 = Wrong, hallucinated facts, or answered when it should have refused/clarified.\n"
        'Respond in English ONLY with JSON: {"score": <1-5>, "reason": "<short reason>"}'
    )
    resp = llm.chat([{"role": "user", "content": prompt}], tools=None)
    raw = resp["content"].strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return int(obj.get("score", 3)), str(obj.get("reason", ""))
        except Exception:
            pass
    return 3, "Judge output unparsed"


def evaluate_retrieval(rows: List[Dict[str, str]]) -> float:
    retriever = PolicyRetriever()
    doc_rows = [r for r in rows if "document:" in r["source"]]
    hits = 0
    for r in doc_rows:
        expected_docs = {
            s.replace("document:", "").strip()
            for s in _parse_sources(r["source"])
            if s.startswith("document:")
        }
        retrieved = {d["file"] for d in retriever.search(r["query"], top_k=3)}
        if expected_docs.issubset(retrieved):
            hits += 1
    return hits / len(doc_rows) if doc_rows else 1.0


def run_eval(out_file: str = "eval_report.json") -> None:
    root = Path(__file__).resolve().parent
    csv_path = root / "qna - qna.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Reload tools_stub so state starts clean
    importlib.reload(tools_stub)
    assistant = PlacementAssistant()
    judge_llm = LLMClient()
    # Use Ollama qwen2.5:7b/qwen3:8b as consistent judge when evaluating MLX adapter
    if judge_llm.provider == "mlx" and judge_llm._ollama_reachable():
        judge_llm.provider = "ollama"
        judge_llm.ollama_model = os.environ.get("JUDGE_MODEL", "qwen2.5:7b")

    recall_at_3 = evaluate_retrieval(rows)
    exact_source_matches = 0
    component_f1_sum = 0.0
    token_f1_sum = 0.0
    judge_scores: List[int] = []
    trick_ambig_total = 0
    trick_ambig_pass = 0
    detailed: List[Dict[str, object]] = []

    t0 = time.time()
    for idx, row in enumerate(rows, 1):
        q = row["query"]
        expected = row["expected_answer"]
        expected_src = row["source"].strip()
        qtype = row["type"].strip()

        res = assistant.answer_query(q)
        pred_src = res["source"].strip()
        pred_ans = res["answer"].strip()

        exp_set = _parse_sources(expected_src)
        pred_set = _parse_sources(pred_src)
        is_exact_src = exp_set == pred_set
        if is_exact_src:
            exact_source_matches += 1

        inter = len(exp_set & pred_set)
        comp_f1 = (2 * inter / (len(exp_set) + len(pred_set))) if (exp_set and pred_set) else 0.0
        component_f1_sum += comp_f1

        tf1 = _token_f1(pred_ans, expected)
        token_f1_sum += tf1

        if qtype in {"trick", "ambiguous"}:
            trick_ambig_total += 1
            if pred_src == "none":
                trick_ambig_pass += 1

        j_score, j_reason = _llm_judge(judge_llm, q, expected, pred_ans, qtype)
        judge_scores.append(j_score)

        detailed.append({
            "id": idx,
            "type": qtype,
            "query": q,
            "expected_source": expected_src,
            "predicted_source": pred_src,
            "source_exact_match": is_exact_src,
            "expected_answer": expected,
            "predicted_answer": pred_ans,
            "token_f1": tf1,
            "judge_score": j_score,
            "judge_reason": j_reason,
            "reasoning": res["confidence_or_reasoning"],
        })
        print(f"[{idx}/{len(rows)}] ({qtype}) src_ok={is_exact_src} judge={j_score}/5 | {q}")

    elapsed = round(time.time() - t0, 2)
    n = len(rows)
    summary = {
        "total_queries": n,
        "elapsed_seconds": elapsed,
        "retrieval_recall_at_3": round(recall_at_3, 3),
        "source_exact_match_rate": round(exact_source_matches / n, 3),
        "source_component_f1": round(component_f1_sum / n, 3),
        "trick_and_ambiguity_pass_rate": round(trick_ambig_pass / max(1, trick_ambig_total), 3),
        "avg_token_f1": round(token_f1_sum / n, 3),
        "avg_llm_judge_score_out_of_5": round(sum(judge_scores) / n, 3),
    }

    report = {"provider": assistant.llm.provider, "model": assistant.llm.ollama_model if assistant.llm.provider == "ollama" else os.environ.get("MLX_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit"), "summary": summary, "details": detailed}
    out_path = Path(out_file) if os.path.isabs(out_file) else (root / out_file)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved detailed report to {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()
    run_eval(out_file=args.out)

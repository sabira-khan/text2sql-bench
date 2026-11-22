import argparse
import importlib
import json
import statistics
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import dspy

from text2sql.data import ROOT, Example, load_examples
from text2sql.execute import run_sql, same_result
from text2sql.pricing import PER_MILLION, usage_cost


class SpendCapReached(Exception):
    pass


class UsageMissing(Exception):
    pass


class Budget:
    def __init__(self, cap: float, spent: float = 0.0):
        self.cap = cap
        self.spent = spent
        self.lock = threading.Lock()

    def check(self) -> None:
        with self.lock:
            if self.spent >= self.cap:
                raise SpendCapReached(f"spent ${self.spent:.4f} of ${self.cap:.2f}")

    def add(self, amount: float) -> None:
        with self.lock:
            self.spent += amount


def evaluate(example: Example, pipeline, lm: dspy.LM, model: str, budget: Budget) -> dict:
    budget.check()
    local_lm = lm.copy()
    started = time.monotonic()
    try:
        sql, raw = pipeline.generate(example, local_lm)
        error = None
    except Exception as e:
        sql, raw, error = "", "", f"{type(e).__name__}: {e}"
    latency = time.monotonic() - started

    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for entry in local_lm.history:
        reported = entry.get("usage") or {}
        usage["prompt_tokens"] += reported.get("prompt_tokens") or reported.get("input_tokens") or 0
        usage["completion_tokens"] += reported.get("completion_tokens") or reported.get("output_tokens") or 0
    if model in PER_MILLION and local_lm.history and not usage["prompt_tokens"]:
        raise UsageMissing(f"no token usage reported for {example.question_id}, so spend cannot be tracked")
    cost = usage_cost(model, usage)
    budget.add(cost)

    gold = run_sql(example.gold_sql, example.db_path)
    predicted = run_sql(sql, example.db_path) if sql else None
    return {
        "question_id": example.question_id,
        "db_id": example.db_id,
        "difficulty": example.difficulty,
        "correct": bool(predicted and same_result(predicted, gold)),
        "sql": sql,
        "generation_error": error,
        "execution_error": predicted.error if predicted else "no sql",
        "gold_error": gold.error,
        "latency_seconds": round(latency, 3),
        "calls": len(local_lm.history),
        "usage": usage,
        "cost": cost,
        "raw": raw,
    }


def summarize(rows: list[dict], meta: dict) -> dict:
    by_difficulty = defaultdict(list)
    for row in rows:
        by_difficulty[row["difficulty"]].append(row["correct"])
    latencies = sorted(r["latency_seconds"] for r in rows)
    return {
        **meta,
        "questions": len(rows),
        "execution_accuracy": round(100 * sum(r["correct"] for r in rows) / len(rows), 2),
        "by_difficulty": {
            k: {"n": len(v), "ex": round(100 * sum(v) / len(v), 2)} for k, v in sorted(by_difficulty.items())
        },
        "invalid_sql": sum(1 for r in rows if r["execution_error"] not in (None, "timeout")),
        "timeouts": sum(1 for r in rows if r["execution_error"] == "timeout"),
        "gold_errors": sum(1 for r in rows if r["gold_error"]),
        "latency_p50": round(statistics.median(latencies), 2),
        "latency_p95": round(latencies[int(0.95 * (len(latencies) - 1))], 2),
        "total_cost": round(sum(r["cost"] for r in rows), 4),
        "cost_per_question": round(sum(r["cost"] for r in rows) / len(rows), 6),
        "tokens": {
            k: sum(r["usage"][k] for r in rows) for k in ("prompt_tokens", "completion_tokens")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", default="baseline")
    parser.add_argument("--model", default="anthropic/claude-haiku-5-5")
    parser.add_argument("--api-base")
    parser.add_argument("--name")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--spend-cap", type=float, default=5.0)
    args = parser.parse_args()

    pipeline = importlib.import_module(f"text2sql.pipelines.{args.pipeline}")
    lm_kwargs = {"cache": False, "max_tokens": args.max_tokens}
    if args.api_base:
        lm_kwargs.update(api_base=args.api_base, api_key="local", model_type="chat")
    lm = dspy.LM(args.model, **lm_kwargs)

    name = args.name or f"{args.pipeline}-{args.model.split('/')[-1]}"
    out = ROOT / "results" / f"{name}.jsonl"
    done = {}
    if out.exists():
        for line in out.open():
            row = json.loads(line)
            if not row["generation_error"]:
                done[row["question_id"]] = row

    examples = load_examples(limit=args.limit)
    todo = [e for e in examples if e.question_id not in done]
    budget = Budget(args.spend_cap, sum(r["cost"] for r in done.values()))
    print(f"{name}: {len(done)} done, {len(todo)} to run, spent ${budget.spent:.4f} of ${args.spend_cap:.2f}")

    rows = dict(done)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(evaluate, e, pipeline, lm, args.model, budget) for e in todo]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
            except (SpendCapReached, UsageMissing) as e:
                print(f"stopped: {e}")
                for f in futures:
                    f.cancel()
                break
            rows[row["question_id"]] = row
            if i % 25 == 0 or i == len(todo):
                correct = sum(r["correct"] for r in rows.values())
                print(f"{len(rows)}/{len(examples)} ex={100 * correct / len(rows):.1f}% spent=${budget.spent:.4f}")

    ordered = [rows[e.question_id] for e in examples if e.question_id in rows]
    out.write_text("".join(json.dumps(r) + "\n" for r in ordered))
    summary = summarize(ordered, {"name": name, "pipeline": args.pipeline, "model": args.model})
    (ROOT / "results" / f"{name}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
from math import comb

from text2sql.data import ROOT


def load(name: str) -> dict[int, bool]:
    path = ROOT / "results" / f"{name}.jsonl"
    return {row["question_id"]: row["correct"] for row in map(json.loads, path.open())}


def mcnemar_exact(fixed: int, broken: int) -> float:
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(a: str, b: str) -> dict:
    left, right = load(a), load(b)
    shared = sorted(left.keys() & right.keys())
    fixed = sum(1 for q in shared if right[q] and not left[q])
    broken = sum(1 for q in shared if left[q] and not right[q])
    return {"a": a, "b": b, "questions": len(shared), "b_fixes": fixed, "b_breaks": broken, "p": mcnemar_exact(fixed, broken)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact McNemar test between two runs, question by question.")
    parser.add_argument("a")
    parser.add_argument("b")
    args = parser.parse_args()
    print(json.dumps(compare(args.a, args.b), indent=2))


if __name__ == "__main__":
    main()

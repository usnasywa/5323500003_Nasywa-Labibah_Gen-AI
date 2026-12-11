import csv
from dataclasses import asdict
from pathlib import Path


def precision_at_k(ids: list[str], relevant: set[str], k: int = 3) -> float:
    return sum(item in relevant for item in ids[:k]) / max(min(k, len(ids)), 1)


def compare_retrievers(test_cases: list[dict], methods: dict[str, callable], k: int = 3) -> dict[str, float]:
    scores = {name: [] for name in methods}
    for case in test_cases:
        for name, retrieve in methods.items():
            scores[name].append(precision_at_k(retrieve(case["query"], k), set(case["relevant_ids"]), k))
    return {name: round(sum(values) / len(values), 3) for name, values in scores.items()}


def save_eval_csv(results: list, output: str = "data/rag_eval.csv") -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(item) for item in results]
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return path


if __name__ == "__main__":
    cases = [
        {"query": "RAG", "relevant_ids": ["d1", "d2"]},
        {"query": "BM25", "relevant_ids": ["d3"]},
    ]
    methods = {
        "dense": lambda query, k: ["d1", "d4", "d5"] if query == "RAG" else ["d4", "d3", "d2"],
        "hybrid": lambda query, k: ["d2", "d1", "d4"] if query == "RAG" else ["d3", "d4", "d2"],
    }
    scores = compare_retrievers(cases, methods)
    print("=== Retriever Comparison Exercise ===")
    print(f"Test cases: {len(cases)}")
    print("Metric: mean Precision@3\n")
    for name, score in scores.items():
        print(f"{name:>8}: {score:.3f}")
    print(f"\nBest method: {max(scores, key=scores.get)}")

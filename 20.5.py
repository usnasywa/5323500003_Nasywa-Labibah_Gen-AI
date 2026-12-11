import json
from pathlib import Path

class RegressionSuite:
    def __init__(self, baseline_path: str = "data/baselines/eval_baseline.json"):
        self.path = Path(baseline_path)
        self.baseline = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save_baseline(self, results: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        self.baseline = results

    def compare(self, current: dict, threshold: float = 0.05) -> list[dict]:
        regressions = []
        for metric, score in current.get("summary", {}).items():
            old = self.baseline.get("summary", {}).get(metric)
            if old is not None and old - score > threshold:
                regressions.append({"metric": metric, "baseline": old, "current": score, "drop": round(old - score, 4)})
        return regressions


if __name__ == "__main__":
    suite = RegressionSuite()
    passing = {"summary": {"faithfulness": .84, "answer_relevance": .87, "hallucination": .91}}
    failing = {"summary": {"faithfulness": .70, "answer_relevance": .87, "hallucination": .80}}
    passing_regressions = suite.compare(passing)
    failing_regressions = suite.compare(failing)
    print("=== Evaluation Regression Testing ===")
    print(f"Baseline metrics: {suite.baseline['summary']}")
    print(f"Passing run regressions: {len(passing_regressions)}")
    print(f"Degraded run regressions: {len(failing_regressions)}")
    for regression in failing_regressions:
        print(f"- {regression['metric']}: {regression['baseline']:.2f} -> {regression['current']:.2f} (drop={regression['drop']:.2f})")

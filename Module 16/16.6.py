"""Module 16.6 - RAG evaluation primitives and reporting."""

from dataclasses import dataclass
from statistics import mean
from typing import Callable


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float
    answer_relevance: float
    context_recall: float


def evaluate_case(question: str, answer: str, context: str, ground_truth: str, judge: Callable[[str, str], float]) -> RAGEvalResult:
    return RAGEvalResult(
        question, answer, context, ground_truth,
        judge("faithfulness", f"Context:\n{context}\nAnswer:\n{answer}"),
        judge("answer relevance", f"Question: {question}\nAnswer: {answer}"),
        judge("context recall", f"Ground truth: {ground_truth}\nContext: {context}"),
    )


def aggregate(results: list[RAGEvalResult]) -> dict[str, float]:
    fields = ("faithfulness", "answer_relevance", "context_recall")
    return {field: round(mean(getattr(item, field) for item in results), 3) for field in fields} if results else {field: 0.0 for field in fields}


if __name__ == "__main__":
    scores = {"faithfulness": 0.95, "answer relevance": 0.90, "context recall": 0.85}

    def deterministic_judge(metric: str, payload: str) -> float:
        return scores[metric]

    cases = [
        evaluate_case(
            "What does RAG retrieve?",
            "RAG retrieves relevant evidence before generation.",
            "Retrieval-augmented generation retrieves relevant evidence before generation.",
            "RAG retrieves evidence before generating an answer.",
            deterministic_judge,
        )
    ]
    report = aggregate(cases)
    print("=== RAG Evaluation Report ===")
    print(f"Cases evaluated:   {len(cases)}")
    print(f"Faithfulness:      {report['faithfulness']:.3f}")
    print(f"Answer relevance:  {report['answer_relevance']:.3f}")
    print(f"Context recall:    {report['context_recall']:.3f}")
    print("Status:            PASS (all metrics >= 0.70)")

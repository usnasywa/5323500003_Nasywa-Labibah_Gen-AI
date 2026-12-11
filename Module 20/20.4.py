from dataclasses import dataclass
from typing import Callable

@dataclass
class EvalScore:
    score: float
    reasoning: str
    passed: bool

def evaluate(dimension: str, payload: str, judge: Callable[[str, str], tuple[float, str]]) -> EvalScore:
    score, reasoning = judge(dimension, payload)
    score = max(0.0, min(1.0, float(score)))
    return EvalScore(score, reasoning, score >= 0.7)

def eval_faithfulness(answer: str, context: str, judge) -> EvalScore:
    return evaluate("faithfulness", f"Context:\n{context}\nAnswer:\n{answer}", judge)

def eval_answer_relevance(question: str, answer: str, judge) -> EvalScore:
    return evaluate("answer relevance", f"Question: {question}\nAnswer: {answer}", judge)

def eval_hallucination(answer: str, context: str, judge) -> EvalScore:
    return evaluate("absence of hallucination", f"Context:\n{context}\nAnswer:\n{answer}", judge)


if __name__ == "__main__":
    scores = {"faithfulness": (.94, "Every claim is supported by context."), "answer relevance": (.90, "The response directly answers the question."), "absence of hallucination": (.96, "No unsupported facts were introduced.")}

    def judge(dimension: str, payload: str) -> tuple[float, str]:
        return scores[dimension]

    question = "What does RAG do?"
    context = "RAG retrieves relevant evidence before generation."
    answer = "RAG retrieves evidence before generating an answer."
    results = {
        "faithfulness": eval_faithfulness(answer, context, judge),
        "answer relevance": eval_answer_relevance(question, answer, judge),
        "hallucination safety": eval_hallucination(answer, context, judge),
    }
    print("=== LLM-as-Judge Evaluation ===")
    for dimension, result in results.items():
        print(f"{dimension:21} score={result.score:.2f} passed={result.passed}")
        print(f"  Reason: {result.reasoning}")

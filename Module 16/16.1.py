from typing import Callable
from types import SimpleNamespace


def hyde_retrieve(query: str, generate_hypothesis: Callable[[str], str], search: Callable[[str, int], list], k: int = 5, use_both: bool = True) -> list:
    hypothesis = generate_hypothesis(query)
    result_lists = [search(hypothesis, k)]
    if use_both:
        result_lists.append(search(query, k))
    best: dict[str, object] = {}
    for results in result_lists:
        for item in results:
            item_id = getattr(item, "id", f"{getattr(item, 'doc_id', '')}:{getattr(item, 'chunk_index', 0)}")
            if item_id not in best or item.score > best[item_id].score:
                best[item_id] = item
    return sorted(best.values(), key=lambda item: item.score, reverse=True)[:k]


if __name__ == "__main__":
    corpus = {
        "hypothesis": [
            SimpleNamespace(id="d1", text="RAG reduces hallucination by grounding answers in retrieved evidence.", score=0.94),
            SimpleNamespace(id="d2", text="Vector search finds semantically related passages.", score=0.81),
        ],
        "query": [
            SimpleNamespace(id="d2", text="Vector search finds semantically related passages.", score=0.88),
            SimpleNamespace(id="d3", text="Prompt templates structure model instructions.", score=0.55),
        ],
    }

    def generate_hypothesis(query: str) -> str:
        return "hypothesis"

    def search(text: str, k: int) -> list:
        return corpus["hypothesis" if text == "hypothesis" else "query"][:k]

    question = "How does RAG reduce hallucination?"
    results = hyde_retrieve(question, generate_hypothesis, search, k=3)
    print("=== Hypothetical Document Embeddings (HyDE) ===")
    print(f"Question:   {question}")
    print("Hypothesis: RAG grounds generated answers in retrieved external evidence.\n")
    for rank, result in enumerate(results, 1):
        print(f"{rank}. {result.id} score={result.score:.2f} - {result.text}")

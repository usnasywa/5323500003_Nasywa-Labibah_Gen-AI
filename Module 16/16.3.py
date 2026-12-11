from collections import defaultdict
from dataclasses import dataclass


@dataclass
class RankedResult:
    id: str
    text: str
    score: float


def reciprocal_rank_fusion(ranked_lists: list[list[RankedResult]], k: int = 60, top_n: int = 5) -> list[RankedResult]:
    scores, lookup = defaultdict(float), {}
    for results in ranked_lists:
        for rank, result in enumerate(results, 1):
            scores[result.id] += 1 / (k + rank)
            lookup[result.id] = result
    return [RankedResult(item_id, lookup[item_id].text, round(scores[item_id], 6)) for item_id in sorted(scores, key=scores.get, reverse=True)[:top_n]]


if __name__ == "__main__":
    dense = [RankedResult("a", "RAG overview", .9), RankedResult("b", "BM25", .7)]
    sparse = [RankedResult("b", "BM25", 12), RankedResult("a", "RAG overview", 8)]
    fused = reciprocal_rank_fusion([dense, sparse])
    print("=== Reciprocal Rank Fusion ===")
    print("Dense ranking:  a -> b")
    print("Sparse ranking: b -> a")
    print("\nFused results:")
    for rank, result in enumerate(fused, 1):
        print(f"{rank}. {result.id} score={result.score:.6f} - {result.text}")

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass
class ChunkQualityScorer:
    min_score: float = 0.45

    def score(self, text: str) -> float:
        words = re.findall(r"\b\w+\b", text.lower())
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        if not words:
            return 0.0
        richness = len(set(words)) / len(words)
        average_sentence = len(words) / max(len(sentences), 1)
        sentence_score = 1.0 if 5 <= average_sentence <= 30 else 0.5
        complete = 1.0 if text.rstrip().endswith((".", "!", "?", ":", "```")) else 0.0
        return round(0.5 * richness + 0.3 * sentence_score + 0.2 * complete, 3)

    def filter(self, chunks: list) -> list:
        return [chunk for chunk in chunks if self.score(chunk.text) >= self.min_score]


def discover_documents(input_dir: str) -> list[Path]:
    root = Path(input_dir)
    return sorted([*root.rglob("*.txt"), *root.rglob("*.md")])


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    top = retrieved_ids[:k]
    return sum(item in relevant_ids for item in top) / max(len(top), 1)


def reciprocal_rank_fusion(rankings: list[list[str]], constant: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (constant + rank)
    return sorted(scores, key=scores.get, reverse=True)


if __name__ == "__main__":
    scorer = ChunkQualityScorer()
    print("quality:", scorer.score("RAG retrieves useful evidence. It grounds generated answers."))
    print("RRF:", reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]]))

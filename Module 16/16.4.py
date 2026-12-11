from dataclasses import dataclass, field
import re
import numpy as np


@dataclass
class HybridDocument:
    id: str
    text: str
    embedding: list[float]
    metadata: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridSearchEngine:
    def __init__(self, alpha: float = 0.5):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha, self.docs, self.bm25, self.matrix = alpha, [], None, None

    def add_documents(self, docs: list[HybridDocument]) -> None:
        from rank_bm25 import BM25Okapi
        self.docs = docs
        self.bm25 = BM25Okapi([tokenize(doc.text) for doc in docs])
        matrix = np.asarray([doc.embedding for doc in docs], dtype=np.float32)
        self.matrix = matrix / np.where(np.linalg.norm(matrix, axis=1, keepdims=True) == 0, 1, np.linalg.norm(matrix, axis=1, keepdims=True))

    def search(self, query: str, query_embedding: list[float], k: int = 5) -> list[tuple[HybridDocument, float]]:
        if self.bm25 is None or self.matrix is None:
            raise RuntimeError("No documents indexed")
        sparse = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        sparse = sparse / sparse.max() if sparse.max() > 0 else sparse
        vector = np.asarray(query_embedding, dtype=np.float32)
        vector = vector / np.linalg.norm(vector) if np.linalg.norm(vector) else vector
        dense = (self.matrix @ vector + 1) / 2
        scores = self.alpha * dense + (1 - self.alpha) * sparse
        indices = np.argsort(scores)[::-1][:k]
        return [(self.docs[int(index)], float(scores[index])) for index in indices]


if __name__ == "__main__":
    documents = [
        HybridDocument("d1", "RAG combines retrieval with language model generation.", [1.0, 0.2, 0.0]),
        HybridDocument("d2", "BM25 performs sparse keyword retrieval.", [0.1, 1.0, 0.0]),
        HybridDocument("d3", "Banana bread is baked in an oven.", [0.0, 0.1, 1.0]),
    ]
    engine = HybridSearchEngine(alpha=0.6)
    engine.add_documents(documents)
    query = "RAG retrieval and generation"
    results = engine.search(query, [1.0, 0.3, 0.0], k=3)
    print("=== Hybrid Search: BM25 + Dense Vectors ===")
    print("Alpha: 0.6 dense / 0.4 sparse")
    print(f"Query: {query}\n")
    for rank, (document, score) in enumerate(results, 1):
        print(f"{rank}. {document.id} score={score:.4f} - {document.text}")

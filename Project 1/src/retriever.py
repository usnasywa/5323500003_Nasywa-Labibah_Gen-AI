from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int
    chunk_index: int
    score: float


class Retriever:
    def __init__(self, index):
        self.index = index

    def retrieve(self, query: str, k: int = 6, sources: list[str] | None = None) -> list[RetrievedChunk]:
        if not self.index.collection.count():
            return []

        query_vector = self.index.embed([query], task_type="RETRIEVAL_QUERY")[0]
        kwargs = {
            "query_embeddings": [query_vector],
            "n_results": min(k, self.index.collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if sources:
            kwargs["where"] = {"source": {"$in": sources}}

        result = self.index.collection.query(**kwargs)
        return [
            RetrievedChunk(
                text,
                meta["source"],
                meta["page"],
                meta["chunk_index"],
                round(1 - distance / 2, 4),
            )
            for text, distance, meta in zip(
                result["documents"][0],
                result["distances"][0],
                result["metadatas"][0],
            )
        ]
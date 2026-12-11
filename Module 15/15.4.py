from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    def __init__(self, collection, embed_fn: Callable[[list[str]], list[list[float]]]):
        self.collection = collection
        self.embed_fn = embed_fn

    def retrieve(self, query: str, k: int = 5, metadata_filter: dict | None = None) -> list[RetrievedChunk]:
        if self.collection.count() == 0:
            return []
        kwargs = {
            "query_embeddings": [self.embed_fn([query])[0]],
            "n_results": min(k, self.collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            kwargs["where"] = metadata_filter
        result = self.collection.query(**kwargs)
        chunks = [
            RetrievedChunk(text, meta.get("doc_id", ""), meta.get("chunk_index", 0), round(1 - distance / 2, 4), meta)
            for text, distance, meta in zip(result["documents"][0], result["distances"][0], result["metadatas"][0])
        ]
        return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)


if __name__ == "__main__":
    from importlib.util import module_from_spec, spec_from_file_location

    def load_sibling(filename: str, name: str):
        spec = spec_from_file_location(name, Path(__file__).with_name(filename))
        module = module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        return module

    chunking = load_sibling("15.2.2.py", "chunking")
    indexing = load_sibling("15.2.3.py", "indexing")
    source = Path(__file__).parent / "data" / "docs" / "rag_notes.txt"
    chunks = chunking.sentence_chunk(source.read_text(encoding="utf-8"), source.stem, sentences_per_chunk=1, overlap_sentences=0)
    indexer = indexing.RAGIndexer(collection_name="module15_retrieval_demo", persist_dir="data/chroma_module15")
    indexer.index_chunks(chunks, {"topic": "rag"})
    retriever = RAGRetriever(indexer.collection, indexing.embed_texts)
    query = "How does reranking improve retrieval?"
    results = retriever.retrieve(query, k=3, metadata_filter={"topic": {"$eq": "rag"}})

    print("=== Semantic Retrieval Pipeline ===")
    print(f"Query: {query}")
    print("Filter: topic == 'rag'")
    print("\nTop results:")
    for rank, result in enumerate(results, 1):
        print(f"{rank}. score={result.score:.4f} source={result.doc_id} chunk={result.chunk_index}")
        print(f"   {result.text}")

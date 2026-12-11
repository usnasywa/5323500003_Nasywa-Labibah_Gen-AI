from pathlib import Path
from typing import Any, Callable

from _gemini_client import embed_texts, embedding_model, provider_name


class RAGIndexer:
    def __init__(
        self,
        collection_name: str = "rag_docs",
        persist_dir: str = "data/chroma_db",
        embed_fn: Callable[[list[str]], list[list[float]]] = embed_texts,
    ):
        import chromadb

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self._client.get_or_create_collection(
            collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embed_fn = embed_fn

    def index_chunks(self, chunks: list[Any], extra_metadata: dict | None = None) -> int:
        ids = [f"{c.doc_id}_chunk_{c.chunk_index}" for c in chunks]
        existing = set(self.collection.get(ids=ids, include=[])["ids"]) if ids else set()
        fresh = [(chunk_id, chunk) for chunk_id, chunk in zip(ids, chunks) if chunk_id not in existing]
        if not fresh:
            return 0

        texts = [chunk.text for _, chunk in fresh]
        self.collection.add(
            ids=[chunk_id for chunk_id, _ in fresh],
            documents=texts,
            embeddings=self.embed_fn(texts),
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    **(extra_metadata or {}),
                }
                for _, c in fresh
            ],
        )
        return len(fresh)

    def delete_document(self, doc_id: str) -> int:
        ids = self.collection.get(where={"doc_id": {"$eq": doc_id}}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    @property
    def count(self) -> int:
        return self.collection.count()


if __name__ == "__main__":
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("chunking", Path(__file__).with_name("15.2.2.py"))
    chunking = module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(chunking)

    source = Path(__file__).parent / "data" / "docs" / "rag_notes.txt"
    chunks = chunking.sentence_chunk(
        source.read_text(encoding="utf-8"),
        source.stem,
        sentences_per_chunk=1,
        overlap_sentences=0,
    )

    indexer = RAGIndexer(
        collection_name="module15_gemini_embedding_demo",
        persist_dir="data/chroma_module15",
    )
    added = indexer.index_chunks(chunks, {"source": source.name})

    sample = indexer.collection.get(limit=1, include=["embeddings"])
    sample_embeddings = sample.get("embeddings")
    vector_dim = len(sample_embeddings[0]) if sample_embeddings is not None and len(sample_embeddings) > 0 else 0

    print("=== Batched Embeddings and Persistent Index ===")
    print(f"Provider:         {provider_name()}")
    print(f"Embedding model:  {embedding_model()}")
    print(f"Documents:        1 ({source.name})")
    print(f"Chunks:           {len(chunks)}")
    print(f"Vector dimension: {vector_dim:>5}")
    print(f"Newly indexed:    {added}")
    print(f"Collection size:  {indexer.count}")
from pathlib import Path
import chromadb
from google.genai import types

from src.config import embedding_model, gemini_client
from src.ingestion import ingest_file

BATCH_SIZE = 100


class ResearchIndex:
    def __init__(self, persist_dir: str = "data/chroma_db"):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.collection = chromadb.PersistentClient(path=persist_dir).get_or_create_collection(
            "research_docs_gemini",
            metadata={"hnsw:space": "cosine"},
        )
        self.client = gemini_client()

    def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        if not texts:
            return []

        model_name = embedding_model()
        vectors: list[list[float]] = []

        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            response = self.client.models.embed_content(
                model=model_name,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            if not response.embeddings:
                raise RuntimeError("Gemini API returned empty embeddings.")
            vectors.extend(list(item.values) for item in response.embeddings if item.values is not None)

        return vectors

    def add_file(self, path: str, source_name: str | None = None) -> int:
        chunks = ingest_file(path)
        if source_name:
            for chunk in chunks:
                chunk.source = source_name
                chunk.__post_init__()

        existing = set(self.collection.get(include=[])["ids"])
        chunks = [chunk for chunk in chunks if chunk.doc_id not in existing]
        if chunks:
            self.collection.add(
                ids=[c.doc_id for c in chunks],
                documents=[c.text for c in chunks],
                embeddings=self.embed([c.text for c in chunks], task_type="RETRIEVAL_DOCUMENT"),
                metadatas=[
                    {"source": c.source, "page": c.page or 0, "chunk_index": c.chunk_index}
                    for c in chunks
                ],
            )
        return len(chunks)

    def sources(self) -> list[str]:
        if not self.collection.count():
            return []
        return sorted({m["source"] for m in self.collection.get(include=["metadatas"])["metadatas"]})

    def remove(self, source: str) -> int:
        ids = self.collection.get(where={"source": {"$eq": source}}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)
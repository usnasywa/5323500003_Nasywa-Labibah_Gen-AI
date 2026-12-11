from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()

class IndexRequest(BaseModel):
    collection_name: str = "default"
    documents: list[dict] = Field(min_length=1, max_length=100)

class QueryRequest(BaseModel):
    collection_name: str = "default"
    query: str = Field(min_length=1, max_length=5000)
    k: int = Field(default=5, ge=1, le=20)

@router.post("/rag/index")
async def index_documents(body: IndexRequest, request: Request) -> dict:
    import chromadb
    if not hasattr(request.app.state, "chroma"):
        request.app.state.chroma = chromadb.Client()
        request.app.state.collections = {}
    collection = request.app.state.collections.setdefault(body.collection_name, request.app.state.chroma.get_or_create_collection(body.collection_name, metadata={"hnsw:space": "cosine"}))
    texts = [document["text"] for document in body.documents]
    import os
    response = await request.app.state.openai.embeddings.create(model=os.getenv("AMANAI_EMBEDDING_MODEL", "amanai/bge-m3"), input=texts)
    collection.add(ids=[f"{body.collection_name}_{collection.count()+i}" for i in range(len(texts))], documents=texts, embeddings=[item.embedding for item in sorted(response.data, key=lambda item: item.index)], metadatas=[document.get("metadata", {}) for document in body.documents])
    return {"indexed": len(texts), "total": collection.count()}

@router.post("/rag/query")
async def query_documents(body: QueryRequest, request: Request) -> dict:
    collection = getattr(request.app.state, "collections", {}).get(body.collection_name)
    if collection is None: raise HTTPException(404, "Collection not found")
    import os
    response = await request.app.state.openai.embeddings.create(model=os.getenv("AMANAI_EMBEDDING_MODEL", "amanai/bge-m3"), input=[body.query])
    result = collection.query(query_embeddings=[response.data[0].embedding], n_results=min(body.k, collection.count()), include=["documents", "distances", "metadatas"])
    sources = [{"text": text, "score": round(1-distance/2, 4), **metadata} for text, distance, metadata in zip(result["documents"][0], result["distances"][0], result["metadatas"][0])]
    return {"query": body.query, "sources": sources, "chunks_used": len(sources)}

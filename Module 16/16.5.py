from typing import Callable


def multi_hop_rag(question: str, retrieve: Callable[[str, int], list], plan_follow_up: Callable[[str, list], str | None], max_hops: int = 3, k_per_hop: int = 3) -> dict:
    chunks, seen, queries = [], set(), [question]
    for hop in range(max_hops):
        for chunk in retrieve(queries[-1], k_per_hop):
            key = f"{getattr(chunk, 'doc_id', '')}:{getattr(chunk, 'chunk_index', '')}:{getattr(chunk, 'text', '')[:30]}"
            if key not in seen:
                seen.add(key)
                chunks.append(chunk)
        if hop == max_hops - 1:
            break
        follow_up = plan_follow_up(question, chunks)
        if not follow_up:
            break
        queries.append(follow_up)
    return {"chunks": chunks, "hops": len(queries), "queries_used": queries}


if __name__ == "__main__":
    from types import SimpleNamespace

    knowledge = {
        "Who created Python and where did he work?": [SimpleNamespace(doc_id="python", chunk_index=0, text="Python was created by Guido van Rossum.")],
        "Where did Guido van Rossum work?": [SimpleNamespace(doc_id="guido", chunk_index=0, text="Guido van Rossum worked at Google, Dropbox, and Microsoft.")],
    }

    def retrieve(query: str, k: int) -> list:
        return knowledge.get(query, [])[:k]

    def plan_follow_up(question: str, chunks: list) -> str | None:
        return "Where did Guido van Rossum work?" if len(chunks) == 1 else None

    question = "Who created Python and where did he work?"
    result = multi_hop_rag(question, retrieve, plan_follow_up)
    print("=== Iterative Multi-Hop Retrieval ===")
    print(f"Question: {question}")
    print(f"Hops used: {result['hops']}")
    for hop, query in enumerate(result["queries_used"], 1):
        print(f"Hop {hop}: {query}")
    print("\nEvidence:")
    for chunk in result["chunks"]:
        print(f"- [{chunk.doc_id}] {chunk.text}")

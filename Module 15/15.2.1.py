STAGES = {
    "indexing": ["load", "chunk", "embed", "store"],
    "retrieval": ["embed query", "search", "rerank", "select top-k"],
    "generation": ["build prompt", "call LLM", "return grounded answer"],
}

FAILURE_MODES = {
    "retrieval failure": "Tune chunking, embeddings, and metadata filters.",
    "context too long": "Reduce top-k or enforce a context budget.",
    "hallucination": "Require context-only answers and evaluate faithfulness.",
    "stale index": "Re-index changed documents and deduplicate chunks.",
}

if __name__ == "__main__":
    for stage, steps in STAGES.items():
        print(f"{stage.title()}: {' -> '.join(steps)}")
    for failure, fix in FAILURE_MODES.items():
        print(f"- {failure}: {fix}")

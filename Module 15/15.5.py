from dataclasses import dataclass


@dataclass
class RAGPromptBuilder:
    max_context_chars: int = 8000
    system_template: str = (
        "Answer using ONLY the provided context. If it is insufficient, say "
        "you do not have enough information. Do not invent facts."
    )

    def build(self, query: str, chunks: list, min_score: float = 0.3) -> tuple[str, str]:
        blocks, used = [], 0
        for number, chunk in enumerate((c for c in chunks if c.score >= min_score), 1):
            block = f"[Source {number}: {chunk.doc_id}, chunk {chunk.chunk_index}]\n{chunk.text}"
            if used + len(block) > self.max_context_chars:
                break
            blocks.append(block)
            used += len(block)
        context = "\n\n---\n\n".join(blocks) or "No relevant context found."
        return self.system_template, f"Context:\n{context}\n\n---\nQuestion: {query}"


if __name__ == "__main__":
    from types import SimpleNamespace
    demo = [SimpleNamespace(text="RAG retrieves evidence.", doc_id="guide", chunk_index=0, score=0.92)]
    print(RAGPromptBuilder().build("What is RAG?", demo)[1])

from dataclasses import dataclass
import re


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks = []
    for idx, start in enumerate(range(0, len(text), chunk_size - overlap)):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(text[start:end], doc_id, idx, start, end))
        if end == len(text):
            break
    return chunks


def recursive_split(text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Split on natural boundaries, then add overlap from the prior chunk."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    separators = ["\n\n", "\n", ". ", "! ", "? ", " "]

    def split_part(part: str, level: int = 0) -> list[str]:
        if len(part) <= chunk_size:
            return [part]
        if level >= len(separators):
            return [part[i:i + chunk_size] for i in range(0, len(part), chunk_size)]
        sep = separators[level]
        pieces, current = part.split(sep), ""
        result = []
        for piece in pieces:
            candidate = f"{current}{sep if current else ''}{piece}"
            if current and len(candidate) > chunk_size:
                result.extend(split_part(current, level + 1))
                current = piece
            else:
                current = candidate
        if current:
            result.extend(split_part(current, level + 1))
        return result

    raw = [part for part in split_part(text.strip()) if part]
    result = []
    cursor = 0
    for idx, part in enumerate(raw):
        value = (raw[idx - 1][-overlap:] + part) if idx and overlap else part
        start = max(0, cursor - (overlap if idx else 0))
        result.append(Chunk(value, doc_id, idx, start, start + len(value)))
        cursor += len(part)
    return result


def sentence_chunk(text: str, doc_id: str, sentences_per_chunk: int = 5, overlap_sentences: int = 1) -> list[Chunk]:
    if sentences_per_chunk <= 0 or not 0 <= overlap_sentences < sentences_per_chunk:
        raise ValueError("Invalid sentence chunk settings")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    step, chunks = sentences_per_chunk - overlap_sentences, []
    for start in range(0, len(sentences), step):
        value = " ".join(sentences[start:start + sentences_per_chunk])
        if value:
            chunks.append(Chunk(value, doc_id, len(chunks), 0, len(value)))
    return chunks


if __name__ == "__main__":
    sample = "RAG retrieves relevant context. It grounds an LLM answer. Chunking quality affects retrieval. " * 5
    for strategy in (fixed_char_chunk, recursive_split, sentence_chunk):
        kwargs = {"chunk_size": 100, "overlap": 15} if strategy != sentence_chunk else {"sentences_per_chunk": 3, "overlap_sentences": 1}
        chunks = strategy(sample, "demo", **kwargs)
        print(strategy.__name__, len(chunks), chunks[0])

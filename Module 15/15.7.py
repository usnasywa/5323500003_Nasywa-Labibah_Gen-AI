from dataclasses import dataclass
import re

_ABBREVIATIONS = (
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)"
    r"(?<!\bSr)(?<!\bJr)(?<!\bvs)(?<!\betc)(?<!\be\.g)(?<!\bi\.e)"
)
_SENTENCE_BOUNDARY_RE = re.compile(rf"{_ABBREVIATIONS}(?:(?<=[.!?])|(?<=[.!?][\"'\)\]]))\s+")
_PUNCTUATION_SEPARATORS = {". ", "! ", "? "}


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def _validate_window(size: int, overlap: int, label: str) -> None:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError(f"Require {label} > 0 and 0 <= overlap < {label}")


def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Split text into fixed-size character windows with exact source offsets."""
    _validate_window(chunk_size, overlap, "chunk_size")
    if not text:
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for idx, start in enumerate(range(0, len(text), step)):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(text[start:end], doc_id, idx, start, end))
        if end == len(text):
            break
    return chunks


def _split_atomic_spans(text: str, start: int, end: int, sep: str) -> list[tuple[int, int]]:
    """Split text[start:end] on sep while preserving exact character offsets and punctuation."""
    spans: list[tuple[int, int]] = []
    cursor = start
    search_pos = start
    keep_first_char = sep in _PUNCTUATION_SEPARATORS

    while True:
        idx = text.find(sep, search_pos, end)
        if idx == -1:
            break
        piece_end = idx + 1 if keep_first_char else idx
        if piece_end > cursor:
            spans.append((cursor, piece_end))
        cursor = idx + len(sep)
        search_pos = cursor

    if cursor < end:
        spans.append((cursor, end))
    return spans


def recursive_split(text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Split on natural boundaries using source spans so offsets and punctuation stay intact."""
    _validate_window(chunk_size, overlap, "chunk_size")
    if not text or not text.strip():
        return []

    separators = ["\n\n", "\n", ". ", "! ", "? ", " "]

    def split_span(start: int, end: int, level: int = 0) -> list[tuple[int, int]]:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start >= end:
            return []
        if end - start <= chunk_size:
            return [(start, end)]
        if level >= len(separators):
            return [(i, min(i + chunk_size, end)) for i in range(start, end, chunk_size)]

        sep = separators[level]
        atomic_spans = _split_atomic_spans(text, start, end, sep)
        if len(atomic_spans) <= 1:
            return split_span(start, end, level + 1)

        merged: list[tuple[int, int]] = []
        cur_start, cur_end = -1, -1

        for p_start, p_end in atomic_spans:
            if p_end - p_start > chunk_size:
                if cur_start != -1:
                    merged.append((cur_start, cur_end))
                    cur_start, cur_end = -1, -1
                merged.extend(split_span(p_start, p_end, level + 1))
                continue

            if cur_start == -1:
                cur_start, cur_end = p_start, p_end
            elif p_end - cur_start <= chunk_size:
                cur_end = p_end
            else:
                merged.append((cur_start, cur_end))
                cur_start, cur_end = p_start, p_end

        if cur_start != -1:
            merged.append((cur_start, cur_end))
        return merged

    raw_spans = split_span(0, len(text))
    chunks: list[Chunk] = []
    for idx, (cur_start, cur_end) in enumerate(raw_spans):
        start = cur_start
        if idx > 0 and overlap > 0:
            prev_start, prev_end = raw_spans[idx - 1]
            room = max(0, chunk_size - (cur_end - cur_start))
            max_ov = min(overlap, prev_end - prev_start, room)
            if max_ov > 0:
                start = max(prev_start, prev_end - max_ov)
        chunks.append(Chunk(text[start:cur_end], doc_id, idx, start, cur_end))
    return chunks


def sentence_chunk(
    text: str,
    doc_id: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Group sentences into overlapping windows with accurate source character offsets."""
    _validate_window(sentences_per_chunk, overlap_sentences, "sentences_per_chunk")
    stripped = text.strip()
    if not stripped:
        return []

    base_offset = len(text) - len(text.lstrip())
    sentence_spans: list[tuple[int, int]] = []
    cursor = 0

    for match in _SENTENCE_BOUNDARY_RE.finditer(stripped):
        end = match.start()
        if end > cursor:
            sentence_spans.append((base_offset + cursor, base_offset + end))
        cursor = match.end()

    if cursor < len(stripped):
        sentence_spans.append((base_offset + cursor, base_offset + len(stripped)))

    step = sentences_per_chunk - overlap_sentences
    chunks: list[Chunk] = []

    for start in range(0, len(sentence_spans), step):
        end = min(start + sentences_per_chunk, len(sentence_spans))
        window = sentence_spans[start:end]
        char_start = window[0][0]
        char_end = window[-1][1]
        value = re.sub(r"\s+", " ", text[char_start:char_end]).strip()
        if value:
            chunks.append(Chunk(value, doc_id, len(chunks), char_start, char_end))
        if end >= len(sentence_spans):
            break

    return chunks


if __name__ == "__main__":
    sample = "RAG retrieves relevant context. It grounds an LLM answer. Chunking quality affects retrieval. " * 5
    for strategy in (fixed_char_chunk, recursive_split, sentence_chunk):
        kwargs = (
            {"chunk_size": 100, "overlap": 15}
            if strategy != sentence_chunk
            else {"sentences_per_chunk": 3, "overlap_sentences": 1}
        )
        chunks = strategy(sample, "demo", **kwargs)
        print(strategy.__name__, len(chunks), chunks[0])
import re

def extract_cited_sources(answer: str, chunks: list) -> list[dict]:
    indices = []
    for match in re.finditer(r"\[Source\s*(\d+)\]", answer):
        index = int(match.group(1)) - 1
        if 0 <= index < len(chunks) and index not in indices: indices.append(index)
    return [{"number": index + 1, "source": chunks[index].source, "page": chunks[index].page, "score": chunks[index].score} for index in indices]

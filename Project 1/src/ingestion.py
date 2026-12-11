from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import re

@dataclass
class DocumentChunk:
    text: str
    source: str
    page: int | None
    chunk_index: int
    doc_id: str = field(init=False)
    def __post_init__(self): self.doc_id = hashlib.md5(f"{self.source}:{self.page}:{self.chunk_index}:{self.text}".encode()).hexdigest()[:12]

def load(path: str | Path) -> list[tuple[str, int]]:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pdfplumber
        with pdfplumber.open(path) as pdf: return [((page.extract_text() or "").strip(), number) for number, page in enumerate(pdf.pages, 1) if (page.extract_text() or "").strip()]
    if path.suffix.lower() in {".txt", ".md"}: return [(path.read_text(encoding="utf-8", errors="ignore"), 1)]
    raise ValueError("Supported types: PDF, TXT, MD")

def chunk_page(text: str, source: str, page: int, start_index: int = 0, chunk_size: int = 800, overlap: int = 100) -> list[DocumentChunk]:
    paragraphs, result, current = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()], [], ""
    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}".strip()
        if current and len(candidate) > chunk_size:
            result.append(DocumentChunk(current, source, page, start_index + len(result)))
            current = current[-overlap:] + "\n\n" + paragraph
        else: current = candidate
    if current: result.append(DocumentChunk(current, source, page, start_index + len(result)))
    return result

def ingest_file(path: str | Path) -> list[DocumentChunk]:
    source, output = Path(path).name, []
    for text, page in load(path): output.extend(chunk_page(text, source, page, len(output)))
    return output

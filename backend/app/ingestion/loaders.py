from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class LoadedSection:
    """Logical section extracted from a source document."""

    text: str
    section_header: str | None = None
    page_number: int | None = None


@dataclass(frozen=True)
class LoadedDocument:
    """Normalized document output from a file or raw text loader."""

    title: str
    doc_type: str
    source_uri: str
    raw_bytes: bytes
    sections: list[LoadedSection]


def load_document_bytes(
    filename: str,
    content: bytes,
    source_uri: str | None = None,
) -> LoadedDocument:
    """Parse PDF, Markdown, or plain text bytes into structured sections."""
    path = Path(filename)
    ext = path.suffix.lower()
    uri = source_uri or filename
    title = path.stem.replace("_", " ").replace("-", " ").title()

    if ext == ".pdf":
        return _load_pdf(title=title, uri=uri, content=content)
    if ext in {".md", ".markdown"}:
        return _load_markdown(title=title, uri=uri, content=content)
    if ext in {".txt", ".text", ".log", ".csv", ".json", ".jsonl"}:
        text = content.decode("utf-8", errors="replace").strip()
        sections = [LoadedSection(text=text)] if text else []
        return LoadedDocument(
            title=title,
            doc_type=ext.lstrip(".") or "txt",
            source_uri=uri,
            raw_bytes=content,
            sections=sections,
        )

    raise ValueError(f"Unsupported document extension: {ext or '(none)'}")


def _load_pdf(title: str, uri: str, content: bytes) -> LoadedDocument:
    reader = PdfReader(BytesIO(content))
    sections: list[LoadedSection] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            sections.append(LoadedSection(text=extracted, page_number=idx))
    return LoadedDocument(
        title=title,
        doc_type="pdf",
        source_uri=uri,
        raw_bytes=content,
        sections=sections,
    )


def _load_markdown(title: str, uri: str, content: bytes) -> LoadedDocument:
    text = content.decode("utf-8", errors="replace")
    lines = text.splitlines()

    sections: list[LoadedSection] = []
    current_header: str | None = None
    buffer: list[str] = []
    doc_title = title

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(LoadedSection(text=body, section_header=current_header))
                buffer = []
            header_text = stripped.lstrip("#").strip()
            if stripped.startswith("# ") and current_header is None and doc_title == title:
                doc_title = header_text
            current_header = header_text
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(LoadedSection(text=body, section_header=current_header))

    return LoadedDocument(
        title=doc_title,
        doc_type="md",
        source_uri=uri,
        raw_bytes=content,
        sections=sections,
    )

"""Hai chiến lược phân đoạn để so sánh trong RQ1."""

import hashlib
import re
from collections.abc import Iterable

from src.common.models import Chunk, Document
from src.common.source_ids import make_source_id

CHAPTER_RE = re.compile(r"^\s*(?:CHƯƠNG|Chương)\s+([IVXLCDM0-9]+)\b.*$", re.IGNORECASE)
ARTICLE_RE = re.compile(r"^\s*(?:Điều|ĐIỀU)\s+(\d+[a-zA-Z]?)\s*[.:–-]?\s*(.*)$")
CLAUSE_RE = re.compile(r"^\s*(\d+)\s*[.]\s+(.+)$")


def _source_spans(text: str) -> list[tuple[int, int, str, str | None]]:
    """Lấy khoảng ký tự thuộc Điều/Khoản để nhãn cố định không phụ thuộc chunk ID."""
    spans: list[tuple[int, int, str, str | None]] = []
    article: str | None = None
    clause: str | None = None
    segment_start = 0
    offset = 0
    for line in text.splitlines(keepends=True):
        article_match = ARTICLE_RE.match(line)
        clause_match = CLAUSE_RE.match(line)
        next_article = article_match.group(1) if article_match else None
        next_clause = clause_match.group(1) if clause_match and article else None
        if article_match or (clause_match and article):
            if article is not None and offset > segment_start:
                spans.append((segment_start, offset, article, clause))
            if article_match:
                article, clause = next_article, None
            else:
                clause = next_clause
            segment_start = offset
        offset += len(line)
    if article is not None and len(text) > segment_start:
        spans.append((segment_start, len(text), article, clause))
    return spans


def _source_ids_for_range(
    document_id: str, spans: list[tuple[int, int, str, str | None]], start: int, end: int
) -> list[str]:
    source_ids: list[str] = []
    for span_start, span_end, article, clause in spans:
        if span_start < end and span_end > start:
            article_id = make_source_id(document_id, article)
            source_ids.append(article_id)
            if clause:
                source_ids.append(make_source_id(document_id, article, clause))
    return list(dict.fromkeys(source_ids))


def _chunk_id(document_id: str, ordinal: int, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return f"{document_id}:{ordinal:05d}:{digest}"


def fixed_overlap(document: Document, size: int = 1000, overlap: int = 200) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Cần size > overlap >= 0 cho phân đoạn cố định")
    text = document.text
    source_spans = _source_spans(text)
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + size // 2, end)
            if boundary > start:
                end = boundary
        content = text[start:end].strip()
        if content:
            ordinal = len(chunks)
            article_ids = list(dict.fromkeys(ARTICLE_RE.findall(content)))
            source_ids = _source_ids_for_range(document.document_id, source_spans, start, end)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(document.document_id, ordinal, content),
                    document_id=document.document_id,
                    text=content,
                    metadata={
                        **document.metadata,
                        "articles": [f"Điều {article_id[0]}" for article_id in article_ids],
                        "source_ids": source_ids,
                        "start_char": start,
                        "end_char": end,
                    },
                )
            )
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _split_long_section(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    clauses = re.split(r"(?=^\s*\d+\s*[.]\s+)", text, flags=re.MULTILINE)
    if len(clauses) == 1:
        lines = text.splitlines()
        groups: list[str] = []
        current: list[str] = []
        for line in lines:
            if current and len("\n".join([*current, line])) > max_chars:
                groups.append("\n".join(current))
                current = []
            current.append(line)
        if current:
            groups.append("\n".join(current))
        return groups
    groups = []
    current = ""
    for clause in clauses:
        if current and len(current) + len(clause) > max_chars:
            groups.append(current.strip())
            current = ""
        current = f"{current}\n{clause}" if current else clause
    if current.strip():
        groups.append(current.strip())
    return groups


def legal_hierarchical(document: Document, max_chars: int = 1800) -> list[Chunk]:
    if max_chars <= 0:
        raise ValueError("max_chars phải lớn hơn 0")
    sections: list[tuple[str, str, str]] = []
    chapter = ""
    article = ""
    body: list[str] = []

    def save_article() -> None:
        nonlocal body
        if article and body:
            sections.append((chapter, article, "\n".join(body).strip()))
        body = []

    for line in document.text.splitlines():
        chapter_match = CHAPTER_RE.match(line)
        article_match = ARTICLE_RE.match(line)
        if chapter_match:
            save_article()
            chapter = chapter_match.group(0).strip()
            article = ""
        elif article_match:
            save_article()
            article = f"Điều {article_match.group(1)}"
            title = article_match.group(2).strip()
            body = [title] if title else []
        elif article:
            body.append(line)
        elif line.strip():
            body.append(line)
    save_article()

    if not sections:
        # Giữ nguyên nội dung nếu tài liệu không có tiêu đề Điều nhận diện được.
        sections = [("", "", document.text)]

    chunks: list[Chunk] = []
    for chapter_name, article_name, section_text in sections:
        heading = "\n".join(part for part in [chapter_name, article_name] if part)
        content = "\n".join(part for part in [heading, section_text] if part)
        for piece in _split_long_section(content, max_chars):
            ordinal = len(chunks)
            clause_match = next(
                (CLAUSE_RE.match(line) for line in piece.splitlines() if CLAUSE_RE.match(line)),
                None,
            )
            article_match = re.match(r"^Điều\s+([\d]+[a-zA-Z]?)", article_name)
            article_number = article_match.group(1) if article_match else None
            source_ids = (
                [make_source_id(document.document_id, article_number)]
                if article_number
                else []
            )
            if article_number:
                source_ids.extend(
                    make_source_id(document.document_id, article_number, match.group(1))
                    for match in CLAUSE_RE.finditer(piece)
                )
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(document.document_id, ordinal, piece),
                    document_id=document.document_id,
                    text=piece,
                    metadata={
                        **document.metadata,
                        "chapter": chapter_name or None,
                        "article": article_name or None,
                        "articles": [article_name] if article_name else [],
                        "clause": clause_match.group(1) if clause_match else None,
                        "source_ids": list(dict.fromkeys(source_ids)),
                    },
                )
            )
    return chunks


def chunk_documents(
    documents: Iterable[Document], strategy: str, *, fixed_size: int = 1000,
    overlap: int = 200, max_chars: int = 1800
) -> list[Chunk]:
    chunker = {
        "fixed_overlap": lambda document: fixed_overlap(document, fixed_size, overlap),
        "legal_hierarchical": lambda document: legal_hierarchical(document, max_chars),
    }.get(strategy)
    if chunker is None:
        raise ValueError(f"Chiến lược phân đoạn không được hỗ trợ: {strategy}")
    return [chunk for document in documents for chunk in chunker(document)]

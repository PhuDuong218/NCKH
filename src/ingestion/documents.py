"""Trích xuất văn bản từ PDF, DOCX và TXT mà không làm mất tên nguồn."""

from pathlib import Path
import csv

from src.common.models import Document

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt"}


def extract_document(path: str | Path) -> Document:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Định dạng chưa được hỗ trợ: {source.suffix}")

    if suffix == ".pdf":
        import fitz

        with fitz.open(source) as pdf:
            text = "\n\n".join(page.get_text("text") for page in pdf)
    elif suffix == ".docx":
        from docx import Document as WordDocument

        word = WordDocument(source)
        paragraphs = [paragraph.text for paragraph in word.paragraphs]
        tables = [
            "\n".join(" | ".join(cell.text for cell in row.cells) for row in table.rows)
            for table in word.tables
        ]
        text = "\n".join(part for part in ["\n".join(paragraphs), *tables] if part.strip())
    else:
        text = source.read_text(encoding="utf-8-sig")

    normalized = "\n".join(line.strip() for line in text.splitlines())
    normalized = "\n".join(line for line in normalized.splitlines() if line)
    if not normalized.strip():
        raise ValueError(f"Không trích xuất được văn bản từ {source.name}")
    return Document(
        document_id=source.stem,
        text=normalized,
        metadata={"doc_name": source.name, "source_path": source.name},
    )


def load_documents(directory: str | Path, manifest_path: str | Path | None = None) -> list[Document]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {root}")
    files = sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    documents = [extract_document(path) for path in files]
    document_ids = [document.document_id for document in documents]
    duplicates = sorted({doc_id for doc_id in document_ids if document_ids.count(doc_id) > 1})
    if duplicates:
        raise ValueError(f"Tên tệp trùng document_id; hãy đổi tên để phân biệt: {duplicates}")
    if manifest_path is None or not Path(manifest_path).exists():
        return documents

    with Path(manifest_path).open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
        required_columns = {
            "document_id", "doc_code", "issued_year", "effective_from", "effective_to", "is_effective"
        }
        if not required_columns.issubset(set(manifest_rows[0]) if manifest_rows else set()):
            raise ValueError(f"manifest.csv cần các cột: {sorted(required_columns)}")
        manifest_ids = [row.get("document_id", "").strip() for row in manifest_rows]
        duplicates = sorted({doc_id for doc_id in manifest_ids if manifest_ids.count(doc_id) > 1})
        if duplicates:
            raise ValueError(f"document_id bị lặp trong manifest.csv: {duplicates}")
        manifest = {row["document_id"].strip(): row for row in manifest_rows}
    for document in documents:
        row = manifest.get(document.document_id)
        if row is None:
            continue
        is_effective = row.get("is_effective", "").strip().casefold()
        if is_effective not in {"true", "false"}:
            raise ValueError(
                f"is_effective của {document.document_id} phải ghi true hoặc false"
            )
        document.metadata.update(
            {
                "doc_code": row.get("doc_code", "").strip() or None,
                "issued_year": row.get("issued_year", "").strip() or None,
                "effective_from": row.get("effective_from", "").strip() or None,
                "effective_to": row.get("effective_to", "").strip() or None,
                "is_effective": is_effective == "true",
            }
        )
    return documents

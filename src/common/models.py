"""Kiểu dữ liệu chuẩn hóa cho tài liệu, đoạn văn và câu hỏi đánh giá."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    document_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Chunk":
        """Đọc Chunk theo cả schema chuẩn ({metadata}) lẫn schema phẳng của nhóm dữ liệu."""
        if "chunk_id" not in value or "text" not in value:
            raise ValueError("Mỗi chunk cần có tối thiểu chunk_id và text")
        if "metadata" in value and isinstance(value["metadata"], dict):
            document_id = str(value.get("document_id") or value["metadata"].get("doc_code") or "")
            return cls(
                chunk_id=str(value["chunk_id"]),
                document_id=document_id,
                text=str(value["text"]),
                metadata=dict(value["metadata"]),
            )
        extra_metadata = {
            key: item
            for key, item in value.items()
            if key not in {"chunk_id", "document_id", "text"}
        }
        document_id = str(
            value.get("document_id")
            or value.get("doc_code")
            or value.get("source_file")
            or ""
        )
        return cls(
            chunk_id=str(value["chunk_id"]),
            document_id=document_id,
            text=str(value["text"]),
            metadata=extra_metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class QAItem:
    question_id: str
    question: str
    answer: str
    relevant_source_ids: list[str]
    out_of_scope: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "QAItem":
        """Đọc QAItem theo cả schema cũ và schema dữ liệu bàn giao (qa_dataset.jsonl)."""
        if "question_id" not in value or "question" not in value:
            raise ValueError("Thiếu trường bắt buộc question_id hoặc question")

        if "answer" in value and "relevant_source_ids" in value:
            source_ids = value["relevant_source_ids"]
            if not isinstance(source_ids, list):
                raise ValueError("relevant_source_ids phải là một danh sách")
            return cls(
                question_id=str(value["question_id"]),
                question=str(value["question"]),
                answer=str(value["answer"]),
                relevant_source_ids=[str(item) for item in source_ids],
                out_of_scope=bool(value.get("out_of_scope", False)),
                metadata=dict(value.get("metadata", {})),
            )

        if "reference_answer" not in value:
            missing = sorted({"answer", "relevant_source_ids"} - value.keys())
            raise ValueError(f"Thiếu trường bắt buộc trong câu hỏi: {missing}")

        expected_legal_ids = [str(item) for item in value.get("expected_chunk_ids", [])]
        expected_behavior = str(value.get("expected_behavior", "answer"))
        answerable = bool(value.get("answerable", expected_behavior == "answer"))
        out_of_scope = bool(value.get("out_of_scope", not answerable))
        metadata = dict(value.get("metadata", {}))
        for key in (
            "query_context",
            "category",
            "rationale",
            "must_not_say",
            "expected_behavior",
            "answerable",
            "accepted_alternative",
            "expected_chunk_ids",
            "scope_evidence_chunk_ids",
            "evidence",
            "excluded_version_evidence",
            "diagnostic_evidence",
            "conditional_evidence_chunk_ids",
            "conditional_evidence",
            "fixed_answer_evidence",
            "fixed_scope_evidence",
            "expected_fixed_chunk_ids",
            "fixed_conditional_evidence",
            "expected_conditional_fixed_chunk_ids",
            "review_status",
        ):
            if key in value:
                metadata[key] = value[key]

        return cls(
            question_id=str(value["question_id"]),
            question=str(value["question"]),
            answer=str(value["reference_answer"]),
            relevant_source_ids=expected_legal_ids,
            out_of_scope=out_of_scope,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

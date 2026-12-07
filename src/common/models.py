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
        required = {"question_id", "question", "answer", "relevant_source_ids"}
        missing = required - value.keys()
        if missing:
            raise ValueError(f"Thiếu trường bắt buộc trong câu hỏi: {sorted(missing)}")
        source_ids = value["relevant_source_ids"]
        if not isinstance(source_ids, list):
            raise ValueError("relevant_source_ids phải là một danh sách")
        return cls(
            question_id=str(value["question_id"]),
            question=str(value["question"]),
            answer=str(value["answer"]),
            relevant_source_ids=[str(item) for item in value["relevant_source_ids"]],
            out_of_scope=bool(value.get("out_of_scope", False)),
            metadata=value.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

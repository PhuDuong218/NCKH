"""Lọc chunk theo ngày tra cứu, khóa tuyển sinh và quan hệ sửa đổi."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from src.common.models import Chunk


def _matches_scope(
    effective_from: str | None,
    cohort_min: int | None,
    cohort_max: int | None,
    *,
    as_of: str | None,
    admission_cohort: int | None,
) -> bool:
    """Kiểm tra điều kiện ngày hiệu lực và khóa tuyển sinh."""
    if as_of and effective_from and as_of < str(effective_from):
        return False
    if admission_cohort is not None:
        if cohort_min is not None and admission_cohort < int(cohort_min):
            return False
        if cohort_max is not None and admission_cohort > int(cohort_max):
            return False
    return True


def is_applicability_active(
    applicability: dict[str, Any] | None,
    *,
    as_of: str | None,
    admission_cohort: int | None,
) -> bool:
    """Xác định một điều khoản/mảnh văn bản có nằm trong phạm vi áp dụng không."""
    if not applicability:
        return True
    return _matches_scope(
        applicability.get("effective_from"),
        applicability.get("admission_cohort_min"),
        applicability.get("admission_cohort_max"),
        as_of=as_of,
        admission_cohort=admission_cohort,
    )


def is_superseded_by_amendment(
    relations: Sequence[dict[str, Any]] | None,
    *,
    as_of: str | None,
    admission_cohort: int | None,
) -> bool:
    """Kiểm tra bản gốc đã bị thay thế tại ngữ cảnh truy vấn cụ thể chưa.

    Khi `admission_cohort is None` (thiếu khóa như câu điều kiện), không loại bản gốc
    nếu điều khoản sửa đổi có giới hạn khóa cụ thể, để giữ cả hai nhánh đối chiếu.
    """
    if not relations:
        return False
    for relation in relations:
        if relation.get("type") != "amended_by":
            continue
        cohort_min = relation.get("cohort_min")
        cohort_max = relation.get("cohort_max")
        if admission_cohort is None and (cohort_min is not None or cohort_max is not None):
            continue
        if _matches_scope(
            relation.get("effective_from"),
            cohort_min,
            cohort_max,
            as_of=as_of,
            admission_cohort=admission_cohort,
        ):
            return True
    return False


def _is_fragment_active(
    applicability: dict[str, Any] | None,
    relations: Sequence[dict[str, Any]] | None,
    *,
    as_of: str | None,
    admission_cohort: int | None,
) -> bool:
    return is_applicability_active(
        applicability, as_of=as_of, admission_cohort=admission_cohort
    ) and not is_superseded_by_amendment(
        relations, as_of=as_of, admission_cohort=admission_cohort
    )


def _resolve_fixed_chunk(
    chunk: Chunk,
    *,
    as_of: str | None,
    admission_cohort: int | None,
) -> Chunk | None:
    fragments = chunk.metadata.get("scope_fragments")
    if not isinstance(fragments, list) or not fragments:
        applicability = chunk.metadata.get("applicability")
        relations = chunk.metadata.get("relations")
        if _is_fragment_active(
            applicability, relations, as_of=as_of, admission_cohort=admission_cohort
        ):
            return chunk
        return None

    active_fragments = [
        fragment
        for fragment in fragments
        if _is_fragment_active(
            fragment.get("applicability"),
            fragment.get("relations"),
            as_of=as_of,
            admission_cohort=admission_cohort,
        )
    ]
    if not active_fragments:
        return None
    if len(active_fragments) == len(fragments):
        return chunk

    resolved_text = "\n\n".join(
        str(fragment.get("text", "")).strip()
        for fragment in active_fragments
        if str(fragment.get("text", "")).strip()
    )
    if not resolved_text:
        return None
    updated_metadata = {
        **chunk.metadata,
        "scope_fragments": active_fragments,
        "filtered_out_fragments": len(fragments) - len(active_fragments),
    }
    return replace(chunk, text=resolved_text, metadata=updated_metadata)


def filter_chunks_for_context(
    chunks: Sequence[Chunk],
    *,
    as_of: str | None = None,
    admission_cohort: int | None = None,
    filter_effective_only: bool = True,
) -> list[Chunk]:
    """Lọc chunk hợp lệ cho cả schema cũ (boolean) lẫn schema ngày/khóa mới."""
    if not chunks:
        return []

    uses_legacy_flag = all(isinstance(chunk.metadata.get("is_effective"), bool) for chunk in chunks)
    if uses_legacy_flag:
        if not filter_effective_only:
            return list(chunks)
        filtered = [chunk for chunk in chunks if chunk.metadata.get("is_effective") is True]
        if not filtered:
            raise ValueError("Không còn chunk của văn bản đang hiệu lực")
        return filtered

    # Nếu chưa có schema applicability (ví dụ chunk thủ công chỉ thiếu is_effective), báo lỗi như cũ.
    has_scope_schema = any(
        "applicability" in chunk.metadata or "scope_fragments" in chunk.metadata
        for chunk in chunks
    )
    if filter_effective_only and not has_scope_schema:
        unverified = [chunk.chunk_id for chunk in chunks if "is_effective" not in chunk.metadata]
        if unverified:
            raise ValueError(
                "Chưa xác minh hiệu lực cho mọi văn bản. Hãy hoàn thiện data/raw/manifest.csv; "
                f"ví dụ chunk chưa có trạng thái: {unverified[0]}"
            )

    if not filter_effective_only or (as_of is None and admission_cohort is None):
        return list(chunks)

    resolved: list[Chunk] = []
    for chunk in chunks:
        if "scope_fragments" in chunk.metadata:
            fixed_chunk = _resolve_fixed_chunk(
                chunk, as_of=as_of, admission_cohort=admission_cohort
            )
            if fixed_chunk is not None:
                resolved.append(fixed_chunk)
            continue

        if _is_fragment_active(
            chunk.metadata.get("applicability"),
            chunk.metadata.get("relations"),
            as_of=as_of,
            admission_cohort=admission_cohort,
        ):
            resolved.append(chunk)
    return resolved


def extract_query_context(metadata: dict[str, Any]) -> tuple[str | None, int | None]:
    """Lấy `(as_of, admission_cohort)` từ metadata của câu hỏi."""
    context = metadata.get("query_context")
    if not isinstance(context, dict):
        return None, None
    as_of = context.get("as_of")
    cohort = context.get("admission_cohort")
    return (str(as_of) if as_of else None, int(cohort) if cohort is not None else None)

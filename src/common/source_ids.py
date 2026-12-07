"""Chuẩn hóa định danh điều khoản để gán nhãn liên tục giữa hai kiểu chunk."""

import re


def make_source_id(document_id: str, article: str, clause: str | None = None) -> str:
    """Tạo ID dạng ``document_id|article:5|clause:2``; ``*`` là cả Điều."""
    article_number = re.sub(r"^Điều\s*", "", article, flags=re.IGNORECASE).strip()
    return f"{document_id}|article:{article_number}|clause:{clause or '*'}"


def source_matches(gold_source_id: str, candidate_source_ids: list[str]) -> bool:
    """Khớp nguồn cụ thể; nhãn ``clause:*`` khớp mọi Khoản trong cùng Điều."""
    if gold_source_id in candidate_source_ids:
        return True
    match = re.fullmatch(r"(.+\|article:[^|]+)\|clause:\*", gold_source_id)
    return bool(match and any(item.startswith(match.group(1) + "|clause:") for item in candidate_source_ids))

"""Đo các kết quả truy xuất khi nhãn chuẩn là mã Điều/Khoản ổn định."""

import math
from collections.abc import Sequence

from src.common.models import Chunk
from src.common.source_ids import source_matches


def source_metrics(
    ranked_chunks: Sequence[Chunk], relevant_source_ids: set[str], *, k: int = 5
) -> dict[str, float]:
    if k <= 0:
        raise ValueError("k phải lớn hơn 0")
    if not relevant_source_ids:
        raise ValueError("Câu hỏi cần ít nhất một Điều/Khoản nguồn chuẩn")

    found_at_k: set[str] = set()
    first_relevant_rank: int | None = None
    dcg = 0.0
    for rank, chunk in enumerate(ranked_chunks, start=1):
        candidate_ids = [str(item) for item in chunk.metadata.get("source_ids", [])]
        newly_found = {
            gold for gold in relevant_source_ids if source_matches(gold, candidate_ids)
        }
        if newly_found and first_relevant_rank is None:
            first_relevant_rank = rank
        if rank <= k and newly_found - found_at_k:
            dcg += 1.0 / math.log2(rank + 1)
            found_at_k.update(newly_found)
    ideal_count = min(len(relevant_source_ids), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {
        f"recall@{k}": len(found_at_k) / len(relevant_source_ids),
        "mrr": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        f"ndcg@{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
    }

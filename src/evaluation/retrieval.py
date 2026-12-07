"""Đo các kết quả truy xuất cho cả nhãn Điều/Khoản và nhãn support_options."""

import math
from collections.abc import Sequence

from src.common.models import Chunk, QAItem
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


def _dcg_for_sequence(
    ranked_ids: Sequence[str],
    normalized_units: Sequence[Sequence[set[str]]],
    k: int,
) -> tuple[float, set[int], int | None]:
    seen_ids: set[str] = set()
    satisfied_overall: set[int] = set()
    satisfied_at_k: set[int] = set()
    first_relevant_rank: int | None = None
    dcg = 0.0

    for rank, chunk_id in enumerate(ranked_ids, start=1):
        seen_ids.add(chunk_id)
        newly_satisfied = [
            index
            for index, options in enumerate(normalized_units)
            if index not in satisfied_overall
            and any(option.issubset(seen_ids) for option in options)
        ]
        if newly_satisfied:
            if first_relevant_rank is None:
                first_relevant_rank = rank
            satisfied_overall.update(newly_satisfied)
            if rank <= k:
                dcg += len(newly_satisfied) / math.log2(rank + 1)
                satisfied_at_k.update(newly_satisfied)

    return dcg, satisfied_at_k, first_relevant_rank


def _ideal_dcg(normalized_units: Sequence[Sequence[set[str]]], k: int) -> float:
    """Tính ideal DCG có xét option nhiều chunk và 1 chunk phủ nhiều đơn vị."""
    from itertools import permutations, product

    total_combinations = 1
    for options in normalized_units:
        total_combinations *= len(options)

    # Dùng tìm kiếm chính xác khi số tổ hợp nhỏ (dữ liệu thực tế thường 1-3 units).
    if len(normalized_units) <= 4 and total_combinations <= 16:
        best = 0.0
        for unit_order in permutations(range(len(normalized_units))):
            ordered_options = [normalized_units[idx] for idx in unit_order]
            for chosen_options in product(*ordered_options):
                ideal_ids: list[str] = []
                seen: set[str] = set()
                for option in chosen_options:
                    for cid in sorted(option):
                        if cid not in seen:
                            seen.add(cid)
                            ideal_ids.append(cid)
                            if len(ideal_ids) >= k:
                                break
                    if len(ideal_ids) >= k:
                        break
                dcg, _, _ = _dcg_for_sequence(ideal_ids, normalized_units, k)
                best = max(best, dcg)
        return best

    # Fallback greedy khi có nhiều đơn vị căn cứ.
    remaining = set(range(len(normalized_units)))
    ideal_ids = []
    seen = set()
    while remaining and len(ideal_ids) < k:
        best_choice: tuple[int, float, list[str]] | None = None
        for unit_idx in remaining:
            for option in normalized_units[unit_idx]:
                needed = sorted(option - seen)
                cost = len(needed)
                if cost == 0:
                    continue
                gain = sum(
                    1
                    for other_idx in remaining
                    if any(opt.issubset(seen | set(needed)) for opt in normalized_units[other_idx])
                )
                score = gain / cost
                if best_choice is None or score > best_choice[1] or (
                    score == best_choice[1] and cost < best_choice[0]
                ):
                    best_choice = (cost, score, needed)
        if best_choice is None:
            break
        for cid in best_choice[2]:
            if len(ideal_ids) >= k:
                break
            seen.add(cid)
            ideal_ids.append(cid)
        remaining = {
            idx
            for idx in remaining
            if not any(opt.issubset(seen) for opt in normalized_units[idx])
        }
    dcg, _, _ = _dcg_for_sequence(ideal_ids, normalized_units, k)
    return dcg


def evidence_metrics(
    ranked_chunks: Sequence[Chunk],
    evidence_units: Sequence[Sequence[Sequence[str]]],
    *,
    k: int = 5,
) -> dict[str, float]:
    """Đo Recall@k, MRR, nDCG@k theo từng đơn vị căn cứ (hỗ trợ OR giữa các option và AND trong một option)."""
    if k <= 0:
        raise ValueError("k phải lớn hơn 0")
    if not evidence_units:
        raise ValueError("Câu hỏi cần ít nhất một đơn vị căn cứ chuẩn")

    normalized_units = [
        [set(option) for option in unit if option] for unit in evidence_units if unit
    ]
    if not normalized_units or any(not unit for unit in normalized_units):
        raise ValueError("Mỗi đơn vị căn cứ cần ít nhất một phương án chunk_id hợp lệ")

    ranked_ids = [chunk.chunk_id for chunk in ranked_chunks]
    dcg, satisfied_at_k, first_relevant_rank = _dcg_for_sequence(
        ranked_ids, normalized_units, k
    )
    ideal_dcg = _ideal_dcg(normalized_units, k)
    return {
        f"recall@{k}": len(satisfied_at_k) / len(normalized_units),
        "mrr": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        f"ndcg@{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
    }


def get_evidence_units(question: QAItem, strategy: str) -> list[list[list[str]]] | None:
    """Trả về đơn vị căn cứ chunk-level nếu QAItem dùng schema chunk ID; trả về None nếu dùng source_ids."""
    if strategy == "fixed_overlap":
        fixed_evidence = question.metadata.get("fixed_answer_evidence")
        if isinstance(fixed_evidence, list) and fixed_evidence:
            units: list[list[list[str]]] = []
            for item in fixed_evidence:
                options = item.get("support_options") or []
                if options:
                    units.append([[str(cid) for cid in option] for option in options if option])
            if units:
                return units
        fixed_ids = question.metadata.get("expected_fixed_chunk_ids")
        if isinstance(fixed_ids, list) and fixed_ids:
            return [[[str(cid)]] for cid in fixed_ids]

    expected_legal_ids = question.metadata.get("expected_chunk_ids")
    if isinstance(expected_legal_ids, list) and expected_legal_ids:
        return [[[str(cid)]] for cid in expected_legal_ids]
    return None


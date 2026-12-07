"""Độ đo cho xếp hạng điều khoản và so sánh ghép cặp theo câu hỏi."""

from collections.abc import Sequence
import math


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k phải lớn hơn 0")
    if not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> float:
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k phải lớn hơn 0")
    gains = [1.0 / math.log2(rank + 1) for rank, chunk_id in enumerate(ranked_ids[:k], 1) if chunk_id in relevant_ids]
    ideal_count = min(len(relevant_ids), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return sum(gains) / ideal if ideal else 0.0


def paired_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    resamples: int = 10_000,
    seed: int = 2026,
    alternative: str = "greater",
) -> dict[str, float]:
    """Bootstrap ghép cặp; p-value lấy từ bootstrap dưới H0 bằng cách tâm hóa chênh lệch."""
    import numpy as np

    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("Hai cấu hình cần cùng số câu hỏi và không được rỗng")
    if resamples < 1 or alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("Tham số bootstrap không hợp lệ")
    differences = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    observed = float(differences.mean())
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(resamples, len(differences)))
    draws = differences[indices].mean(axis=1)
    centered = differences - observed
    null_draws = centered[indices].mean(axis=1)
    if alternative == "greater":
        p_value = (int((null_draws >= observed).sum()) + 1) / (resamples + 1)
    elif alternative == "less":
        p_value = (int((null_draws <= observed).sum()) + 1) / (resamples + 1)
    else:
        p_value = (int((np.abs(null_draws) >= abs(observed)).sum()) + 1) / (resamples + 1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "mean_difference": observed,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value": float(p_value),
        "n_questions": int(len(differences)),
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Hiệu chỉnh Holm, trả về p-value đã hiệu chỉnh theo thứ tự ban đầu."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running_max = 0.0
    for position, index in enumerate(order):
        value = min(1.0, (count - position) * float(p_values[index]))
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


def cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Kappa cho hai người chấm cùng một tập câu; nhãn có thể là đúng/sai/không rõ."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Hai bộ nhãn phải có cùng số phần tử và không được rỗng")
    categories = set(labels_a) | set(labels_b)
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / len(labels_a)
    expected = sum(
        (sum(label == category for label in labels_a) / len(labels_a))
        * (sum(label == category for label in labels_b) / len(labels_b))
        for category in categories
    )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)

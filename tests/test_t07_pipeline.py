"""Kiểm thử pipeline dữ liệu, lọc ngữ cảnh, độ đo và sinh câu trả lời cho T07."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.common.config import project_root
from src.common.jsonl import read_jsonl
from src.common.models import Chunk, QAItem
from src.evaluation.retrieval import evidence_metrics, get_evidence_units
from src.generation.answer import RAGGenerator, build_prompt_messages, format_chunk_citation
from src.retrieval.context_filter import extract_query_context, filter_chunks_for_context
from src.retrieval.rankers import BM25Retriever, reciprocal_rank_fusion


def _load_real_data() -> tuple[list[Chunk], list[Chunk], list[QAItem]]:
    root = project_root()
    legal = [Chunk.from_dict(row) for row in read_jsonl(root / "data/processed/chunks_legal.jsonl")]
    fixed = [Chunk.from_dict(row) for row in read_jsonl(root / "data/processed/chunks_fixed.jsonl")]
    qa = [QAItem.from_dict(row) for row in read_jsonl(root / "data/eval/qa_dataset.jsonl")]
    return legal, fixed, qa


def test_real_dataset_loads_both_schemas() -> None:
    legal, fixed, qa = _load_real_data()
    assert len(legal) == 96
    assert len(fixed) == 42
    assert len(qa) == 100

    pilot_3183 = [
        QAItem.from_dict(row)
        for row in read_jsonl(project_root() / "data/eval/qa_pilot_3183.jsonl")
    ]
    assert len(pilot_3183) == 6
    assert pilot_3183[0].relevant_source_ids == ["sgu_3183_2025|article:2|clause:*"]


def test_context_filter_respects_date_cohort_and_amendments() -> None:
    legal, fixed, _ = _load_real_data()

    # Trước ngày ký QĐ 3183 (14/11/2025): chỉ giữ QĐ 258.
    before_3183 = filter_chunks_for_context(
        legal, as_of="2025-11-13", admission_cohort=2025
    )
    before_ids = {c.chunk_id for c in before_3183}
    assert "sgu_258_2022_a7_c4_pnone_1" in before_ids
    assert "sgu_3183_2025_a1_c2_pnone_1" not in before_ids

    # Khóa 2024 sau ngày ký: rút môn học dùng bản mới (3183 k2), thang điểm giữ bản cũ (258 Đ9.3a).
    cohort_2024 = filter_chunks_for_context(
        legal, as_of="2026-12-04", admission_cohort=2024
    )
    ids_2024 = {c.chunk_id for c in cohort_2024}
    assert "sgu_3183_2025_a1_c2_pnone_1" in ids_2024
    assert "sgu_258_2022_a7_c4_pnone_1" not in ids_2024
    assert "sgu_258_2022_a9_c3_pa_1" in ids_2024
    assert "sgu_3183_2025_a1_c3_pnone_1" not in ids_2024

    # Khóa 2025 sau ngày ký: dùng thang điểm mới (3183 k3), loại bản cũ (258 Đ9.3a).
    cohort_2025 = filter_chunks_for_context(
        legal, as_of="2026-12-06", admission_cohort=2025
    )
    ids_2025 = {c.chunk_id for c in cohort_2025}
    assert "sgu_3183_2025_a1_c3_pnone_1" in ids_2025
    assert "sgu_258_2022_a9_c3_pa_1" not in ids_2025

    # Thiếu khóa tuyển sinh (PILOT-018): giữ cả hai nhánh để trả lời có điều kiện.
    no_cohort = filter_chunks_for_context(
        legal, as_of="2026-12-04", admission_cohort=None
    )
    ids_no_cohort = {c.chunk_id for c in no_cohort}
    assert "sgu_258_2022_a9_c3_pa_1" in ids_no_cohort
    assert "sgu_3183_2025_a1_c3_pnone_1" in ids_no_cohort

    # Fixed overlap: cắt mảnh sai khóa khỏi sgu_3183_2025_fixed_002 cho khóa 2024.
    fixed_2024 = filter_chunks_for_context(
        fixed, as_of="2026-12-04", admission_cohort=2024
    )
    fixed_002 = next(c for c in fixed_2024 if c.chunk_id == "sgu_3183_2025_fixed_002")
    assert "filtered_out_fragments" in fixed_002.metadata
    assert "C+: từ 6,3 đến 6,9" not in fixed_002.text


def test_all_answerable_questions_keep_gold_evidence_after_filtering() -> None:
    legal, fixed, qa = _load_real_data()
    answerable = [q for q in qa if not q.out_of_scope]
    assert len(answerable) == 95

    for strategy, corpus in (("legal_hierarchical", legal), ("fixed_overlap", fixed)):
        for item in answerable:
            as_of, cohort = extract_query_context(item.metadata)
            active = filter_chunks_for_context(
                corpus, as_of=as_of, admission_cohort=cohort, filter_effective_only=True
            )
            active_ids = {c.chunk_id for c in active}
            units = get_evidence_units(item, strategy)
            assert units is not None
            for unit in units:
                assert any(set(option).issubset(active_ids) for option in unit), (
                    f"{item.question_id} ({strategy}) bị mất căn cứ khi lọc {as_of}/{cohort}"
                )


def test_evidence_metrics_handles_or_and_multi_quote_single_chunk() -> None:
    chunks = [
        Chunk(chunk_id="c1", document_id="d", text="one"),
        Chunk(chunk_id="c2", document_id="d", text="two"),
        Chunk(chunk_id="c3", document_id="d", text="three"),
    ]

    # Hai unit đều thỏa mãn bởi cùng một chunk c1 (giống PILOT-010): nDCG phải <= 1.0 và đúng bằng 1.0 ở rank 1.
    same_chunk_metrics = evidence_metrics(chunks, [[["c1"]], [["c1"]]], k=5)
    assert same_chunk_metrics["recall@5"] == pytest.approx(1.0)
    assert same_chunk_metrics["mrr"] == pytest.approx(1.0)
    assert same_chunk_metrics["ndcg@5"] == pytest.approx(1.0)

    # Unit 0 cần (c2 AND c3), Unit 1 cần (c1): xếp [c1, c2, c3] đạt tối ưu tuyệt đối.
    mixed_units = [[["c2", "c3"]], [["c1"]]]
    optimal_metrics = evidence_metrics(chunks, mixed_units, k=5)
    assert optimal_metrics["recall@5"] == pytest.approx(1.0)
    assert optimal_metrics["mrr"] == pytest.approx(1.0)
    assert optimal_metrics["ndcg@5"] == pytest.approx(1.0)

    # Phương án OR: chỉ cần c2 hoặc c3 -> rank 2 đủ recall=1.0.
    or_metrics = evidence_metrics(chunks, [[["c2"], ["c3"]]], k=5)
    assert or_metrics["recall@5"] == pytest.approx(1.0)
    assert or_metrics["mrr"] == pytest.approx(0.5)


def test_bm25_rrf_and_mocked_rag_generator() -> None:
    legal, _, qa = _load_real_data()
    sample_q = next(q for q in qa if q.question_id == "PILOT-002")
    as_of, cohort = extract_query_context(sample_q.metadata)
    active = filter_chunks_for_context(legal, as_of=as_of, admission_cohort=cohort)

    bm25 = BM25Retriever(active)
    ranked = bm25.search(sample_q.question, top_k=5)
    assert len(ranked) == 5
    fused = reciprocal_rank_fusion([ranked, ranked], k=60)
    assert fused[0][0].chunk_id == ranked[0][0].chunk_id

    top_chunks = [c for c, _ in ranked]
    citation = format_chunk_citation(top_chunks[0])
    assert "QĐ-ĐHSG" in citation

    messages = build_prompt_messages(
        sample_q.question, top_chunks, as_of=as_of, admission_cohort=cohort
    )
    assert "Ngày tra cứu: 2026-12-04" in messages[1]["content"]
    assert "Khóa tuyển sinh: 2024" in messages[1]["content"]

    generator = RAGGenerator(base_url="http://localhost:11434/v1", api_key="test", model="mock")
    mock_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Theo 3183/QĐ-ĐHSG..."))],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
    )
    generator.client.chat.completions.create = MagicMock(return_value=mock_response)
    result = generator.generate(
        sample_q.question, top_chunks, as_of=as_of, admission_cohort=cohort
    )
    assert result.answer == "Theo 3183/QĐ-ĐHSG..."
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 30
    assert len(result.retrieved_chunk_ids) == 5

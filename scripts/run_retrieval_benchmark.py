"""Chạy ma trận truy xuất 2 chiến lược chunk x 4 cấu hình retriever."""

import argparse
import csv
from pathlib import Path
from typing import Any

from src.common.config import load_yaml, project_root
from src.common.jsonl import read_jsonl
from src.common.models import Chunk, QAItem
from src.evaluation.metrics import holm_adjust, paired_bootstrap
from src.evaluation.retrieval import source_metrics
from src.common.source_ids import source_matches
from src.retrieval.rankers import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    reciprocal_rank_fusion,
)


def _read_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**row) for row in read_jsonl(path)]


def _read_questions(path: Path, max_questions: int | None) -> list[QAItem]:
    rows = [QAItem.from_dict(row) for row in read_jsonl(path)]
    rows = [row for row in rows if not row.out_of_scope]
    if any(not row.relevant_source_ids for row in rows):
        raise ValueError("Mỗi câu trong phạm vi cần có relevant_source_ids")
    return rows[:max_questions] if max_questions else rows


def _build_ranked(
    name: str,
    question: str,
    bm25: BM25Retriever | None,
    dense: DenseRetriever | None,
    reranker: CrossEncoderReranker | None,
    *,
    candidate_k: int,
    rrf_k: int,
) -> list[tuple[Chunk, float]]:
    if name == "bm25":
        assert bm25 is not None
        return bm25.search(question, candidate_k)
    if name == "dense":
        assert dense is not None
        return dense.search(question, candidate_k)
    assert bm25 is not None and dense is not None
    fused = reciprocal_rank_fusion(
        [bm25.search(question, candidate_k), dense.search(question, candidate_k)], k=rrf_k
    )
    if name == "hybrid_rerank":
        assert reranker is not None
        return reranker.rerank(question, fused, candidate_k)
    return fused


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _comparisons(per_question: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    by_pipeline_question = {
        (row["pipeline"], row["question_id"]): row for row in per_question
    }
    pipelines = {row["pipeline"] for row in per_question}
    rq_pairs: dict[str, list[tuple[str, str]]] = {"RQ1": [], "RQ2": [], "RQ3": []}
    retrievers = [item["name"] for item in config["retrievers"]]
    for retriever in retrievers:
        rq_pairs["RQ1"].append((f"fixed_{retriever}", f"legal_{retriever}"))
    for strategy in ("fixed", "legal"):
        rq_pairs["RQ2"].extend(
            [(f"{strategy}_hybrid", f"{strategy}_bm25"),
             (f"{strategy}_hybrid", f"{strategy}_dense")]
        )
        rq_pairs["RQ3"].append((f"{strategy}_hybrid_rerank", f"{strategy}_hybrid"))

    metrics = ("recall@5", "mrr", "ndcg@5")
    for rq, pairs in rq_pairs.items():
        raw_rows: list[dict[str, Any]] = []
        for pipeline_a, pipeline_b in pairs:
            if pipeline_a not in pipelines or pipeline_b not in pipelines:
                continue
            question_ids = sorted(
                question_id for pipeline, question_id in by_pipeline_question
                if pipeline == pipeline_a and (pipeline_b, question_id) in by_pipeline_question
            )
            for metric in metrics:
                result = paired_bootstrap(
                    [by_pipeline_question[(pipeline_a, q)][metric] for q in question_ids],
                    [by_pipeline_question[(pipeline_b, q)][metric] for q in question_ids],
                    resamples=int(config["benchmark"]["bootstrap_resamples"]),
                    seed=int(config["benchmark"]["random_seed"]),
                    alternative="two-sided",
                ) if question_ids else None
                if result is not None:
                    raw_rows.append({
                        "research_question": rq,
                        "metric": metric,
                        "pipeline_a": pipeline_a,
                        "pipeline_b": pipeline_b,
                        **result,
                    })
        corrected = holm_adjust([row["p_value"] for row in raw_rows])
        for row, adjusted in zip(raw_rows, corrected):
            row["p_value_holm"] = adjusted
            row["alpha"] = float(config["benchmark"]["alpha"])
        all_rows.extend(raw_rows)

    return all_rows


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, default=root / "data/eval/qa_dataset.jsonl")
    parser.add_argument("--chunks-dir", type=Path, default=root / "data/processed")
    parser.add_argument("--experiments", type=Path, default=root / "configs/experiments.yaml")
    parser.add_argument("--models", type=Path, default=root / "configs/models.yaml")
    parser.add_argument("--output-dir", type=Path, default=root / "experiments/results")
    parser.add_argument("--max-questions", type=int, help="Giới hạn để kiểm tra luồng dữ liệu")
    args = parser.parse_args()

    experiment_config = load_yaml(args.experiments)
    model_config = load_yaml(args.models)
    chunk_config = load_yaml(root / "configs/chunking.yaml")["strategies"]
    questions = _read_questions(args.qa, args.max_questions)
    if not questions:
        raise SystemExit("Bộ câu hỏi trong phạm vi trống; hãy bổ sung data/eval/qa_dataset.jsonl")

    retriever_config = {item["name"]: item for item in experiment_config["retrievers"]}
    defaults = experiment_config["retrieval_defaults"]
    per_question: list[dict[str, Any]] = []
    for strategy in experiment_config["chunk_strategies"]:
        chunk_filename = chunk_config[strategy]["output_file"]
        chunks = _read_chunks(args.chunks_dir / chunk_filename)
        if experiment_config["retrieval_defaults"].get("filter_effective_only", False):
            unverified = [chunk.chunk_id for chunk in chunks if "is_effective" not in chunk.metadata]
            if unverified:
                raise ValueError(
                    "Chưa xác minh hiệu lực cho mọi văn bản. Hãy hoàn thiện data/raw/manifest.csv; "
                    f"ví dụ chunk chưa có trạng thái: {unverified[0]}"
                )
            chunks = [chunk for chunk in chunks if chunk.metadata.get("is_effective") is True]
            if not chunks:
                raise ValueError(f"Không còn chunk của văn bản đang hiệu lực cho {strategy}")
        available_sources = [
            str(source_id)
            for chunk in chunks
            for source_id in chunk.metadata.get("source_ids", [])
        ]
        missing_sources = sorted({
            source_id
            for question in questions
            for source_id in question.relevant_source_ids
            if not source_matches(source_id, available_sources)
        })
        if missing_sources:
            raise ValueError(
                f"Không ánh xạ được nhãn nguồn sang chunk trong {strategy}: {missing_sources[:3]}"
            )
        bm25 = BM25Retriever(chunks) if any(r["use_bm25"] for r in retriever_config.values()) else None
        needs_dense = any(r["use_dense"] for r in retriever_config.values())
        dense = (
            DenseRetriever(chunks, model_config["embedding"]["model_name"])
            if needs_dense else None
        )
        reranker = (
            CrossEncoderReranker(model_config["reranker"]["model_name"])
            if any(r["use_rerank"] for r in retriever_config.values()) else None
        )
        for pipeline in experiment_config["pipelines"]:
            if pipeline["chunk_strategy"] != strategy:
                continue
            retriever_name = pipeline["retriever"]
            if retriever_name not in retriever_config:
                raise ValueError(f"Retriever không được cấu hình: {retriever_name}")
            for question in questions:
                ranked_pairs = _build_ranked(
                    retriever_name, question.question, bm25, dense, reranker,
                    candidate_k=int(defaults["top_k_candidates"]),
                    rrf_k=int(defaults["rrf_k"]),
                )
                ranked_chunks = [chunk for chunk, _ in ranked_pairs]
                result: dict[str, Any] = {
                    "pipeline": pipeline["name"],
                    "question_id": question.question_id,
                }
                for k in experiment_config["benchmark"]["retrieval_k"]:
                    result.update(
                        source_metrics(ranked_chunks, set(question.relevant_source_ids), k=int(k))
                    )
                per_question.append(result)
            print(f"Đã chạy {pipeline['name']} với {len(questions)} câu")

    output = args.output_dir
    _write_csv(output / "retrieval_per_question.csv", per_question)
    aggregate: list[dict[str, Any]] = []
    for pipeline in sorted({row["pipeline"] for row in per_question}):
        rows = [row for row in per_question if row["pipeline"] == pipeline]
        for metric in ("recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"):
            aggregate.append({
                "pipeline": pipeline,
                "metric": metric,
                "mean": sum(row[metric] for row in rows) / len(rows),
                "n_questions": len(rows),
            })
    _write_csv(output / "retrieval_summary.csv", aggregate)
    _write_csv(output / "retrieval_tests.csv", _comparisons(per_question, experiment_config))
    print(f"Kết quả truy xuất được lưu tại {output}")


if __name__ == "__main__":
    main()

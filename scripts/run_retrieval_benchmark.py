"""Chạy ma trận truy xuất 2 chiến lược chunk x 4 cấu hình retriever."""

import argparse
import csv
from pathlib import Path
from typing import Any

from src.common.config import load_yaml, project_root
from src.common.jsonl import read_jsonl
from src.common.models import Chunk, QAItem
from src.common.source_ids import source_matches
from src.evaluation.metrics import holm_adjust, paired_bootstrap
from src.evaluation.retrieval import evidence_metrics, get_evidence_units, source_metrics
from src.retrieval.context_filter import extract_query_context
from src.retrieval.pipeline import build_chunks_by_context, retrieve_for_pipelines


def _read_chunks(path: Path) -> list[Chunk]:
    return [Chunk.from_dict(row) for row in read_jsonl(path)]


def _read_questions(path: Path, max_questions: int | None) -> list[QAItem]:
    rows = [QAItem.from_dict(row) for row in read_jsonl(path)]
    rows = [row for row in rows if not row.out_of_scope]
    for row in rows:
        has_chunk_gold = (
            get_evidence_units(row, "legal_hierarchical") is not None
            or get_evidence_units(row, "fixed_overlap") is not None
        )
        if not row.relevant_source_ids and not has_chunk_gold:
            raise ValueError(
                f"Câu hỏi trong phạm vi cần có relevant_source_ids hoặc expected_chunk_ids: {row.question_id}"
            )
    return rows[:max_questions] if max_questions else rows


def _validate_gold_coverage(
    chunks_by_context: dict[tuple[str | None, int | None], list[Chunk]],
    questions: list[QAItem],
    strategy: str,
) -> None:
    """Đảm bảo nhãn chuẩn khớp với tập chunk còn lại sau lọc ngữ cảnh."""
    for question in questions:
        ctx_key = extract_query_context(question.metadata)
        active_chunks = chunks_by_context[ctx_key]
        if not active_chunks:
            raise ValueError(
                f"Không còn chunk hợp lệ cho câu {question.question_id} với ngữ cảnh {ctx_key}"
            )
        units = get_evidence_units(question, strategy)
        if units is not None:
            active_ids = {chunk.chunk_id for chunk in active_chunks}
            for unit in units:
                if not any(set(option).issubset(active_ids) for option in unit):
                    raise ValueError(
                        f"Nhãn chuẩn của {question.question_id} ({strategy}) không còn nằm trong "
                        f"tập chunk hợp lệ cho ngữ cảnh {ctx_key}: {unit}"
                    )
        else:
            available_sources = [
                str(source_id)
                for chunk in active_chunks
                for source_id in chunk.metadata.get("source_ids", [])
            ]
            missing = [
                source_id
                for source_id in question.relevant_source_ids
                if not source_matches(source_id, available_sources)
            ]
            if missing:
                raise ValueError(
                    f"Không ánh xạ được nhãn nguồn sang chunk trong {strategy}: {missing[:3]}"
                )


def _score_question(
    ranked_chunks: list[Chunk],
    question: QAItem,
    strategy: str,
    retrieval_ks: list[int],
) -> dict[str, Any]:
    units = get_evidence_units(question, strategy)
    result: dict[str, Any] = {}
    for k in retrieval_ks:
        if units is not None:
            result.update(evidence_metrics(ranked_chunks, units, k=int(k)))
        else:
            result.update(
                source_metrics(ranked_chunks, set(question.relevant_source_ids), k=int(k))
            )
    return result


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
    parser.add_argument(
        "--pipelines",
        nargs="+",
        help="Chỉ chạy các pipeline được liệt kê (vd: fixed_bm25 legal_bm25)",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Ghi đè thiết bị chạy")
    parser.add_argument(
        "--no-context-filter",
        action="store_true",
        help="Tắt lọc ngày hiệu lực/khóa tuyển sinh (dùng để chạy đối chứng ablation)",
    )
    args = parser.parse_args()

    experiment_config = load_yaml(args.experiments)
    model_config = load_yaml(args.models)
    chunk_config = load_yaml(root / "configs/chunking.yaml")["strategies"]
    questions = _read_questions(args.qa, args.max_questions)
    if not questions:
        raise SystemExit("Bộ câu hỏi trong phạm vi trống; hãy bổ sung data/eval/qa_dataset.jsonl")

    retriever_config = {item["name"]: item for item in experiment_config["retrievers"]}
    selected_names = set(args.pipelines) if args.pipelines else None
    filter_effective_only = (
        False
        if args.no_context_filter
        else bool(experiment_config["retrieval_defaults"].get("filter_effective_only", False))
    )
    retrieval_ks = [int(k) for k in experiment_config["benchmark"]["retrieval_k"]]

    per_question: list[dict[str, Any]] = []
    for strategy in experiment_config["chunk_strategies"]:
        strategy_pipelines = [
            pipeline
            for pipeline in experiment_config["pipelines"]
            if pipeline["chunk_strategy"] == strategy
            and (selected_names is None or pipeline["name"] in selected_names)
        ]
        if not strategy_pipelines:
            continue
        for pipeline in strategy_pipelines:
            if pipeline["retriever"] not in retriever_config:
                raise ValueError(f"Retriever không được cấu hình: {pipeline['retriever']}")

        chunk_filename = chunk_config[strategy]["output_file"]
        chunks = _read_chunks(args.chunks_dir / chunk_filename)
        chunks_by_context = build_chunks_by_context(
            chunks, questions, filter_effective_only=filter_effective_only
        )
        _validate_gold_coverage(chunks_by_context, questions, strategy)

        ranked_by_pipeline = retrieve_for_pipelines(
            chunks,
            questions,
            strategy_pipelines,
            retriever_config,
            experiment_config,
            model_config,
            chunks_by_context=chunks_by_context,
            device_override=args.device,
            filter_effective_only=filter_effective_only,
        )
        for pipeline in strategy_pipelines:
            pipeline_name = pipeline["name"]
            for question in questions:
                per_question.append(
                    {
                        "pipeline": pipeline_name,
                        "question_id": question.question_id,
                        **_score_question(
                            ranked_by_pipeline[pipeline_name][question.question_id],
                            question,
                            strategy,
                            retrieval_ks,
                        ),
                    }
                )
            print(f"Đã chạy {pipeline_name} với {len(questions)} câu")

    if not per_question:
        raise SystemExit("Không có pipeline nào khớp với lựa chọn --pipelines")

    output = args.output_dir
    _write_csv(output / "retrieval_per_question.csv", per_question)
    aggregate: list[dict[str, Any]] = []
    for pipeline_name in sorted({row["pipeline"] for row in per_question}):
        rows = [row for row in per_question if row["pipeline"] == pipeline_name]
        for metric in ("recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"):
            aggregate.append({
                "pipeline": pipeline_name,
                "metric": metric,
                "mean": sum(row[metric] for row in rows) / len(rows),
                "n_questions": len(rows),
            })
    _write_csv(output / "retrieval_summary.csv", aggregate)
    _write_csv(output / "retrieval_tests.csv", _comparisons(per_question, experiment_config))
    print(f"Kết quả truy xuất được lưu tại {output}")


if __name__ == "__main__":
    main()

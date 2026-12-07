"""Chạy thử nghiệm sinh câu trả lời LLM (pilot) có checkpoint, log latency và xuất biểu mẫu chấm."""

import argparse
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.common.config import load_yaml, project_root
from src.common.jsonl import read_jsonl
from src.common.models import Chunk, QAItem
from src.evaluation.retrieval import evidence_metrics, get_evidence_units
from src.generation.answer import (
    PROMPT_VERSION,
    RAGGenerator,
    build_prompt_messages,
    format_chunk_citation,
)
from src.retrieval.context_filter import extract_query_context
from src.retrieval.pipeline import retrieve_for_pipelines


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_checkpoints(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        qid = row.get("question_id")
        if qid:
            records[str(qid)] = row
    return records


def main() -> None:
    root = project_root()
    load_dotenv(root / ".env")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, default=root / "data/eval/qa_dataset.jsonl")
    parser.add_argument("--chunks-dir", type=Path, default=root / "data/processed")
    parser.add_argument("--experiments", type=Path, default=root / "configs/experiments.yaml")
    parser.add_argument("--models", type=Path, default=root / "configs/models.yaml")
    parser.add_argument("--checkpoint-dir", type=Path, default=root / "experiments/checkpoints")
    parser.add_argument("--output-dir", type=Path, default=root / "experiments/results")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=["legal_hybrid_rerank"],
        help="Các pipeline cần chạy thử nghiệm sinh câu trả lời",
    )
    parser.add_argument(
        "--profile",
        help="Tên profile LLM trong configs/models.yaml (vd: colab_ollama_qwen, cloud_gemini)",
    )
    parser.add_argument("--max-questions", type=int, help="Giới hạn số câu hỏi cho pilot nhanh")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Ghi đè thiết bị retrieval")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy thử không gọi API LLM (chỉ kiểm tra retrieval context, prompt và xuất file mẫu)",
    )
    parser.add_argument(
        "--reset-checkpoints",
        action="store_true",
        help="Xóa checkpoint cũ của pipeline được chọn để chạy lại từ đầu",
    )
    args = parser.parse_args()

    experiment_config = load_yaml(args.experiments)
    model_config = load_yaml(args.models)
    chunk_config = load_yaml(root / "configs/chunking.yaml")["strategies"]
    retriever_config = {item["name"]: item for item in experiment_config["retrievers"]}

    questions = [QAItem.from_dict(row) for row in read_jsonl(args.qa)]
    if args.max_questions:
        questions = questions[: args.max_questions]
    if not questions:
        raise SystemExit("Không tìm thấy câu hỏi nào trong tập QA")

    pipeline_map = {item["name"]: item for item in experiment_config["pipelines"]}
    selected_pipelines: list[dict[str, Any]] = []
    for name in args.pipelines:
        if name not in pipeline_map:
            raise ValueError(f"Pipeline không tồn tại trong experiments.yaml: {name}")
        selected_pipelines.append(pipeline_map[name])

    active_profile = args.profile or model_config["llm"]["active_profile"]
    generator = (
        None
        if args.dry_run
        else RAGGenerator.from_config(model_config, profile_name=active_profile)
    )
    filter_effective_only = bool(
        experiment_config["retrieval_defaults"].get("filter_effective_only", True)
    )
    top_k_final = int(experiment_config["retrieval_defaults"]["top_k_final"])

    chunk_cache: dict[str, list[Chunk]] = {}
    all_outputs: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for pipeline in selected_pipelines:
        pipeline_name = pipeline["name"]
        strategy = pipeline["chunk_strategy"]
        if strategy not in chunk_cache:
            chunk_file = args.chunks_dir / chunk_config[strategy]["output_file"]
            chunk_cache[strategy] = [Chunk.from_dict(row) for row in read_jsonl(chunk_file)]

        checkpoint_suffix = "dry_run" if args.dry_run else active_profile
        checkpoint_path = (
            args.checkpoint_dir / f"generation_{checkpoint_suffix}_{pipeline_name}.jsonl"
        )
        if args.reset_checkpoints and checkpoint_path.exists():
            checkpoint_path.unlink()
        existing = _load_checkpoints(checkpoint_path)

        pending_questions = [q for q in questions if q.question_id not in existing]
        retrieved_contexts: dict[str, list[Chunk]] = {}
        if pending_questions:
            retrieved_by_pipeline = retrieve_for_pipelines(
                chunk_cache[strategy],
                pending_questions,
                [pipeline],
                retriever_config,
                experiment_config,
                model_config,
                device_override=args.device,
                filter_effective_only=filter_effective_only,
                rerank_top_k=top_k_final,
            )
            retrieved_contexts = {
                qid: ranked[:top_k_final]
                for qid, ranked in retrieved_by_pipeline[pipeline_name].items()
            }

        pipeline_records: list[dict[str, Any]] = []
        for question in questions:
            qid = question.question_id
            if qid in existing:
                pipeline_records.append(existing[qid])
                continue

            top_chunks = retrieved_contexts[qid]
            as_of, admission_cohort = extract_query_context(question.metadata)
            units = get_evidence_units(question, strategy)
            recall_at_k = (
                evidence_metrics(top_chunks, units, k=top_k_final)[f"recall@{top_k_final}"]
                if units is not None
                else None
            )

            if args.dry_run:
                messages = build_prompt_messages(
                    question.question,
                    top_chunks,
                    as_of=as_of,
                    admission_cohort=admission_cohort,
                )
                record = {
                    "pipeline": pipeline_name,
                    "chunk_strategy": strategy,
                    "profile": "dry_run",
                    "model": "dry_run",
                    "prompt_version": PROMPT_VERSION,
                    "question_id": qid,
                    "question": question.question,
                    "query_context": {"as_of": as_of, "admission_cohort": admission_cohort},
                    "expected_behavior": question.metadata.get("expected_behavior", "answer"),
                    "answerable": not question.out_of_scope,
                    "reference_answer": question.answer,
                    "must_not_say": question.metadata.get("must_not_say", []),
                    "generated_answer": (
                        f"[DRY-RUN] Prompt dài {len(messages[1]['content'])} ký tự "
                        f"với {len(top_chunks)} đoạn ngữ cảnh."
                    ),
                    "retrieved_chunk_ids": [c.chunk_id for c in top_chunks],
                    "retrieved_citations": [format_chunk_citation(c) for c in top_chunks],
                    f"retrieval_recall@{top_k_final}": recall_at_k,
                    "latency_sec": 0.0,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                }
            else:
                assert generator is not None
                gen_result = generator.generate(
                    question.question,
                    top_chunks,
                    as_of=as_of,
                    admission_cohort=admission_cohort,
                )
                record = {
                    "pipeline": pipeline_name,
                    "chunk_strategy": strategy,
                    "profile": active_profile,
                    "model": gen_result.model,
                    "prompt_version": gen_result.prompt_version,
                    "question_id": qid,
                    "question": question.question,
                    "query_context": {"as_of": as_of, "admission_cohort": admission_cohort},
                    "expected_behavior": question.metadata.get("expected_behavior", "answer"),
                    "answerable": not question.out_of_scope,
                    "reference_answer": question.answer,
                    "must_not_say": question.metadata.get("must_not_say", []),
                    "generated_answer": gen_result.answer,
                    "retrieved_chunk_ids": gen_result.retrieved_chunk_ids,
                    "retrieved_citations": gen_result.retrieved_citations,
                    f"retrieval_recall@{top_k_final}": recall_at_k,
                    "latency_sec": gen_result.latency_sec,
                    "prompt_tokens": gen_result.prompt_tokens,
                    "completion_tokens": gen_result.completion_tokens,
                }

            _append_jsonl(checkpoint_path, record)
            pipeline_records.append(record)

        all_outputs.extend(pipeline_records)
        latencies = [float(r["latency_sec"]) for r in pipeline_records]
        recalls = [
            float(r[f"retrieval_recall@{top_k_final}"])
            for r in pipeline_records
            if r.get(f"retrieval_recall@{top_k_final}") is not None
        ]
        summary_rows.append(
            {
                "pipeline": pipeline_name,
                "profile": "dry_run" if args.dry_run else active_profile,
                "model": pipeline_records[0]["model"] if pipeline_records else "",
                "n_questions": len(pipeline_records),
                f"mean_retrieval_recall@{top_k_final}": (
                    round(sum(recalls) / len(recalls), 4) if recalls else None
                ),
                "mean_latency_sec": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
                "median_latency_sec": round(statistics.median(latencies), 4) if latencies else 0.0,
                "max_latency_sec": round(max(latencies), 4) if latencies else 0.0,
            }
        )
        print(
            f"Hoàn tất generation pilot {pipeline_name}: {len(pipeline_records)} câu "
            f"(resume {len(existing)} câu từ checkpoint)"
        )

    output_dir = args.output_dir
    _write_jsonl(output_dir / "generation_pilot_outputs.jsonl", all_outputs)
    _write_csv(output_dir / "generation_pilot_summary.csv", summary_rows)

    # Xáo trộn ngẫu nhiên cố định seed để đảm bảo chấm mù khách quan giữa các pipeline.
    paired_outputs = list(all_outputs)
    random.Random(int(experiment_config["benchmark"]["random_seed"])).shuffle(paired_outputs)

    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(paired_outputs, start=1):
        eval_id = f"EVAL-{idx:04d}"
        blind_rows.append(
            {
                "eval_id": eval_id,
                "question_id": row["question_id"],
                "question": row["question"],
                "query_context": json.dumps(row["query_context"], ensure_ascii=False),
                "expected_behavior": row["expected_behavior"],
                "retrieved_citations": " | ".join(row["retrieved_citations"]),
                "generated_answer": row["generated_answer"],
                "reference_answer": row["reference_answer"],
                "must_not_say": " ; ".join(row["must_not_say"]),
                "answer_accuracy": "",
                "has_hallucination": "",
                "citation_accuracy": "",
                "rejection_accuracy": "",
                "notes": "",
            }
        )
        key_rows.append(
            {
                "eval_id": eval_id,
                "pipeline": row["pipeline"],
                "profile": row["profile"],
                "model": row["model"],
                "question_id": row["question_id"],
            }
        )
    _write_csv(output_dir / "human_eval_blind_sheet.csv", blind_rows)
    _write_csv(output_dir / "human_eval_key.csv", key_rows)
    print(f"Kết quả generation pilot được lưu tại {output_dir}")


if __name__ == "__main__":
    main()

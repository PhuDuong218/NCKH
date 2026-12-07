"""Điều phối truy xuất theo ngữ cảnh (ngày/khóa) và giải phóng VRAM giữa các mô hình."""

from collections.abc import Sequence
from typing import Any

from src.common.models import Chunk, QAItem
from src.retrieval.context_filter import extract_query_context, filter_chunks_for_context
from src.retrieval.rankers import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    reciprocal_rank_fusion,
    release_model,
    resolve_device,
)


def build_chunks_by_context(
    chunks: Sequence[Chunk],
    questions: Sequence[QAItem],
    *,
    filter_effective_only: bool = True,
) -> dict[tuple[str | None, int | None], list[Chunk]]:
    """Tạo bảng chunk đã lọc cho từng tổ hợp `(as_of, admission_cohort)` xuất hiện trong QA."""
    contexts = {extract_query_context(question.metadata) for question in questions}
    if not contexts:
        contexts = {(None, None)}
    sorted_contexts = sorted(
        contexts,
        key=lambda item: (item[0] or "", -1 if item[1] is None else item[1]),
    )
    return {
        ctx_key: filter_chunks_for_context(
            chunks,
            as_of=ctx_key[0],
            admission_cohort=ctx_key[1],
            filter_effective_only=filter_effective_only,
        )
        for ctx_key in sorted_contexts
    }


def retrieve_for_pipelines(
    chunks: Sequence[Chunk],
    questions: Sequence[QAItem],
    pipelines: Sequence[dict[str, Any]],
    retriever_config: dict[str, dict[str, Any]],
    experiment_config: dict[str, Any],
    model_config: dict[str, Any],
    *,
    chunks_by_context: dict[tuple[str | None, int | None], list[Chunk]] | None = None,
    device_override: str | None = None,
    filter_effective_only: bool = True,
    rerank_top_k: int | None = None,
) -> dict[str, dict[str, list[Chunk]]]:
    """Chạy truy xuất cho nhiều pipeline trên cùng bộ chunk, giải phóng VRAM giữa Dense và Reranker.

    Trả về `{pipeline_name: {question_id: [Chunk, ...]}}`.
    """
    if chunks_by_context is None:
        chunks_by_context = build_chunks_by_context(
            chunks, questions, filter_effective_only=filter_effective_only
        )

    defaults = experiment_config["retrieval_defaults"]
    candidate_k = int(defaults["top_k_candidates"])
    rrf_k = int(defaults["rrf_k"])
    rerank_k = rerank_top_k or candidate_k

    runtime_cfg = model_config.get("runtime", {})
    device = resolve_device(device_override or runtime_cfg.get("device", "auto"))
    dtype = runtime_cfg.get("dtype", "auto")
    auto_clear_vram = bool(runtime_cfg.get("auto_clear_vram", True))

    active_specs = [retriever_config[pipeline["retriever"]] for pipeline in pipelines]
    needs_bm25 = any(spec["use_bm25"] for spec in active_specs)
    needs_dense = any(spec["use_dense"] for spec in active_specs)
    needs_rerank = any(spec["use_rerank"] for spec in active_specs)

    bm25_results: dict[str, list[tuple[Chunk, float]]] = {}
    if needs_bm25:
        bm25_by_context = {
            ctx_key: BM25Retriever(ctx_chunks)
            for ctx_key, ctx_chunks in chunks_by_context.items()
        }
        for question in questions:
            ctx_key = extract_query_context(question.metadata)
            bm25_results[question.question_id] = bm25_by_context[ctx_key].search(
                question.question, candidate_k
            )

    dense_results: dict[str, list[tuple[Chunk, float]]] = {}
    if needs_dense:
        emb_cfg = model_config["embedding"]
        emb_batch = int(
            emb_cfg["batch_size_gpu"] if device == "cuda" else emb_cfg["batch_size_cpu"]
        )
        dense = DenseRetriever(
            chunks,
            emb_cfg["model_name"],
            device=device,
            dtype=dtype,
            batch_size=emb_batch,
            normalize_embeddings=bool(emb_cfg.get("normalize_embeddings", True)),
        )
        try:
            all_variant_chunks = [
                chunk for ctx_chunks in chunks_by_context.values() for chunk in ctx_chunks
            ]
            dense.warm_cache(all_variant_chunks)
            for question in questions:
                ctx_key = extract_query_context(question.metadata)
                dense_results[question.question_id] = dense.search(
                    question.question,
                    candidate_k,
                    candidate_chunks=chunks_by_context[ctx_key],
                )
        finally:
            if auto_clear_vram:
                release_model(dense)

    outputs: dict[str, dict[str, list[Chunk]]] = {}
    rerank_pipelines: list[dict[str, Any]] = []
    for pipeline in pipelines:
        retriever_name = pipeline["retriever"]
        if retriever_name == "hybrid_rerank":
            rerank_pipelines.append(pipeline)
            continue
        per_q: dict[str, list[Chunk]] = {}
        for question in questions:
            qid = question.question_id
            if retriever_name == "bm25":
                ranked_pairs = bm25_results[qid]
            elif retriever_name == "dense":
                ranked_pairs = dense_results[qid]
            elif retriever_name == "hybrid":
                ranked_pairs = reciprocal_rank_fusion(
                    [bm25_results[qid], dense_results[qid]], k=rrf_k
                )
            else:
                raise ValueError(f"Retriever không được hỗ trợ: {retriever_name}")
            per_q[qid] = [chunk for chunk, _ in ranked_pairs]
        outputs[pipeline["name"]] = per_q

    if needs_rerank and rerank_pipelines:
        fused_by_qid = {
            question.question_id: reciprocal_rank_fusion(
                [bm25_results[question.question_id], dense_results[question.question_id]],
                k=rrf_k,
            )
            for question in questions
        }
        rerank_cfg = model_config["reranker"]
        rerank_batch = int(
            rerank_cfg["batch_size_gpu"] if device == "cuda" else rerank_cfg["batch_size_cpu"]
        )
        reranker = CrossEncoderReranker(
            rerank_cfg["model_name"],
            device=device,
            dtype=dtype,
            batch_size=rerank_batch,
            max_length=int(rerank_cfg.get("max_length", 512)),
        )
        try:
            for pipeline in rerank_pipelines:
                per_q = {}
                for question in questions:
                    qid = question.question_id
                    reranked = reranker.rerank(question.question, fused_by_qid[qid], rerank_k)
                    per_q[qid] = [chunk for chunk, _ in reranked]
                outputs[pipeline["name"]] = per_q
        finally:
            if auto_clear_vram:
                release_model(reranker)

    return outputs

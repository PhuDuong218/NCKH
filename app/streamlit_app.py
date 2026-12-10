"""Giao diện Streamlit chatbot tra cứu Quy chế Đào tạo Trường Đại học Sài Gòn."""

from __future__ import annotations

import datetime as dt
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env", override=True)

from src.common.config import load_yaml  # noqa: E402
from src.common.jsonl import read_jsonl  # noqa: E402
from src.common.models import Chunk  # noqa: E402
from src.generation.answer import RAGGenerator, format_chunk_citation  # noqa: E402
from src.retrieval.context_filter import filter_chunks_for_context  # noqa: E402
from src.retrieval.rankers import BM25Retriever  # noqa: E402

CHUNKING_CONFIG_PATH = PROJECT_ROOT / "configs" / "chunking.yaml"
MODELS_CONFIG_PATH = PROJECT_ROOT / "configs" / "models.yaml"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RETRIEVAL_FIGURE_PATH = PROJECT_ROOT / "experiments" / "figures" / "retrieval_comparison.png"
RETRIEVAL_SUMMARY_PATH = PROJECT_ROOT / "experiments" / "results" / "retrieval_summary.csv"

SAMPLE_QUESTIONS = [
    "Điều kiện để sinh viên được xét tốt nghiệp và xếp loại hạng tốt nghiệp là gì?",
    "Sinh viên bị cảnh báo kết quả học tập trong những trường hợp nào?",
    "Thang điểm đánh giá học phần theo 258/QĐ-ĐHSG và 3183/QĐ-ĐHSG khác nhau ra sao?",
    "Sinh viên được đăng ký tối đa và tối thiểu bao nhiêu tín chỉ trong một học kỳ chính?",
]


@st.cache_data(show_spinner=False)
def load_configs(chunking_mtime: int, models_mtime: int) -> tuple[dict[str, Any], dict[str, Any]]:
    _ = (chunking_mtime, models_mtime)
    chunking_cfg = load_yaml(CHUNKING_CONFIG_PATH)
    models_cfg = load_yaml(MODELS_CONFIG_PATH)
    return chunking_cfg, models_cfg


@st.cache_data(show_spinner=False)
def load_chunks_from_file(file_path_str: str) -> list[Chunk]:
    rows = read_jsonl(file_path_str)
    return [Chunk.from_dict(row) for row in rows]


@st.cache_resource(show_spinner=False)
def get_bm25_retriever(
    file_path_str: str,
    as_of: str | None,
    admission_cohort: int | None,
    filter_effective_only: bool,
) -> tuple[BM25Retriever | None, int, int]:
    all_chunks = load_chunks_from_file(file_path_str)
    filtered = filter_chunks_for_context(
        all_chunks,
        as_of=as_of,
        admission_cohort=admission_cohort,
        filter_effective_only=filter_effective_only,
    )
    if not filtered:
        return None, len(all_chunks), 0
    return BM25Retriever(filtered), len(all_chunks), len(filtered)


def format_scope_badge(chunk: Chunk) -> str:
    app = chunk.metadata.get("applicability")
    if not isinstance(app, dict):
        return ""
    parts: list[str] = []
    if app.get("effective_from"):
        parts.append(f"Hiệu lực từ {app['effective_from']}")
    c_min = app.get("admission_cohort_min")
    c_max = app.get("admission_cohort_max")
    if c_min is not None and c_max is not None:
        parts.append(f"Khóa {c_min}–{c_max}")
    elif c_min is not None:
        parts.append(f"Khóa từ {c_min}")
    elif c_max is not None:
        parts.append(f"Khóa đến {c_max}")
    return " | ".join(parts)


def build_offline_answer(
    results: list[tuple[Chunk, float]],
    *,
    as_of: str | None,
    admission_cohort: int | None,
) -> str:
    if not results:
        return (
            "Không tìm thấy điều khoản phù hợp trong phạm vi ngữ cảnh đã chọn. "
            "Hãy thử điều chỉnh ngày tra cứu, khóa tuyển sinh hoặc từ khóa câu hỏi."
        )

    scope_parts: list[str] = []
    if as_of:
        scope_parts.append(f"ngày tra cứu **{as_of}**")
    if admission_cohort is not None:
        scope_parts.append(f"khóa tuyển sinh **{admission_cohort}**")
    else:
        scope_parts.append("khóa tuyển sinh **chưa giới hạn**")

    lines = [
        f"*(Chế độ truy xuất offline — BM25, ngữ cảnh: {', '.join(scope_parts)})*",
        "",
        f"Tìm thấy **{len(results)}** điều khoản liên quan nhất:",
    ]
    for idx, (chunk, score) in enumerate(results, start=1):
        citation = format_chunk_citation(chunk)
        scope_badge = format_scope_badge(chunk)
        snippet = chunk.text.strip().replace("\n", " ")
        if len(snippet) > 320:
            snippet = snippet[:317].rstrip() + "..."
        extra = f" — _{scope_badge}_" if scope_badge else ""
        lines.append(f"{idx}. **{citation}** (BM25: `{score:.3f}`){extra}\n   > {snippet}")
    return "\n".join(lines)


def create_gemini_generator(
    models_cfg: dict[str, Any], api_key: str, model_name: str | None = None
) -> RAGGenerator:
    profile = models_cfg["llm"]["profiles"]["cloud_gemini"]
    return RAGGenerator(
        base_url=str(profile["base_url"]),
        api_key=api_key,
        model=model_name or str(profile["model_name"]),
        temperature=float(profile.get("temperature", 0.1)),
        max_tokens=int(profile.get("max_tokens", 1024)),
        timeout_sec=float(profile.get("timeout_sec", 60)),
    )


def render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Trích dẫn điều khoản gốc ({len(citations)} đoạn)", expanded=False):
        for idx, item in enumerate(citations, start=1):
            header = f"**[{idx}] {item['citation']}** — BM25: `{item['score']:.3f}`"
            if item.get("scope"):
                header += f" | {item['scope']}"
            st.markdown(header)
            st.caption(f"chunk_id: `{item['chunk_id']}`")
            st.markdown(item["text"])
            if idx < len(citations):
                st.divider()


def render_metrics_bar(metrics: dict[str, Any]) -> None:
    parts = [
        f"Truy xuất: `{metrics['retrieval_ms']:.1f} ms`",
    ]
    if metrics.get("generation_ms") is not None:
        parts.append(f"Sinh câu trả lời ({metrics.get('model', 'Gemini')}): `{metrics['generation_ms']:.0f} ms`")
    parts.append(f"Tổng latency: `{metrics['total_ms']:.1f} ms`")
    if metrics.get("prompt_tokens") is not None or metrics.get("completion_tokens") is not None:
        parts.append(
            f"Tokens: `{metrics.get('prompt_tokens') or 0}` in / `{metrics.get('completion_tokens') or 0}` out"
        )
    st.caption(" • ".join(parts))


def render_experiments_tab() -> None:
    st.subheader("Kết quả thực nghiệm truy xuất (RQ1 & RQ2)")
    st.markdown(
        "So sánh hiệu năng truy xuất giữa chiến lược phân đoạn **Fixed-size Overlap** (`chunks_fixed.jsonl`) "
        "và **Legal Hierarchical** (`chunks_legal.jsonl`) trên bộ câu hỏi đánh giá Quy chế Đào tạo ĐH Sài Gòn."
    )

    if RETRIEVAL_FIGURE_PATH.exists():
        st.image(
            str(RETRIEVAL_FIGURE_PATH),
            caption="Biểu đồ so sánh các pipeline truy xuất (experiments/figures/retrieval_comparison.png)",
            use_container_width=True,
        )
    else:
        st.warning(f"Không tìm thấy tệp hình ảnh: `{RETRIEVAL_FIGURE_PATH}`")

    st.divider()
    st.subheader("Bảng tổng hợp chỉ số truy xuất")
    if RETRIEVAL_SUMMARY_PATH.exists():
        df = pd.read_csv(RETRIEVAL_SUMMARY_PATH)
        if {"pipeline", "metric", "mean"}.issubset(df.columns):
            pivot = df.pivot(index="pipeline", columns="metric", values="mean")
            ordered_cols = [c for c in ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"] if c in pivot.columns]
            remaining_cols = [c for c in pivot.columns if c not in ordered_cols]
            pivot = pivot[ordered_cols + remaining_cols]
            st.dataframe(pivot.style.format("{:.4f}"), use_container_width=True)

            with st.expander("Xem bảng dữ liệu gốc (retrieval_summary.csv)", expanded=False):
                st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.warning(f"Không tìm thấy tệp kết quả: `{RETRIEVAL_SUMMARY_PATH}`")


def main() -> None:
    st.set_page_config(
        page_title="Tra cứu Quy chế Đào tạo ĐH Sài Gòn",
        page_icon="🎓",
        layout="wide",
    )

    chunking_cfg, models_cfg = load_configs(
        CHUNKING_CONFIG_PATH.stat().st_mtime_ns,
        MODELS_CONFIG_PATH.stat().st_mtime_ns,
    )
    strategies_cfg = chunking_cfg.get("strategies", {})
    legal_file = PROCESSED_DIR / strategies_cfg.get("legal_hierarchical", {}).get(
        "output_file", "chunks_legal.jsonl"
    )
    fixed_file = PROCESSED_DIR / strategies_cfg.get("fixed_overlap", {}).get(
        "output_file", "chunks_fixed.jsonl"
    )

    st.title("🎓 Trợ lý Tra cứu Quy chế Đào tạo — ĐH Sài Gòn")
    st.caption(
        "Nguồn dữ liệu: Quyết định 258/QĐ-ĐHSG và Quyết định 3183/QĐ-ĐHSG (sửa đổi, bổ sung) • Truy xuất BM25 + lọc hiệu lực theo ngày & khóa tuyển sinh"
    )

    with st.sidebar:
        st.header("⚙️ Cấu hình tra cứu")

        strategy_options = {
            "Phân đoạn theo cấu trúc pháp lý (chunks_legal.jsonl)": str(legal_file),
            "Phân đoạn cố định có chồng lấp (chunks_fixed.jsonl)": str(fixed_file),
        }
        selected_strategy_label = st.selectbox(
            "Chiến lược phân đoạn dữ liệu",
            options=list(strategy_options.keys()),
            index=0,
        )
        selected_chunks_path = strategy_options[selected_strategy_label]

        top_k = st.slider("Số điều khoản truy xuất (Top-K)", min_value=1, max_value=12, value=5)

        st.divider()
        st.subheader("📅 Ngữ cảnh hiệu lực")
        use_context_filter = st.checkbox(
            "Lọc theo ngày tra cứu & khóa tuyển sinh",
            value=True,
            help="Loại bỏ các điều khoản chưa có hiệu lực hoặc đã bị sửa đổi/thay thế tại ngữ cảnh truy vấn.",
        )

        query_date = st.date_input(
            "Ngày tra cứu",
            value=dt.date.today(),
            min_value=dt.date(2020, 1, 1),
            max_value=dt.date(2035, 12, 31),
            disabled=not use_context_filter,
        )
        as_of_str = query_date.isoformat() if use_context_filter else None

        cohort_options: list[str | int] = ["Không giới hạn (xem tất cả nhánh khóa)", 2021, 2022, 2023, 2024, 2025, 2026]
        selected_cohort = st.selectbox(
            "Khóa tuyển sinh",
            options=cohort_options,
            index=0,
            disabled=not use_context_filter,
            help="Chọn khóa tuyển sinh cụ thể để lọc đúng phiên bản quy định áp dụng.",
        )
        admission_cohort: int | None = (
            int(selected_cohort)
            if use_context_filter and isinstance(selected_cohort, int)
            else None
        )

        st.divider()
        st.subheader("🤖 Chế độ trả lời")
        default_env_key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or ""
        mode = st.radio(
            "Chọn chế độ hoạt động",
            options=[
                "Chỉ truy xuất điều khoản (Offline BM25)",
                "Gọi Gemini API (profile cloud_gemini)",
            ],
            index=1 if default_env_key else 0,
        )

        gemini_api_key = ""
        gemini_profile = models_cfg["llm"]["profiles"]["cloud_gemini"]
        default_gemini_model = str(gemini_profile["model_name"])
        selected_gemini_model = default_gemini_model
        if mode == "Gọi Gemini API (profile cloud_gemini)":
            gemini_model_options = list(
                dict.fromkeys(
                    [
                        default_gemini_model,
                        "gemini-3-flash-preview",
                        "gemini-flash-lite-latest",
                    ]
                )
            )
            selected_gemini_model = st.selectbox(
                "Chọn model Gemini",
                options=gemini_model_options,
                index=0,
            )
            gemini_api_key = st.text_input(
                "Gemini API Key",
                value=default_env_key,
                type="password",
                placeholder="Nhập GEMINI_API_KEY (hoặc cấu hình trong .env)",
            ).strip()
            if not gemini_api_key:
                st.info("Chưa nhập API key — hệ thống sẽ tự động chạy ở chế độ truy xuất offline.")

        st.divider()
        if st.button("🗑️ Xóa lịch sử hội thoại", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Khởi tạo / lấy BM25Retriever theo cấu hình hiện tại
    if not Path(selected_chunks_path).exists():
        st.error(f"Không tìm thấy tệp dữ liệu chunk: `{selected_chunks_path}`")
        return

    retriever, total_chunks, active_chunks = get_bm25_retriever(
        selected_chunks_path,
        as_of=as_of_str,
        admission_cohort=admission_cohort,
        filter_effective_only=use_context_filter,
    )

    with st.sidebar:
        st.caption(f"Đoạn văn bản khả dụng: **{active_chunks}/{total_chunks}**")

    tab_chat, tab_experiments = st.tabs(
        ["💬 Chatbot Tra cứu Quy chế", "📊 Kết quả Thực nghiệm Truy xuất"]
    )

    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        if not st.session_state.messages and not st.session_state.get("pending_prompt"):
            st.markdown("#### Gợi ý câu hỏi nhanh")
            cols = st.columns(2)
            for idx, sample in enumerate(SAMPLE_QUESTIONS):
                if cols[idx % 2].button(sample, key=f"sample_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = sample
                    st.rerun()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("metrics"):
                    render_metrics_bar(msg["metrics"])
                if msg.get("citations"):
                    render_citations(msg["citations"])

        pending_prompt = st.session_state.pop("pending_prompt", None)
        user_input = st.chat_input("Nhập câu hỏi về Quy chế Đào tạo ĐH Sài Gòn...")
        prompt = pending_prompt or user_input

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                total_start = time.perf_counter()

                if retriever is None:
                    answer_text = (
                        "Không có điều khoản nào còn hiệu lực với ngày tra cứu và khóa tuyển sinh đã chọn. "
                        "Vui lòng chọn ngày từ 2022-02-22 trở đi hoặc nới lỏng bộ lọc khóa tuyển sinh."
                    )
                    metrics = {
                        "retrieval_ms": 0.0,
                        "generation_ms": None,
                        "total_ms": (time.perf_counter() - total_start) * 1000.0,
                    }
                    citations_payload: list[dict[str, Any]] = []
                    st.warning(answer_text)
                    render_metrics_bar(metrics)
                else:
                    ret_start = time.perf_counter()
                    results = retriever.search(prompt, top_k=top_k)
                    retrieval_ms = (time.perf_counter() - ret_start) * 1000.0

                    top_chunks = [chunk for chunk, _ in results]
                    citations_payload = [
                        {
                            "chunk_id": chunk.chunk_id,
                            "citation": format_chunk_citation(chunk),
                            "score": score,
                            "scope": format_scope_badge(chunk),
                            "text": chunk.text,
                        }
                        for chunk, score in results
                    ]

                    use_gemini = (
                        mode == "Gọi Gemini API (profile cloud_gemini)"
                        and bool(gemini_api_key)
                    )
                    generation_ms: float | None = None
                    model_used: str | None = None
                    prompt_tokens: int | None = None
                    completion_tokens: int | None = None

                    if use_gemini:
                        with st.spinner(f"Đang tổng hợp câu trả lời bằng {selected_gemini_model}..."):
                            try:
                                generator = create_gemini_generator(
                                    models_cfg, gemini_api_key, model_name=selected_gemini_model
                                )
                                gen_result = generator.generate(
                                    prompt,
                                    top_chunks,
                                    as_of=as_of_str,
                                    admission_cohort=admission_cohort,
                                )
                                answer_text = gen_result.answer
                                generation_ms = gen_result.latency_sec * 1000.0
                                model_used = gen_result.model
                                prompt_tokens = gen_result.prompt_tokens
                                completion_tokens = gen_result.completion_tokens
                            except Exception as exc:
                                st.error(f"Lỗi khi gọi Gemini API: {exc}")
                                answer_text = (
                                    "⚠️ Không thể gọi Gemini API, chuyển sang hiển thị điều khoản truy xuất offline:\n\n"
                                    + build_offline_answer(
                                        results,
                                        as_of=as_of_str,
                                        admission_cohort=admission_cohort,
                                    )
                                )
                    else:
                        answer_text = build_offline_answer(
                            results,
                            as_of=as_of_str,
                            admission_cohort=admission_cohort,
                        )

                    total_ms = (time.perf_counter() - total_start) * 1000.0
                    metrics = {
                        "retrieval_ms": retrieval_ms,
                        "generation_ms": generation_ms,
                        "total_ms": total_ms,
                        "model": model_used,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    }

                    st.markdown(answer_text)
                    render_metrics_bar(metrics)
                    render_citations(citations_payload)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "metrics": metrics,
                    "citations": citations_payload,
                }
            )

    with tab_experiments:
        render_experiments_tab()


if __name__ == "__main__":
    main()

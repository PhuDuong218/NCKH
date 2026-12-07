"""Gọi LLM theo giao diện OpenAI-compatible với prompt ràng buộc ngữ cảnh và trích dẫn."""

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

from src.common.models import Chunk

PROMPT_VERSION = "v1.1-scope-citation"

SYSTEM_PROMPT = (
    "Bạn là trợ lý tra cứu Quy chế Đào tạo đại học của Trường Đại học Sài Gòn. "
    "Hãy tuân thủ nghiêm ngặt các quy tắc sau:\n"
    "1. Chỉ trả lời dựa trên căn cứ có trong phần Ngữ cảnh được cung cấp; tuyệt đối không suy đoán hay bịa đặt quy định.\n"
    "2. Nêu rõ số hiệu/tên văn bản (ví dụ 258/QĐ-ĐHSG hoặc 3183/QĐ-ĐHSG) và Điều, Khoản tương ứng cho từng ý chính.\n"
    "3. Đối chiếu chặt chẽ ngày tra cứu và khóa tuyển sinh của người hỏi: không áp dụng quy định chưa có hiệu lực tại ngày tra cứu "
    "hoặc quy định giới hạn cho khóa tuyển sinh khác.\n"
    "4. Nếu người hỏi không nêu khóa tuyển sinh và ngữ cảnh có quy định khác nhau giữa các khóa, hãy nêu rõ từng nhánh khóa tương ứng "
    "và ghi chú phần khóa ngoài phạm vi tài liệu chưa đủ căn cứ.\n"
    "5. Nếu ngữ cảnh không đủ căn cứ, nằm ngoài phạm vi tài liệu được cung cấp, hoặc không nêu quy định chuyển tiếp/xử lý hồ sơ đang diễn ra, "
    "hãy nói rõ chưa đủ căn cứ trong tài liệu được cung cấp và đề nghị người dùng kiểm tra văn bản gốc hoặc liên hệ Phòng Đào tạo."
)


@dataclass(slots=True)
class GenerationResult:
    answer: str
    latency_sec: float
    model: str
    prompt_version: str
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    retrieved_citations: list[str] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def format_chunk_citation(chunk: Chunk) -> str:
    """Tạo nhãn trích dẫn dễ đọc cho từng chunk từ metadata legal hoặc fixed."""
    meta = chunk.metadata
    doc_label = str(meta.get("doc_code") or meta.get("doc_name") or chunk.document_id or "Văn bản")

    article = meta.get("article")
    clause = meta.get("clause")
    point = meta.get("point")

    if article is not None:
        parts = [f"Điều {article}" if not str(article).startswith("Điều") else str(article)]
        if clause is not None:
            parts.append(f"Khoản {clause}")
        if point is not None:
            parts.append(f"Điểm {point}")
        location = ", ".join(parts)
    elif isinstance(meta.get("scope_fragments"), list) and meta["scope_fragments"]:
        refs: list[str] = []
        for frag in meta["scope_fragments"]:
            frag_art = frag.get("article")
            frag_clause = frag.get("clause")
            if frag_art is None:
                continue
            ref = f"Điều {frag_art}"
            if frag_clause is not None:
                ref += f" Khoản {frag_clause}"
            if ref not in refs:
                refs.append(ref)
        location = "; ".join(refs) if refs else "đoạn tổng hợp"
    else:
        articles = meta.get("articles", [])
        location = ", ".join(str(a) for a in articles) if articles else "điều khoản chưa xác định"

    pages = meta.get("source_pdf_pages")
    page_note = f" | trang PDF {pages}" if pages else ""
    return f"{doc_label} | {location}{page_note}"


def _format_applicability(chunk: Chunk) -> str:
    app = chunk.metadata.get("applicability")
    if not isinstance(app, dict):
        return ""
    effective_from = app.get("effective_from")
    cohort_min = app.get("admission_cohort_min")
    cohort_max = app.get("admission_cohort_max")
    parts: list[str] = []
    if effective_from:
        parts.append(f"hiệu lực từ {effective_from}")
    if cohort_min is not None and cohort_max is not None:
        parts.append(f"khóa {cohort_min}–{cohort_max}")
    elif cohort_min is not None:
        parts.append(f"khóa từ {cohort_min}")
    elif cohort_max is not None:
        parts.append(f"khóa đến {cohort_max}")
    return f" ({', '.join(parts)})" if parts else ""


def build_prompt_messages(
    question: str,
    chunks: Sequence[Chunk],
    *,
    as_of: str | None = None,
    admission_cohort: int | None = None,
) -> list[dict[str, str]]:
    """Dựng danh sách message chuẩn OpenAI chat completions."""
    context_parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        citation = format_chunk_citation(chunk)
        scope_note = _format_applicability(chunk)
        context_parts.append(
            f"[Đoạn {index} | {citation}{scope_note} | id={chunk.chunk_id}]\n{chunk.text}"
        )
    context_text = "\n\n".join(context_parts) if context_parts else "(Không tìm thấy đoạn quy chế phù hợp)"

    context_lines: list[str] = []
    if as_of:
        context_lines.append(f"- Ngày tra cứu: {as_of}")
    if admission_cohort is not None:
        context_lines.append(f"- Khóa tuyển sinh: {admission_cohort}")
    else:
        context_lines.append("- Khóa tuyển sinh: Chưa cung cấp (cần nêu rõ theo từng nhánh khóa nếu quy định khác nhau)")
    query_meta_block = "\n".join(context_lines)

    user_content = (
        f"Thông tin ngữ cảnh truy vấn:\n{query_meta_block}\n\n"
        f"Ngữ cảnh quy chế:\n{context_text}\n\n"
        f"Câu hỏi: {question}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class RAGGenerator:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_sec: float = 120,
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_sec)
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @classmethod
    def from_config(
        cls,
        model_config: dict[str, Any],
        *,
        profile_name: str | None = None,
        use_env_overrides: bool = True,
    ) -> "RAGGenerator":
        """Khởi tạo RAGGenerator từ `configs/models.yaml` và biến môi trường `.env`."""
        llm_cfg = model_config["llm"]
        selected_profile = profile_name or llm_cfg["active_profile"]
        if selected_profile not in llm_cfg["profiles"]:
            raise ValueError(f"Profile LLM không tồn tại trong models.yaml: {selected_profile}")
        profile = llm_cfg["profiles"][selected_profile]

        base_url = str(profile["base_url"])
        model_name = str(profile["model_name"])
        temperature = float(profile.get("temperature", 0.1))
        max_tokens = int(profile.get("max_tokens", 1024))
        timeout_sec = float(profile.get("timeout_sec", 120))
        backend = str(profile.get("backend", ""))
        default_api_key = "ollama" if backend == "ollama" else ""
        api_key = default_api_key

        if use_env_overrides:
            base_url = os.getenv("LLM_BASE_URL") or base_url
            model_name = os.getenv("LLM_MODEL") or model_name
            api_key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or api_key
            if os.getenv("LLM_TIMEOUT_SEC"):
                timeout_sec = float(os.environ["LLM_TIMEOUT_SEC"])

        if not api_key:
            raise ValueError(
                f"Chưa có API key cho profile '{selected_profile}'. "
                "Hãy cấu hình LLM_API_KEY trong file .env hoặc Colab Secrets."
            )

        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_sec=timeout_sec,
        )

    def generate(
        self,
        question: str,
        chunks: Sequence[Chunk],
        *,
        as_of: str | None = None,
        admission_cohort: int | None = None,
        max_retries: int = 3,
    ) -> GenerationResult:
        messages = build_prompt_messages(
            question,
            chunks,
            as_of=as_of,
            admission_cohort=admission_cohort,
        )
        start_time = time.perf_counter()
        response = None
        last_error: Exception | None = None
        for attempt in range(max(1, max_retries)):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    messages=messages,
                )
                break
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_error = exc
                if attempt + 1 >= max(1, max_retries):
                    raise
                time.sleep(2.0 * (attempt + 1))

        if response is None:
            raise RuntimeError("Không nhận được phản hồi từ LLM") from last_error

        latency_sec = time.perf_counter() - start_time
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        return GenerationResult(
            answer=content,
            latency_sec=round(latency_sec, 4),
            model=self.model,
            prompt_version=PROMPT_VERSION,
            retrieved_chunk_ids=[chunk.chunk_id for chunk in chunks],
            retrieved_citations=[format_chunk_citation(chunk) for chunk in chunks],
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
        )

    def answer(self, question: str, chunks: Sequence[Chunk]) -> str:
        return self.generate(question, chunks).answer

"""Gọi LLM theo giao diện OpenAI-compatible và yêu cầu dẫn nguồn."""

from collections.abc import Sequence

from openai import OpenAI

from src.common.models import Chunk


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
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def answer(self, question: str, chunks: Sequence[Chunk]) -> str:
        context_parts = []
        for chunk in chunks:
            article = chunk.metadata.get("article")
            if not article:
                articles = chunk.metadata.get("articles", [])
                article = ", ".join(articles) if articles else "điều khoản chưa xác định"
            context_parts.append(
                f"[{chunk.metadata.get('doc_name', chunk.document_id)} | {article}]\n{chunk.text}"
            )
        context = "\n\n".join(context_parts)
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn hỗ trợ tra cứu quy chế đào tạo. Chỉ trả lời bằng căn cứ trong ngữ cảnh. "
                        "Nêu văn bản và điều khoản cho từng ý chính. Nếu ngữ cảnh không đủ căn cứ, "
                        "hãy nói rõ chưa tìm thấy căn cứ và đề nghị người dùng kiểm tra văn bản gốc. "
                        "Không suy đoán quy định."
                    ),
                },
                {"role": "user", "content": f"Ngữ cảnh:\n{context}\n\nCâu hỏi: {question}"},
            ],
        )
        return response.choices[0].message.content or ""

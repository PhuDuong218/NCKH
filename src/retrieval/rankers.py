"""BM25, dense retrieval, RRF và tùy chọn xếp hạng lại."""

import gc
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from src.common.models import Chunk


def resolve_device(device: str = "auto") -> str:
    """Chọn thiết bị chạy model ('cuda' hoặc 'cpu')."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def resolve_torch_dtype(dtype: str = "auto", device: str = "cpu") -> Any:
    """Chuyển tên dtype trong YAML sang torch.dtype phù hợp thiết bị."""
    try:
        import torch
    except ImportError:
        return None
    if dtype == "auto":
        return torch.float16 if device == "cuda" else torch.float32
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(dtype.lower(), torch.float32)


def release_model(*objects: Any) -> None:
    """Giải phóng tham chiếu mô hình và dọn CUDA cache khi đổi pha Embedding/Rerank."""
    for obj in objects:
        if obj is None:
            continue
        for attr in ("model", "embeddings", "_embedding_cache"):
            if hasattr(obj, attr):
                setattr(obj, attr, None)
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def tokenize_vietnamese(text: str) -> list[str]:
    """Tách từ bằng PyVi; regex là dự phòng để báo lỗi cài đặt dễ hiểu hơn."""
    try:
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize(text.casefold()).split()
    except ImportError:
        return re.findall(r"[\w]+", text.casefold(), flags=re.UNICODE)


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("Không thể tạo BM25 index từ danh sách đoạn trống")
        from rank_bm25 import BM25Okapi

        self.chunks = list(chunks)
        self.index = BM25Okapi([tokenize_vietnamese(chunk.text) for chunk in chunks])

    def search(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        scores = self.index.get_scores(tokenize_vietnamese(query))
        ranked = sorted(enumerate(scores), key=lambda item: (-float(item[1]), item[0]))
        return [(self.chunks[index], float(score)) for index, score in ranked[:top_k]]


class DenseRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        model_name: str,
        *,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int | None = None,
        normalize_embeddings: bool = True,
    ) -> None:
        if not chunks:
            raise ValueError("Không thể tạo dense index từ danh sách đoạn trống")
        from sentence_transformers import SentenceTransformer

        self.device = resolve_device(device)
        torch_dtype = resolve_torch_dtype(dtype, self.device)
        self.batch_size = batch_size or (32 if self.device == "cuda" else 4)
        self.normalize_embeddings = normalize_embeddings
        self.chunks = list(chunks)

        model_kwargs = (
            {"torch_dtype": torch_dtype}
            if self.device == "cuda" and torch_dtype is not None
            else None
        )
        self.model = SentenceTransformer(
            model_name, device=self.device, model_kwargs=model_kwargs
        )
        self._embedding_cache: dict[tuple[str, str], Any] = {}
        self.embeddings = self._encode_and_cache(self.chunks)

    def _encode_and_cache(self, chunks: Sequence[Chunk]) -> Any:
        import numpy as np

        missing_pairs: list[tuple[str, str]] = []
        seen_missing: set[tuple[str, str]] = set()
        for chunk in chunks:
            key = (chunk.chunk_id, chunk.text)
            if key not in self._embedding_cache and key not in seen_missing:
                seen_missing.add(key)
                missing_pairs.append(key)

        if missing_pairs:
            encoded = self.model.encode(
                [text for _, text in missing_pairs],
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=len(missing_pairs) > 8,
            )
            for key, vector in zip(missing_pairs, encoded):
                self._embedding_cache[key] = np.asarray(vector, dtype=np.float32)

        return np.vstack([self._embedding_cache[(c.chunk_id, c.text)] for c in chunks])

    def warm_cache(self, chunks: Sequence[Chunk]) -> None:
        """Encode trước các biến thể chunk (ví dụ sau lọc scope_fragments) để tránh gọi model lặp lại."""
        if chunks:
            self._encode_and_cache(chunks)

    def search(
        self,
        query: str,
        top_k: int = 20,
        *,
        candidate_chunks: Sequence[Chunk] | None = None,
    ) -> list[tuple[Chunk, float]]:
        target_chunks = list(candidate_chunks) if candidate_chunks is not None else self.chunks
        if not target_chunks:
            return []
        matrix = (
            self.embeddings
            if candidate_chunks is None and self.embeddings is not None
            else self._encode_and_cache(target_chunks)
        )
        query_vector = self.model.encode(
            [query],
            batch_size=1,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )[0]
        scores = matrix @ query_vector
        ranked = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:top_k]
        return [(target_chunks[index], float(scores[index])) for index in ranked]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[tuple[Chunk, float]]], k: int = 60
) -> list[tuple[Chunk, float]]:
    if k <= 0:
        raise ValueError("RRF k phải lớn hơn 0")
    scores: dict[str, float] = defaultdict(float)
    chunks_by_id: dict[str, Chunk] = {}
    first_seen: dict[str, int] = {}
    order = 0
    for ranked_list in ranked_lists:
        for rank, (chunk, _) in enumerate(ranked_list, start=1):
            scores[chunk.chunk_id] += 1.0 / (k + rank)
            chunks_by_id[chunk.chunk_id] = chunk
            first_seen.setdefault(chunk.chunk_id, order)
            order += 1
    ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], first_seen[chunk_id]))
    return [(chunks_by_id[chunk_id], scores[chunk_id]) for chunk_id in ranked_ids]


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        *,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int | None = None,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.device = resolve_device(device)
        torch_dtype = resolve_torch_dtype(dtype, self.device)
        self.batch_size = batch_size or (16 if self.device == "cuda" else 2)
        model_kwargs = (
            {"torch_dtype": torch_dtype}
            if self.device == "cuda" and torch_dtype is not None
            else None
        )
        self.model = CrossEncoder(
            model_name,
            device=self.device,
            max_length=max_length,
            model_kwargs=model_kwargs,
        )

    def rerank(
        self, query: str, candidates: Sequence[tuple[Chunk, float]], top_k: int
    ) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        pairs = [(query, chunk.text) for chunk, _ in candidates]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        ranked = sorted(
            zip(candidates, scores), key=lambda item: -float(item[1])
        )[:top_k]
        return [(candidate[0], float(score)) for candidate, score in ranked]

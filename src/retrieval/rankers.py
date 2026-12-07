"""BM25, dense retrieval, RRF và tùy chọn xếp hạng lại."""

import re
from collections import defaultdict
from collections.abc import Sequence

from src.common.models import Chunk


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
    def __init__(self, chunks: Sequence[Chunk], model_name: str) -> None:
        if not chunks:
            raise ValueError("Không thể tạo dense index từ danh sách đoạn trống")
        from sentence_transformers import SentenceTransformer

        self.chunks = list(chunks)
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(
            [chunk.text for chunk in chunks], normalize_embeddings=True, show_progress_bar=True
        )

    def search(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        query_vector = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ query_vector
        ranked = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:top_k]
        return [(self.chunks[index], float(scores[index])) for index in ranked]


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
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(
        self, query: str, candidates: Sequence[tuple[Chunk, float]], top_k: int
    ) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        pairs = [(query, chunk.text) for chunk, _ in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(
            zip(candidates, scores), key=lambda item: -float(item[1])
        )[:top_k]
        return [(candidate[0], float(score)) for candidate, score in ranked]

# Nhật ký kỹ thuật Pilot — Hạng mục T07

**Người thực hiện:** Việt (Kỹ thuật RAG & LLM)  
**Nhánh làm việc:** `Viet` (hợp nhất code nền từ `origin/Duong` và dữ liệu pilot từ `origin/xuan-anh/data-testing`)  
**Phạm vi dữ liệu pilot:** 96 legal chunks (`chunks_legal.jsonl`), 42 fixed chunks (`chunks_fixed.jsonl`), bảng sửa đổi `amendment_map.json` và 100 câu kiểm thử (`qa_dataset.jsonl`: 95 câu trong phạm vi + 5 ca đặc biệt về khóa ngoài phạm vi, thiếu khóa và thiếu quy định chuyển tiếp).

---

## 1. Các vấn đề kỹ thuật phát hiện khi tích hợp và giải pháp

1. **Lệch cấu trúc schema giữa mã nguồn và dữ liệu bàn giao:**
   - Mã nguồn ban đầu kỳ vọng `Chunk` gói trong `{chunk_id, document_id, text, metadata}` và cờ `metadata.is_effective == true`, còn `QAItem` đòi `{answer, relevant_source_ids}`.
   - Dữ liệu bàn giao của Xuân Anh lưu phẳng các thuộc tính ở top-level, đặt `is_effective: null` (yêu cầu phân giải hiệu lực theo `(as_of, admission_cohort)` thay vì dùng boolean tĩnh), và đánh nhãn theo `expected_chunk_ids` / `fixed_answer_evidence[].support_options`.
   - **Giải pháp:** Bổ sung `Chunk.from_dict` và `QAItem.from_dict` trong `src/common/models.py` hỗ trợ đồng thời cả schema cũ và mới.

2. **Xử lý hiệu lực theo ngày tra cứu & khóa tuyển sinh (`src/retrieval/context_filter.py`):**
   - Với `legal_hierarchical`, lọc bỏ đoạn chưa đến `effective_from`, ngoài phạm vi `[admission_cohort_min, admission_cohort_max]`, hoặc bị thay thế bởi quan hệ `amended_by` tại `(as_of, admission_cohort)`.
   - Khi `admission_cohort` bị bỏ trống (như `PILOT-018`), giữ nguyên cả hai nhánh quy định để mô hình trả lời theo từng nhánh khóa.
   - Với `fixed_overlap`, xử lý từng mảnh trong `scope_fragments` (đặc biệt 2 cửa sổ trộn phạm vi khóa `sgu_3183_2025_fixed_002` và `sgu_3183_2025_fixed_003`) để loại bỏ nội dung sai khóa/hết hiệu lực trước khi lập chỉ mục và đưa vào ngữ cảnh LLM.

3. **Đo lường công bằng cho `support_options` (`src/evaluation/retrieval.py`):**
   - Bổ sung `evidence_metrics` xử lý phép **OR** giữa các phương án thay thế trong `support_options` và phép **AND** giữa nhiều cửa sổ trong cùng một phương án (ví dụ `PILOT-020`, `PILOT-099`).
   - Chuẩn hóa `ideal_dcg` bằng tìm kiếm phương án tối ưu thực tế để tránh `nDCG@k > 1.0` khi một cửa sổ fixed bao phủ đồng thời nhiều trích dẫn (ví dụ `PILOT-010`).

4. **Tối ưu bộ nhớ GPU (`src/retrieval/rankers.py`, `src/retrieval/pipeline.py`):**
   - Hỗ trợ tự động chọn thiết bị (`auto`/`cuda`/`cpu`), `fp16` trên GPU, cache embedding theo biến thể `(chunk_id, text)` và giải phóng VRAM (`release_model`) giữa pha Embedding (`BAAI/bge-m3`) và pha Reranker (`BAAI/bge-reranker-v2-m3`) để tránh tràn VRAM (4 GB trên RTX 3050 local và 15 GB trên Colab T4).

5. **Thiết kế Prompt trích dẫn & pipeline LLM (`src/generation/answer.py`, `scripts/run_generation_pilot.py`):**
   - Phiên bản prompt `v1.1-scope-citation` truyền rõ `Ngày tra cứu`, `Khóa tuyển sinh`, số hiệu văn bản (`258/QĐ-ĐHSG`, `3183/QĐ-ĐHSG`), Điều/Khoản/trang PDF và điều kiện áp dụng vào ngữ cảnh.
   - Bổ sung lưu checkpoint theo từng câu (`save_every_n=1`), đo `latency_sec`, token usage và xuất bảng chấm mù `human_eval_blind_sheet.csv` (đã xáo trộn seed 2026) cùng `human_eval_key.csv`.

---

## 2. Cấu hình thử nghiệm

- **Retrieval (`configs/experiments.yaml`):** `top_k_candidates=20`, `top_k_final=5`, `rrf_k=60`, độ đo `recall@1`, `recall@3`, `recall@5`, `mrr`, `ndcg@5`; kiểm định bootstrap ghép cặp (`10.000` resamples, `alpha=0.05`, hiệu chỉnh Holm).
- **Mô hình (`configs/models.yaml`):**
  - Embedding: `BAAI/bge-m3`
  - Reranker: `BAAI/bge-reranker-v2-m3` (`max_length=512`)
  - LLM pilot (Colab): `qwen2.5:7b` qua Ollama (`temperature=0.1`, `max_tokens=1024`) hoặc `gemini-2.5-flash`.

---

## 3. Kết quả chạy kiểm chứng tại Local (BM25 + Dry-run)

- **Kiểm thử tự động (`pytest`):** **5/5 passed** (`tests/test_t07_pipeline.py`), xác nhận 100% (95/95) câu hỏi trong phạm vi giữ nguyên đầy đủ căn cứ chuẩn sau khi áp dụng bộ lọc `(as_of, admission_cohort)` trên cả hai bộ `chunks_legal.jsonl` và `chunks_fixed.jsonl`.
- **Dry-run pipeline sinh câu trả lời (`scripts/run_generation_pilot.py --pipelines legal_bm25 --dry-run`):** Đã kiểm chứng toàn bộ 100/100 câu QA (gồm 95 câu answerable + 5 ca đặc biệt), tạo checkpoint và xuất bảng chấm mù không lỗi.
- **Kết quả BM25 local trên 95 câu trong phạm vi (`experiments/results/retrieval_summary.csv`, `retrieval_tests.csv`):**

| Pipeline | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- | --- |
| `fixed_bm25` | 0.6368 | 0.8895 | 0.9211 | 0.7785 | 0.8285 |
| `legal_bm25` | 0.7737 | 0.8579 | 0.8632 | 0.8286 | 0.8278 |

- **Kiểm định bootstrap ghép cặp (10.000 resamples, hiệu chỉnh Holm, `alpha = 0.05`) giữa `fixed_bm25` và `legal_bm25`:**
  - `recall@5`: chênh lệch `+0.0579` (`p_holm = 0.3603`) — chưa có ý nghĩa thống kê.
  - `mrr`: chênh lệch `-0.0502` (`p_holm = 0.3603`, `legal_bm25` cao hơn ở hạng 1) — chưa có ý nghĩa thống kê.
  - `ndcg@5`: chênh lệch `+0.0007` (`p_holm = 0.9824`) — tương đương.
- **Nhận xét kỹ thuật sơ bộ:** `legal_bm25` cho độ chính xác ở top-1 (`Recall@1 = 0.7737` vs `0.6368`) và `MRR` cao hơn vì mỗi chunk bám sát một Điều/Khoản. Tuy nhiên trên corpus pilot nhỏ (42 cửa sổ fixed vs 96 chunk legal), việc lấy top-5 trên `fixed` phủ khoảng 12% toàn bộ văn bản nên kéo `Recall@5` lên `0.9211` dù dễ lẫn nội dung ngoài câu hỏi vào ngữ cảnh — cần đối chiếu tiếp trên `dense`, `hybrid`, `hybrid_rerank` và đánh giá sinh câu trả lời trên Google Colab.

---

## 4. Kết quả Pilot đầy đủ trên Google Colab T4 (cần điền sau khi chạy notebook `T07_pilot_colab.ipynb`)

| Pipeline | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- | --- |
| `fixed_bm25` | 0.6368 | 0.8895 | 0.9211 | 0.7785 | 0.8285 |
| `fixed_dense` | *(từ Colab)* | | | | |
| `fixed_hybrid` | *(từ Colab)* | | | | |
| `fixed_hybrid_rerank` | *(từ Colab)* | | | | |
| `legal_bm25` | 0.7737 | 0.8579 | 0.8632 | 0.8286 | 0.8278 |
| `legal_dense` | *(từ Colab)* | | | | |
| `legal_hybrid` | *(từ Colab)* | | | | |
| `legal_hybrid_rerank` | *(từ Colab)* | | | | |

### Tóm tắt thử nghiệm LLM (Generation Pilot)
- **Model / Profile đã chạy:** *(điền sau khi chạy Colab)*
- **Latency trung bình / median / max (giây):** *(điền sau khi chạy Colab)*
- **Nhận xét các ca đặc biệt (`PILOT-017`, `PILOT-018`, `PILOT-096–098`):** *(điền sau khi chạy Colab)*
- **Lỗi điển hình & hướng cải thiện cho bản chính thức (Mục 12.3 & 12.6):** *(điền sau khi chạy Colab)*

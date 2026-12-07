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

## 4. Kết quả Pilot đầy đủ trên Google Colab T4

### 4.1. Kết quả ma trận truy xuất `2 × 4` trên 95 câu trong phạm vi (`experiments/results/retrieval_summary.csv`)

| Pipeline | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- | --- |
| `fixed_bm25` | 0.6368 | 0.8895 | 0.9211 | 0.7785 | 0.8285 |
| `fixed_dense` | 0.6579 | 0.9158 | 0.9421 | 0.7967 | 0.8500 |
| `fixed_hybrid` | 0.6947 | 0.9368 | 0.9632 | 0.8283 | 0.8828 |
| `fixed_hybrid_rerank` | 0.7632 | 0.9737 | **0.9842** | 0.8789 | 0.9301 |
| `legal_bm25` | 0.7737 | 0.8579 | 0.8632 | 0.8286 | 0.8278 |
| `legal_dense` | 0.8474 | 0.9053 | 0.9368 | 0.8937 | 0.8973 |
| `legal_hybrid` | 0.8211 | 0.8842 | 0.8842 | 0.8754 | 0.8634 |
| `legal_hybrid_rerank` | **0.9105** | **0.9737** | **0.9842** | **0.9495** | **0.9564** |

### 4.2. Tổng hợp kiểm định thống kê (`experiments/results/retrieval_tests.csv`, Bootstrap 10.000 lần + Holm, `alpha = 0.05`)

- **RQ1 (Phân đoạn theo Điều/Khoản vs Cố định):**
  - `legal_dense` đạt `MRR` cao hơn `fixed_dense` (`+0.0970`, `95% CI [0.0351, 0.1596]`, **`p_holm = 0.0240 < 0.05`**).
  - Ở cấu hình cuối `hybrid_rerank`, cả hai đều đạt `Recall@5 = 0.9842`, nhưng `legal_hybrid_rerank` đạt `Recall@1` cao hơn rõ rệt (`0.9105` vs `0.7632`) và `MRR` cao hơn `+0.0706` (`p_raw = 0.0060`, `p_holm = 0.0660`).
- **RQ2 (Hybrid RRF vs BM25 / Dense đơn lẻ):**
  - `fixed_hybrid` cải thiện so với `fixed_bm25` trên `nDCG@5` (`+0.0543`, `p_raw = 0.0043`, `p_holm = 0.0516`).
  - `legal_hybrid` cải thiện `MRR` so với `legal_bm25` (`+0.0467`, `p_raw = 0.0046`, `p_holm = 0.0516`), tuy nhiên bị tụt nhẹ ở `Recall@5` so với `legal_dense` (`-0.0526`, `p_holm = 0.2376`) do trọng số RRF kéo một số đoạn BM25 sai điều khoản lên trước bước rerank.
- **RQ3 (Bổ sung Cross-Encoder Reranker vs Hybrid):**
  - Trên `legal`: `legal_hybrid_rerank` vượt trội **có ý nghĩa thống kê rất mạnh** so với `legal_hybrid` ở cả 3 độ đo: `Recall@5` (`+0.1000`, **`p_holm = 0.0085`**), `MRR` (`+0.0741`, **`p_holm = 0.0085`**), và `nDCG@5` (`+0.0930`, **`p_holm = 0.0042`**).
  - Trên `fixed`: `fixed_hybrid_rerank` cải thiện có ý nghĩa thống kê ở `MRR` (`+0.0506`, **`p_holm = 0.0141`**) và `nDCG@5` (`+0.0472`, **`p_holm = 0.0141`**).

### 4.3. Kết quả thử nghiệm LLM (`experiments/results/generation_pilot_summary.csv`, `generation_pilot_outputs.jsonl`)

- **Model / Profile đã chạy:** `qwen2.5:7b` (`colab_ollama_qwen`) trên GPU Tesla T4, prompt `v1.1-scope-citation`, 100 câu QA cho mỗi pipeline (tổng 200 lượt sinh hợp lệ, 0 câu rỗng).

| Pipeline | Số câu | Retrieval Recall@5 (95 câu) | Mean Latency (s) | Median Latency (s) | Max Latency (s) |
| --- | --- | --- | --- | --- | --- |
| `legal_hybrid_rerank` | 100 | 0.9842 | 10.1806 | 8.1220 | 182.4623 *(cold start câu đầu)* |
| `fixed_hybrid_rerank` | 100 | 0.9842 | 8.8413 | 7.7996 | 39.7217 |

### 4.4. Nhận xét các ca đặc biệt & lỗi điển hình

- **Các ca ngoài phạm vi & chuyển tiếp (`PILOT-017`, `096`, `097`, `098`):** Ở cả hai pipeline, `qwen2.5:7b` đều nhận diện đúng khoảng trống thông tin và từ chối trả lời có trách nhiệm (không bịa học phí ngành CNTT 2026–2027, không bịa điểm chuẩn, không suy đoán thang điểm cho khóa 2020 hay hồ sơ tuần 4 khi QĐ 3183 mới ký). Riêng ở `PILOT-098` (`fixed_hybrid_rerank`), phần giải thích phụ có nhầm nhẹ phạm vi khóa của khoản rút học phần (nêu khóa từ 2025 dù Điều 2 chỉ giới hạn khoản 3, 4, 5), nhưng kết luận từ chối cuối vẫn đúng.
- **Lỗi truy xuất sót (`PILOT-005`, `PILOT-011`, `PILOT-048`, `PILOT-099`):**
  - `PILOT-005` (`legal_hybrid_rerank`, `Recall@5 = 0.0`): Câu hỏi về "điểm 6,5 trên thang 10 xếp điểm chữ nào" cho khóa 2024 bị lấy nhầm các đoạn ở Điều 10 (quy đổi điểm trung bình sang thang 4) và Điều 9 Khoản 3 mở đầu/điểm d, bỏ sót `sgu_258_2022_a9_c3_pa_1` (bảng thang điểm chữ).
  - `PILOT-048` (`fixed_hybrid_rerank`, `Recall@5 = 0.0`): Hệ thống tìm được cửa sổ chứa ý chính `"tối đa 30%..."` giúp LLM trả lời đúng, nhưng bị tính `0.0` theo tiêu chí chặt vì thiếu cửa sổ ghép cặp thứ hai trong `support_options`.
- **Lỗi câu trả lời điều kiện (`PILOT-018` — thiếu khóa tuyển sinh, điểm 6,5):**
  - `legal_hybrid_rerank`: Do top-5 ưu tiên các đoạn quy đổi thang 4 (`Điều 10`) thay vì hai đoạn quy định thang điểm chữ (`258 Đ9.3a` và `3183 Đ1.3`), LLM phân tách đúng 2 phiên bản văn bản nhưng không kết luận được `C` (khóa 2021–2024) và `C+` (khóa từ 2025).
  - `fixed_hybrid_rerank`: Có đoạn thang điểm nhưng LLM bị nhầm lẫn khi đọc bản gốc `258/QĐ-ĐHSG` (`6,5` đọc nhầm thành `B+` thay vì `C`).
- **Hướng cải thiện cho bản chính thức (Mục 12.3 & 12.6):**
  1. Bổ sung query expansion / từ khóa cấu trúc nhẹ (ví dụ nối thêm `article_title` vào `text` khi lập chỉ mục `legal` để phân biệt rõ *"Đánh giá kết quả học phần - thang điểm chữ"* ở Điều 9 với *"Quy đổi điểm trung bình"* ở Điều 10).
  2. Tăng `top_k_candidates` hoặc mở rộng kiểm tra các câu bảng điểm số (`6,5` -> khoảng `5,5–6,9` / `6,3–6,9`), và thực hiện bước **chấm mù 2 người** trên `experiments/results/human_eval_blind_sheet.csv` theo kế hoạch của nhóm để tính `Cohen's kappa` và tỷ lệ hallucination chính thức.

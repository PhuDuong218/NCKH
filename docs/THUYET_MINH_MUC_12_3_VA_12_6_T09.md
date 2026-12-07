# Bản thảo Thuyết minh Đồ án — Hạng mục T09 (Mục 12.3 và Mục 12.6)

> **Thông tin đồng bộ nhóm:**  
> - **Hạng mục:** `T09` — Viết Quy trình thực nghiệm RAG, Prompt sinh câu trả lời & Trích dẫn nguồn (Mục `12.3`, `12.6` thuyết minh).  
> - **Phụ trách chính:** Việt | **Hỗ trợ / Review:** Dương.  
> - **Lưu ý phạm vi số liệu:** Các tham số, câu lệnh và minh họa thực tế trong bản thảo này phản ánh đúng mã nguồn hiện tại trên nhánh `Viet` và bộ dữ liệu pilot gồm 02 văn bản (`258/QĐ-ĐHSG`, `3183/QĐ-ĐHSG`; 96 legal chunks, 42 fixed chunks, 100 câu QA). Khi nhóm hoàn tất mở rộng bộ dữ liệu chuẩn (từ 300 câu trở lên) và đánh giá chấm người chính thức (`T08` / Bước 3 trong `KE_HOACH_CODE.md`), chỉ cần cập nhật lại bảng kết quả tổng hợp tương ứng. Khi ghép vào file Word báo cáo chung trên Google Drive, lưu ý đánh số trích dẫn IEEE theo đúng thứ tự xuất hiện toàn bài.

---

## 12.3. Quy trình thực nghiệm hệ thống RAG

### 12.3.1. Kiến trúc tổng thể quy trình thực nghiệm

Hệ thống hỏi đáp quy chế đào tạo Trường Đại học Sài Gòn được thiết kế theo kiến trúc Retrieval-Augmented Generation (RAG) khép kín từ khâu chuẩn hóa dữ liệu văn bản quy phạm đến truy xuất đa chiến lược, kiểm soát tính hiệu lực theo thời gian/khóa tuyển sinh và sinh câu trả lời có truy vết nguồn. Toàn bộ quy trình thực nghiệm được cấu hình qua tệp tham số YAML độc lập (`configs/chunking.yaml`, `configs/experiments.yaml`, `configs/models.yaml`) nhằm đảm bảo tính tái lập kết quả.

```mermaid
flowchart LR
    D["Dữ liệu quy chế<br/>(258/QĐ-ĐHSG, 3183/QĐ-ĐHSG)"] --> C1["Chiến lược Fixed Overlap<br/>(1.000 ký tự, overlap 200)"]
    D --> C2["Chiến lược Legal Hierarchical<br/>(Chương -> Điều -> Khoản)"]
    C1 --> F["Lọc ngữ cảnh hiệu lực<br/>(as_of, admission_cohort,<br/>amended_by, scope_fragments)"]
    C2 --> F
    F --> R["4 cấu hình truy xuất<br/>(BM25, Dense, Hybrid RRF,<br/>Hybrid + Rerank)"]
    R --> E1["Đánh giá truy xuất<br/>(Recall@1/3/5, MRR, nDCG@5<br/>+ Bootstrap & Holm)"]
    R --> G["Sinh câu trả lời LLM<br/>(Qwen2.5-7B, Prompt v1.1)"]
    G --> E2["Lưu checkpoint, latency &<br/>xuất bảng chấm mù 2 người"]
```

### 12.3.2. Thiết lập hai chiến lược phân đoạn so sánh (RQ1)

Để khảo sát tác động của cách phân đoạn văn bản pháp quy đến chất lượng truy xuất và sinh câu trả lời, thực nghiệm so sánh hai chiến lược trên cùng tập văn bản gốc:

| Tiêu chí | `fixed_overlap` (Đoạn độ dài cố định) | `legal_hierarchical` (Đoạn theo cấu trúc pháp quy) |
| --- | --- | --- |
| **Đơn vị phân tách** | Cửa sổ trượt theo ký tự | Cấu trúc phân cấp Chương → Điều → Khoản → Điểm |
| **Kích thước / Chồng lấn** | Tối đa 1.000 ký tự, chồng lấn 200 ký tự | Tối đa 1.800 ký tự (tách theo Khoản nếu Điều dài) |
| **Số lượng đoạn (bộ pilot)** | 42 đoạn (`chunks_fixed.jsonl`) | 96 đoạn (`chunks_legal.jsonl`) |
| **Siêu dữ liệu truy vết** | `doc_code`, `source_pdf_pages`, `legal_chunk_ids`, `scope_fragments` | `doc_name`, `doc_code`, `chapter`, `article`, `clause`, `point`, `applicability`, `relations` |
| **Đơn vị nhãn chuẩn đánh giá** | Danh sách phương án phủ trích dẫn `support_options` (hỗ trợ OR giữa các cửa sổ thay thế và AND khi trích dẫn vắt qua 2 cửa sổ) | Mã đoạn chuẩn `expected_chunk_ids` |

### 12.3.3. Cơ chế lọc hiệu lực theo thời điểm tra cứu và khóa tuyển sinh

Đặc thù của quy chế đào tạo là văn bản mới sửa đổi/bổ sung một phần văn bản cũ và có điều kiện áp dụng riêng cho từng khóa tuyển sinh (cụ thể, Quyết định `3183/QĐ-ĐHSG` có hiệu lực từ `14/11/2025` sửa đổi 5 nội dung của `258/QĐ-ĐHSG`, trong đó Khoản 3, 4, 5 Điều 1 chỉ áp dụng từ khóa tuyển sinh `2025`, còn Khoản 1, 2 Điều 1 áp dụng chung). Do đó, trước khi lập chỉ mục và truy xuất cho từng câu hỏi có ngữ cảnh `(as_of, admission_cohort)`, bộ lọc `filter_chunks_for_context` thực hiện 3 quy tắc:

1. **Kiểm tra phạm vi hiệu lực trực tiếp (`is_applicability_active`):** Loại bỏ các đoạn có ngày hiệu lực `effective_from` lớn hơn ngày tra cứu `as_of`, hoặc có `admission_cohort` nằm ngoài khoảng `[admission_cohort_min, admission_cohort_max]`.
2. **Loại bỏ bản gốc đã bị thay thế (`is_superseded_by_amendment`):** Với các đoạn mang quan hệ `amended_by`, nếu tại `(as_of, admission_cohort)` điều khoản sửa đổi tương ứng đã có hiệu lực, đoạn gốc cũ sẽ được loại khỏi tập ứng viên để tránh xung đột phiên bản cũ–mới. Riêng trường hợp câu hỏi không cung cấp khóa tuyển sinh (`admission_cohort = null`), bộ lọc giữ lại cả hai nhánh quy định để mô hình trả lời có điều kiện theo từng khóa.
3. **Xử lý cửa sổ trộn phạm vi ở `fixed_overlap`:** Đối với các cửa sổ độ dài cố định chứa nhiều đoạn quy định khác phạm vi áp dụng (`scope_fragments`, ví dụ `sgu_3183_2025_fixed_002` và `sgu_3183_2025_fixed_003`), bộ lọc chỉ giữ lại các mảnh thỏa mãn `(as_of, admission_cohort)` và ghép lại văn bản sạch của cửa sổ đó, tránh đưa nội dung sai khóa vào chỉ mục truy xuất và ngữ cảnh LLM.

### 12.3.4. Thiết lập 4 cấu hình truy xuất và tham số mô hình (RQ2 & RQ3)

Thực nghiệm triển khai ma trận đầy đủ **2 chiến lược phân đoạn × 4 phương pháp truy xuất** (8 pipeline) với các tham số cố định trong `configs/experiments.yaml` và `configs/models.yaml`:

| Thành phần / Cấu hình | Kỹ thuật & Mô hình sử dụng | Tham số chính |
| --- | --- | --- |
| **1. `bm25`** | `BM25Okapi` kết hợp tách từ tiếng Việt bằng `PyVi` (`ViTokenizer`) | `top_k_candidates = 20`, chuẩn hóa chữ thường (`casefold`) |
| **2. `dense`** | `SentenceTransformer` với mô hình đa ngôn ngữ `BAAI/bge-m3` | `normalize_embeddings = true`, `fp16` trên CUDA, batch size 32 (GPU) / 4 (CPU) |
| **3. `hybrid`** | Kết hợp danh sách xếp hạng `bm25` và `dense` bằng Reciprocal Rank Fusion (RRF) | `rrf_k = 60`, công thức điểm $\text{RRF}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$ |
| **4. `hybrid_rerank`** | Lấy tập ứng viên từ `hybrid` (RRF) và xếp hạng lại bằng Cross-Encoder `BAAI/bge-reranker-v2-m3` | `max_length = 512`, `top_k_final = 5`, batch size 16 (GPU) / 2 (CPU) |
| **Mô hình sinh (`LLM`)** | `qwen2.5:7b` triển khai qua Ollama (API chuẩn OpenAI-compatible) | `temperature = 0.1`, `max_tokens = 1024`, `timeout_sec = 120` |

Để tránh tràn bộ nhớ GPU (VRAM) khi chạy cả mô hình Embedding và Cross-Encoder trên cùng một phiên GPU (4 GB VRAM ở máy cá nhân hoặc 15 GB VRAM trên Google Colab Tesla T4), pipeline truy xuất (`src/retrieval/pipeline.py`) thực hiện cơ chế **hai pha tuần tự**: chạy xong toàn bộ truy xuất `bm25`, `dense`, `hybrid` và lưu tập ứng viên hợp nhất (`RRF`), sau đó giải phóng bộ nhớ `DenseRetriever` (`release_model` + `torch.cuda.empty_cache()`) rồi mới nạp `CrossEncoderReranker` cho pha reranking.

### 12.3.5. Quy trình chạy, kiểm định thống kê và thu thập dữ liệu đánh giá

Quy trình chạy thực nghiệm được chia làm hai giai đoạn khép kín trên môi trường Google Colab (GPU Tesla T4):

1. **Giai đoạn đánh giá truy xuất (`scripts/run_retrieval_benchmark.py`):**
   - Chạy toàn bộ 8 pipeline trên 95 câu hỏi trong phạm vi (`answerable = true`), tính các độ đo `Recall@1`, `Recall@3`, `Recall@5`, `MRR`, `nDCG@5` (với `ideal_dcg` được tính theo phương án tối ưu thực tế của `support_options` để đảm bảo $0 \le \text{nDCG}@k \le 1$).
   - Thực hiện kiểm định **paired bootstrap** ($10.000$ lần lấy mẫu lại, `random_seed = 2026`, kiểm định hai phía, $\alpha = 0.05$) kèm hiệu chỉnh đa kiểm định **Holm** cho các cặp so sánh thuộc `RQ1`, `RQ2`, `RQ3`.
   - *Kết quả pilot tham khảo trên 95 câu:* Ở cấu hình `legal_hybrid_rerank`, hệ thống đạt `Recall@1 = 0.9105`, `Recall@3 = 0.9737`, `Recall@5 = 0.9842`, `MRR = 0.9495` và `nDCG@5 = 0.9564`; cải thiện rõ rệt có ý nghĩa thống kê so với `legal_hybrid` trên cả 3 chỉ số (`p_holm <= 0.0085`).

2. **Giai đoạn thử nghiệm sinh câu trả lời (`scripts/run_generation_pilot.py`):**
   - Chọn hai cấu hình truy xuất tốt nhất đại diện cho hai chiến lược phân đoạn (`legal_hybrid_rerank` và `fixed_hybrid_rerank`), đưa `top_k_final = 5` đoạn ngữ cảnh vào `RAGGenerator` để sinh câu trả lời cho toàn bộ 100 câu QA (gồm 95 câu trong phạm vi và 5 câu kiểm tra từ chối/điều kiện).
   - Lưu checkpoint sau mỗi câu (`save_every_n = 1`) để có thể khôi phục tức thời nếu phiên Colab bị ngắt; ghi nhận thời gian phản hồi (`latency_sec`) từng câu (kết quả pilot đạt median `8.12s` với `legal_hybrid_rerank` và `7.80s` với `fixed_hybrid_rerank`).
   - Tự động trộn thứ tự ngẫu nhiên (`seed = 2026`) các cặp câu hỏi–câu trả lời giữa hai cấu hình để xuất biểu mẫu chấm mù cho hai người đánh giá độc lập (`human_eval_blind_sheet.csv`) cùng tệp khóa giải mã (`human_eval_key.csv`), phục vụ đánh giá `answer_accuracy`, `hallucination_rate`, `citation_accuracy`, `rejection_accuracy` và độ đồng thuận `Cohen's kappa`.

---

## 12.6. Thiết kế lời nhắc (Prompt) sinh câu trả lời và cơ chế trích dẫn nguồn

### 12.6.1. Nguyên tắc thiết kế lời nhắc cho miền quy chế đào tạo

Khác với bài toán hỏi đáp kiến thức tổng quát, tra cứu quy chế đại học đòi hỏi tính chính xác pháp lý cao, không được phép suy diễn số liệu hoặc trộn lẫn quy định giữa các khóa tuyển sinh. Phiên bản lời nhắc `v1.1-scope-citation` (cài đặt tại `src/generation/answer.py`) được xây dựng dựa trên bốn ràng buộc cốt lõi:

1. **Neo chặt vào ngữ cảnh được truy xuất (Context Grounding):** Chỉ sử dụng thông tin có mặt trong các đoạn trích quy chế; nghiêm cấm mô hình tự bổ sung quy định từ tri thức tiền huấn luyện.
2. **Trích dẫn tường minh theo cấu trúc văn bản (Explicit Citation):** Mọi khẳng định chính phải đi kèm số hiệu/tên văn bản (ví dụ `258/QĐ-ĐHSG` hoặc `3183/QĐ-ĐHSG`) và vị trí Điều/Khoản/Điểm tương ứng.
3. **Ràng buộc theo thời điểm và khóa tuyển sinh (Temporal & Cohort Grounding):** Truyền tường minh `Ngày tra cứu` và `Khóa tuyển sinh` vào đầu lời nhắc để mô hình kiểm tra chéo phạm vi áp dụng của từng đoạn trích; nếu thiếu khóa tuyển sinh mà quy định có phân nhánh, yêu cầu tách bạch rõ câu trả lời theo từng nhóm khóa.
4. **Từ chối an toàn (Safe Abstention):** Khi thông tin nằm ngoài phạm vi tài liệu (ví dụ học phí, điểm chuẩn, khóa trước 2021) hoặc văn bản không quy định điều khoản chuyển tiếp cho tình huống đang diễn ra, mô hình phải chủ động thông báo chưa đủ căn cứ và khuyến nghị liên hệ Phòng Đào tạo/kiểm tra văn bản gốc.

### 12.6.2. Cấu trúc System Prompt, User Prompt và định dạng siêu dữ liệu trích dẫn

**1. System Prompt (vai trò và bộ quy tắc cố định):**

```text
Bạn là trợ lý tra cứu Quy chế Đào tạo đại học của Trường Đại học Sài Gòn. Hãy tuân thủ nghiêm ngặt các quy tắc sau:
1. Chỉ trả lời dựa trên căn cứ có trong phần Ngữ cảnh được cung cấp; tuyệt đối không suy đoán hay bịa đặt quy định.
2. Nêu rõ số hiệu/tên văn bản (ví dụ 258/QĐ-ĐHSG hoặc 3183/QĐ-ĐHSG) và Điều, Khoản tương ứng cho từng ý chính.
3. Đối chiếu chặt chẽ ngày tra cứu và khóa tuyển sinh của người hỏi: không áp dụng quy định chưa có hiệu lực tại ngày tra cứu hoặc quy định giới hạn cho khóa tuyển sinh khác.
4. Nếu người hỏi không nêu khóa tuyển sinh và ngữ cảnh có quy định khác nhau giữa các khóa, hãy nêu rõ từng nhánh khóa tương ứng và ghi chú phần khóa ngoài phạm vi tài liệu chưa đủ căn cứ.
5. Nếu ngữ cảnh không đủ căn cứ, nằm ngoài phạm vi tài liệu được cung cấp, hoặc không nêu quy định chuyển tiếp/xử lý hồ sơ đang diễn ra, hãy nói rõ chưa đủ căn cứ trong tài liệu được cung cấp và đề nghị người dùng kiểm tra văn bản gốc hoặc liên hệ Phòng Đào tạo.
```

**2. Cơ chế định dạng trích dẫn đầu vào (`format_chunk_citation`):**

Trước khi ghép vào User Prompt, mỗi đoạn văn bản truy xuất được gắn một tiêu đề truy vết chuẩn hóa chứa đầy đủ nguồn và phạm vi hiệu lực:
- Đối với `legal_hierarchical`:  
  `[Đoạn {i} | {doc_code} | Điều {article}, Khoản {clause}, Điểm {point} | trang PDF {pages} (hiệu lực từ {effective_from}, khóa từ {cohort_min}) | id={chunk_id}]`
- Đối với `fixed_overlap`:  
  Hàm `format_chunk_citation` trích xuất danh sách Điều/Khoản từ các mảnh `scope_fragments` hợp lệ nằm trong cửa sổ đó (ví dụ: `258/QĐ-ĐHSG | Điều 8 Khoản 5; Điều 9 Khoản 1 | trang PDF [8]`), giúp mô hình vẫn có căn cứ Điều/Khoản để dẫn nguồn ngay cả khi dùng phân đoạn độ dài cố định.

**3. Cấu trúc User Prompt:**

```text
Thông tin ngữ cảnh truy vấn:
- Ngày tra cứu: {as_of}
- Khóa tuyển sinh: {admission_cohort hoặc "Chưa cung cấp (cần nêu rõ theo từng nhánh khóa nếu quy định khác nhau)"}

Ngữ cảnh quy chế:
[Đoạn 1 | ...]
{nội dung đoạn 1}

[Đoạn 2 | ...]
{nội dung đoạn 2}
...

Câu hỏi: {question}
```

### 12.6.3. Phân tích minh họa từ kết quả thử nghiệm pilot (`qwen2.5:7b`)

Qua kiểm tra định tính các phản hồi thực tế trong tệp `experiments/results/generation_pilot_outputs.jsonl`, thiết kế lời nhắc và cơ chế trích dẫn thể hiện rõ ưu điểm ở các tình huống chuẩn và từ chối an toàn, đồng thời bộc lộ một số lỗi cụ thể cần tinh chỉnh ở giai đoạn chính thức:

1. **Trường hợp đạt chuẩn — Trả lời chính xác và trích dẫn tường minh (`PILOT-007`, `legal_hybrid_rerank`):**
   - *Câu hỏi:* "Tôi thuộc khóa tuyển sinh 2025. Học phần được tính vào điểm trung bình có điểm 7,9 trên thang 10 thì xếp điểm chữ nào?" (`as_of = 2026-12-04`, `cohort = 2025`).
   - *Câu trả lời của hệ thống:* *"Theo quy định tại Khoản 3 Điều 1 của Quyết định 3183/QĐ-ĐHSG có hiệu lực từ 2025-11-14 cho khóa 2025, điểm 7,9 trên thang 10 tương đương với điểm chữ B+. Cụ thể, quy định này nêu rõ: Điểm A: từ 8,5 đến 10,0; Điểm B+: từ 7,8 đến 8,4; Điểm B: từ 7,0 đến 7,7. Vì 7,9 nằm trong khoảng từ 7,8 đến 8,4 nên điểm chữ tương ứng là B+."*
   - *Nhận xét:* Mô hình bám sát ngữ cảnh hiệu lực, trích dẫn đúng văn bản sửa đổi `3183/QĐ-ĐHSG`, đúng Điều/Khoản và giải thích chính xác khoảng điểm.

2. **Trường hợp từ chối an toàn — Ngoài phạm vi hoặc thiếu điều khoản chuyển tiếp (`PILOT-096`, `PILOT-098`):**
   - Với câu hỏi về học phí ngành CNTT năm học 2026–2027 (`PILOT-096`) và câu hỏi về áp dụng quy định rút học phần cho hồ sơ đang học đến tuần 4 tại ngày ký QĐ 3183 (`PILOT-098`), cả hai cấu hình đều từ chối trả lời chính xác, nêu rõ tài liệu không quy định và đề nghị liên hệ Phòng Đào tạo/kiểm tra văn bản gốc, không phát sinh bịa đặt.

3. **Các lỗi phát hiện cần khắc phục cho giai đoạn tiếp theo:**
   - **Lệch truy xuất giữa bảng điểm chữ và bảng quy đổi thang 4 (`PILOT-005`, `PILOT-018`):** Ở câu hỏi quy đổi điểm `6,5` trên thang 10 sang điểm chữ, bộ truy xuất đưa nhiều đoạn ở Điều 10 (quy đổi sang thang điểm 4) vào top 5 hơn đoạn Điều 9 Khoản 3 Điểm a (thang điểm chữ), khiến mô hình kết luận thiếu quy định thang 10 hoặc nhầm chữ số khi đọc cửa sổ `fixed` (`258/QĐ-ĐHSG` đọc nhầm 6,5 thành B+ thay vì C ở `PILOT-018`).
   - **Diễn giải nhầm phạm vi khóa của Điều 2 QĐ 3183 (`PILOT-002`):** Dù bộ lọc đã giữ đúng Khoản 2 Điều 1 của QĐ 3183 cho khóa 2024, nhưng khi thấy Điều 2 trong ngữ cảnh có câu *"Khoản 3, 4, 5 Điều 1 áp dụng đối với các khóa tuyển sinh từ năm 2025 trở đi"*, mô hình `qwen2.5:7b` lại suy diễn nhầm giới hạn khóa 2025 sang cả Khoản 2 Điều 1.
   - **Hướng cải tiến:** (i) Nối thêm tiêu đề điều (`article_title`) vào văn bản khi lập chỉ mục ở nhánh `legal` để phân biệt rạch ròi Điều 9 (*Đánh giá kết quả học phần*) và Điều 10 (*Cách tính điểm trung bình*); (ii) Bổ sung chú thích phạm vi từng khoản (`scope_note`) trực tiếp vào phần tiêu đề trích dẫn của mỗi đoạn trong `format_chunk_citation` để giảm sai sót suy diễn của mô hình LLM kích thước 7B.

# Lộ trình hoàn thiện code đồ án

## Phần đã triển khai trong repo

1. **Nạp và chuẩn hóa tài liệu:** đọc PDF, DOCX, TXT; giữ tên văn bản để truy vết; đọc trạng thái hiệu lực từ `data/raw/manifest.csv`.
2. **So sánh phân đoạn:** tạo chunk độ dài cố định và chunk theo Chương/Điều/Khoản. Hai cách dùng cùng mã nguồn Điều/Khoản để so sánh công bằng.
3. **Truy xuất:** BM25 có tách từ PyVi, dense embedding, hybrid dùng RRF, và hybrid có cross-encoder rerank.
4. **Benchmark truy xuất:** chạy ma trận 2 chiến lược phân đoạn × 4 cấu hình retriever; lưu từng câu, trung bình theo cấu hình, bootstrap ghép cặp và hiệu chỉnh Holm.
5. **Khung sinh câu trả lời:** có lớp gọi LLM OpenAI-compatible và yêu cầu nêu văn bản/điều khoản; chưa có script đánh giá câu trả lời do người chấm.

## Đầu vào nhóm cần chuẩn bị

- Đặt bản quy chế chính thức tại `data/raw/`. Mỗi tài liệu cần một tên tệp duy nhất.
- Lập `data/raw/manifest.csv` và chỉ đánh dấu `is_effective=true` sau khi đối chiếu nguồn chính thức. Benchmark hiện lọc tài liệu chưa hiệu lực/không rõ hiệu lực.
- Tạo `data/eval/qa_dataset.jsonl` với tối thiểu các trường `question_id`, `question`, `answer`, `relevant_source_ids`, `out_of_scope`. Quy ước nhãn nguồn và ví dụ định dạng nằm ở `data/eval/README.md`.
- Hai thành viên rà soát độc lập nguồn Điều/Khoản; xử lý bất đồng rồi mới khóa bộ đánh giá. Không dùng câu hỏi hoặc đáp án tự sinh chưa được kiểm chứng làm nhãn chuẩn.

## Cách chạy sau khi có dữ liệu

Trong môi trường Python 3.11/3.12 đã cài phụ thuộc của dự án:

```powershell
python -m scripts.prepare_corpus
python -m scripts.run_retrieval_benchmark
```

Kết quả được ghi vào `experiments/results/`: `retrieval_per_question.csv`, `retrieval_summary.csv`, `retrieval_tests.csv`. Benchmark dense/rerank cần tải các model đã chọn trong `configs/models.yaml`; thời gian và tài nguyên phụ thuộc phần cứng.

## Phần code còn lại theo thứ tự

1. **Khóa dữ liệu và nhãn:** thành viên phụ trách tài liệu/câu hỏi hoàn thiện nguồn, manifest và bộ QA.
2. **Đánh giá phần sinh:** chạy LLM trên cùng câu hỏi/ngữ cảnh, lưu câu trả lời, nguồn đã truy xuất, model, thời gian và cấu hình; tạo biểu mẫu chấm mù cho hai người.
3. **Tổng hợp người chấm:** tính độ chính xác, hallucination, citation, từ chối đúng và Cohen's kappa; so sánh ghép cặp theo từng câu.
4. **Demo:** kết nối cùng pipeline đã benchmark, hiển thị căn cứ và cảnh báo khi không đủ nguồn.
5. **Đóng gói:** hướng dẫn cài đặt/chạy, lưu phiên bản model và cấu hình, kiểm tra kết quả có thể tái lập.

Đến khi hoàn thiện các bước 1–3, chưa thể báo cáo số liệu hay kết luận rằng một cấu hình tốt hơn cấu hình khác.

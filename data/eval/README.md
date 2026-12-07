# Bộ câu hỏi đánh giá

Tạo `qa_dataset.jsonl`, mỗi dòng là một đối tượng JSON UTF-8. Không đưa dữ liệu ví dụ giả định vào bộ đánh giá chính thức.

Trường bắt buộc:

- `question_id`: mã câu hỏi ổn định, không trùng.
- `question`: câu hỏi cần tra cứu.
- `answer`: đáp án chuẩn do nhóm biên soạn và rà soát.
- `relevant_source_ids`: một hoặc nhiều nguồn theo dạng `document_id|article:5|clause:2`.
  Dùng `clause:*` khi toàn bộ Điều là nguồn liên quan.
- `out_of_scope`: `true` cho câu không thể trả lời từ kho quy chế; các câu này được loại khỏi độ đo truy xuất.
- `metadata`: tùy chọn, ví dụ chủ đề hoặc người rà soát.

`document_id` phải bằng tên tệp quy chế không kèm phần mở rộng (stem). Mã Điều/Khoản phải khớp nội dung văn bản đã trích xuất. Hai thành viên nên rà soát độc lập nhãn nguồn trước khi đóng băng bộ dữ liệu.

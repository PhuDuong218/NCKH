# Dữ liệu Xuân Anh — gói Git tối giản

## Bốn file dữ liệu

| File | Dùng để |
| --- | --- |
| `data/processed/chunks_legal.jsonl` | 96 đoạn theo Điều/Khoản để lập chỉ mục. |
| `data/processed/chunks_fixed.jsonl` | 42 đoạn tối đa 1.000 ký tự, chồng lấn 200 ký tự để so sánh. |
| `data/processed/amendment_map.json` | 5 nội dung sửa đổi và phạm vi ngày/khóa. |
| `data/eval/qa_dataset.jsonl` | 100 câu kiểm thử, đáp án, ngữ cảnh và căn cứ. |

Mỗi dòng JSONL là một đối tượng JSON. Đây là dữ liệu bàn giao để nhóm tích hợp và
chốt; không có kết quả chạy chatbot. Trạng thái/lịch sử review trong dữ liệu được
giữ nguyên, không tự đổi thành phê duyệt cuối của nhóm.

## Những điểm Việt cần dùng đúng

- `chunk_id` là khóa nối. `relations[].target_chunk_id` trỏ chunk đối diện;
  `update_id` là mã mục sửa đổi trong `amendment_map.json`, không phải ID chunk.
- `text` dùng để truy xuất; `source_text` ở bộ legal giữ trích đoạn trước chuẩn hóa.
  `source_pdf_pages` tính từ trang đầu PDF, khác số trang in.
- Chọn quy định theo cả ngày và khóa tuyển sinh. Phần Điều 6/7 sửa đổi từ ngày
  14/11/2025 trong phạm vi khóa từ 2021; các thay đổi thang điểm/ký hiệu/quy đổi
  giới hạn cho khóa từ 2025. Không dùng cờ `is_effective=null` để loại đoạn.
- Với fixed, `scope_fragments` giữ điều kiện của từng mảnh; một cửa sổ có thể chứa
  cả phần áp dụng và phần không áp dụng. Cần xử lý từng phần trước khi sử dụng.
- `expected_chunk_ids` là căn cứ trả lời trực tiếp. `excluded_version_evidence`
  và `diagnostic_evidence` không phải nhãn truy xuất dương.
- Ánh xạ fixed nằm trong các trường `fixed_*_evidence`. Mỗi `support_options`
  chứa những phương án đủ căn cứ: trong một phương án cần đủ ID, giữa các phương
  án là thay thế. Hợp ID không có nghĩa bắt buộc truy xuất mọi cửa sổ thay thế.
- Câu 018 dùng `conditional_answer`: khi thiếu khóa, nêu C cho khóa 2021–2024,
  C+ cho khóa từ 2025 tại ngày tra cứu; khóa trước 2021 chưa đủ căn cứ. Các trường
  `conditional_evidence` và `fixed_conditional_evidence` lưu căn cứ cho hai nhánh.
  `answerable=false` ở đây chỉ việc không xác định một mức duy nhất, không phải
  yêu cầu từ chối mọi câu trả lời.
- Có tình huống tài liệu chưa nêu cách chuyển tiếp cho học kì đang diễn ra;
  không suy ra cách giải quyết một hồ sơ cụ thể chỉ từ ngày ký.

## PDF gốc

Gói tối giản không kèm PDF, mã nguồn hay môi trường. `source_file` vẫn lưu đường
dẫn của PDF gốc để truy vết. Khi cần xem/trích dẫn PDF, tải về đúng đường dẫn đó:

- QĐ 258: `data/raw/QuyCheDaoTaoDHSG 2021.pdf` — [PDF chính thức](https://daotao.sgu.edu.vn/images/pdf/quy_dinh/4.%20QuyCheDaoTaoDHSG%202021.pdf).
- QĐ 3183: `data/raw/QD 3183.2025 - Sua doi Quy che Dao tao trinh do DH_LienQuanRutMonHoc.pdf` — [PDF chính thức](https://daotao.sgu.edu.vn/images/pdf/quy_dinh/QD%203183.2025%20-%20Sua%20doi%20Quy%20che%20Dao%20tao%20trinh%20do%20DH_LienQuanRutMonHoc.pdf).

Corpus chỉ có hai văn bản này, chưa gồm quy định riêng về chuyển chương trình
và học hai chương trình. Các câu liên quan chỉ trả lời trong phạm vi hai tài liệu
đã cung cấp; không coi là đã thu thập toàn bộ quy định hiện hành.

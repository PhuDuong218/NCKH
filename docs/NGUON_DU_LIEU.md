# Nguồn dữ liệu và rà soát

- Quyết định 258/QĐ-ĐHSG: [trang Phòng Đào tạo](https://daotao.sgu.edu.vn/index.php/van-ban/quy-che-quy-dinh/quy-che-dao-tao-dai-hoc/quy-che-dao-tao-trinh-do-dai-hoc-ap-dung-khoa-dao-tao-tuyen-sinh-nam-2021-tro-di), [PDF](https://daotao.sgu.edu.vn/images/pdf/quy_dinh/4.%20QuyCheDaoTaoDHSG%202021.pdf). Tên tệp dự kiến: sgu_258_2022.pdf. PDF cần kiểm tra lớp văn bản và OCR nếu cần.
- Quyết định 3183/QĐ-ĐHSG: [PDF Phòng Đào tạo](https://daotao.sgu.edu.vn/images/pdf/quy_dinh/QD%203183.2025%20-%20Sua%20doi%20Quy%20che%20Dao%20tao%20trinh%20do%20DH_LienQuanRutMonHoc.pdf). Tên tệp dự kiến: sgu_3183_2025.pdf. Điều 2 ghi hiệu lực từ ngày ký 14/11/2025. Chỉ các khoản 3, 4, 5 Điều 1 có điều kiện riêng áp dụng từ khóa tuyển sinh 2025.

Bộ qa_pilot_3183.jsonl là bản nháp để rà nhãn. Mã căn cứ trỏ vào Điều/Khoản của quyết định sửa đổi, không phải số Điều/Khoản của quy chế gốc. Cần đối chiếu ánh xạ thực tế sau tiền xử lý. Giữ bộ thử riêng khỏi tập kiểm tra. Hai người rà độc lập trước khi dùng dữ liệu làm nhãn chuẩn.

## Nguồn phương pháp cần ghép vào thuyết minh

- Mục 8.1 và 12.5: [Lewis và cộng sự, bài gốc về RAG](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html).
- Mục 12.2 và 12.4: [Cohen, hệ số nhất trí](https://doi.org/10.1177/001316446002000104).
- Mục 12.4: [Koehn, bootstrap trong đánh giá NLP](https://aclanthology.org/W04-3250/) và [Holm, hiệu chỉnh nhiều phép kiểm định](https://www.jstor.org/stable/4615733). Bài Koehn là nguồn phương pháp tham khảo, không xác nhận biến thể bootstrap tâm hóa trong dự án.

Khi ghép vào Word, đối chiếu từng nhận định và đánh số IEEE theo thứ tự xuất hiện. Số cũ trong bản thuyết minh đang trỏ đến các bài khác.

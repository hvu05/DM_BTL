# Báo cáo SOHAS

Báo cáo môn học tiếng Việt, 5 chương, dùng bố cục nhận diện của mẫu `template_report_hcmut` đã cung cấp. PDF: `main.pdf`. Mã nguồn chính: `main.tex`; nội dung trong `chapters/`.

## Biên dịch

Từ thư mục `report/`, với TeX Live có hỗ trợ tiếng Việt (vntex), TikZ và latexmk:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Bản nguồn tự chứa logo và hình. Các thành phần trình bày được lấy trực tiếp từ mẫu: lớp `article`, đánh số La Mã, lề và header/footer của mẫu, giãn dòng 1.5. Chữ thân bài 13pt theo điều chỉnh được cho phép. Các dấu kiểm tra số liệu nằm trong `evidence/source-manifest.json`, không đưa thành phụ lục trong PDF.

## Thông tin bìa

Mẫu gốc mang thông tin môn khác nên bản báo cáo không sao chép tên môn, tên đề tài hoặc danh sách thành viên của mẫu. Tên giảng viên, tên sinh viên, MSSV và lớp chưa được cung cấp; bìa không tự gán các thông tin này. Có thể bổ sung tại `partials/title.tex` trước khi nộp.

## Phạm vi kết quả

- SVM/RF: kết quả đã lưu trong repo; không huấn luyện lại khi biên soạn.
- KNN hiện hành: báo cáo `_refit`, test 1.588 ảnh; phân biệt với báo cáo cũ test 4.773 ảnh.
- So sánh SVM/KNN/RF mang tính mô tả vì phạm vi huấn luyện và tiền xử lý chưa hoàn toàn đồng nhất.
- Ảnh ứng dụng là ảnh chụp thực tế; bộ ảnh minh họa cùng nguồn SOHAS, không phải đánh giá ngoài dữ liệu.

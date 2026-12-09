# Ứng dụng học máy trong phát hiện văn bản do AI tạo ra

Mã nguồn và dữ liệu thực nghiệm của tiểu luận học phần **Nhập môn Học máy**, Trường Đại học Quy Nhơn.

- **Sinh viên:** Nguyễn Trọng Khôi (MSV 4651130059), lớp Sư phạm Tin học K46
- **Giảng viên hướng dẫn:** TS. Lê Quang Hùng

Chương trình xây dựng các bộ phân loại học máy nhận vào một bài luận tiếng Anh và cho biết bài đó do **người viết (0)** hay **AI viết (1)**, rồi đánh giá độ tin cậy của chúng trong các tình huống gần với thực tế: đề bài mới, mô hình AI mới, văn bản bị làm giả và văn bản được một LLM khác viết lại.

## Phương pháp

Văn bản → làm sạch, cắt 200 từ → **TF-IDF mức ký tự** (cụm 2–5 ký tự, 50.000 đặc trưng) → 5 mô hình của scikit-learn → xác suất do AI tạo ra.

| Mô hình | Tham số |
|---|---|
| Naïve Bayes | `MultinomialNB(alpha=0.1)` |
| Logistic Regression | `LogisticRegression(C=10)` |
| SVM tuyến tính | `LinearSVC(C=1.0)` |
| Random Forest | 300 cây |
| MLP (mạng nơ-ron) | 1 lớp ẩn 256 nơ-ron |

## Dữ liệu

- **Nguồn:** bộ [DAIGT V2 Train Dataset](https://www.kaggle.com/datasets/thedrcat/daigt-v2-train-dataset) trên Kaggle, tệp `train_v2_drcat_02.csv` (44.868 bài luận tiếng Anh, khoảng 100 MB). Bài người viết lấy từ kho PERSUADE của học sinh Mỹ lớp 6–12; bài AI do 8 họ mô hình viết: ChatGPT, GPT-4, Llama-2, Mistral, PaLM, Falcon, Claude và Cohere.
- **`data/du_lieu_thuc_nghiem.zip`:** 25.364 bài đã làm sạch và cắt 200 từ, đúng các tập huấn luyện và kiểm thử đã dùng trong Thực nghiệm 1 và 2. Cột `tap` ghi bài đó thuộc tập nào.
- **`claude_texts_en.json`:** 20 văn bản của Thực nghiệm 4 (10 bài ChatGPT được Claude viết lại, 10 bài mới do Claude viết).
- **`vi_du/`:** 3 văn bản mẫu để thử `du_doan.py`.

Để chạy lại toàn bộ chương trình, tải `train_v2_drcat_02.csv` từ Kaggle và đặt vào thư mục `data/`. Tệp gốc vượt giới hạn tải lên GitHub nên không được đưa vào kho.

## Cài đặt và chạy

```bash
python -m pip install -r requirements.txt
python prepare.py        # làm sạch, chia tập (chạy trước)
python exp1.py           # Thực nghiệm 1 – so sánh 5 mô hình
python exp2.py           # Thực nghiệm 2 – đề bài mới, mô hình sinh mới
python exp3.py           # Thực nghiệm 3 – tấn công làm giả và phòng thủ
python exp3b.py          # Thực nghiệm 3 (bổ sung) – TF-IDF mức từ và mức ký tự
python exp4.py           # Thực nghiệm 4 – nhân hóa bằng một LLM khác
python exp5.py           # Thực nghiệm phụ – độ dài văn bản
python figures.py        # vẽ hình vào figs/
python du_doan.py vi_du/bai_chatgpt.txt   # kiểm tra một văn bản bất kỳ
```

Có thể chạy tất cả bằng lệnh `python run_all.py`. Trên Windows PowerShell, gõ `$env:PYTHONUTF8=1` trước khi chạy. Hướng dẫn chi tiết nằm trong `HUONG_DAN.txt`.

Notebook `thuc_nghiem_phat_hien_van_ban_AI.ipynb` chứa cùng quy trình để chạy trên Kaggle hoặc Google Colab, kèm phần tinh chỉnh RoBERTa (cần GPU, chưa chạy trong tiểu luận).

## Kết quả chính

| Thực nghiệm | Kết quả |
|---|---|
| 1. So sánh 5 mô hình (2.000 bài kiểm thử) | SVM 99,10%; MLP 99,00%; Logistic Regression 98,70%; Random Forest 96,40%; Naïve Bayes 95,20% |
| 2a. Đề bài chưa thấy | Vẫn phát hiện khoảng 97% bài AI, nhưng bắt nhầm 22–25% bài học sinh |
| 2b. Mô hình sinh chưa thấy | Chỉ học từ ChatGPT: phát hiện 28% bài GPT-4 và 9,3% bài PaLM. Học từ 8 họ: phát hiện ≥ 92% ở mọi họ |
| 3. Tấn công cơ học | Tỷ lệ phát hiện giảm tối đa khoảng 3 điểm; chuẩn hóa Unicode phục hồi hoàn toàn |
| 4. Nhân hóa bằng LLM khác | Logistic Regression/SVM: 9/10 → 3/10 bài bị phát hiện |

Kết quả chi tiết nằm trong `results/*.json`, hình nằm trong `figs/`.

![So sánh 5 mô hình](figs/p_e1_bar.png)
![Mô hình sinh chưa thấy](figs/p_e2.png)
![Nhân hóa bằng LLM khác](figs/p_e4.png)

## Cấu trúc thư mục

| Tệp/thư mục | Nội dung |
|---|---|
| `common.py` | Làm sạch dữ liệu, TF-IDF, 5 mô hình, chỉ số đánh giá, các kiểu tấn công |
| `prepare.py` | Đọc dữ liệu Kaggle, làm sạch, thống kê, chia tập |
| `exp1.py` … `exp5.py`, `exp3b.py` | Các thực nghiệm |
| `figures.py` | Vẽ hình |
| `du_doan.py` | Kiểm tra một văn bản bất kỳ |
| `run_all.py` | Chạy tất cả các bước |
| `results/` | Kết quả dạng JSON |
| `figs/` | Hình dạng PNG |
| `data/` | Dữ liệu thực nghiệm; nơi đặt tệp CSV tải từ Kaggle |

## Tài liệu tham khảo chính

1. A. Boutadjine, F. Harrag, K. Shaalan, "Human vs. Machine: A Comparative Study on the Detection of AI-Generated Content," *ACM TALLIP*, 2025.
2. B. Sharimbayev, S. Kadyrov, "Detection of AI-Obfuscated, AI-Refined, and Humanized AI-Generated Text: A Systematic Review," *ETASR*, vol. 16, no. 4, 2026.
3. thedrcat, "DAIGT V2 Train Dataset," Kaggle, 2023.

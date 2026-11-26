# DS201 Lab 4 — Encoder–Decoder và Attention cho Dịch Máy Anh–Việt (small-PhoMT)

**Họ tên:** Phạm Ngọc Minh  
**MSSV:** 24521082  
**Lớp:** DS201.R12  

Repo này gồm bài giải hoàn chỉnh, toàn bộ output đã chạy trên Kaggle cùng các biểu đồ và bảng kết quả cho ba bài tập của Lab 04:
1. **Bài 1:** Encoder–Decoder LSTM thuần túy (Không Attention)
2. **Bài 2:** Encoder–Decoder LSTM với **Bahdanau Additive Attention** (kèm trực quan hóa Heatmap Attention)
3. **Bài 3:** Encoder–Decoder LSTM với **Luong Multiplicative Attention** (`global-general` kết hợp `input-feeding`)

---

## Cấu trúc thư mục

```text
DS201_Lab04/
├── 24521082_Lab04.ipynb                     # Notebook chính có đầy đủ code, output và nhận xét
├── bieu_do/                                 # Biểu đồ quá trình huấn luyện & Heatmap Attention
│   ├── none_learning_curves.png             # Đồ thị Train Loss & Dev ROUGE-L (Bài 1)
│   ├── bahdanau_learning_curves.png         # Đồ thị Train Loss & Dev ROUGE-L (Bài 2)
│   ├── luong_learning_curves.png            # Đồ thị Train Loss & Dev ROUGE-L (Bài 3)
│   ├── learning_curves.png                  # Đồ thị so sánh chung 3 mô hình qua 10 epoch
│   ├── attention_bahdanau_3samples.png      # Heatmap Attention trên 3 câu tập Test (Bài 2)
│   └── attention_toy.png                    # Heatmap kiểm tra học thuộc cặp câu Toy
├── ket_qua/                                 # Bảng tổng hợp kết quả và các câu dịch mẫu
│   ├── summary_table_c2.csv                 # Bảng tổng hợp kết quả Phần C.2
│   ├── comparison_dev.csv                   # Điểm đánh giá 3 mô hình trên tập Dev
│   ├── comparison_test.csv                  # Điểm đánh giá 3 mô hình trên tập Test
│   ├── none_samples_test.csv                # 3 câu dịch mẫu (đúng / một phần / sai) của Bài 1
│   ├── bahdanau_samples_test.csv            # 3 câu dịch mẫu (đúng / một phần / sai) của Bài 2
│   ├── luong_samples_test.csv               # 3 câu dịch mẫu (đúng / một phần / sai) của Bài 3
│   └── top_improved_examples.csv            # 5 câu mẫu đối chiếu trực tiếp cả 3 mô hình
├── lich_su_huan_luyen/                      # Log chi tiết từng epoch (loss, ROUGE-L, BLEU, thời gian)
│   ├── none_history.csv                     # Lịch sử huấn luyện 10 epoch của Bài 1
│   ├── bahdanau_history.csv                 # Lịch sử huấn luyện 10 epoch của Bài 2
│   └── luong_history.csv                    # Lịch sử huấn luyện 10 epoch của Bài 3
└── README.md
```

`24521082_Lab04.ipynb` là **bài nộp chính**, chứa toàn bộ mã nguồn huấn luyện, đánh giá, biểu đồ và nhận xét chi tiết. *(Theo yêu cầu đề bài, thư mục dữ liệu `data/` và các tệp trọng số `.pt` dung lượng lớn không đưa lên GitHub).*

---

## Dữ liệu và Phương pháp

- **Bộ dữ liệu:** `small-PhoMT` (dịch máy Anh --> Việt), đã kiểm tra khớp 100% mã băm SHA-256 trên cả 3 tệp.
- **Tiền xử lý & Từ điển:** Chuẩn hóa Unicode NFC, chữ thường, tách từ theo khoảng trắng và giữ các cặp câu có độ dài $\le 50$ token ở cả hai ngôn ngữ:
  - Tập **Train:** **18.607 / 20.000** cặp câu (582 batch/epoch với `batch_size = 32`)
  - Tập **Dev:** **1.901 / 2.000** cặp câu
  - Tập **Test:** **1.786 / 2.000** cặp câu
  - Từ điển xây dựng độc lập từ tập Train với `min_freq = 2`: Tiếng Anh có **8.943** token, Tiếng Việt có **4.003** token (4 token đặc biệt: `<pad>: 0`, `<unk>: 1`, `<bos>: 2`, `<eos>: 3`).
- **Cấu hình chung cho cả 3 bài :**
  - Encoder & Decoder: **3 lớp LSTM** mỗi bên, `hidden_size = 256`, `emb = 256`, `dropout = 0.3`.
  - Huấn luyện: Tối ưu bằng **Adam** (`lr = 1e-3`, `batch_size = 32`, `teacher_ratio = 0.5`, `clip = 1.0`) trong **10 epoch** với `seed = 42`.
  - Giải mã & Đánh giá: Giải mã tự hồi quy bằng **Greedy Decoding** (`max_steps = 50`), chọn checkpoint có **ROUGE-L (F1) trên tập Dev** cao nhất (với custom tokenizer `UnicodeTokens` giữ nguyên dấu tiếng Việt), sau đó đánh giá một lần duy nhất trên tập **Test**.

---

## Bảng tổng hợp kết quả thực nghiệm 

| Mô hình | ROUGE-L dev | ROUGE-L test | BLEU dev | BLEU test | Best Epoch | Số tham số | Giây/epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bài 1. Không attention (`none`)** | 0.2298 | **0.2346** | 2.34 | **2.61** | 10 | 7.500.963 | 74.15 |
| **Bài 2. Bahdanau (`bahdanau`)** | 0.2975 | **0.3138** | 4.56 | **5.83** | 10 | 8.025.763 | 117.94 |
| **Bài 3. Luong (`luong`)** | 0.2905 | **0.3054** | 4.49 | **5.52** | 10 | 7.959.971 | 107.88 |

> **Lưu ý về hiển thị bảng kết quả trong Notebook:** Các bảng tổng hợp kết quả (`summary_table_c2`, `top_improved_examples` và các bảng câu dịch mẫu) được xuất bằng hàm `IPython.display.display(DataFrame)` khi chạy trên Kaggle nên output được lưu dưới định dạng HTML (`display_data`). Khi mở trực tiếp file `.ipynb` trên GitHub preview hoặc trình xem chưa bật chế độ *Trust HTML*, khối bảng HTML có thể bị ẩn đi. Toàn bộ số liệu gốc đã được trích xuất nguyên vẹn trong thư mục [`ket_qua/`](./ket_qua/) (đặc biệt là [`ket_qua/summary_table_c2.csv`](./ket_qua/summary_table_c2.csv)) và được tổng hợp đầy đủ tại Mục 9 của notebook.

---

## Hướng dẫn chạy lại trên Kaggle

1. Tạo Kaggle Notebook mới và tải file `24521082_Lab04.ipynb` lên.
2. Dùng **Add Input** gắn bộ dữ liệu `small-PhoMT` (chứa 3 tệp `small-train.json`, `small-dev.json`, `small-test.json`).
3. Chọn tăng tốc phần cứng **GPU** và bấm **Run All** để chạy toàn bộ từ bước kiểm tra SHA-256 đến huấn luyện và đánh giá cả 3 mô hình.

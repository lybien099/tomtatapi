# Hướng Dẫn Đọc Các Metric Và Biểu Đồ Đánh Giá Tóm Tắt

Tài liệu này giải thích chi tiết ý nghĩa toán học, mục đích thực nghiệm và cách diễn giải các bảng số liệu, biểu đồ được sinh ra bởi module `evaluate.py`, giúp tránh những nhầm lẫn phổ biến khi phân tích kết quả nghiên cứu.

---

## 1. Ba Thực Thể Trong Quá Trình Đánh Giá

Để không bị nhầm lẫn giữa các biểu đồ, trước tiên cần phân biệt rõ 3 thực thể dữ liệu:
1. **$D$ (Original Document / Văn bản gốc)**: Bài báo đầy đủ thông tin ban đầu (hàng trăm đến hàng nghìn từ).
2. **$H$ (Human Reference Summary / Tóm tắt chuẩn của người - ký hiệu $p_1$ / $B_1$)**: Bản tóm tắt do con người viết để làm đáp án mẫu (ground truth).
3. **$A_i$ (AI Generated Summaries / Tóm tắt do AI sinh ra - ký hiệu $p_2$ / $B_2$)**: Các bản tóm tắt được tạo bởi từng kỹ thuật Prompt khác nhau (ví dụ: `basic_summary`, `chain_of_density`, `factcore_v2`, `lost_in_middle`).

---

## 2. Giải Nghĩa Chi Tiết Từng Chỉ Số Đánh Giá (Metrics)

### 2.1. Nhóm Trùng Khớp Từ Vựng Truyền Thống (Lexical Matching)

* **`ROUGE-1 (F1)` (Unigram Overlap)**:
  - **Cách tính**: Tỷ lệ trùng khớp các từ đơn lẻ giữa bản tóm tắt và văn bản đối chiếu.
  - **Ý nghĩa**: Đo lường khả năng giữ lại các từ khóa, thực thể (tên, số liệu, địa danh).
* **`ROUGE-2 (F1)` (Bigram Overlap)**:
  - **Cách tính**: Tỷ lệ trùng khớp các cụm 2 từ liền kề nhau (ví dụ: *"khởi tố"*, *"tài sản"*).
  - **Ý nghĩa**: Đo độ trôi chảy ngữ pháp và tính chuẩn xác của các cụm từ ngữ chuyên ngành.
* **`ROUGE-L (F1)` (Longest Common Subsequence)**:
  - **Cách tính**: Đo chuỗi từ chung dài nhất xuất hiện theo đúng trật tự câu (không nhất thiết phải đứng sát cạnh nhau).
  - **Ý nghĩa**: Đo lường sự tương đồng về mặt cấu trúc và mạch diễn đạt của câu.
* **`BLEU` (SacreBLEU)**:
  - **Cách tính**: Đếm độ chính xác tích lũy của các chuỗi n-gram (1-gram đến 4-gram) có phạt độ dài (brevity penalty).
  - **Ý nghĩa**: Phản ánh mức độ giống câu chữ nguyên văn.
  - ⚠️ **Lưu ý tránh hiểu lầm**: Trong bài toán tóm tắt văn bản (khác với dịch máy), điểm BLEU thường rất thấp (chỉ dao động từ **3 đến 8 điểm** trên thang 100) vì bản tóm tắt có thể diễn đạt rất đúng ý nhưng dùng cách ghép câu khác. Điểm BLEU 5.0 không đồng nghĩa với bản tóm tắt bị hỏng, mà cho thấy đây là tóm tắt trừu xuất (abstractive) chứ không phải sao chép nguyên văn.

---

### 2.2. Nhóm Tương Đồng Ngữ Nghĩa Sâu (Semantic Matching)

* **`BERTScore` (Precision, Recall, F1)**:
  - **Cách tính**: Không đếm từ trùng khớp mà sử dụng mô hình ngôn ngữ sâu (ở đây là `xlm-roberta-base`) để chuyển đổi từng từ thành vector nhúng ngữ nghĩa (embeddings), sau đó tính Cosine Similarity từng cặp từ ngữ cảnh.
  - **`BERTScore-P` (Precision)**: Các từ trong bản tóm tắt AI có được bảo chứng ngữ nghĩa bởi văn bản nguồn hay không (đo mức độ không bị ảo giác).
  - **`BERTScore-R` (Recall)**: Các ý quan trọng trong văn bản nguồn có được bản tóm tắt bao quát hết hay không.
  - **`BERTScore-F1`**: Trung bình điều hòa giữa Precision và Recall.
  - 💡 **Ưu điểm**: Nhận diện được từ đồng nghĩa và cách diễn đạt tương đương (ví dụ: *"chiếm đoạt"* $\leftrightarrow$ *"trộm cắp"*; *"bị phạt tù"* $\leftrightarrow$ *"xử phạt án tù giam"*).

---

### 2.3. Nhóm Phân Tích Thống Kê Tương Quan (Correlation)

Đo lường tính đồng thuận giữa con người và máy tính:
* **`Pearson r` (Tương quan tuyến tính)**:
  - Thang đo từ -1.0 đến +1.0.
  - Đo xem khi điểm số của con người tăng thì điểm số của AI có tăng theo tỷ lệ thuận tuyến tính hay không.
* **`Spearman rho` ($\rho$ - Tương quan thứ hạng)**:
  - Thang đo từ -1.0 đến +1.0.
  - Đo xem trật tự xếp hạng độ khó/dễ giữa các bài viết có nhất quán giữa Người và AI hay không (bài mà người tóm tắt dở nhất thì AI có cũng bị xếp hạng thấp nhất không).

---

### 2.4. Nhóm Chỉ Số Chất Lượng Văn Bản (Quality Metrics)

* **`Word count` & `Sentence count`**: Độ dài số từ và số câu thực tế của bản tóm tắt.
* **`Compression ratio` (Tỷ lệ nén)**: $\frac{\text{Số từ tóm tắt}}{\text{Số từ bài viết gốc}}$. Tỷ lệ càng nhỏ chứng tỏ khả năng cô đọng càng cao.
* **`Repeated trigram rate`**: Tỷ lệ lặp lại các cụm 3 từ trong cùng một bài tóm tắt. Càng gần 0.0 càng tốt (ít nói lặp ý).
* **`Sentence redundancy`**: Tỷ lệ câu có ngữ nghĩa trùng lặp nhau (ngưỡng Cosine $\ge 0.80$).
* **`Transition coherence`**: Độ liên kết mạch lạc giữa các câu kế tiếp nhau. Càng cao thì đọc càng trôi chảy.
* **`Overall score`**: Điểm tổng hợp trọng số: $60\% \text{ Content} + 20\% \text{ Conciseness} + 20\% \text{ Coherence}$.

---

## 3. Hướng Dẫn Đọc 3 Biểu Đồ Trực Quan Hóa (Tránh Hiểu Lầm)

---

### 📊 BIỂU ĐỒ 1: `chart_prompt_comparison.png`
* **File biểu đồ**: [chart_prompt_comparison.png](file:///c:/Users/TOAN%20PHUC/Desktop/python/api_summarization/evaluate/version_20260930_152207/chart_prompt_comparison.png)
* **File dữ liệu**: [evaluation_summary.csv](file:///c:/Users/TOAN%20PHUC/Desktop/python/api_summarization/evaluate/version_20260930_152207/evaluation_summary.csv)

#### Mục Đích
> **Xếp hạng xem Prompt AI nào sinh ra bản tóm tắt giống với tóm tắt mẫu của con người nhất.**

```mermaid
flowchart LR
    A[Bản tóm tắt AI: basic, density, factcore, lost] -->|So sánh trực tiếp| H[Bản tóm tắt mẫu của con người]
    H --> S[Chấm điểm: ROUGE, BLEU, BERTScore-F1]
```

#### Cách Đọc
* **Trục hoành (X)**: Các chỉ số ROUGE-1, ROUGE-2, ROUGE-L, BLEU và BERTScore-F1.
* **Trục tung (Y)**: Thang điểm chuẩn hóa từ 0 đến 100.
* **Các màu cột**: Đại diện cho 4 kỹ thuật Prompt.

#### ⚠️ Nguy Cơ Hiểu Lầm Phổ Biến
1. **Hiểu lầm**: Nghĩ rằng biểu đồ này đang so sánh các bản tóm tắt với văn bản gốc dài.
   $\rightarrow$ **Đúng**: Biểu đồ này **CHỈ so sánh với tóm tắt con người ($H$)**.
2. **Hiểu lầm**: Cột BLEU chỉ đạt ~5 điểm là mô hình AI tóm tắt kém.
   $\rightarrow$ **Đúng**: Điểm BLEU 5.0 là bình thường trong bài toán tóm tắt tiếng Việt vì AI và người dùng từ ngữ diễn đạt khác nhau. Thay vào đó, hãy nhìn sang cột **`BERTScore-F1` đạt ~85.6%**, chứng minh AI và người đồng thuận rất cao về mặt ý nghĩa cốt lõi.

---

### 📊 BIỂU ĐỒ 2: `bertscore_B1_vs_B2_original_text.png`
* **File biểu đồ**: [bertscore_B1_vs_B2_original_text.png](file:///c:/Users/TOAN%20PHUC/Desktop/python/api_summarization/evaluate/version_20260930_152207/bertscore_B1_vs_B2_original_text.png)
* **File dữ liệu**: [bertscore_comparisons.csv](file:///c:/Users/TOAN%20PHUC/Desktop/python/api_summarization/evaluate/version_20260930_152207/bertscore_comparisons.csv)

#### Mục Đích
> **Đo lường độ toàn vẹn ngữ nghĩa so với văn bản gốc dài: Bản tóm tắt của Người hay của AI bám sát nội dung gốc hơn?**

```mermaid
flowchart TD
    D[Văn bản gốc bài báo]
    H[Bản tóm tắt Người B1] -->|Đo BERTScore| D
    A[Các bản tóm tắt AI B2] -->|Đo BERTScore| D
```

#### Cách Đọc
* **Cụm B1 (`B1: original summary`)**: Điểm BERTScore (Precision, Recall, F1) khi đem tóm tắt người so với văn bản gốc.
* **Các cụm B2 (`B2: basic_summary`, `B2: chain_of_density`,...)**: Điểm BERTScore của từng Prompt AI so với văn bản gốc.

#### ⚠️ Nguy Cơ Hiểu Lầm Phổ Biến
1. **Hiểu lầm**: Thấy điểm BERTScore của AI (~87.5%) cao hơn điểm của Người (~83.9%) nên kết luận *"AI tóm tắt thông minh hơn con người"*.
   $\rightarrow$ **Đúng**: Điểm Recall ngữ nghĩa của AI cao hơn vì AI có xu hướng tóm tắt dài hơn và nhồi nhét nhiều dữ kiện trích từ bài viết gốc hơn. Con người thường tóm tắt rất ngắn và cô đọng nên bỏ qua nhiều chi tiết phụ, dẫn đến Recall so với toàn văn bài báo thấp hơn.

---

### 📊 BIỂU ĐỒ 3: `summary_comparison_and_correlation.png`
* **File biểu đồ**: [summary_comparison_and_correlation.png](file:///c:/Users/TOAN%20PHUC/Desktop/python/api_summarization/evaluate/version_20260930_152207/summary_comparison_and_correlation.png)
* **File dữ liệu**: [human_summary_evaluation.csv](file:///c:/Users/TOAN%20PHUC/Desktop/python/api_summarization/evaluate/version_20260930_152207/human_summary_evaluation.csv), [ai_summary_evaluation.csv](file:///c:/Users/TOAN%20PHUC/Desktop/python/api_summarization/evaluate/version_20260930_152207/ai_summary_evaluation.csv), [summary_correlation.csv](file:///c:/Users/TOAN%20PHUC/Desktop/python/api_summarization/evaluate/version_20260930_152207/summary_correlation.csv)

#### Mục Đích
> **Phân tích mức độ bám câu chữ gốc của Người vs AI, và kiểm tra xem đánh giá giữa Người và AI có đồng thuận xu hướng với nhau không.**

#### Cấu Trúc Biểu Đồ Kép (2 Panel)
* **Panel 1 (Bên trái - Điểm trung bình so với bản gốc)**:
  - Đặt cột của **Bản người** cạnh cột của **các Prompt AI** trên thang đo ROUGE-1, ROUGE-2, ROUGE-L, BLEU khi cùng so chiếu với **Văn bản gốc ($D$)**.
  - **Ý nghĩa**: Cho thấy bản người chỉ có ROUGE-1 khoảng 17.37% (người tự viết lại câu chữ theo ngôn từ riêng), trong khi AI đạt 38 - 44% (AI trích xuất và giữ lại nhiều từ vựng gốc hơn).
* **Panel 2 (Bên phải - Tương quan điểm bản người và AI)**:
  - Hiển thị hệ số **Pearson $r$** và **Spearman $\rho$**.
  - **Ý nghĩa**: Trả lời câu hỏi *"Trên những bài báo phức tạp khiến con người tóm tắt bị điểm thấp so với gốc, thì điểm của AI có giảm theo không?"*. 
  - Hệ số $r = 0.639$ (ROUGE-1) và $r = 0.747$ (BLEU) khẳng định Người và AI có **mức độ tương quan dương mạnh mẽ**, tức là độ khó/dễ của bài viết có tác động đồng dạng lên cả người lẫn máy.

#### ⚠️ Nguy Cơ Hiểu Lầm Phổ Biến
1. **Hiểu lầm**: Nghĩ rằng Panel 2 (Tương quan) là đo xem văn bản của người và AI giống nhau bao nhiêu phần trăm.
   $\rightarrow$ **Đúng**: Tương quan ở đây là tương quan thống kê giữa **hai dãy điểm số chất lượng trên từng bài báo cụ thể**, nhằm kiểm định tính khách quan và nhất quán của bài toán đánh giá.

---

## 4. Ma Trận Tra Cứu Nhanh

| Biểu Đồ | Chuẩn So Sánh (Reference) | Đối Tượng Chấm Điểm (Candidate) | Chỉ Số Thể Hiện | Ý Nghĩa Thực Tiễn |
| :--- | :--- | :--- | :--- | :--- |
| **`chart_prompt_comparison.png`** | **Tóm tắt con người ($H$)** | Các bản tóm tắt AI ($A_i$) | ROUGE (1, 2, L), BLEU, BERTScore | **Chọn Prompt nào tối ưu nhất theo gu của con người**. |
| **`bertscore_B1_vs_B2_original_text.png`** | **Văn bản gốc bài báo ($D$)** | Tóm tắt người ($H$) VÀ Tóm tắt AI ($A_i$) | BERTScore (P, R, F1) | **Đo độ bảo toàn ngữ nghĩa sâu so với bài báo gốc**. |
| **`summary_comparison_and_correlation.png`** | **Văn bản gốc bài báo ($D$)** | Điểm số của Người ($H$) và Điểm số của AI ($A_i$) | ROUGE/BLEU trung bình + Hệ số Pearson $r$, Spearman $\rho$ | **Đo độ sao chép từ vựng gốc và sự đồng thuận xu hướng Người - Máy**. |

---
*Tài liệu được sinh tự động và chuẩn hóa bởi module evaluate.py - Hệ thống API Summarization.*

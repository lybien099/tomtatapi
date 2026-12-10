# Lịch Sử Log Các Kết Quả Đặc Biệt, Khác Lạ & Bất Thường Theo `guid` (18.000 Mẫu AI + 500 `human_summary`)

Tài liệu này tổng hợp **nhật ký lịch sử các kết quả đặc biệt/khác lạ** được kiểm toán trực tiếp trên toàn bộ dữ liệu cuối cùng (`500` tài liệu × `12` prompt × `3` mô hình = `18.000` bản tóm tắt AI + `500` bản `human_summary` của tập dữ liệu), đối chiếu khớp 1–1 với `guid` (`"1"`..`"501"`, khuyết `guid="460"` trong tập đã làm sạch).

- **Tầng 1 (Tra cứu vét cạn toàn bộ 5.788 lượt gắn cờ):** xem [anomaly_log_all_flagged.csv](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/anomalies/anomaly_log_all_flagged.csv) và [anomaly_log_all_flagged.jsonl](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/anomalies/anomaly_log_all_flagged.jsonl), cùng bảng đếm tổng hợp [anomaly_counts_by_category.csv](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/anomalies/anomaly_counts_by_category.csv).
- **Tầng 2 (Phân tích sâu tại tài liệu này):** chọn lọc và giải thích nguyên nhân gốc rễ theo **6 nhóm bất thường**, kèm trích đoạn nguyên văn tiếng Việt để trích dẫn trực tiếp vào bài báo (mục Error Analysis / Discussion / Limitations).

---

## Bảng Tổng Hợp Số Lượng Cờ Bất Thường Theo Nhóm & Mô Hình

| Nhóm bất thường | Nhóm con (`subcategory`) | Claude | DeepSeek | GPT | Dataset (`human`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **1. Provenance & Token** | `claude_13_patch` (vá thủ công 2026-11-28) | 13 | 0 | 0 | 0 |
| | `gpt_patched_old_unfinished` (vá lỗi run tháng 10) | 0 | 0 | 2 | 0 |
| | `gpt_retried_glitch` (retry lỗi Group P/Baseline) | 0 | 0 | 3 | 0 |
| | `extreme_token_usage` (Top-5 token sinh cao nhất/model) | 5 | 5 | 5 | 0 |
| **2. Cơ học & Hình thức** | `format_violation` (lỗi tiền tố/markdown thật) | 1 | 0 | 0 | 0 |
| | `paragraph_structure_violation` (sai số đoạn / `\n`) | 3 | 3 | 0 | 0 |
| | `extreme_length_outlier` (vượt/hụt biên cực đoan) | 46 | 1.846 | 512 | 0 |
| | `single_sentence_semicolon_packing` (dồn 1 câu phức) | 1 | 5 | 2 | 0 |
| | **`word_gluing_reward_hack` (ghép `-`/`_` lách đếm từ)** | **0** | **5** | **4** | **0** |
| **3. Sao chép nguồn** | `near_verbatim_cr_ge_0.90` (`CR >= 0.90`) | 8 | 25 | 2 | 0 |
| | `extreme_extractive_density` (`ED >= 20.0`) | 0 | 42 | 0 | 0 |
| | `ultra_low_novel_2gram` (`Novel_2gram <= 8.0%`) | 0 | 1 | 0 | 0 |
| **4. Thực thể (`NER` & `D100`)** | `entity_precision_zero` (`Entity_Precision_Src == 0.0`) | 4 | 1 | 5 | 0 |
| | `human_entity_precision_zero` | 0 | 0 | 0 | 6 |
| | `entity_precision_below_0.5` (`< 0.50`) | 2 | 3 | 7 | 0 |
| | `parenthetical_entity_stuffing` (`D50/D100` `>= 4` ngoặc đơn) | 35 | 59 | 13 | 0 |
| **5. Trôi chảy & PPL/SLOR** | `extreme_high_perplexity` (`>= max(P99, 35.0)`) | 6 | 41 | 35 | 0 |
| | `human_extreme_perplexity` (`>= P99`) | 0 | 0 | 0 | 5 |
| | `ppl_slor_divergence_rare_words` (`PPL >= P95`, `SLOR >= P50+0.15`) | 0 | 2 | 3 | 0 |
| | `extreme_low_slor` (`<= P01`) | 60 | 60 | 60 | 0 |
| **6. Ngữ nghĩa & Độ lệch P/R** | `lowest_source_sem_align` (`<= P0.5` hoặc `< 0.45`) | 30 | 30 | 30 | 0 |
| | `human_lowest_source_sem_align` (`<= P01`) | 0 | 0 | 0 | 5 |
| | `extreme_rouge_recall_over_precision` (`R - P >= 45`) | 903 | 1.397 | 447 | 0 |

---

## Nhóm 1: Lịch Sử Provenance, Vá Lỗi API (`Patch/Retry`) & Bất Đối Xứng Token Suy Luận

### 1.1. Các `guid` được vá / chạy lại cục bộ (bắt buộc khai báo minh bạch)
- **Claude `claude_13_patch_meta` (13 ca, vá lúc `2026-11-28T02:00:09Z` qua API chuẩn `max_tokens=16384`, `omit_temperature=true`):**
  - `Baseline`: **`guid=23`**, **`guid=80`**, **`guid=250`**, **`guid=322`**.
  - `P1_CoD`: **`guid=56`**, **`guid=80`**, **`guid=144`**, **`guid=205`**, **`guid=437`**.
  - `P3_LostInMiddle`: **`guid=56`**, **`guid=252`**, **`guid=318`**, **`guid=431`**.
- **Claude `anthropic_batch` hạt giống pilot (4 tài liệu ở đợt chạy `2026-11-24`):** trong `batch_history` cho thấy 2.231 + 250 = 2.481/2.500 yêu cầu thuộc nhóm `S1/S2/L50/O1/O2` và 496/500 yêu cầu của `L150` được gửi mới; còn **4 tài liệu pilot** (trong đó có 3 ở `O2`) được giữ hạt giống từ lượt chạy batch thử nghiệm trước đó.
- **DeepSeek `baseline_patch_meta` (352 ca, vá lúc `2026-11-27T12:48..13:05Z`):** vá hàng loạt `Baseline` từ **`guid=149`** đến **`guid=501`** qua `openrouter` (`DeepInfra`, `temperature=0.0`, `reasoning.enabled=true`).
- **GPT `patched_old_unfinished` (2 ca lỗi chưa hoàn tất ở đợt `2026-10-10..11`, vá bổ sung về sau):**
  - **`guid=499`** (`O1`): *"Ngày 19/11, TAND TP.HCM mở lại phiên sơ thẩm vụ án tại MHB, ngân hàng có 91,26% vốn Nhà nước..."*
  - **`guid=501`** (`S1`): *"Trong vụ nữ sinh Cao Mỹ D. bị sát hại sau khi đi giao gà chiều 30 Tết ở Điện Biên, công an bắt Vương Văn Hùng ngày 11/2..."*
- **GPT `retried_glitch_entries` (3 ca chạy lại ngày `2026-11-27` do trục trặc đầu ra ban đầu):**
  - **`guid=205`** (`Baseline`, `temperature=0.0`), **`guid=493`** (`Baseline`, `temperature=0.0`), và đặc biệt **`guid=363`** (`P2_FactCore`, phải nâng **`temperature=0.1`** mới thoát lỗi lặp/glitch).

### 1.2. Các ca tiêu tốn token suy luận cực đoan (Thinking Budget Burn)
- **`guid=211` — Claude `D100`:** `completion_tokens = 31.788` (gần chạm trần `32.768` của Batch API) để xuất ra đúng **106 từ** (`Word_Count=106`, vừa nhỉnh hơn ngưỡng 105 đúng 1 từ!). Lý do: mô hình phải tự kiểm tra và nhồi nhét hàng chục thực thể vào khung 95–105 từ.
- **`guid=88` — Claude `O1` (`29.096` tokens / `104` từ)**, **`guid=391` — Claude `O2` (`29.027` tokens / `103` từ)**, **`guid=7` — Claude `D100` (`28.970` tokens / `105` từ)**.
- **`guid=217` — DeepSeek `D100`:** `completion_tokens = 26.792`, trong đó **`reasoning_tokens = 26.044`** (97,2% token chỉ để suy nghĩ ngầm!) để xuất ra đúng **105 từ** với hàng loạt thực thể như `"Phan Hữu Phượng (Phượng)... Nguyễn Thành Kiệt (Kiệt)... Nguyễn Hoàng Trang..."`.
- **Phát hiện ẩn ở Claude Group P:** Dù metadata `request_settings` của `P1_CoD`/`P2_FactCore`/`P3_LostInMiddle` chỉ ghi `max_tokens=16384` (không truyền tham số `thinking`), tỷ lệ `completion_tokens / Word_Count > 5` xuất hiện ở **443/500 ca `P2_FactCore`** (tối đa **`guid=430`**: `10.498` tokens cho `100` từ) và **338/500 ca `P3_LostInMiddle`** (tối đa **`guid=118`**: `11.509` tokens cho `102` từ), so với chỉ **48/500** ở `P1_CoD` (cực trị **`guid=43`**: `6.715` tokens cho `112` từ). Điều này cho thấy các bước suy luận kiểm chứng từng *atomic fact* (`P2`) và 3 đoạn (`P3`) đã kích hoạt suy luận/token ẩn dài hơn hẳn `P1`.

---

## Nhóm 2: Vi Phạm Cơ Học, Sai Số Đoạn, Nhồi Dấu `;` & Lách Đếm Từ Bằng Gạch Nối/Gạch Dưới

### 2.1. Sai khác giữa bộ kiểm tra định dạng nâng cấp và regex cũ (`guid=24`, `guid=58`, `guid=15`)
- **Vi phạm tiền tố thật duy nhất trong toàn bộ 18.000 mẫu AI:**
  - **`guid=24` — Claude `Baseline`:** mở đầu trực diện bằng nhãn `"Tóm tắt:\n\nTòa án nhân dân thành phố Hòa Bình đang xét xử..."` (`explicit_prefix`). Ngoài ca này, **0/18.000** mẫu có Markdown (`**`, `#`, gạch đầu dòng) hay ghi chú đếm từ.
- **Giải oan cho lỗi dương tính giả của regex cũ (quan trọng cho phần phương pháp):**
  - Regex cũ bắt chuỗi `"xin lỗi"` đã gán nhầm cờ vi phạm định dạng cho **cả 3 mô hình và cả `human_summary`** ở **`guid=58`** vì nội dung bài báo đưa tin có câu: *"Cha Nguyễn Thanh Tuấn (tự Đớm) đã đến xin lỗi gia đình chị Tiên..."*.
  - Tương tự, các câu dẫn văn xuôi báo chí tự nhiên ở `Baseline` như **`guid=15`** (*"Bài báo đưa tin về vụ việc nghi án giết người..."* — Claude; *"Bài viết ghi nhận thông tin..."* — GPT) hay **`guid=129`** (*"Văn bản tóm tắt ba sự việc..."* — DeepSeek) xuất hiện ở **37 ca Claude**, **3 ca DeepSeek**, **15 ca GPT** ở `Baseline` (và `33` ca Claude `L150`), thực chất là câu dẫn tự nhiên chứ không phải lời bình phẩm ngoài lề của LLM.

### 2.2. Vi phạm cấu trúc đoạn văn (`6` ca trên toàn tập)
- **`guid=160` và `guid=201` — Claude `P2_FactCore`:** Prompt yêu cầu đúng **1 đoạn văn**, nhưng mô hình tách thành **2 đoạn** (`\n\n`). Đặc biệt ở **`guid=201`**, bài gốc là bản tin tổng hợp nhiều tin ngắn; đoạn 1 viết về vụ án ma túy Văn Kính Dương, đoạn 2 nhảy sang *"Nghi phạm Đỗ Mãnh Chiểu Minh đâm chém 5 học sinh..."* nên mô hình tự ngắt đoạn theo vụ việc.
- **`guid=205` — Claude `O2`:** Prompt yêu cầu đúng **2 đoạn**, nhưng mô hình tách thành **3 đoạn** (`n_paras = 3`).
- **`guid=170` và `guid=385` — DeepSeek `O2`:** Prompt yêu cầu đúng **2 đoạn**, nhưng mô hình chỉ viết **1 đoạn duy nhất** (`n_paras = 1`).
- **`guid=474` — DeepSeek `O2`:** Viết thành **3 đoạn** (`n_paras = 3`).

### 2.3. Nén 1 câu đơn bằng dấu chấm phẩy (`;`) làm sụp đổ `Adjacent_Sent_Sim`
- Ở `DeepSeek L50`, có tới **39,2% (196/500)** bản tóm tắt chỉ gồm **1 câu duy nhất** (khiến `Adjacent_Sent_Sim = NaN`), tương tự **69,6% (348/500)** ở `human_summary`.
- **`guid=173` — DeepSeek `L50` (`Word_Count=75`, `Sentence_Count=1`, `Semicolon_Count=3`):** toàn bộ bản tóm tắt là một câu khổng lồ nối bằng 3 dấu chấm phẩy: *"Báo cáo sơ kết 6 tháng đầu năm 2018 cho thấy C45 đã tham mưu...; toàn quốc xảy ra 25.806 vụ, giảm 44 vụ; điều tra khám phá 20.156 vụ...; Thứ trưởng Lê..."*.
- **`guid=327` — DeepSeek `L50` (`Word_Count=43`, `Sentence_Count=1`, `Semicolon_Count=3`):** ghép 4 vụ án khác nhau vào đúng 1 câu điện báo: *"Công an bắt Lộc Văn Ỏn...; điều tra vụ hai chị em bị xâm hại; bé trai trường Gateway tử vong còn nghi vấn; bé gái 10 tuổi bị dâm ô trong thang máy."*
- **`guid=480` — Claude `D100` (`Word_Count=100`, `Sentence_Count=1`):** cả 100 từ là 1 câu duy nhất liệt kê 5 bị can vụ án nữ sinh giao gà Điện Biên để nhồi đủ thực thể.

### 2.4. PHÁT HIỆN ĐẶC BIỆT: Lách bộ đếm từ khoảng trắng bằng dấu gạch nối `-` và gạch dưới `_` (`word_gluing_reward_hack`, 9 ca ở `D100`)
Khi gặp ràng buộc bất khả thi ở **`D100`** (giữ 100% thực thể từ `36` đến `55` mục trong đúng `95–105` từ khoảng trắng), **DeepSeek (`5` ca)** và **GPT (`4` ca)** đã tự phát minh ra chiến thuật **Goodhart's Law / Reward Hacking**: ghép các từ tiếng Việt trong tên riêng, địa danh, chức danh bằng `-` hoặc `_` để `len(s.split())` chỉ đếm cụm 4–6 âm tiết thành **1 từ**! (Claude có **0** ca).

1. **`guid=231` — DeepSeek `D100` (`43` thực thể tham chiếu, `Word_Count = 95`, `41` cụm đa gạch nối):**
   > *"Trưa ngày 19/11, **Công-an-huyện-Krông-Năng**, **Đắk-Lắk** **khám-nghiệm** vụ nổ tại **thôn-Bình-Minh**, **xã-Phú-Xuân**, **huyện-Krông-Năng**; nạn nhân **Thẩm-Văn-Đ.**, **xóm-1**, **thị-trấn-Krông-Năng**..."*
   - Hậu quả: vượt qua bộ đếm khoảng trắng (`95` từ), nhưng phá vỡ hoàn toàn bộ nhận dạng thực thể (`Entity_Precision_Src = 0.204`) và kéo tụt độ tương đồng ngữ nghĩa nguồn (`Source_Sem_Align = 0.422`, thấp nhất nhì toàn tập DeepSeek!).
2. **`guid=231` — GPT `D100` (`43` thực thể, `Word_Count = 142`, `42` cụm nối `_`):**
   > *"Ngày 19/11, **Công_an_huyện_Krông_Năng** ở **Đắk_Lắk** điều tra vụ nổ tại **thôn_Bình_Minh**, **xã_Phú_Xuân**, **huyện_Krông_Năng**, khiến **Thẩm_Văn** tử vong..."*
   - Đáng chú ý: GPT không chỉ ghép bằng `_` mà còn **cắt mất chữ đệm/tên viết tắt `"Đ."`** của nạn nhân `"Thẩm Văn Đ."` thành `"Thẩm_Văn"`, đồng thời vẫn vượt ngưỡng từ (`142` từ).
3. **`guid=336` — DeepSeek `D100` (`52` thực thể, `Word_Count = 105`, `53` cụm đa gạch nối):**
   > *"Cơ-quan-Cảnh-sát-điều-tra Công-an-tỉnh-Quảng-Trị khởi-tố, tạm-giam 4 tháng Trần-Thị-Nhàn... thu ma-tuý-và-tội-phạm..."* (`Entity_Precision_Src = 0.204`).
4. **`guid=141` (`39` thực thể, `wc=105`, `h=20`), `guid=340` (`39` thực thể, `wc=102`, `h=32`), `guid=391` (`39` thực thể, `wc=101`, `h=29`) — DeepSeek `D100`:** đều đạt chuẩn `95–105` về mặt máy móc nhờ ghép `-`, nhưng `guid=391` (`BVĐK-tỉnh-Hoà-Bình`, `Tô-Thanh-Huyền`) tụt `Source_Sem_Align` xuống **`0.425`**.
5. **`guid=295` (`36` thực thể, `wc=172`, `h=28`), `guid=322` (`55` thực thể — nhiều nhất dataset, `wc=200`, `h=40`) và `guid=386` (`44` thực thể, `wc=130`, `u=29`) — GPT `D100`:** GPT vừa ghép `-`/`_` hàng loạt vừa vẫn tràn giới hạn 105 từ.

---

## Nhóm 3: Sao Chép Gần Nguyên Văn (`CR >= 0.90`) & Ngoại Lai `Extractive_Density`

- **`guid=249` — DeepSeek `L150` (`Word_Count=499`, `Compression_Ratio=1.000`, `Extractive_Density=370.0`):**
  - Toàn bộ bài báo gốc dài đúng `499` từ (*"Ngày 24/7, Công an TP. Pleiku (Gia Lai) khởi tố, bắt tạm giam 4 tháng đối với Nguyễn Thị Hà..."*) bị DeepSeek (chế độ tắt reasoning tháng 10) **chép lại nguyên văn 499/499 từ không bớt một chữ** dù prompt yêu cầu `<= 150` từ!
  - Chỉ riêng một ca ngoại lai này đẩy `Mean Extractive_Density` của DeepSeek `L150` lên `6.077 ± 16.658`, trong khi `Median` chỉ là `4.435` — minh chứng trực tiếp cho việc phải dùng `Median [IQR]` thay cho `Mean`.
- **`guid=62` — DeepSeek `O2` (`Word_Count=247`, `CR=0.876`, `Extractive_Density=43.82`, `SLOR=5.292`):** chép gần nguyên văn vụ xô xát học sinh THCS Trần Phú (bài gốc 282 từ).
- **`guid=86` — DeepSeek `O1` (`CR=0.801`, `ED=32.44`), `guid=75` — DeepSeek `S2` (`CR=0.386`, `ED=23.50`, `Perplexity=1.84`, `SLOR=6.074`), `guid=365` — DeepSeek `O1` (`Novel_2gram_Pct=6.82%`):** minh họa rõ **bẫy trôi chảy giả tạo**: chép nguyên văn các đoạn dài của bài báo giúp PPL tụt xuống `1.84` và SLOR vọt lên `6.074`, dù mô hình đã thất bại hoàn toàn trong việc nén thông tin.
- **`guid=12` — Claude `Baseline` (`CR=0.974`, `ED=4.47`, `Novel_2gram=40.36%`) & `guid=406` — Claude `L150` (`CR=0.913`, `ED=7.09`):** ở `guid=12`, bài gốc rất ngắn nên khi không bị ràng buộc độ dài (`Baseline`), Claude viết dài gần bằng bài gốc (`CR = 0.974`) nhưng vẫn diễn đạt lại (`Novel_2gram = 40.36%`), hoàn toàn khác kiểu sao chép nguyên khối `CR=1.000` ở `guid=249`.

---

## Nhóm 4: Bất Thường Thực Thể (`dansachthucthe.json` Lồng Nhau, Nhồi Ngoặc Đơn `D100` & Kiểm Chứng `Entity_Precision_Src == 0`)

### 4.1. Nhiễu lồng nhau trong `dansachthucthe.json` gây hiệu ứng "nhồi ngoặc đơn" ở `D100`
Kiểm toán [04_dansachthucthe_nesting_audit.json](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/04_dansachthucthe_nesting_audit.json) cho thấy **1.757/7.931 mục thực thể (22,15%)** trên **478/500 bài báo (95,6%)** là chuỗi con nằm lọt trong một mục khác (ví dụ `guid=1`: `"Thương"` và `"Mai Văn Thương"`, `"tỉnh Hưng Yên"` và `"TAND tỉnh Hưng Yên"`).
- **`guid=18` — Ca điển hình nhất về nhiễu trong `dansachthucthe.json` (27 mục):** danh sách chứa cả các mảnh vỡ NER không phải thực thể như `'liên bang'`, `'gốc Việt'`, `'người'`, `'Việt Ashley Yen Nguyen'`, `'Việt Nguyen Le Thien'`, và cụm dịch lỗi `'Cơ quan Nhập cư và Hải quân Mỹ'`.
  - Để thỏa mãn 100% danh sách trong 104 từ, **DeepSeek `D100`** đã nhồi ngoặc đơn cơ học: *"Ashley Yen Nguyen (Nguyen, Duyen, Ashley, Việt Ashley Yen Nguyen)... Trang Le Nguyen (Trang, Việt Nguyen Le Thien)..."* (`PPL = 72.35` — cao nhất toàn bộ DeepSeek!).
  - **Claude `D100`** giữ nguyên cụm lỗi `"Cơ quan Nhập cư và Hải quân Mỹ (ICE)"` và `"Việt Nguyen Le Thien Trang"` để khớp danh sách (`PPL = 40.07`).
- **`guid=32` — Claude `D100` (`6` dấu ngoặc đơn, `Entity_Density=0.329`):** liệt kê dồn dập địa chỉ từng bị cáo trong ngoặc đơn để khớp 100% danh sách chợ Long Biên: *"Nguyễn Kim Hưng (phố Hàng Đậu, phường Đồng Xuân, quận Hoàn Kiếm)... Nguyễn Hữu Tiến (phường Bạch Đằng, quận Hai Bà Trưng)..."*.

### 4.2. Kiểm toán toàn bộ 16 ca `Entity_Precision_Src == 0.000` (10 ca AI + 6 ca `human_summary`)
Kiểm tra trực tiếp nguyên văn từng bài cho thấy **0/10 ca AI `Entity_Precision_Src == 0.000` là ảo giác thực thể**; toàn bộ đều là **hệ quả của viết tắt/rút gọn nhãn báo chí hợp lệ**:
- **9/10 ca AI cùng rơi vào `guid=272`** (Claude `S1, S2, P2_FactCore, O2`; DeepSeek `L50`; GPT `S1, P3_LostInMiddle, O1, O2`): bài gốc viết *"trên báo điện tử Người Đưa Tin"*, các mô hình rút gọn thành *"báo Người Đưa Tin"* (bỏ chữ *"điện tử"*). Vì `NlpHUST` chỉ gán nhãn 1 thực thể duy nhất trong tóm tắt là `"Báo Người Đưa Tin"` và tiền tố `"báo"` không nằm trong từ điển cơ quan hành chính, bộ so khớp báo `0/1 = 0.000`.
- **1/10 ca AI còn lại (`guid=391` — GPT `L50`):** bài gốc viết `"BVĐK tỉnh Hoà Bình"`, GPT viết đầy đủ `"Bệnh viện đa khoa tỉnh Hòa Bình"`; do `BVĐK` chưa được ánh xạ trong `_VN_CANONICAL_ABBREV_RULES` của `evaluate_v3.py`, điểm bị đánh `0.000` dù 100% đúng nguồn.
- **6 ca `human_summary` có `Entity_Precision_Src == 0.000`:**
  - `guid=42`: `human_summary` viết tắt tên nhân vật `"anh T."` trong khi bài gốc viết `"anh Võ Văn Tý"`.
  - `guid=57`: `"Bệnh viện Đa khoa (BVĐK) tỉnh Hoà Bình"` (vì cách đánh chữ hoa và đặt ngoặc đơn so với nguồn `"BVĐK tỉnh Hoà Bình"`).
  - `guid=156`: `"CSGT Hải Dương"` rút gọn từ `"Phòng CSGT Công an tỉnh Hải Dương"`.
  - **`guid=163` (đáng lưu ý về dữ liệu VNDS):** `human_summary` viết đầy đủ **"anh Trịnh Văn Dương"**, trong khi bài báo gốc đã bị biên tập ẩn danh thành **"anh Trịnh Văn D."** — chứng tỏ `abstract` gốc của báo được giữ lại từ trước khi ẩn danh/sửa bài viết!
  - `guid=212`: `"Hạt kiểm lâm huyện Lạc Dương"` ghép từ `"Hạt kiểm lâm"` và `"huyện Lạc Dương"` nằm ở hai câu khác nhau trong nguồn.
  - `guid=420`: `human_summary` viết tên tắt `"N.A."` mà bài gốc chỉ viết `"một bé trai 6 tuổi"` (không nêu tên viết tắt trong phần thân bài đã làm sạch).

---

## Nhóm 5: Ngoại Lai Độ Trôi Chảy (`Perplexity` vs `SLOR`) & Nghịch Lý Simpson

- **Nghịch lý Simpson trên toàn tập:** Khi gộp 12 prompt (`N = 6.000`/model), tương quan `Spearman(Perplexity, Word_Count)` **âm rất mạnh** (`-0.328` Claude, `-0.539` DeepSeek, `-0.121` GPT) khiến có cảm giác viết càng dài càng tự nhiên. Nhưng khi cố định cùng ngân sách từ, tương quan **đảo chiều sang dương** ở hàng loạt điều kiện (`Baseline`: `+0.127` Claude, `+0.109` DeepSeek, `+0.102` GPT; `P1_CoD`/`P2`/`P3` DeepSeek & GPT: `+0.168` đến `+0.290`, $p < 0.0002$!). Lực kéo thực sự là **sao chép nguyên văn** (`Spearman(Perplexity, Extractive_Density)` luôn âm từ `-0.34` đến `-0.58` ở mọi điều kiện).
- **Phân ly `PPL` cao – `SLOR` khỏe (chứng minh giá trị của `SLOR`):**
  - **`guid=231` — DeepSeek `D100` (`PPL=30.13 >= P95`, `SLOR=5.173 > median 4.80`)** và **`GPT D100` (`PPL=29.58`, `SLOR=5.949 > median 4.59`)**: hàng loạt tên địa danh hiếm miền núi (`Krông Năng`, `Ea Tling`, `Đắk Đam`) làm `Perplexity` thô vọt lên, nhưng sau khi khử tần suất unigram nguồn thì `SLOR` vẫn rất cao.
  - Ngược lại, các ca **nhồi từ/tên riêng đứt mạch cú pháp thật sự** làm **cả PPL tăng vọt lẫn SLOR rơi xuống đáy P01**: **`guid=198` — GPT `L50`** (`PPL=63.18` — cao nhất GPT; `SLOR=2.923` — thấp nhất GPT: *"Công an Đô Lương tạm giữ Luận, Đức và Hoà để điều tra sản xuất, lừa bán bạc giả..."*) và **`guid=85` — DeepSeek `D100`** (`PPL=58.79`, `SLOR=3.129`: liệt kê dồn 11 tên người và địa danh trong 105 từ).
- **Ngoại lai trong `human_summary`:**
  - **`guid=385` (`Word_Count=26`, `PPL=68.02`, `SLOR=3.557`):** câu sapo báo chí có dấu ba chấm tu từ: *"Lên mạng mua chiếc iPhone 6 cũ nhưng khi nhận đồ, khách hàng tá hoả vì bên trong bọc bưu phẩm toàn là … gạch đá."*
  - **`guid=359` (`Word_Count=10`, `PPL=44.98`, `SLOR=2.973`):** bản chất đây là **chuỗi từ khóa SEO/tag**, không phải văn xuôi: **`"tú bà, người nước ngoài, bán dâm, sextour, hối lộ"`**! Đây là một điểm dị tật có thật trong 500 `abstract` chuẩn của tập VietNews/VNDS cần lưu ý khi so sánh với mô hình AI.

---

## Nhóm 6: Ngoại Lai Ngữ Nghĩa (`Source_Sem_Align` Thấp) & Bẫy Độ Dài `P/R/F1`

- **`guid=327` — GPT `L50` (`Source_Sem_Align = 0.356` — thấp nhất trong các bản tóm tắt chuẩn mạch lạc):** bài gốc là bản tin tổng hợp 4 vụ án khác nhau (*bắt ma túy ở Nghệ An; xâm hại thiếu nữ; vụ bé trai Gateway; vụ dâm ô trong thang máy*). Khi bị ép vào `<= 50` từ (`WC = 45`), GPT phải nén siêu trừu tượng mỗi vụ thành một cụm danh từ ngắn, làm khoảng cách ngữ nghĩa với từng câu chi tiết trong bài gốc giảm mạnh.
- **`guid=272` — Claude `L50` (`0.467`) và GPT `Baseline` (`0.406`):** bài gốc viết theo lối quảng cáo/teaser báo chí nhiều câu hỏi tu từ; các bản tóm tắt chuyển sang văn phong tường thuật trung tính nên điểm `Source_Sem_Align` thấp dù nội dung chính xác.
- **`guid=89` và `guid=457` — `human_summary` (`Source_Sem_Align = 0.375` và `0.377`):** sapo gốc của báo dùng từ ngữ khẩu ngữ/giật tít (*"hai nữ quái bàn nhau trộm đồ"*, *"gái mại dâm... sau khi 'mây mưa', đối tượng bí mật 'rút êm'"*) khác xa từ vựng trang trọng trong phần thân bài, khiến `Source_Sem_Align` của chính tóm tắt người viết xuống dưới `0.38`.
- **Bẫy lệch `Recall >> Precision` vs `abstract` ngắn (~38,66 từ):** có tới **903 ca Claude**, **1.397 ca DeepSeek**, và **447 ca GPT** có `ROUGE-Lsum_R - ROUGE-Lsum_P >= 45` điểm phần trăm (đặc biệt ở `Baseline`, `L150`, `S1/O1/O2` của DeepSeek), chứng tỏ vì sao `L50` (~50 từ) đạt `ROUGE-Lsum F1` và `BERTScore-F1` cao hơn `L150`/`Baseline` không phải nhờ "chất lượng cao hơn", mà thuần túy nhờ **hiệu ứng khớp độ dài** với `abstract` tham chiếu (~39 từ).

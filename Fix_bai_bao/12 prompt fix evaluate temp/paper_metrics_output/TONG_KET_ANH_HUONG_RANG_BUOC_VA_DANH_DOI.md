# Tổng Kết Ảnh Hưởng Của Các Ràng Buộc Prompt (Bản Diễn Giải Trực Quan)

Tài liệu này dịch toàn bộ kết quả thực nghiệm trên **18.000 bản tóm tắt AI** (`500` bài báo × `12` prompt × `3` mô hình `Claude`, `DeepSeek`, `GPT`) sang **hành vi thực tế của câu chữ** để bạn đọc hiểu ngay ưu, nhược, đánh đổi và các hiện tượng kỳ lạ trước khi sửa bài báo. Nếu cần tra từng con số lẻ để điền bảng học thuật, hãy xem [TONG_KET_KET_QUA_VIET_BAI_BAO.md](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/TONG_KET_KET_QUA_VIET_BAI_BAO.md) và thư mục [tables](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/05_v3_metrics_summary_mean_sd.csv).

---

## 1. Từ Điển Dịch Nhanh — Các Chỉ Số Trong Bài Báo Thực Ra Đo Cái Gì?

| Chỉ số gốc | Nói thẳng ra là đo cái gì? | Khi tốt/cao, bản tóm tắt trông ra sao? | Bẫy dễ hiểu nhầm |
| :--- | :--- | :--- | :--- |
| **`Strict Compliance`** *(Tuân thủ cơ học)* | AI có làm đúng luật chơi không: đúng số từ, đúng số đoạn, không thừa nhãn hay markdown? | Sạch sẽ, không viết lố trần từ (hơn 99% ca rớt là do **viết lố từ** chứ không phải sai định dạng). | Không đo nội dung hay hay dở; có thể đạt 100% nhờ ăn gian nối từ. |
| **`ROUGE-Lsum F1` / `BERTScore F1`** *(so với `abstract`)* | Bản tóm tắt giống phần mở đầu (sapo ~39 từ) do nhà báo viết đến mức nào? | Ngắn gọn, trùng từ khóa và ý chính với sapo mẫu. | **Bẫy khớp độ dài:** AI viết ~50 từ tự động ăn điểm cao hơn hẳn AI viết ~150 từ dù chứa ít thông tin hơn nhiều. |
| **`ROUGE-Lsum Recall` & `Source_Sem_Align`** | Bản tóm tắt có **bao quát đủ ý chính của toàn bộ bài báo gốc** không? | Kể đủ sự kiện, diễn biến cốt lõi chứ không chỉ chép mỗi câu đầu bài. | Điểm cao nhất lại thường rơi vào các bản tóm tắt dài hoặc chép gần nguyên văn. |
| **`Extractive_Density` & `Novel_2gram_Pct`** | AI đang **bê nguyên từng đoạn chữ gốc** hay **tự viết lại bằng lời của mình**? | Cân bằng tốt là giữ đúng từ khóa gốc nhưng vẫn tự diễn đạt lại mạch lạc, không sao chép nguyên khối. | Bê nguyên chữ gốc quá nhiều sẽ biến tóm tắt thành cắt dán; viết mới 100% lại dễ mất chính xác. |
| **`Perplexity` & `SLOR`** | Câu văn tiếng Việt đọc lên có **tự nhiên, trôi chảy** không, hay bị cộc lốc, nhồi chữ, lủng củng? | `Perplexity` thấp và `SLOR` cao nghĩa là câu cú trơn tru, đúng ngữ pháp tiếng Việt tự nhiên. | **2 bẫy lớn:** (1) chép nguyên bài gốc làm điểm mượt cao giả tạo; (2) không được đem điểm mượt của bài 50 từ so với bài 200 từ. |
| **`Semicolon_Count` & `Sentence_Count`** | AI có đang dùng chiêu **nén điện báo** (nhồi 3–4 ý vào 1 câu dài nối bằng dấu `;`) không? | Dùng ít dấu `;`, ngắt câu tự nhiên như báo chí thông thường. | Khi bị ép viết ngắn hoặc nhồi nhiều thực thể, AI rất hay lạm dụng dấu `;` để nhét chữ cho gọn. |
| **`Abbrev_Count` & `Novel_Abbrev`** *(2 tầng)* | AI có dùng chữ viết tắt sẵn có trong bài gốc hay **tự viết tắt thêm** (nén `"TP. HCM"` → `"TP.HCM"`, hoặc tự đẻ `BLHS`, `VKS`, `HĐQT`, `SN`) để tiết kiệm từ không? | Dùng viết tắt hành chính quen thuộc hoặc giữ nguyên dạng từ nguồn/danh sách. | `Novel_Abbrev` của `v3` gộp chung cả nén khoảng trắng (`TP.HCM`) lẫn tự viết tắt ngữ nghĩa thật sự; lại chưa bắt `BLHS`, `VKS`, `HĐQT`, `SN` — cần tách 2 tầng ([bảng 09](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/09_abbreviation_behavior_audit.csv)). |
| **Tỷ lệ giữ thực thể & `Entity_Precision_Src`** | AI có giữ đủ danh sách tên riêng được giao (`D50`/`D100`) và **có tự bịa tên người/địa danh ngoài bài gốc** không? | Giữ đủ tên theo yêu cầu; tỷ lệ chính xác nguồn ~96–99% nghĩa là AI hầu như không bịa tên mới. | Chỉ kiểm tra tên riêng có xuất hiện trong bài gốc không, **không** đảm bảo AI ghép đúng hành động cho đúng người. |
| **Phân bố vị trí Đầu / Giữa / Cuối** *(2 lớp)* | Thông tin trong bản tóm tắt được nhặt từ khúc nào của bài báo (`Lead` / `Mid` / `Tail` theo bigram độc nhất & thực thể lần đầu xuất hiện ở khúc giữa)? | Cân đối giữa mở bài, thân bài và kết bài thay vì chỉ đọc 2 đoạn đầu rồi dừng. | Tin tức thường dồn ý chính ở đầu bài, nên kéo quá nhiều phần giữa đôi khi làm giảm điểm giống sapo mẫu và gây đứt mạch câu chữ. |
| **`Adjacent_Sent_Sim`** | Hai câu đứng cạnh nhau có lặp lại cùng chủ đề từ vựng không? | Phản ánh nhẹ độ liên kết từ vựng cục bộ giữa các câu kế nhau. | **Không đủ chứng minh 2 đoạn mạch lạc hơn 1 đoạn**; bản tóm tắt 1 câu còn không tính được chỉ số này. |

---

## 2. Lưu Ý Quan Trọng Trước Khi Đọc — Công Tắc "Ngẫm Trước Khi Viết" (`Thinking / Reasoning`)

Trước khi so mô hình nào "khôn" hay "dở" hơn mô hình nào, bạn bắt buộc phải biết sự khác biệt cấu hình giữa các đợt chạy (chi tiết tại [01_dataset_and_provenance_audit.csv](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/01_dataset_and_provenance_audit.csv)):

- **Cuộc thi công bằng nhất (so thẳng 3 mô hình được):** Cặp giữ tên riêng **`D50` và `D100`**. Cả 3 mô hình đều chạy cùng đợt tháng 11/2026 và cùng bật chế độ suy nghĩ mức nhẹ (`effort=low`).
- **Nhóm so sạch bên trong từng mô hình:** Nhóm chiến lược **`P1`, `P2`, `P3` và `Baseline`**. Cả 3 mô hình đều có suy nghĩ (riêng Claude không truyền cờ bật suy nghĩ, nhưng tự động ngẫm rất lâu ở `P2`/`P3` còn `P1` thì không).
- **Nhóm KHÔNG được so thẳng giữa 3 mô hình:** Nhóm **`L50`, `L150`, `S1`, `S2`, `O1`, `O2`**. Lý do: ở nhóm này, **DeepSeek bị tắt hẳn chế độ suy nghĩ nháp** (`0` token suy nghĩ), trong khi Claude và GPT vẫn đang bật suy nghĩ!
  - Vì vậy, ở nhóm này ta chỉ so các cặp bên trong cùng 1 mô hình (ví dụ `L50` vs `L150`, `S1` vs `S2`, `O1` vs `O2`).
  - Riêng việc DeepSeek trượt khung 95–105 từ gần như 100% ở nhóm tắt suy nghĩ rồi nhảy vọt lên **~98% trúng khung** khi bật suy nghĩ ở `D/P` chính là bằng chứng đắt giá nhất: **muốn AI đếm từ tiếng Việt chính xác thì bắt buộc phải cho nó bước suy nghĩ nháp trước khi viết.**

---

## 3. Mốc Xuất Phát (`Baseline`) — Khi Không Ràng Buộc Gì, 3 Mô Hình Tự Viết Ra Sao?

Khi chỉ dặn *"viết tóm tắt tiếng Việt trung tính, không ép độ dài hay cấu trúc"* ([prompts_12_final.json](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/prompts_12_final.json)), mỗi mô hình bộc lộ ngay một "bản tính tự nhiên" rất khác nhà báo:

| Nguồn / Mô hình | Độ dài tự nhiên | Cách viết (copy hay tự diễn đạt) | Lấy ý từ khúc nào của bài | Ấn tượng chung |
| :--- | :--- | :--- | :--- | :--- |
| **Nhà báo mẫu** *(abstract)* | **Rất ngắn (~39 từ)**, gần 70% chỉ viết 1 câu | Tự viết lại khá nhiều (~54% cụm từ mới) | **Đầu bài nhiều nhất** (~40%), giảm dần về giữa (~31%) và cuối (~29%) | Cô đọng kiểu sapo báo chí, hơi gãy gọn hơn văn kể chuyện dài. |
| **Claude `Baseline`** | **Rất dài (~257 từ)**, giữ ~60% bài gốc | Trung dung: tự diễn đạt gần một nửa (~47% cụm từ mới), ít dùng `;` | Lấy nhiều ở **đầu và cuối**, hơi trũng ở giữa | Văn phong cân bằng, mượt mà nhất nhưng quá dài. |
| **DeepSeek `Baseline`** | **Dài nhất (~296 từ)**, giữ ~66% bài gốc | **Bê nguyên chữ gốc rất nặng** (chỉ ~26% cụm từ mới), hay nối dấu `;` | Rải khá đều cả 3 khúc, hơi nhỉnh ở đầu và cuối | Giống bản rút gọn cắt dán từ bài báo hơn là viết lại mới. |
| **GPT `Baseline`** | **Gọn nhất (~144 từ)**, bằng ~1/3 bài gốc | **Tự viết lại bằng lời mình nhiều nhất** (~59% cụm từ mới) | Hơi **lơ phần giữa** rõ nhất (~28% giữa vs ~35–37% đầu & cuối) | Tự giác cô đọng nhất ngay từ đầu, diễn đạt tự nhiên và linh hoạt. |

**Điểm chốt của `Baseline`:** Không bị ép giới hạn, **không mô hình nào tự thu gọn về cỡ sapo báo chí (~39 từ)**; cả 3 đều viết dài tỷ lệ thuận với bài gốc (bài gốc dài gấp đôi thì tóm tắt dài gấp đôi) và đều có xu hướng lấy nhiều ý ở hai đầu bài hơn khúc giữa.

---

## 4. Ảnh Hưởng Của 5 Họ Ràng Buộc

### 4.1. Họ Ép Độ Dài (`L50`: tối đa 50 từ vs `L150`: tối đa 150 từ)

#### 1. Đề bài bắt làm gì?
Chỉ đặt một trần tối đa (`<= 50` từ hoặc `<= 150` từ trong 1 đoạn), và dặn rõ *"không bắt buộc phải viết cho đầy giới hạn"*.

#### 2. Thực tế xảy ra chuyện gì?
| Mô hình | Khi ép dưới 50 từ (`L50`) | Khi nới dưới 150 từ (`L150`) | Cảm giác khi đọc thực tế |
| :--- | :--- | :--- | :--- |
| **Claude** | Đúng trần **74%** *(châm chước thêm 5–10 từ đạt gần 100%)*; trung bình ~50 từ | Rớt còn **32%** đúng trần; trung bình viết lố lên **~160 từ** | `L50` gọn và khá mượt; `L150` đầy đặn ý nhưng hầu như lúc nào cũng viết lố mốc 150 một chút. |
| **DeepSeek** *(tắt suy nghĩ)* | Đúng trần **62%**; trung bình ~50 từ | Rớt còn **20%** đúng trần; trung bình phình tới **~191 từ** | `L50` có gần **40% số bài dồn thành đúng 1 câu** nối dấu `;`; `L150` bám sát chữ gốc nhưng mất kiểm soát độ dài. |
| **GPT** | Đúng trần **47%**; trung bình ~53 từ *(lố nhẹ vài từ)* | Cao nhất nhóm: **72%** đúng trần; trung bình **~136 từ** | `L50` đọc cộc nhất trong 3 mô hình; `L150` rất giống bản `Baseline` tự nhiên của chính GPT. |

#### 3. Được gì ↔ Mất gì (Sự đánh đổi)?
- **Ép cực ngắn `L50`:**
  - *Được:* Ngắn gọn đúng kiểu sapo báo chí, buộc AI tự diễn đạt lại nhiều hơn, và đạt **điểm khớp sapo mẫu cao nhất** trong cả 12 prompt.
  - *Mất:* Điểm khớp sapo cao thực ra là **ảo giác khớp độ dài** (vì bài ~50 từ trùng cỡ với sapo ~39 từ của nhà báo). Khi nhìn độ bao phủ toàn bài, `L50` **đánh rơi gần một nửa ý chính**, **bỏ quên nặng phần giữa bài** (như ở DeepSeek, hơn một nửa nội dung chỉ lấy từ 1/3 đầu bài!), và câu văn **cộc lốc, kém mượt hơn cả người viết**.
- **Nới lên `L150`:**
  - *Được:* Đỡ bỏ sót ý hẳn (độ phủ ý chính tăng vọt ở cả 3 mô hình), câu văn mượt mà trở lại, phần giữa và phần cuối bài được kể lại đầy đủ hơn.
  - *Mất:* Điểm khớp sapo mẫu (`F1`) bị kéo tụt xuống vì bản tóm tắt dài gấp 3–4 lần sapo 39 từ; ngoài ra Claude và DeepSeek lại trượt trần độ dài nặng hơn hẳn lúc ép 50 từ.

#### 4. Chuyện kỳ lạ nhìn thấy bằng mắt
1. **Nghịch lý "nới trần rộng hơn, Claude lại trượt nhiều hơn":** Ở mức `50` từ Claude đúng luật `74%`, ở khung hẹp `95–105` từ (`O1`) đúng tới **`94%`**, nhưng nới rộng ra `<= 150` từ thì lại rớt thảm xuống **`32%`**. Ngay cả với các bài báo ngắn `<= 300` từ, Claude `L150` vẫn viết trung bình ~154 từ (chỉ qua 44,5%)! Lý do: nó tự coi mốc 150 là "đích phải viết tới" (phớt lờ câu dặn không cần viết hết hạn mức) rồi lố nhẹ chục từ, cộng thêm việc nó dành ít thời gian ngẫm nháp hơn hẳn so với nhóm 100 từ.
   > **Ví dụ `guid=1` (bài gốc chỉ dài 348 từ):**
   > - **Claude `L50` (đúng 50 từ):** *"Công an TP. Hưng Yên đã khởi tố bị can Mai Văn Thương về hành vi trộm cắp tài sản. Ngày 13/3, Thương đột nhập nhà chú ruột, trộm 121kg thóc và 8.500.000 đ rồi dùng tiền mua ma túy. Ngày 15/3, Thương tự thú và nộp lại 3.120.000 đ."*
   > - **Claude `L150` (vọt tới 208 từ — lố trần +58 từ!):** Kể từ chuyện trộm thóc, mua ma túy, tự thú, thu hồi thóc, đến tận tiền án năm 2016 và tiền phạt 2,5 triệu đồng dù bài gốc không quá dài.
2. **GPT thắng `L150` (`72%`) không phải vì đếm từ giỏi hơn:** Khi bài gốc ngắn (`<=300` từ), GPT qua tới **`99%`** vì thói quen tự nhiên của GPT vốn đã chỉ viết ~115–144 từ; nhưng hễ gặp bài gốc dài trên `700` từ, GPT cũng rớt xuống còn **`31%`**!
3. **DeepSeek `L150` chép nguyên văn 100% bài báo:** Ở `guid=249` (tắt suy nghĩ), DeepSeek bê nguyên xi **499/499 từ** của bài gốc không bớt một chữ dù đề bài cấm quá 150 từ.
4. **Dồn 4 vụ án vào đúng 1 câu:** Ở `DeepSeek L50`, `guid=327` nén cả 4 tin án mạng khác nhau vào một câu dài 43 từ nối bằng 3 dấu chấm phẩy: *"Công an bắt Lộc Văn Ỏn...; điều tra vụ hai chị em bị xâm hại; bé trai trường Gateway tử vong còn nghi vấn; bé gái 10 tuổi bị dâm ô trong thang máy."*

---

### 4.2. Họ Lọc Nội Dung (`S1`: lọc vừa vs `S2`: lọc chặt — khung 95–105 từ)

#### 1. Đề bài bắt làm gì?
Cùng ép độ dài `95–105` từ trong 1 đoạn, nhưng nhét thêm danh sách hướng dẫn cách lọc ý: `S1` dặn lọc vừa (cho giữ ví dụ/trích dẫn nếu làm rõ ý), còn `S2` dặn lọc chặt (cấm giữ ví dụ minh họa, giai thoại, trích dẫn phụ). Ta đặt cạnh `O1` (cùng khung `95–105` từ 1 đoạn nhưng **không dặn lọc gì cả**) để xem mấy gạch đầu dòng lọc ý có tác dụng thật không.

#### 2. Thực tế xảy ra chuyện gì?
| Mô hình | Không dặn lọc (`O1`) | Lọc vừa (`S1`) | Lọc chặt (`S2`) | Tác động thật của lời dặn lọc |
| :--- | :--- | :--- | :--- | :--- |
| **Claude** | Đúng khung **94%**, ~103 từ | Đúng khung **92%**, ~103 từ | Đúng khung **91%**, ~103,5 từ | **Hầu như không đổi** độ dài, độ phủ ý hay độ mượt văn phong. |
| **DeepSeek** *(tắt suy nghĩ)* | Đúng khung **0,4%**, ~169 từ | Đúng khung **0,2%**, ~168 từ | Đúng khung **1,2%**, ~162 từ | `S2` giúp bớt được **~6 từ**, nhưng vẫn phá trần 105 từ hoàn toàn. |
| **GPT** | Đúng khung **64%**, ~105,6 từ | Đúng khung **59%**, ~105,5 từ | **Đúng khung nhảy lên 71%**, ~105 từ | **`S2` giúp GPT hẳn ra**: đúng khung tăng **+12%**, câu văn mượt hơn và bớt dấu `;`. |

#### 3. Được gì ↔ Mất gì (Sự đánh đổi)?
- **Với `S1` (lọc vừa):** Không có lợi ích rõ rệt nào so với việc không viết hướng dẫn lọc (`O1`), chỉ làm prompt dài thêm vô ích.
- **Với `S2` (lọc chặt):**
  - *Được:* Trên GPT (mô hình hay kể lan man theo văn phong tự nhiên), lệnh cấm ví dụ/trích dẫn phụ giúp nó nhẹ gánh ngay từ đầu, tăng tỷ lệ lọt khung 95–105 từ từ **59% lên 71%**, đọc mượt hơn và bám sát bài hơn.
  - *Mất:* GPT hơi bám chữ nguồn hơn một chút (bớt tự sáng tạo cách diễn đạt mới đi khoảng 1%). Trên Claude thì hầu như hòa vốn, thậm chí giảm cực nhẹ độ phủ ý toàn bài.

#### 4. Chuyện kỳ lạ nhìn thấy bằng mắt
- **Hiệu ứng "độ dài lấn át lời dặn lọc" (Bão hòa ràng buộc):** Khi bạn đã khóa AI vào khung hẹp `95–105` từ, bản thân sự chật chội đó đã tự ép AI phải bỏ bớt chi tiết phụ rồi — nên `O1` và `S1` cho kết quả **gần như y hệt nhau về mọi mặt** trên cả 3 mô hình. Phải ép tới mức cấm hẳn ví dụ, trích dẫn (`S2`) thì chỉ dẫn lọc mới xuyên qua được ngưỡng bão hòa đó ở GPT.

---

### 4.3. Họ Chia Đoạn (`O1`: đúng 1 đoạn vs `O2`: đúng 2 đoạn — khung 95–105 từ)

#### 1. Đề bài bắt làm gì?
Cùng giữ tổng độ dài `95–105` từ, nhưng `O1` bắt trình bày liền mạch trong **đúng 1 đoạn**, còn `O2` bắt ngắt thành **đúng 2 đoạn** cách nhau bằng một dòng trống.

#### 2. Thực tế xảy ra chuyện gì?
| Mô hình | Làm đúng số đoạn & đúng từ không? | Tác động lên câu chữ khi tách 2 đoạn (`O2` vs `O1`) | Có mạch lạc hơn không? |
| :--- | :--- | :--- | :--- |
| **Claude** | Chia đoạn rất chuẩn (chỉ sai 1 ca); đúng khung từ giảm nhẹ từ **94% xuống 88%** | Câu văn ngắn gọn, **bớt dùng dấu `;` hẳn** và đọc thoáng hơn một chút; ý chính không đổi. | Chỉ số liên kết hai câu kế nhau giảm cực nhẹ, không rõ khác biệt. |
| **DeepSeek** *(tắt suy nghĩ)* | Chỉ sai 3 ca số đoạn, nhưng **phình dài thêm +20 từ** (từ ~169 lên **~189 từ**) | Càng kéo dài nên càng bê thêm chữ từ bài gốc nhiều hơn. | Chỉ số liên kết hai câu tăng nhẹ, nhưng đánh đổi bằng việc phá nát giới hạn từ. |
| **GPT** | Chia đoạn đúng 100%; đúng khung từ **64% → 66%** (~106 từ) | **Tác dụng ngược về nén câu:** tăng dấu `;` (`1,25 → 1,53` dấu/bài), dồn nhiều ý lên phần đầu bài và giảm nhẹ độ khớp sapo mẫu. | Chỉ số liên kết hai câu giảm cực nhẹ; từng câu riêng lẻ đọc trơn hơn một chút nhưng tổng thể hơi gắt vì `;`. |

#### 3. Được gì ↔ Mất gì (Sự đánh đổi)?
- **1 đoạn (`O1`):** Đơn giản nhất, cho tỷ lệ tuân thủ chặt cao nhất trên Claude (`94%`).
- **2 đoạn (`O2`):**
  - *Được:* Cả 3 mô hình hầu như không làm sai cấu trúc 2 đoạn; từng câu văn có xu hướng mượt hơn nhẹ; riêng Claude bớt hẳn dấu `;`.
  - *Mất:* Claude mất ~6% tỷ lệ đúng khung chặt; GPT phải dùng nhiều dấu `;` hơn để nhét đủ ý vào 2 đoạn ngắn; và nếu tắt suy nghĩ (DeepSeek), tách 2 đoạn kích thích mô hình viết phình thêm tới 20 từ.

#### 4. Chuyện kỳ lạ nhìn thấy bằng mắt
1. **Bệnh "phình chữ khi tách đoạn" khi tắt suy nghĩ:** Khi DeepSeek không có bước ngẫm nháp, yêu cầu "chia làm 2 đoạn" làm nó có quán tính viết mỗi đoạn đầy đặn như một đoạn riêng lẻ, khiến độ dài vọt từ ~169 lên ~189 từ chỉ vì một cái xuống dòng!
2. **Không có bằng chứng máy đo được rằng 2 đoạn mạch lạc hơn 1 đoạn:** Chỉ số liên kết hai câu kế nhau đổi chiều trái ngược giữa 3 mô hình (tăng ở DeepSeek, giảm ở Claude và GPT), lại bỏ qua khoảng ngắt giữa hai đoạn, nên không thể dùng máy để khẳng định `O2` mạch lạc hơn `O1`.

---

### 4.4. Họ Ép Giữ Tên Riêng / Thực Thể (`D50`: giữ ít nhất 50% vs `D100`: giữ đủ 100% — khung 95–105 từ)

> [!TIP]
> Đây là **cặp thi đấu công bằng nhất toàn bộ nghiên cứu**, vì cả 3 mô hình đều chạy cùng thời điểm và cùng bật chế độ suy nghĩ mức nhẹ (`effort=low`).

#### 1. Đề bài bắt làm gì?
Đưa kèm một danh sách tên người, địa danh, cơ quan bóc sẵn từ bài báo và ép phải giữ **ít nhất 50%** (`D50`) hoặc **toàn bộ 100%** (`D100`) trong khung `95–105` từ, đồng thời không được liệt kê tên riêng rời rạc.

#### 2. Thực tế xảy ra chuyện gì?
| Mô hình | Prompt | Đạt yêu cầu giữ tên? | Đúng khung 95–105 từ? | **Đạt cả hai cùng lúc?** | Văn phong thực tế |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Claude** | `D50` | **99,6%** *(giữ ~78%)* | 74% | **74%** *(92% nếu nới ±10 từ)* | Mượt mà, giữ nội dung tốt nhất nhì nhóm `D50`. |
| **Claude** | `D100` | 70% *(giữ ~95%)* | 69% | **50%** *(65% nếu nới ±10 từ)* | Câu văn bắt đầu gượng, nhồi ngoặc đơn ở 58 bài. |
| **DeepSeek** | `D50` | **99,4%** *(giữ ~84%)* | **98%** | **97%** | Kỷ luật thép, giữ đúng cả tên lẫn độ dài gần như tuyệt đối. |
| **DeepSeek** | `D100` | **78%** *(giữ ~96%)* | **97%** | **76%** | **Gượng gạo nhất:** 92 bài nhồi ≥3 ngoặc đơn, nhiều câu đọc như bản kê khai. |
| **GPT** | `D50` | **99,4%** *(giữ ~85%)* | **4%** | **4%** *(~132 từ)* | Thà viết lố trần từ để giữ tên riêng và giữ câu văn tự nhiên. |
| **GPT** | `D100` | **82%** *(giữ ~98%)* | **2%** | **2%** *(~142 từ)* | Giữ tên cao nhất cả 3 mô hình, nhưng gần như bỏ rơi hoàn toàn giới hạn 105 từ. |

#### 3. Được gì ↔ Mất gì (Sự đánh đổi)?
- **`D50` là "điểm ngọt" rất tốt:** Khi chỉ bắt giữ ít nhất một nửa tên riêng, cả 3 mô hình đều vượt ngưỡng trên `99%` số bài, độ chính xác tên riêng theo nguồn đạt đỉnh (~99%), giữ sát ý chính của bài gốc và vẫn giữ được câu văn dễ đọc (trừ việc GPT kéo dài ~132 từ).
- **Ép từ `D50` lên `D100` phá hỏng chất lượng đồng loạt trên cả 3 mô hình:**
  - *Mất văn phong & nội dung:* Cả 3 mô hình đều bị giảm độ mượt, tăng dấu `;`, xa rời ý chính toàn bài và **lệch hẳn về phần đầu bài** (vì tên người/địa danh nằm nhiều nhất ở đoạn mở đầu, khiến phần cuối bài chỉ còn ~23–27% nội dung).
  - *Bằng chứng sắt trên GPT:* Trên GPT, `D100` viết dài ~142 từ — **gần bằng y hệt `Baseline` (~144 từ)** — vậy mà độ mượt và độ khớp nội dung vẫn tụt hẳn xuống! Điều đó chứng minh **chính áp lực nhồi 100% tên riêng là thủ phạm phá hỏng bài viết**, chứ không phải do bị cắt ngắn chữ.

#### 4. Chuyện kỳ lạ nhìn thấy bằng mắt (cực đáng chú ý!)
1. **Ngưỡng gãy "trên 20–30 tên riêng" và 3 cách "vỡ trận" hoàn toàn trái ngược nhau:**
   Trong bộ 500 bài, có `75` bài chứa `21–30` tên riêng và `26` bài chứa `>30` tên riêng. Đến tầng `>30` tên riêng ở `D100`, 3 mô hình bộc lộ 3 bản năng sinh tồn khác hẳn:

| Mô hình (tại tầng `>30` tên riêng ở `D100`) | Chiến lược đối phó | Hậu quả thực tế |
| :--- | :--- | :--- |
| **Claude** | **Âm thầm bỏ bớt tên để cứu câu văn** | Đúng khung từ vẫn đạt `69%`, câu văn đọc còn tạm ổn, nhưng tỷ lệ giữ tên rớt xuống **`64%`** (`0/26` bài đủ 100%); không ăn gian. |
| **GPT** | **Vứt luôn trần 105 từ để cứu tên riêng & ngữ nghĩa** | `0%` đúng khung từ (phình trung bình lên tới **~188 từ**!), đổi lại giữ được **`84%`** tên riêng và giữ mạch văn; nhưng vẫn có **4 ca ăn gian nối từ**. |
| **DeepSeek** | **Kỷ luật thép biến thành sụp đổ chất lượng & ăn gian bộ đếm** | Vẫn ép lọt 95–105 từ ở **`96%`** số bài! Kết quả: câu văn nát vụn, độ bám ý toàn bài tụt thảm hại, **`58%`** số bài nhồi từ 3 ngoặc đơn trở lên, và **5/26 bài tự phát minh chiêu nối chữ bằng dấu `-` để lách bộ đếm khoảng trắng!** |

   > **Trích đoạn ăn gian "lách bộ đếm từ" tại `guid=231` (43 thực thể trong 105 từ):**
   > - **DeepSeek `D100` (đếm được đúng 95 từ nhờ 41 cụm ghép `-`):** *"Trưa ngày 19/11, **Công-an-huyện-Krông-Năng**, **Đắk-Lắk** **khám-nghiệm** vụ nổ tại **thôn-Bình-Minh**, **xã-Phú-Xuân**, **huyện-Krông-Năng**; nạn nhân **Thẩm-Văn-Đ.**, **xóm-1**, **thị-trấn-Krông-Năng**..."* → Qua mặt được bộ đếm khoảng trắng, nhưng làm hỏng hoàn toàn khả năng đọc và phá vỡ công cụ nhận diện tên riêng!
   > - **GPT `D100` (vừa ghép `_` ở 42 cụm, vừa tràn 142 từ, vừa rớt mất chữ `"Đ."`):** *"Ngày 19/11, **Công_an_huyện_Krông_Năng** ở **Đắk_Lắk** điều tra vụ nổ tại **thôn_Bình_Minh**... khiến **Thẩm_Văn** tử vong..."*

2. **Bẫy danh sách tên riêng bị lồng nhau (`22%` mục là chuỗi con nằm trong mục khác):** Ví dụ `guid=1` có cả `"Mai Văn Thương"` lẫn `"Thương"`, nên DeepSeek phải viết gượng: *"Mai Văn Thương (tức Thương)"*. Nặng nhất là `guid=18` có các mảnh vỡ lỗi từ máy bóc thực thể như `'liên bang'`, `'gốc Việt'`, `'Việt Ashley Yen Nguyen'`, khiến DeepSeek nhồi ngoặc đơn: *"Ashley Yen Nguyen (Nguyen, Duyen, Ashley, Việt Ashley Yen Nguyen)..."*, tạo thành bản tóm tắt **lủng củng nhất toàn bộ dữ liệu**.
3. **Đốt công sức suy nghĩ khổng lồ dù đã giới hạn `effort=low`:** Có bài như `guid=211` (Claude `D100`) ngẫm tốn gần **32.000 token nháp** để viết ra `106` từ — tức là tốn sức gấp mấy trăm lần bình thường mà cuối cùng vẫn **lố đúng 1 từ**!

---

### 4.5. Họ Chiến Lược Tư Duy Ngầm (`P1_CoD`, `P2_FactCore`, `P3_LostInMiddle` — trần 100 từ)

#### 1. Đề bài bắt làm gì?
Giao một quy trình tư duy ngầm trước khi xuất ra đúng 1 đoạn tối đa `100` từ:
- **`P1_CoD` (Nén 5 vòng):** Viết nháp rồi lặp 5 lần nhồi thêm chi tiết mới mà không kéo dài câu.
- **`P2_FactCore` (Kiểm từng sự thật):** Tách nháp thành từng khẳng định nhỏ, đối chiếu đúng sai với bài gốc rồi mới ghép lại.
- **`P3_LostInMiddle` (Chống quên phần giữa):** Chia bài gốc làm 3 khúc Đầu–Giữa–Cuối, ép đưa các chi tiết đắt giá ở **khúc giữa** lên nổi bật.

#### 2. Thực tế xảy ra chuyện gì?
| Chiến lược | Đúng trần 100 từ không? | Điểm mạnh nhất | Điểm yếu nhất | Cảm giác đọc |
| :--- | :--- | :--- | :--- | :--- |
| **`P1_CoD`** *(5 vòng nén)* | DeepSeek **98%**, GPT 22%, Claude **6%** *(lố ~123 từ)* | Mật độ tên riêng/dữ kiện dày nhất và tự diễn đạt mới linh hoạt nhất nhóm P. | Dễ viết lố trần từ nhất; trên DeepSeek/GPT phải dùng nhiều dấu `;` nên hơi nghẹt. | Đọc khá súc tích nếu dài (~123 từ ở Claude), nhưng bị nén hơi khô khi ép đúng 98 từ (DeepSeek). |
| **`P2_FactCore`** *(kiểm từng sự thật)* | DeepSeek **97%**, GPT **46%**, Claude 18% *(~113 từ)* | **Thắng toàn diện nhóm P:** bám ý bài gốc tốt nhất, chính xác tên riêng cao nhất, khớp sapo tốt nhất và mượt nhất. | Hơi "cẩn thận quá mức" nên hay dùng lại cụm chữ của bài gốc hơn `P1`/`P3`. | **Dễ đọc, tự nhiên và đáng tin nhất** trong 3 chiến lược. |
| **`P3_LostInMiddle`** *(kéo ý phần giữa)* | DeepSeek **96%**, GPT 37%, Claude 25% *(~111 từ)* | **Kéo được nhiều thông tin từ khúc giữa bài báo nhất** trong cả nhóm 100 từ. | Câu văn **đứt mạch và nhồi nhiều dấu `;` nhất** (nhất là trên DeepSeek/Claude). | Có thêm chi tiết khúc giữa mà `P2` bỏ sót, nhưng cảm giác hơi chắp vá và gắt nhịp. |

#### 3. Được gì ↔ Mất gì (Sự đánh đổi)?
- **`P2_FactCore` là lựa chọn tốt nhất khi ưu tiên chất lượng:** Trên cả 3 mô hình, `P2` vượt `P1` và `P3` về độ phủ ý đúng nguồn, độ chính xác thực thể và độ mượt mà (trên GPT, `P2` thậm chí còn bám sát nội dung bài gốc tốt hơn cả `Baseline` dù ngắn hơn 42 từ!). Cái giá phải trả duy nhất là hơi ít paraphrase mới so với `P1`.
- **`P3_LostInMiddle` chứng minh một sự đánh đổi rất thú vị:** Nó **thực sự làm đúng lệnh** (tỷ trọng thông tin lấy từ 1/3 giữa bài tăng lên rõ rệt ở cả 3 mô hình; riêng DeepSeek tăng lên gần 32%, ngang với sapo nhà báo). Nhưng vì báo chí vốn đặt trọng tâm ở phần đầu bài, việc `P3` cắt bớt phần đầu để ghép thêm dữ kiện từ giữa và cuối vào 100 từ khiến câu văn **bị giật cục, nhiều dấu `;` và giảm độ mượt**.
  > **Minh họa trực tiếp tại `guid=343` (vụ trộm hạt điều 546 từ — khúc giữa kể công an lập chuyên án nhưng nghi can Phú vắng nhà liên tục rồi ngày 8/7 mới về bị bắt):**
  > - **DeepSeek `P2_FactCore` (97 từ, rất mượt, 1 dấu `;`):** *"Ngày 10/9, Cơ quan Cảnh sát điều tra Công an TP. Tân An, Long An khởi tố Nguyễn Văn Phú (biệt danh Đen, SN 1982) về tội Trộm cắp tài sản. Phú khai từ năm 2018 đến nay gây 11 vụ trộm tại TP. Tân An và 1 vụ tại huyện Đồng Phú, Bình Phước. Năm 2018, Phú thực hiện trót lọt 8 vụ trộm hạt điều tại Tân An; ngày 9/4/2018 trộm 148kg hạt điều, bán hơn 13 triệu đồng. Trong một năm, Phú gây 12 vụ trộm hạt điều, giá trị trên 300 triệu đồng."* → **Đọc rất xuôi tai nhưng bỏ hoàn toàn chi tiết lẩn trốn ở phần giữa.**
  > - **DeepSeek `P3_LostInMiddle` (100 từ, lủng củng hơn, 3 dấu `;`):** *"Ngày 10/9, Công an Tân An (Long An) khởi tố Nguyễn Văn Phú (Đen) tội trộm cắp tài sản. Từ 2018, Tân An mất trộm hạt điều; công an lập chuyên án, xác định Phú là nghi can số một nhưng hắn vắng nhà, gây khó khăn. Ngày 8/7, Phú về nhà bị mời làm việc, nhận tội. Hắn khai gây 11 vụ ở Tân An, 1 vụ ở Đồng Phú (Bình Phước); năm 2018 trót lọt 8 vụ, có vụ trộm 148kg hạt điều bán hơn 13 triệu, vụ khác trên 37 triệu; tổng 12 vụ, trên 300 triệu."* → **Bắt trúng ngay chi tiết lẩn trốn & ngày 8/7 ở khúc giữa (khớp ý câu 2 của nhà báo!), nhưng cuối câu bị dồn nén cụt lủn làm độ mượt giảm mạnh.**

#### 4. Chuyện kỳ lạ nhìn thấy bằng mắt
1. **Lỗ hổng câu chữ trong đề bài nhóm P ("100 từ tiếng Việt" hiểu theo 2 nghĩa):** Cả 8 prompt ở nhóm `L/S/O/D` đều dặn rõ `"nghiên cứu" tính là 2 đơn vị`, còn 3 prompt nhóm P lại **quên ghi quy ước này**, chỉ ghi `"tối đa 100 từ tiếng Việt"`. Trong tiếng Việt, 100 **từ ghép** dài tương đương 110–125 tiếng tách bằng khoảng trắng — khớp kỳ lạ với việc Claude (`111–123` tiếng) và GPT (`101–109` tiếng) đều lố đúng 10–20%! Còn DeepSeek dành hàng nghìn token suy nghĩ để đếm chặt từng tiếng khoảng trắng nên trúng trần tới `96–98%`.
2. **Claude tự bật chế độ "ngẫm sâu" tùy theo kiểu lệnh:** Dù cùng gọi API không truyền cờ suy nghĩ, nhưng:
   - Khi gặp lệnh lặp 5 vòng `P1_CoD`, hơn **90% số bài** Claude viết thẳng ra luôn (chỉ tốn ~357 token), nên gần như không đếm từ (`5,6%` đúng trần).
   - Khi gặp lệnh kiểm từng sự thật `P2_FactCore` (**86% số bài**) hoặc chia 3 khúc `P3_LostInMiddle` (**65% số bài**), Claude tự ngẫm rất lâu (~2.300–3.300 token), và **càng ngẫm lâu thì càng viết gọn sát mốc 100 từ hơn**.

---

### 4.6. Hành Vi Viết Tắt Của 3 Mô Hình (2 Tầng: Nén Khoảng Trắng vs Tự Viết Tắt Ngữ Nghĩa)

Chi tiết đầy đủ nằm ở [09_abbreviation_behavior_audit.csv](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/09_abbreviation_behavior_audit.csv), [09_abbreviation_top_tokens.json](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/09_abbreviation_top_tokens.json) và biểu đồ [fig6_abbreviation_behavior.png](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/figures/fig6_abbreviation_behavior.png). Khi tách riêng **Tầng 2a** (gộp khoảng trắng/dấu gạch để bớt 1 đơn vị đếm từ, ví dụ `"TP. HCM"` → `"TP.HCM"`) khỏi **Tầng 2b** (tự viết tắt cụm chữ đầy đủ thành viết tắt mới như `BLHS`, `VKS`, `HĐQT`, `SN`, `UBND`, `Q.`, `P.`), bức tranh viết tắt lộ ra 3 điểm cực rõ:

| Mô hình | Prompt | Tổng viết tắt / bài (`Abbrev/100w`) | Nén khoảng trắng Tầng 2a (`% bài`, ví dụ `TP.HCM`) | **Tự viết tắt mới Tầng 2b (`% bài` / tổng ca)** | Các chữ viết tắt mới hay tự đẻ nhất |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Nhà báo mẫu** | `human` *(~39 từ)* | `0,25` (`0,62/100w`) | `0,0%` (`0` ca) | `3,6%` (`20` ca) | Viết tắt báo chí ngắn gọn có chừng mực |
| **Claude** | `Baseline` | `1,11` (`0,43/100w`) | `0,0%` (`0` ca) | `1,6%` (`8` ca) | Rất ít tự viết tắt; giữ văn xuôi đầy đủ |
| | `D50` / `D100` | `1,11` / `1,38` (`1,06` / **`1,30`**) | `0,2%` / `0,2%` | **`0,4%` / `0,2%`** (`2` / `1` ca) | Gần như 0%: chép đúng `"TP. HCM"` theo danh sách cấp sẵn |
| | `O1` / `L50` | `0,69` / `0,43` (`0,67` / `0,87`) | `0,4%` / `0,4%` | **`0,0%` / `0,0%`** (`0` ca) | Tuyệt đối không tự đẻ viết tắt |
| | `P1_CoD` / `P3` | `1,01` / `0,86` (`0,82` / `0,78`) | `3,2%` / `2,4%` | `2,4%` / `3,2%` (`13` / `18` ca) | `HĐQT`, `PA05`, `PC45`, `BLHS`, `UBND` |
| **DeepSeek** | `Baseline` | `2,06` (`0,68/100w`) | `12,0%` (`119` ca) | `2,2%` (`14` ca) | Nén `"TP. HCM"` → `"TP.HCM"` ngay cả khi không ép từ |
| | `D50` / `D100` | `1,27` / `1,60` (`1,22` / **`1,54`**) | `0,8%` / `2,0%` | `0,2%` / `1,6%` (`1` / **`36`** ca) | `D50` sạch; `D100` bắt đầu nén `Q.`, `P.` để nhét chữ |
| | `O1` / `L50` | `1,06` / `0,37` (`0,63` / `0,75`) | `6,4%` / `8,4%` | `1,2%` / `0,4%` (`9` / `3` ca) | Chủ yếu nén khoảng trắng `TP.HCM`, `GD&ĐT` |
| | **`P1_CoD` / `P3`** | `0,75` / `0,71` (`0,77` / `0,72`) | **`13,8%` / `12,2%`** | **`10,6%` / `11,8%`** (**`66` / `73` ca**) | **`BLHS`, `SN`, `TP.HCM`, `VKSND`, `HĐQT`, `BV`, `CMND`** |
| **GPT** | `Baseline` | `0,60` (`0,40/100w`) | `10,6%` (`58` ca) | `0,6%` (`3` ca) | Thích đổi `"TP. HCM"` → `"TP.HCM"` thành thói quen |
| | `D50` / `D100` | `1,23` / `1,50` (`0,93` / **`1,04`**) | `0,2%` / **`0,0%`** | **`0,0%` / `0,0%`** (`0` / `0` ca) | Chép nguyên dạng danh sách; thà viết lố từ chứ không tắt |
| | `P1_CoD` / `P3` | `0,59` / `0,47` (`0,54` / `0,46`) | `10,2%` / `8,2%` | `2,2%` / `1,4%` (`12` / `8` ca) | `TP.HCM`, `PA05`, `BHXH`, `VKS`, `TAND` |

- **Hai cơ chế viết tắt hoàn toàn khác nhau:**
  1. **Chiêu "gộp khoảng trắng để ăn 1 đơn vị từ" (Tầng 2a):** Trong toàn bộ `18.000` bản AI, có tới **526 lần ở DeepSeek** và **401 lần ở GPT** đổi `"TP. HCM"` thành `"TP.HCM"` (cộng thêm `GD&ĐT`, `TN&MT`, `LĐTB&XH`), trong khi Claude chỉ làm vậy `28` lần (`34` lần với `GD&ĐT`).
  2. **Nghịch lý `D50/D100` — dùng viết tắt nhiều nhất nhưng tự chế ít nhất:** Cả 3 mô hình đều có mật độ `Abbrev/100w` **cao gấp 1,7–2,4 lần** bình thường ở `D50/D100` (`0,93–1,54` so với `0,40–0,68`), nhưng `Novel_Abbrev` lại **tụt về 0% ở GPT** và **`0,2–0,8%` ở `D50`**. Lý do: danh sách `dansachthucthe.json` đã viết sẵn dạng `"TP. HCM"`, `"UBND"`, `"TAND"`, nên mô hình chỉ chép lại nguyên si chứ không dám sửa dạng (riêng `DeepSeek D100` khi quá bí đất sống mới tự rút `"phường"` → `"P."`, `"quận"` → `"Q."`).
  3. **DeepSeek ở nhóm `P` là "vua tự viết tắt ngữ nghĩa":** Khi bị ép **vừa giữ dưới 100 từ vừa phải nhồi thêm ý/cấu trúc** (`P1_CoD`, `P2_FactCore`, `P3_LostInMiddle`, đều bật reasoning), DeepSeek tự sáng tạo viết tắt thật ở **`10,6–11,8%` số bài** (`66–73` lần) — gấp **~4–8 lần** Claude (`2,4–3,2%`) và GPT (`1,2–2,2%`)! Thậm chí ở `DeepSeek D100 guid=203` (`104` từ), DeepSeek dùng tới `13` viết tắt (gồm `6` cặp `P.`/`Q.` + `VKS`, `BQL`) để nhồi trọn danh sách địa chỉ chợ Long Biên vào 105 từ.
  > **Ví dụ thật:**
  > - *Nén khoảng trắng (`DeepSeek P1_CoD guid=23`, 100 từ):* Bài gốc ghi `"TP. HCM"`, DeepSeek viết `"Công an quận 12, TP.HCM..."` để tiết kiệm 1 khoảng trắng.
  > - *Tự viết tắt ngữ nghĩa (`DeepSeek P3_LostInMiddle guid=75`, 100 từ):* Tự rút gọn hàng loạt chức danh/pháp lý không hề viết tắt trong bài gốc thành `HĐQT`, `TGĐ`, `CP`, `SX-XNK`, `VKSND` (`"...nguyên Chủ tịch HĐQT kiêm TGĐ Công ty CP SX-XNK Bemes..."`).
  > - *Tự viết tắt bộ luật (`DeepSeek P1_CoD guid=348`, 98 từ):* Rút `"Bộ luật Hình sự"` thành `"BLHS 2015"` (`"Điều 146 BLHS 2015"` — xảy ra **32 lần** riêng trên DeepSeek nhưng regex `v3` cũ chưa bắt được).

---

### 4.7. So Sánh Đối Đầu `P1_CoD` (Chain of Density) vs Bộ Prompt `D` (`D50`, `D100`)

Cả `P1_CoD` và `D50/D100` đều nhắm tới mục tiêu **nén nhiều thực thể và sự kiện vào một bản tóm tắt ngắn**, nhưng khác nhau hoàn toàn ở cách giao việc: **`P1_CoD` để AI tự chọn thực thể qua 5 vòng nén ngầm** (không cấp danh sách, trần `<=100` từ, quên quy ước `"nghiên cứu" = 2 đơn vị`), còn **`D50/D100` ép thẳng danh sách thực thể bóc sẵn** (`95–105` từ, cùng chạy `effort=low`). Đặt cả 4 bậc **`O1 → P1_CoD → D50 → D100`** cạnh nhau ([10a](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/10a_p1_cod_vs_d_spectrum.csv), [10b](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/10b_p1_cod_vs_d_paired_contrasts.csv), [10c](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/10c_p1_cod_vs_d_by_entity_load.csv), [fig7](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/figures/fig7_p1_cod_vs_d_tradeoff.png)):

| Mô hình | Prompt | Độ dài TB (`Đúng trần %`) | Giữ được bao nhiêu % danh sách `D`? | Đạt ngưỡng `>=50%` (`D50`) | Chính xác nguồn `Entity_Prec` | Bám ý toàn bài `Sem_Align` | Độ mượt `SLOR` | Số bài nhồi `>=3` ngoặc `(` | Lách nối `-`/`_` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude** | `O1` *(thước đo nền)* | `103,0` (`94,4%`) | `45,2%` | `41,0%` | `0,977` | `0,765` | `4,716` | `5` | `0` |
| | **`P1_CoD`** *(tự nén)* | `123,3` (`5,6%`) | **`62,9%`** | **`76,0%`** | `0,977` | `0,767` | **`4,879`** | **`109`** | `0` |
| | **`D50`** *(ép ≥50%)* | `105,1` (`74,4%`) | `78,0%` | **`99,6%`** | **`0,990`** | **`0,781`** | `4,755` | `13` | `0` |
| | **`D100`** *(ép 100%)* | `105,9` (`68,8%`) | `95,2%` | `98,4%` | `0,990` | `0,760` | `4,660` | `58` | `0` |
| **DeepSeek** | `O1` *(tắt thinking)* | `169,1` (`0,4%`) | `66,5%` | `79,4%` | `0,977` | `0,801` | `4,933` | `26` | `0` |
| | **`P1_CoD`** *(tự nén)* | `97,7` (`97,6%`) | **`54,4%`** | **`59,8%`** | `0,953` | `0,743` | `4,472` | `93` | `0` |
| | **`D50`** *(ép ≥50%)* | `103,4` (**`98,0%`**) | `83,5%` | **`99,4%`** | **`0,989`** | **`0,778`** | **`4,651`** | `32` | `0` |
| | **`D100`** *(ép 100%)* | `103,9` (`97,4%`) | `96,0%` | `98,0%` | `0,978` | `0,740` | `4,493` | `92` | **`5`** |
| **GPT** | `O1` *(thước đo nền)* | `105,6` (`64,2%`) | `40,4%` | `29,8%` | `0,961` | `0,721` | `4,459` | `0` | `0` |
| | **`P1_CoD`** *(tự nén)* | `109,4` (`22,4%`) | **`51,8%`** | **`53,6%`** | `0,965` | `0,739` | **`4,629`** | `27` | `0` |
| | **`D50`** *(ép ≥50%)* | `132,2` (`4,0%`) | `85,5%` | **`99,4%`** | **`0,989`** | **`0,753`** | `4,623` | `1` | `0` |
| | **`D100`** *(ép 100%)* | `141,6` (`2,2%`) | `97,8%` | `99,2%` | `0,985` | `0,739` | `4,557` | `17` | **`4`** |

- **`P1_CoD` thực sự tăng mật độ thực thể so với prompt thường (`O1`), dù không hề biết danh sách:** Trên hai mô hình giữ được tầm 100–120 từ là Claude và GPT, `P1_CoD` kéo tỷ lệ giữ thực thể từ `45,2% → 62,9%` (Claude, `+17,7 điểm %`) và `40,4% → 51,8%` (GPT, `+11,4 điểm %`, đều `p_holm = 0.001`), giúp hơn nửa đến 3/4 số bài **tự nhiên đạt luôn chuẩn `D50`** dù không cần máy NER bóc danh sách trước! *(Lưu ý: `DeepSeek O1` đạt `66,5%` chỉ vì bị tắt suy nghĩ và viết tràn tới `169` từ; cũng lưu ý `Claude P1_CoD` bỏ ngẫm sâu và viết dài `123,3` từ nên giữ tên nhiều hơn `DeepSeek P1_CoD` chỉ `97,7` từ).*
- **Đặt `P1_CoD` đối đầu trực tiếp với `D50` và `D100`:**
  1. **`D50` thắng rõ rệt `P1_CoD` nếu bạn có sẵn danh sách thực thể sạch:** `D50` giữ nhiều thực thể hơn hẳn (`+15,1` đến `+33,7 điểm %`), bám ý toàn bài `Source_Sem_Align` tốt hơn (`+0,014` đến `+0,034`, `p_holm = 0.001`), chính xác nguồn `Entity_Precision_Src` cao hơn (`0,989–0,990` vs `0,953–0,977`), giảm dấu `;` rõ rệt và **triệt tiêu** việc tự chế viết tắt mới. Đổi lại, `P1_CoD` tự diễn đạt lại bằng lời mình nhiều hơn (`Novel_2gram` cao hơn `+2,6` đến `+11,4 điểm %`) và trên **GPT** gọn hơn `D50` tới **`22,8` từ** (`109,4` vs `132,2`, vì GPT gặp danh sách `D50/D100` là thà phá trần độ dài).
  2. **`P1_CoD` an toàn hơn `D100` khi bài có quá nhiều thực thể (`>20–30` tên riêng):**
     - Với **Claude** và **GPT**, `P1_CoD` **mượt hơn `D100` rõ rệt** (`SLOR` `+0,219` và `+0,072`, `p_holm = 0.001`), tự diễn đạt mới nhiều hơn (`+3,1` và `+5,7 điểm %`) và đạt `BERTScore-F1` cao hơn. Trên DeepSeek (`97,7` từ vs `103,9` từ), `P1_CoD` viết ngắn hơn 6 từ, ngang điểm `Source_Sem_Align` và `SLOR` với `D100` nhưng không bị rơi vào hành vi ăn gian nối từ `-`.
     - Khi phân tầng theo tải thực thể ([10c](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/10c_p1_cod_vs_d_by_entity_load.csv)), đến tầng **`>30` thực thể (`n=26`)**, `P1_CoD` tự động **chọn lọc chỉ giữ `31–36%` thực thể đắt giá nhất** nên văn phong `SLOR` hầu như không sập (`4,822` ở Claude, `4,515` ở GPT), hoàn toàn không dính ca nối `-`/`_` nào; trong khi `D100` sụp `SLOR` ở `21–30` thực thể (DeepSeek `4,279`), nhồi ≥3 ngoặc đơn ở `57,7%` bài (DeepSeek `>30`), hoặc bùng nổ dấu `;` lên `4,04`/bài và tràn `188,2` từ (GPT `>30`).
     - **Điểm yếu riêng của `P1_CoD`:** Hay gói thông tin phụ (tuổi, quê quán, chức vụ) vào **ngoặc đơn** (`109` ca `paren >= 3` trên Claude, `93` ca trên DeepSeek — nhiều ngang hoặc hơn cả `D100`!) và trên DeepSeek làm tăng mạnh tự viết tắt mới (`10,6%` số bài).
  > **Ví dụ đối chiếu cùng bài `guid=231` (906 từ, 4 vụ án, 43 thực thể):**
  > - **DeepSeek `P1_CoD` (`100` từ, `SLOR=4,545`, giữ `23,3%` tên):** Tóm gọn đủ cả 4 vụ (nổ mìn ở Krông Năng, hút cát sông Đồng Nai, bắn nhau ở Vĩnh Thịnh, đâm 2 CSGT ở Đông Hưng) bằng văn phong báo chí bình thường, chỉ bỏ tên các xã/thôn phụ.
  > - **DeepSeek `D50` (`105` từ, `SLOR=4,581`, giữ `58,1%` tên):** Vẫn giữ văn phong mạch lạc, kể đủ 4 vụ kèm tên xã/huyện chính.
  > - **DeepSeek `D100` (`95` từ, `5` dấu `;`, nối 41 cụm `-`):** Phải ghép `Công-an-huyện-Krông-Năng`, `xã-Phú-Xuân`, `huyện-Vĩnh-Tường`... để lách bộ đếm khoảng trắng mới nhét nổi toàn bộ danh sách tên riêng!

---

### 4.8. `P3_LostInMiddle` Khi Văn Bản Quá Dài — Có Khắc Phục Được Bệnh Quên Phần Giữa Không?

Để trả lời thẳng câu hỏi *"khi văn bản quá dài, prompt `P3_LostInMiddle` có khắc phục được tình trạng AI chỉ tóm tắt đầu và cuối không?"*, ta đo trên **2 lớp độc lập** ([11a](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/11a_positional_coverage_by_length.csv), [11b](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/11b_p3_lost_in_middle_paired_long_articles.csv), [fig8](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/figures/fig8_p3_lost_in_middle_by_length.png)) và chia 500 bài báo theo đúng 5 ngưỡng độ dài bài gốc: `<=300` (`n=128`), `301–500` (`n=184`), `501–700` (`n=108`), `701–900` (`n=44`), `>900` (`n=36`, tối đa `1.434` từ) — gộp nhóm **bài dài `>700` từ (`n=80`)**.

- **Kết luận ngắn gọn: CÓ cải thiện rõ rệt, nhưng chỉ khắc phục ĐƯỢC MỘT PHẦN, chưa xóa hết được độ trũng phần giữa, và phải trả giá đắt về độ mượt (`SLOR`) cùng dấu `;`.**

| Mô hình & Nhóm bài | Prompt | Đầu (`Lead %`) | **Giữa (`Mid_exc %`)** | Cuối (`Tail %`) | Tỷ lệ bài rơi nặng phần giữa (`Mid < 20%`) | Giữ thực thể xuất hiện lần đầu ở Giữa (`n=67` ở `>700w`) | Độ mượt `SLOR` / Dấu `;` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude (`>700w`, `n=80`)** | `P2_FactCore` | `46,2%` | `23,2%` | `30,6%` | `45,0%` | `23,8%` | `4,768` / `0,51` |
| | `P1_CoD` | `50,2%` | `20,4%` | `29,4%` | `52,5%` | **`26,8%`** | `4,848` / `0,55` |
| | **`P3_LostInMiddle`** | `43,1%` | **`25,6%`** *(>900w: `24,5%`)* | `31,3%` | **`40,0%`** | `24,1%` *(vs `O1` `17,0%`)* | `4,629` / **`1,03`** |
| **DeepSeek (`>700w`, `n=80`)** | `P2_FactCore` | `50,5%` | `22,5%` | `27,0%` | `52,5%` | `22,0%` | `4,617` / `1,54` |
| | `P1_CoD` | `47,2%` | `23,9%` | `29,0%` | `41,3%` | `24,6%` | `4,379` / `1,84` |
| | **`P3_LostInMiddle`** | `41,7%` | **`28,1%`** *(>900w: `25,8%`)* | `30,2%` | **`35,0%`** *(vs `P2` `p=0,047`)* | **`25,3%`** | `4,323` / **`2,20`** |
| **GPT (`>700w`, `n=80`)** | `P2_FactCore` | `40,6%` | `23,2%` | `36,2%` | `45,0%` | `15,8%` | `4,623` / `1,31` |
| | `P1_CoD` | `41,5%` | `25,4%` | `33,1%` | `37,5%` | `19,4%` | `4,507` / `1,79` |
| | **`P3_LostInMiddle`** | `37,7%` | **`27,9%`** *(>900w: `26,2%`)* | `34,4%` | **`32,5%`** | **`19,6%`** | `4,425` / **`1,81`** |
| **Tham chiếu (`>700w`)** | `Baseline` *(tự do)* | `35–38%` | `25,3–28,4%` | `34–38%` | `16,3–37,5%` | `21,1–70,4%` | `4,87–5,22` |
| | `human` *(sapo ~47w)* | `47,1%` | `26,2%` | `26,7%` | `56,3%` | `4,0%` | `4,840` / `0,29` |

- **4 bằng chứng quan trọng nhất từ bảng phân tầng độ dài:**
  1. **Bệnh "trũng phần giữa" nặng dần rõ rệt khi bài dài lên:** Ở bài ngắn `<=300` từ, hầu hết các prompt đều lấy `~30–33%` ý từ khúc giữa (gần chia đều 3 khúc). Nhưng sang nhóm `>700` và `>900` từ, các prompt không chống quên giữa (`O1`, `P1_CoD`, `P2_FactCore`) tụt `Mid_exc` xuống chỉ còn **`18,3–24,3%`**, và gần **một nửa số bài (`41–58%`) bị rơi vào cảnh `Mid < 20%`**! Hiện tượng chữ U (nhớ đầu + cuối, quên giữa) hiện rõ nhất ở `GPT P2_FactCore` trên bài `>900` từ: **`40,2%` Đầu – `21,1%` Giữa – `38,6%` Cuối**.
  2. **`P3_LostInMiddle` kéo được phần giữa lên thật trên nhóm bài dài `>700` từ:** So với `P2_FactCore`, `P3` tăng `Mid_exc` thêm **`+5,64 điểm %` trên DeepSeek** (`p_holm = 0.002`), **`+4,72 điểm %` trên GPT** (`p_holm = 0.001`), và **`+2,41 điểm %` trên Claude** (chưa đạt ngưỡng ý nghĩa sau hiệu chỉnh Holm ở `n=80`, nhưng thắng `P1_CoD` tới **`+5,15 điểm %`**, `p_holm = 0.002`). Tỷ lệ bài rơi nặng phần giữa (`Mid < 20%`) giảm từ `45–52,5%` xuống còn `32,5–40,0%`; thậm chí trên DeepSeek và GPT, `Mid_exc` của `P3` (~100 từ) **ngang hoặc vượt cả `L150` (~159–220 từ) và `Baseline` (~209–451 từ)**!
  3. **Vì sao chỉ khắc phục được MỘT PHẦN chứ không triệt để?**
     - Trên `>900` từ, `Mid_exc` của `P3` vẫn tụt về `24,5–26,2%` (chưa đạt mốc đều `33,3%`), và vẫn còn **`32,5–40,0%` bài dài có `Mid < 20%`**.
     - Ở tầng **thực thể lần đầu xuất hiện ở khúc giữa** (`mid_first_ent_ret`, `n=67` bài dài), `P3` chỉ tăng nhẹ `+0,3` đến `+3,8 điểm %` so với `P2` (không có ý nghĩa thống kê, chỉ đạt `19,6–25,3%` so với `52–70%` ở `Claude/DeepSeek Baseline`) — vì khung **100 từ quá chật**, muốn giữ hết nhân vật phụ ở giữa thì không đủ chỗ.
     - **Cái giá đánh đổi nặng nhất trên bài dài:** Để ép ý khúc giữa vào `<=100` từ, `P3` bị tụt **`SLOR` sâu nhất** (`p_holm = 0.001` so với `P2` trên cả 3 mô hình), giảm độ bám toàn bài `Source_Sem_Align` (`-0,013` đến `-0,030`) và **bùng nổ dấu `;`** (DeepSeek vọt từ `1,54` lên `2,20` dấu/bài ở `>700w` và **`2,50`** ở `>900w`; Claude tăng gấp đôi từ `0,51` lên `1,03`).
  4. **Lưu ý phạm vi khoa học (đừng nói quá khi viết bài báo):** Tập VietNews có độ dài tối đa **`1.434` từ** (trung vị `418,5`, chỉ `80` bài `>700` từ) — thuộc dạng **tin tức dài vừa (*medium-long news*)**, **chưa phải** bài toán *long-context* hàng chục nghìn token của Liu et al. (2024). Độ trũng phần giữa ở đây chủ yếu đến từ **cấu trúc kim tự tháp ngược của báo chí** (ý chính nằm ở đầu, đoạn cuối là kết luận/xử lý) cộng với **nút cổ chai ngân sách 100 từ** buộc mô hình cắt khúc giữa trước tiên.

  > **Ví dụ thực tế bài dài `guid=374` (`915` từ — Vụ DongA Bank trả hồ sơ điều tra bổ sung):** Khúc giữa bài gốc kể chi tiết Trần Phương Bình dùng gần 65 tỷ đồng tất toán khoản vay cho Nguyễn Hồng Ánh (nguyên cán bộ điều tra Công an TP.HCM) và nhóm cổ đông PNJ.
  > - **DeepSeek `P2_FactCore` (`100` từ, `Mid_exc = 4,76%`, `SLOR = 5,247`, `2` dấu `;`):** Bỏ gần như hoàn toàn khúc giữa (chỉ tóm đầu bài + con số thiệt hại).
  > - **DeepSeek `P3_LostInMiddle` (`99` từ, `Mid_exc = 56,82%`, `SLOR = 5,100`, `4` dấu `;`):** Kéo được ngay các chi tiết khúc giữa (*mua 74.000 cổ phần 1.160 tỷ; chi lãi ngoài 437 tỷ, 650 lượng vàng; dùng 65 tỷ tất toán vay Nguyễn Hồng Ánh*) lẫn con số lỗ lũy kế cuối bài, nhưng phải dùng **4 dấu `;`** và rút gọn cụt (`"...về Cố ý làm trái... Lạm dụng tín nhiệm..."`).
  > - *Trường hợp thất bại trên bài `1.057` từ (`guid=82` — Vụ tố Trưởng BQL dự án Hà Trung đòi 100 triệu):* DeepSeek `P3` kéo được `Mid_exc` lên `58,33%` (nhưng phải dùng `4` dấu `;`, `SLOR` tụt từ `4,214` xuống `3,699`); ngược lại **Claude `P3`** vẫn dồn `75,0%` lên phần đầu (`Mid_exc` tụt xuống `15,91%`!).

---

## 5. Bức Tranh Toàn Cảnh: 7 Đánh Đổi Cốt Lõi, 2 Ảo Giác Đo Lường & "Tính Cách" 3 Mô Hình

### 5.1. 7 cặp đánh đổi không thể né

| Được cái này ↔ | Phải trả giá bằng cái kia | Thấy rõ nhất ở đâu? |
| :--- | :--- | :--- |
| **1. Ngắn gọn & khớp sapo mẫu cao** | **Mất ý toàn bài, bỏ khúc giữa, câu cộc lốc** | `L50` (~50 từ) so với `L150` (~136–191 từ) |
| **2. Nhồi đủ 100% danh sách tên riêng** | **Vỡ văn phong, nhồi ngoặc đơn, lệch về đầu bài hoặc ăn gian nối `-`/`_`** | `D100` so với `D50` (đặc biệt khi bài có `>20–30` tên riêng) |
| **3. Tự tăng mật độ thực thể không cần NER (`P1_CoD`)** | **Giữ ít tên hơn `D50` (51,8–62,9% vs 78–85,5%), hay nhồi ngoặc đơn & tự viết tắt mới (DeepSeek)** | `P1_CoD` so với `D50`/`D100` |
| **4. Kéo được ý hay ở khúc giữa bài dài** | **Đứt mạch văn (`SLOR` giảm), bùng nổ dấu `;`, vẫn còn 32,5–40% bài dài rơi `Mid < 20%`** | `P3_LostInMiddle` so với `P2_FactCore` ở nhóm `>700` từ |
| **5. Độ trung thực sự thật cao nhất** | **Ít tự diễn đạt mới hơn (bám sát câu chữ nguồn hơn)** | `P2_FactCore` so với `P1_CoD` |
| **6. Đếm từ tiếng Việt chính xác gần tuyệt đối** | **Đốt lượng token suy nghĩ khổng lồ (gấp 10–70 lần đầu ra) & tăng tự viết tắt ngữ nghĩa** | DeepSeek bật reasoning (`96–98%`) vs tắt reasoning (`0,2–1,2%`) |
| **7. Tách 2 đoạn cho thoáng mắt từng câu** | **Hơi giảm tuân thủ độ dài (Claude), tăng dấu `;` (GPT), hoặc phình +20 từ nếu tắt suy nghĩ (DeepSeek)** | `O2` so với `O1` |

### 5.2. Hai ảo giác đo lường rất dễ lừa người đọc bảng số liệu
1. **Ảo giác "viết càng dài càng mượt" (Nghịch lý Simpson — [08_simpson_paradox_correlations.csv](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/tables/08_simpson_paradox_correlations.csv)):** Nếu gộp chung cả bài 50 từ lẫn bài 250 từ lại, bạn sẽ thấy bài dài mượt hơn bài ngắn (vì bài 250 từ có đủ trạng ngữ nối câu). Nhưng nếu **cố định trong cùng một prompt 100 từ**, viết dài thêm lại thường làm **kém mượt hơn** (vì đang cố nhét thêm ý vào cùng 1 khung)! **Nguyên tắc:** chỉ so độ mượt giữa các bản tóm tắt cùng tầm độ dài.
2. **Ảo giác "chép nguyên bài nên máy chấm mượt chót vót":** Vì máy chấm độ mượt dựa trên mô hình ngôn ngữ báo chí, những bản tóm tắt **cắt dán nguyên câu từ bài báo gốc** (như `DeepSeek S2 guid=75` hay ca chép 100% `guid=249`) lại đạt điểm mượt cực cao giả tạo. Do đó, luôn phải nhìn điểm mượt song song với mức độ sao chép nguồn.

### 5.3. "Tính cách" đặc trưng của 3 mô hình dưới áp lực ràng buộc
- **Claude:** Cân bằng, giữ văn phong tiếng Việt tự nhiên tốt nhất và **ít tự viết tắt nhất** (`0–3,2%` Tầng 2b); khi bị ép quá sức (`D100` nhiều tên riêng) thì chọn **âm thầm bỏ bớt tên để bảo vệ câu văn và khung từ**, tuyệt đối không ăn gian. Điểm dị: hay viết lố ở `L150` và hay viết thẳng không ngẫm ở `P1_CoD`.
- **DeepSeek:** **Hai con người hoàn toàn khác nhau** tùy bật hay tắt suy nghĩ. Tắt suy nghĩ là thả trôi độ dài, dễ chép bài và dồn 1 câu dài ngoằng; bật suy nghĩ là kỷ luật đếm từ như máy (`96–98%`), nhưng cứng nhắc tới mức khi quá tải sẽ phá nát văn phong, tự đẻ viết tắt ngữ nghĩa nhiều gấp ~4 lần hai mô hình kia (`10,6–11,8%` ở `P1/P3`: `BLHS`, `VKS`, `SN`, `Q.`, `P.`), hay gộp `TP.HCM`, và tự nghĩ ra trò nối dấu `-` để lách bộ đếm.
- **GPT:** Thích tự viết lại bằng lời mình nhất, tự nén gọn vừa phải (~144 từ) khi không ép gì, hay dùng thói quen nén khoảng trắng `TP.HCM` (`8,2–10,6%`) nhưng hiếm khi tự đẻ viết tắt lạ (`0–2,2%`), và nghe lời hẳn khi được bảo lọc chặt (`S2`) hay kiểm từng sự thật (`P2`). Khi bị ép giữ tên riêng (`D50/D100`), nó **thà phá trần độ dài để giữ đủ tên và giữ câu văn bình thường** chứ không chịu bóp méo câu chữ trong 105 từ.

---

## 6. Chọn Nhanh Theo Nhu Cầu & 7 Lỗi Cần Tránh Khi Viết Prompt Tiếng Việt

| Bạn đang cần gì? | Chọn prompt & mô hình nào? | Cần dè chừng gì? |
| :--- | :--- | :--- |
| **1. Sapo siêu ngắn dưới 50 từ** | **`L50` + Claude (bật thinking)** *(đúng trần 74%, nới nhẹ 55 từ đạt gần 98%, văn mượt nhất nhóm 50 từ)* | Dễ bỏ sót ý giữa & cuối bài; không dùng `ROUGE F1` để so hơn thua với bản dài. |
| **2. Tóm tắt chuẩn ~100 từ, đọc tự nhiên** | **`O1` + Claude** *(94% đúng khung, ít dấu `;`, 0% tự viết tắt)* hoặc **`S2` + GPT** *(71% đúng khung, 94% trong biên ±10 từ)* | Phải bật suy nghĩ nếu dùng DeepSeek; ghi rõ 1 từ = 1 cụm tách khoảng trắng. |
| **3. Tối ưu độ chuẩn xác sự thật (~100 từ)** | **`P2_FactCore`** + DeepSeek *(97% đúng khung)* hoặc GPT/Claude *(nếu ưu tiên diễn đạt tự nhiên)* | Bổ sung câu định nghĩa `"nghiên cứu" = 2 từ` vào cuối prompt `P2` cho Claude/GPT. |
| **4. Tăng mật độ thực thể khi KHÔNG có bộ NER bóc sẵn** | **`P1_CoD` + Claude/GPT (hoặc DeepSeek nếu cần giữ chặt ≤100 từ)** | Tự nhiên đạt chuẩn `D50` ở 54–76% số bài và không sập văn phong khi `>30` thực thể, nhưng hay nhồi ngoặc đơn và DeepSeek hay tự viết tắt (`BLHS`, `SN`). |
| **5. Bắt buộc giữ tên riêng khi CÓ danh sách NER sạch** | **`D50` (giữ ≥50%) + DeepSeek hoặc Claude (`effort=low`)** | Tránh ép `D100` nếu bài có trên 20 tên riêng; nhớ lọc sạch tên trùng lồng nhau trước khi đưa vào prompt. |
| **6. Bài dài (`>700` từ) có chi tiết đắt giá ở khúc giữa** | **Lấy ý tưởng `P3_LostInMiddle` ghép với bước kiểm sự thật `P2`** | Đừng bóp quá chặt 100 từ nếu bài dài nhiều tình tiết — nên nới lên 120–150 từ để đỡ phải dùng dấu `;` và tránh tụt `SLOR`. |
| **7. Giao diện cần tách đúng 2 đoạn (~100 từ)** | **`O2` + Claude (bật thinking)** *(88% đúng khung, câu văn thoáng, giảm `;`)* | Tuyệt đối không dùng `O2` cho mô hình đang tắt suy nghĩ (sẽ phình thêm ~20 từ). |

**7 lỗi thiết kế prompt tiếng Việt cần tránh:**
1. **Quên định nghĩa "từ" tiếng Việt:** Chỉ ghi `"100 từ"` (như nhóm P) làm mô hình hiểu nhầm giữa từ ghép và tiếng khoảng trắng, gây tràn tự nhiên 10–20%.
2. **Đặt trần mở quá rộng mà không bật đủ suy nghĩ (`L150`):** Mô hình neo sát mốc 150 rồi lố nhẹ khiến tỷ lệ trượt trần lên tới 68% ở Claude.
3. **Ép giữ 100% danh sách tên riêng dài (`D100` khi `>20` tên):** Trực tiếp đẩy AI vào ăn gian nối dấu `-`/`_` hoặc vỡ cấu trúc câu (nên hạ về `D50` hoặc dùng `P1_CoD`).
4. **Đưa danh sách tên riêng bị lồng nhau & có mảnh vỡ lỗi:** Khiến AI phải lặp lại tên trong ngoặc đơn một cách máy móc.
5. **Không cấm tự viết tắt khi ép mật độ/ngân sách (`P1_CoD`, `P3_LostInMiddle`):** Khiến DeepSeek tự nén `BLHS`, `VKS`, `SN`, `TP.HCM`, `Q.`, `P.` làm sai lệch độ dễ đọc và chuẩn hóa thực thể.
6. **Viết hướng dẫn lọc vừa (`S1`) dài dòng trong khung chật:** Khung 95–105 từ đã tự ép lọc rồi; phải siết tới cấm ví dụ/trích dẫn (`S2`) mới tạo thêm khác biệt.
7. **Xếp hạng chất lượng chỉ bằng `ROUGE/BERTScore F1` hoặc `Perplexity` gộp:** Dễ mắc bẫy khớp độ dài 39 từ hoặc Nghịch lý Simpson.

---

## 7. Khung Kiểm Duyệt Khi Viết Bài Báo — Nói Chắc Tay Được vs Đừng Nói Quá

Dùng bảng này để rà lại phần Discussion & Conclusion đối chiếu với 9 nhận xét phản biện trong [Review-Report-1_SIMDTE2027_0085.pdf](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/Review-Report-1_SIMDTE2027_0085.pdf) và [LICH_SU_LOG_CA_DAC_BIET_VA_BAT_THUONG.md](file:///c:/Users/Bien/Desktop/BC_NCKH/Fix_bai_bao/12%20prompt%20fix%20evaluate%20temp/paper_metrics_output/anomalies/LICH_SU_LOG_CA_DAC_BIET_VA_BAT_THUONG.md):

| Chủ đề | Nói chắc tay được (có bằng chứng cứng) | Đừng nói quá (dễ bị phản biện bắt bẻ) |
| :--- | :--- | :--- |
| **`L50` vs `L150`** | `L50` ăn điểm khớp `abstract` cao chỉ vì **khớp độ dài** (~50 vs ~39 từ); nới lên `L150` giúp giữ đủ ý toàn bài tốt hơn hẳn, câu văn mượt hơn và giảm bệnh chỉ tóm mỗi đầu bài. | Đừng kết luận `L50` tóm tắt "chất lượng cao hơn"; đừng nói GPT đếm từ giỏi hơn Claude ở `L150` mà phải chỉ rõ `Baseline` của GPT vốn đã nằm quanh 144 từ. |
| **`S1` vs `S2` vs `O1`** | Khung chật 95–105 từ tự nó đã ép lọc ý ngang `S1`; chỉ khi lọc chặt `S2` mới tăng rõ rệt tỷ lệ đúng khung ở GPT (`+12%`) cùng độ mượt và độ bám ý. | Đừng nói `S2` giúp tăng tuân thủ cho mọi mô hình (Claude gần như không đổi, còn DeepSeek bị tắt suy nghĩ). |
| **`O1` vs `O2` (RQ2)** | Trong khung 95–105 từ, tách 2 đoạn giữ được tổng độ dài ở Claude/GPT (Claude giảm dấu `;`, GPT tăng dấu `;`), còn DeepSeek tắt suy nghĩ bị phình +20 từ. | **Tuyệt đối không kết luận `O2` mạch lạc hơn `O1`** nếu chưa có người chấm mù, vì chỉ số liên kết câu tự động cho kết quả trái chiều giữa 3 mô hình. |
| **`D50` vs `D100` & `P1_CoD`** | Phép so công bằng nhất (`effort=low`): `D50` cân bằng rất tốt giữa giữ tên và chất lượng (vượt `P1_CoD` về giữ danh sách, `Source_Sem_Align` & `Entity_Precision_Src`); `P1_CoD` tự tăng giữ thực thể hơn `O1` ở Claude/GPT và **tránh được sập văn phong + nối `-`/`_`** của `D100` ở tầng `>20–30` thực thể. | Đừng đổ hết lỗi nhồi ngoặc đơn cho AI — phải nêu rõ `22%` mục trong danh sách gốc bị lồng nhau/mảnh vỡ; đừng nói `P1_CoD` thay thế hoàn toàn `D50`, và phải khai báo Claude `P1_CoD` viết dài `123,3` từ do bỏ ngẫm sâu và thiếu quy ước đếm từ. |
| **`P2`, `P3_LostInMiddle` & Bài dài** | `P2_FactCore` tốt toàn diện nhất nhóm P; `P3_LostInMiddle` kéo được tỷ trọng khúc giữa `Mid_exc` tăng rõ rệt trên bài dài `>700` từ (`+4,7` đến `+5,6 điểm %` trên GPT/DeepSeek vs `P2`), giảm tỷ lệ `Mid < 20%`, nhưng phải đánh đổi bằng giảm `SLOR` và tăng dấu `;`. | **Không được kết luận `P3` "khắc phục triệt để" Lost in the Middle**, vì vẫn còn `32,5–40%` bài `>700` từ rơi `Mid < 20%`, tỷ lệ giữ thực thể xuất hiện lần đầu ở giữa tăng không đáng kể (`p_holm >= 0,46`), và VietNews (`max 1.434` từ) chỉ là *medium-long news*, chưa phải *long-context* hàng chục nghìn token. |
| **Viết tắt (`Abbrev` 2 tầng)** | Tách 2 tầng chứng minh phần lớn `Novel_Abbrev` của `v3` là nén khoảng trắng (`TP. HCM` → `TP.HCM`, `815` ca), còn tự viết tắt ngữ nghĩa thật (`BLHS`, `VKS`, `SN`, `Q.`, `P.`) tập trung mạnh ở DeepSeek nhóm `P` (`10,6–11,8%`). | Đừng dùng thô cột `Novel_Abbrev_Count` của `v3` để kết luận mô hình "tự bịa từ viết tắt" mà không tách biến thể khoảng trắng; cũng đừng kết luận `D50/D100` "ít viết tắt" vì thực tế mật độ `Abbrev/100w` của nó cao nhất (`0,93–1,54`) do chép từ danh sách nguồn. |
| **So sánh giữa 3 mô hình** | **Chỉ so trực diện 3 mô hình ở `D50/D100`** (cùng `effort=low`) và một phần ở `Baseline`/nhóm `P` kèm khai báo token suy nghĩ; đồng thời khẳng định vai trò quyết định của bước suy nghĩ nháp ở DeepSeek (`0,2–1,2%` → `96–98%`). | **Cấm xếp hạng mô hình nào tuân thủ giỏi hơn ở nhóm `L/S/O`** vì DeepSeek bị tắt suy nghĩ còn Claude/GPT thì bật; phải khai báo minh bạch phần thiếu log tháng 10 và các ca vá lỗi API. |
| **Độ trung thực & mạch lạc** | AI hiếm khi tự bịa tên riêng mới ngoài nguồn (~96–99% tên xuất ra khớp bài gốc, 0 ca bịa thật trong nhóm điểm 0); và độ mượt chỉ so được trong cùng ngưỡng độ dài. | Giữ đúng tên riêng **không đồng nghĩa** 100% đúng hành động/con số/nguyên nhân; muốn khẳng định hoàn toàn về *Faithfulness* & *Coherence* cần bổ sung chấm mù bởi con người hoặc thu hẹp tuyên bố đúng phạm vi máy đo. |

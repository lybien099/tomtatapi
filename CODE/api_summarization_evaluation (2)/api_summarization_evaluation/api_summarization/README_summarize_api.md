# Web tóm tắt qua API

## Sử dụng giao diện web (không cần notebook)

Giải nén toàn bộ thư mục trước khi chạy. Máy cần **Python 3.10 trở lên**.
Nhấp đúp **`start_web.cmd`** trong thư mục này. Ứng dụng tự tạo môi trường `.venv` riêng và cài thư viện nếu chưa có,
sau đó tự mở trình duyệt tại **http://127.0.0.1:8765**. Giữ cửa sổ chạy ứng dụng mở
trong lúc sử dụng. Kết nối mạng cần thiết để cài thư viện lần đầu và gọi API.
Nếu cổng 8765 đang được dùng, ứng dụng tự chọn cổng trống và mở đúng địa chỉ.
Không cần Jupyter, notebook hoặc IDE. Nếu thiếu `.env`, ứng dụng tạo từ `.env.example`.

## Đóng gói và gửi người khác

Chạy `python share_zip.py` để tạo **`api_summarization_share.zip`** ở thư mục cha.
File ZIP chỉ chứa mã ứng dụng, tài liệu và dữ liệu mẫu, với `.env` có key trống.
Không đóng gói `.env` thật, `.venv`, cache hoặc `outputs_api`.
Gửi file ZIP này, thay vì nén toàn bộ thư mục đang sử dụng.

Người nhận: cài Python nếu chưa có → giải nén → điền `.env` → nhấp đúp `start_web.cmd`.
Xem `HUONG_DAN_CHAY.txt` để biết các bước cụ thể.

## Cấu hình API key và model trong .env

Mở file `.env` cạnh `web_app.py`, điền key và danh sách model thật mà tài khoản có quyền dùng:

```dotenv
OPENAI_API_KEY=
OPENAI_MODELS=

DEEPSEEK_API_KEY=
DEEPSEEK_MODELS=

GEMINI_API_KEY=
GEMINI_MODELS=
OPENROUTER_API_KEY=
OPENROUTER_MODELS=
```

Ví dụ cú pháp danh sách: `OPENAI_MODELS=model-a,model-b`. Thay bằng tên model thật.
Một key của nhà cung cấp dùng cho các model của nhà cung cấp đó. Web đọc trực tiếp file này,
không lấy key từ trình duyệt hoặc dùng biến môi trường hệ thống thay thế.
Provider chưa có key hoặc model sẽ bị khóa nút chạy. Đây là kiểm tra cấu hình đã điền;
tính hợp lệ của key và quyền truy cập model được kiểm tra khi gọi API.

Sau khi sửa và lưu `.env`, bấm **Nạp lại cấu hình .env** trên web, không cần khởi động lại server.
File `.env` được đưa vào `.gitignore` và không phục vụ qua HTTP; chỉ trạng thái key và
tên model được gửi cho UI.

Tất cả thao tác chạy tóm tắt thực hiện trên web:

1. Chọn OpenAI, DeepSeek, Gemini hoặc OpenRouter, rồi chọn model từ danh sách trong `.env`.
2. Tải file data và prompt dạng **JSON hoặc CSV**, hoặc bấm **Dùng mẫu D50/D100**.
3. Bấm **Kiểm tra dữ liệu** để xem số văn bản/prompt, số lượt gọi và nội dung đầu vào.
4. Bấm **Chạy tóm tắt** để bắt đầu; kết quả hiện dần ngay trên trang.
5. Bấm **Tải JSON** khi hoàn thành. File cũng được lưu trong `outputs_api` cạnh ứng dụng.

Nút **Dừng** chờ request đang chạy kết thúc rồi dừng trước request tiếp theo.
Các kết quả đã hoàn thành vẫn tải xuống được. Tải lại trang trong cùng tab sẽ khôi phục
tiến trình/kết quả của lượt hiện tại nếu server vẫn chạy. Khi server khởi động lại,
file kết quả cũ vẫn ở `outputs_api` nhưng trạng thái lượt chạy trong bộ nhớ không còn.

Ứng dụng chạy local trên máy; văn bản/prompt được gửi đến nhà cung cấp bạn chọn khi bấm chạy.
API key không được ghi vào file kết quả, log hay bộ nhớ lưu trữ của trình duyệt.
Chỉ ID của lượt chạy được lưu trong session của tab để khôi phục khi tải lại trang.

Có thể chạy thủ công trong terminal:

```powershell
python -m pip install -r requirements_web.txt
python web_app.py --open
```

Các file web: `web_app.py` (server và tiến trình), `web/index.html` (giao diện),
`web/style.css` (định dạng), `web/app.js` (thao tác UI), `start_web.cmd` (khởi động).
Web tiếp tục dùng phần xử lý API trong `api_summarizer.py`.

Mỗi lượt chạy dùng một nhà cung cấp và một model, xử lý tất cả cặp văn bản/prompt.
SDK tự thử lại tối đa hai lần cho lỗi tạm thời. Lỗi 400/401/403/404 dừng lượt chạy;
các lỗi khác được ghi nhận và tiếp tục cặp tiếp theo.

## Dữ liệu và prompt

Web nhận cả `.json` và `.csv`; có thể dùng data CSV với prompt JSON hoặc ngược lại.
CSV phải mã hóa UTF-8 (chấp nhận BOM), có hàng đầu tiên là tên cột.
Hỗ trợ dấu phân cách phẩy, chấm phẩy hoặc tab. Ô chứa dấu phân cách hoặc nhiều dòng
phải đặt trong dấu nháy kép; dấu nháy kép bên trong ô viết thành hai dấu nháy kép.

**CSV dữ liệu:** mỗi hàng là một văn bản. Cột `document` bắt buộc theo mặc định;
có thể chọn tên cột khác trong ô "Trường chứa văn bản" trên web.
Các cột `id`, `title`, `summary` là tùy chọn; giá trị CSV được giữ dưới dạng chuỗi.

```csv
id,title,document
1,Văn bản 1,"Nội dung cần tóm tắt, có dấu phẩy."
2,Văn bản 2,"Nội dung văn bản thứ hai."
```

**CSV prompt:** mỗi hàng là một prompt; cần cột `text`, cột `name` tùy chọn.
Nếu không có tên hoặc tên rỗng, ứng dụng tự đặt `p0`, `p1`, ...

```csv
name,text
ngan_gon,"Tóm tắt trong 3 câu: {document}"
chi_tiet,"Tóm tắt thành 5 gạch đầu dòng: {document}"
```

Kết quả vẫn xuất JSON như bên dưới.

`data_sample.json` và `prompts_d50_d100.json` là cặp file mẫu D50/D100.
`prompts_sample.json` là ví dụ các prompt chỉ dùng nội dung văn bản.

Data chấp nhận mảng bản ghi, một bản ghi, hoặc object có khóa `data` chứa mảng bản ghi.
Chỉ bắt buộc trường `document` là chuỗi không rỗng; đổi tên trường trong giao diện nếu cần.
Các trường dữ liệu gốc khác được giữ nguyên. Không dùng data đã có `generated_summaries`
để tránh ghi đè kết quả cũ.

Prompt chấp nhận mảng chuỗi, `{"prompts": ["..."]}`, hoặc:

```json
{"prompts": [{"name": "p0", "text": "Tóm tắt văn bản: {document}"}]}
```

Tên prompt phải duy nhất và nội dung không được rỗng. `{document}` và `{VAN_BAN_NGUON}`
đều chèn văn bản nguồn. Nếu mẫu không có hai biến này, văn bản được nối vào cuối.

### Danh sách thực thể D50/D100

Khi mẫu có `{DANH_SACH_THUC_THE}`, mỗi bản ghi cần một `guid` (hoặc `id`) duy nhất
và `reference_entities` là mảng tên thực thể không rỗng. Chuẩn bị một mục cho mỗi
thực thể, kể cả khi thực thể có nhiều bí danh. Ví dụ CSV:

```csv
guid,document,reference_entities
VB001,PTIT phối hợp với VNPT tổ chức hội thảo tại Hà Nội.,"[""PTIT"",""VNPT"",""Hà Nội""]"
```

Với JSON, đặt `reference_entities` trực tiếp như trong `data_sample.json`, hoặc bấm
**Tải danh sách thực thể** để chọn tệp JSON/CSV riêng. Mỗi dòng trong tệp riêng cần
`guid` (hoặc `id`) và `reference_entities`. Thứ tự hai tệp có thể khác nhau. Khi dùng
tệp riêng, mỗi văn bản phải có một GUID khớp và web dùng danh sách từ tệp riêng.
Bấm **Bỏ tệp** để quay lại dùng danh sách có sẵn trong tệp văn bản.
Bấm **Kiểm tra dữ liệu** để mở bản xem trước của tối đa ba văn bản. Lỗi về GUID hoặc
danh sách được phát hiện trước khi gọi API. Tệp `prompts_d50_d100.json` chạy riêng hai
điều kiện thực thể. Sau khi chạy, đối tượng `request` trong mỗi phần tử tương ứng của
`generated_summaries` lưu `guid`, `reference_entities`, `entity_target_percent`,
`minimum_entities` và `user_prompt` đã gửi. Dùng `request.reference_entities` của
chính kết quả cần chấm làm danh sách tham chiếu.

## JSON đầu ra

```json
{
  "run": {"provider": "gemini", "model": "ten-model", "status": "completed"},
  "data": [
    {
      "id": "1",
      "document": "Văn bản nguồn...",
      "generated_summaries": [
        {"prompt_name": "p0", "summary": "Bản tóm tắt...", "status": "success"}
      ]
    }
  ]
}
```

Ví dụ trên lược bỏ metadata khác. File thực tế ghi toàn bộ prompt, thời gian UTC,
số lượt đã thực hiện, trạng thái kết quả, lý do kết thúc và token usage khi API cung cấp.
Kết quả bị cắt không được tính là thành công. API key không được ghi vào file hoặc log ứng dụng.
File được lưu sau mỗi request và cập nhật trạng thái khi dừng lượt chạy trên web.
Khởi động lại lượt chạy tạo file mới và gọi lại tất cả cặp, không tự tiếp tục lượt cũ.

Chưa nối đầu ra JSON này vào các cell đánh giá CSV của `load.ipynb`.
Gọi API thật gửi văn bản/prompt tới nhà cung cấp đã chọn và có thể phát sinh phí.

## Tài liệu API

- [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat)
- [DeepSeek API](https://api-docs.deepseek.com/guides/harness)
- [Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai)

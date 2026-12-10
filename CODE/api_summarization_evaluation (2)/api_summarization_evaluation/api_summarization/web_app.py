"""Web UI local. Chạy: python web_app.py --open"""
from __future__ import annotations

import argparse
import copy
import json
import socket
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from api_summarizer import (
    ENTITY_FIELD, ENTITY_PLACEHOLDER, PROVIDERS, build_prompt_request, import_file, make_client,
    merge_entity_data, parse_data, parse_prompts, prepare_entity_inputs, record_guid, run_summaries,
)
from env_config import ENV_PATH, public_provider_configs, read_provider_configs

ROOT = Path(__file__).resolve().parent
MAX_BODY = 25 * 1024 * 1024


class Jobs:
    def __init__(self, output_dir=None, env_path=ENV_PATH):
        self.output_dir = Path(output_dir or ROOT / "outputs_api")
        self.env_path = Path(env_path)
        self.items = {}
        self.lock = threading.Lock()

    def start(self, payload):
        records, prompts, field = validate_payload(payload)
        provider = payload.get("provider")
        model = payload.get("model", "")
        if not isinstance(provider, str) or provider not in PROVIDERS or not isinstance(model, str) or not model.strip():
            raise ValueError("Chọn nhà cung cấp và model.")
        config = read_provider_configs(self.env_path)[provider]
        key = config["api_key"]
        if not key:
            raise ValueError(f"Chưa có {PROVIDERS[provider]['env']} trong .env.")
        if model.strip() not in config["models"]:
            raise ValueError("Model chưa được cấu hình trong .env. Nạp lại cấu hình rồi chọn model.")
        with self.lock:
            if any(item["state"]["status"] in {"running", "cancelling"} for item in self.items.values()):
                raise ValueError("Một lượt đang chạy. Hãy đợi hoàn thành hoặc dừng trước khi bắt đầu lượt mới.")
            client = make_client(provider, key)
            key = ""
            job_id = uuid4().hex
            path = self.output_dir / f"summaries_{provider}_{datetime.now():%Y%m%d_%H%M%S}_{job_id[:8]}.json"
            state = {
                "id": job_id, "status": "running", "provider": provider, "model": model.strip(),
                "total": len(records) * len(prompts), "done": 0, "success": 0, "errors": 0,
                "results": [], "message": "Đang bắt đầu…", "download_ready": False,
            }
            item = {"state": state, "path": path, "stop": threading.Event()}
            self.items[job_id] = item
        thread = threading.Thread(
            target=self.work, args=(item, client, records, prompts, field,
                                   str(payload.get("data_filename", "data.json")),
                                   str(payload.get("prompt_filename", "prompts.json"))), daemon=True,
        )
        thread.start()
        return job_id

    def work(self, item, client, records, prompts, field, data_name, prompt_name):
        state = item["state"]

        def progress(done, total, row_index, entry):
            with self.lock:
                state["done"] = done
                state["success" if entry["status"] == "success" else "errors"] += 1
                display_entry = {key: value for key, value in entry.items() if key != "request"}
                state["results"].append({"row": row_index, "title": str(records[row_index - 1].get("title", "")), **copy.deepcopy(display_entry)})
                state["message"] = f"Văn bản {row_index} · {entry['prompt_name']}"

        try:
            result = run_summaries(
                records, prompts, client=client, provider=state["provider"], model=state["model"],
                output_path=item["path"], document_field=field, data_filename=data_name,
                prompt_filename=prompt_name, progress=progress, should_stop=item["stop"].is_set,
            )
            with self.lock:
                state["status"] = result["run"]["status"]
                state["message"] = {
                    "completed": "Đã hoàn thành tất cả bản tóm tắt.",
                    "completed_with_errors": "Đã hoàn thành; một số kết quả có lỗi hoặc chưa đầy đủ.",
                    "cancelled": "Đã dừng. Các kết quả đã hoàn thành được giữ lại.",
                    "failed": "Đã dừng do lỗi API. Kiểm tra key, tên model và quyền truy cập.",
                }.get(state["status"], "Lượt chạy kết thúc.")
        except Exception:
            with self.lock:
                state["status"] = "failed"
                state["message"] = "Không thể hoàn tất. Kiểm tra kết nối và quyền ghi thư mục outputs_api."
        finally:
            try:
                client.close()
            finally:
                with self.lock:
                    state["download_ready"] = item["path"].is_file()

    def snapshot(self, job_id):
        with self.lock:
            return copy.deepcopy(self.items[job_id]["state"])

    def cancel(self, job_id):
        with self.lock:
            item = self.items[job_id]
            if item["state"]["status"] in {"running", "cancelling"}:
                item["stop"].set()
                item["state"]["status"] = "cancelling"
                item["state"]["message"] = "Đang dừng; chờ request hiện tại kết thúc."


def validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Dữ liệu gửi lên phải là object JSON.")
    field = payload.get("document_field", "document")
    if not isinstance(field, str) or not field.strip():
        raise ValueError("Tên trường văn bản không được rỗng.")
    field = field.strip()
    records = parse_data(json.dumps(payload.get("data"), ensure_ascii=False), field)
    prompts = parse_prompts(json.dumps(payload.get("prompts"), ensure_ascii=False))
    if payload.get("entity_data") is not None:
        merge_entity_data(records, payload["entity_data"])
    prepare_entity_inputs(records, prompts)
    return records, prompts, field


def preview_payload(records, prompts, field):
    entity_prompts = [prompt for prompt in prompts if ENTITY_PLACEHOLDER in prompt["text"]]
    preview = []
    for index, row in enumerate(records[:3], 1):
        rendered = [
            {"name": prompt["name"], **build_prompt_request(prompt, row, field)}
            for prompt in entity_prompts
        ]
        preview.append({
            "row": index,
            "guid": record_guid(row),
            "title": str(row.get("title", f"Văn bản {index}")),
            "text": row[field][:500],
            "rendered_prompts": rendered,
        })
    return {
        "documents": len(records), "prompts": len(prompts),
        "requests": len(records) * len(prompts), "document_field": field,
        "preview": preview, "prompt_preview": prompts,
    }


def create_server(port=8765, jobs=None):
    jobs = jobs or Jobs()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Không ghi URL/request, key hoặc văn bản đầu vào ra terminal.

        def allowed(self):
            host = self.headers.get("Host", "")
            allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if host not in allowed_hosts:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin in {f"http://{h}" for h in allowed_hosts}

        def send(self, code, body, content_type="application/json; charset=utf-8", filename=None):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.allowed():
                self.send(403, {"error": "Chỉ truy cập từ giao diện local."})
                return
            path = urlsplit(self.path).path
            static = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/style.css": ("style.css", "text/css; charset=utf-8")}
            if path in static:
                name, mime = static[path]
                self.send(200, (ROOT / "web" / name).read_bytes(), mime)
            elif path == "/api/config":
                try:
                    self.send(200, {"providers": public_provider_configs(jobs.env_path)})
                except (OSError, UnicodeError):
                    self.send(500, {"error": "Không đọc được .env. Kiểm tra quyền đọc và mã hóa UTF-8."})
            elif path == "/api/samples":
                self.send(200, {
                    "data": json.loads((ROOT / "data_sample.json").read_text(encoding="utf-8")),
                    "prompts": json.loads((ROOT / "prompts_d50_d100.json").read_text(encoding="utf-8")),
                })
            elif path.startswith("/api/jobs/"):
                parts = path.strip("/").split("/")
                try:
                    if len(parts) == 3:
                        self.send(200, jobs.snapshot(parts[2]))
                    elif len(parts) == 4 and parts[3] == "download":
                        item = jobs.items[parts[2]]
                        if not item["path"].is_file():
                            self.send(404, {"error": "Chưa có file kết quả."})
                        else:
                            self.send(200, item["path"].read_bytes(), filename=item["path"].name)
                    else:
                        self.send(404, {"error": "Không tìm thấy."})
                except KeyError:
                    self.send(404, {"error": "Không tìm thấy lượt chạy. Có thể server đã khởi động lại; file cũ vẫn ở outputs_api."})
            else:
                self.send(404, {"error": "Không tìm thấy."})

        def do_POST(self):
            if not self.allowed():
                self.send(403, {"error": "Chỉ nhận thao tác từ giao diện local."})
                return
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                self.send(415, {"error": "Yêu cầu application/json."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY:
                    raise ValueError("Dung lượng dữ liệu và prompt phải nhỏ hơn 25 MB.")
                payload = json.loads(self.rfile.read(length))
                path = urlsplit(self.path).path
                if path == "/api/import":
                    if not isinstance(payload, dict) or not isinstance(payload.get("content"), str) or not isinstance(payload.get("filename"), str):
                        raise ValueError("Thông tin file tải lên không hợp lệ.")
                    parsed = import_file(payload["content"], payload["filename"], payload.get("kind"))
                    self.send(200, {"parsed": parsed})
                elif path == "/api/validate":
                    records, prompts, field = validate_payload(payload)
                    self.send(200, preview_payload(records, prompts, field))
                elif path == "/api/jobs":
                    self.send(202, {"id": jobs.start(payload)})
                elif path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    parts = path.strip("/").split("/")
                    if len(parts) != 4:
                        raise KeyError()
                    jobs.cancel(parts[2])
                    self.send(200, {"ok": True})
                else:
                    self.send(404, {"error": "Không tìm thấy."})
            except (ValueError, UnicodeError) as exc:
                # Parser lỗi JSON có thể chứa vị trí, không chứa key hoặc toàn bộ request.
                self.send(400, {"error": str(exc) if not isinstance(exc, json.JSONDecodeError) else "File JSON không hợp lệ."})
            except KeyError:
                self.send(404, {"error": "Không tìm thấy lượt chạy."})
            except ImportError:
                self.send(500, {"error": "Thiếu thư viện openai. Mở ứng dụng bằng start_web.cmd để cài."})
            except Exception:
                self.send(500, {"error": "Không thể xử lý yêu cầu. Kiểm tra cấu hình và kết nối."})

    class LocalServer(ThreadingHTTPServer):
        allow_reuse_address = False

        def server_bind(self):
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

    return LocalServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        server = create_server(args.port)
    except OSError:
        try:
            server = create_server(0)
            print(f"Cong {args.port} ban; ung dung dung cong {server.server_port}.")
        except OSError:
            print("Khong mo duoc server local. Kiem tra quyen chay ung dung.")
            raise SystemExit(1)
    print(f"Mo giao dien: http://127.0.0.1:{server.server_port} | Ctrl+C de tat server.")
    if args.open:
        threading.Timer(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{server.server_port}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

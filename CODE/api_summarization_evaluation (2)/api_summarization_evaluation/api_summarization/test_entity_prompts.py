import csv
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from api_summarizer import import_file, make_client, render_prompt, run_summaries
from web_app import Jobs, create_server, validate_payload


class EntityPromptTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent
        self.records = json.loads((root / "data_sample.json").read_text(encoding="utf-8"))
        self.templates = json.loads((root / "prompts_d50_d100.json").read_text(encoding="utf-8"))["prompts"]

    def test_csv_parses_entities_as_a_list(self):
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["guid", "article", "reference_entities"])
        writer.writerow(["007", "Nguồn, có dấu.", '["Hà Nội", "PTIT"]'])
        records = import_file(output.getvalue(), "study.csv", "data")
        parsed, _, field = validate_payload({
            "data": records, "prompts": self.templates, "document_field": "article",
        })
        self.assertEqual(field, "article")
        self.assertEqual(parsed[0]["guid"], "007")
        self.assertEqual(parsed[0]["reference_entities"], ["Hà Nội", "PTIT"])

    def test_invalid_data_stops_the_entire_run_before_any_call(self):
        for replacement, expected in (
            ({"reference_entities": None}, "danh sách tên thực thể không rỗng"),
            ({"reference_entities": []}, "danh sách tên thực thể không rỗng"),
            ({"reference_entities": '["Hà Nội",]'}, "mảng JSON hợp lệ"),
            ({"reference_entities": [42]}, "thực thể thứ 1"),
            ({"reference_entities": ["Hà Nội", " ha\u0300   nô\u0323i "]}, "trùng với một mục"),
            ({"guid": "VB001"}, "GUID bị trùng"),
            ({"guid": ""}, "cần 'guid' hoặc 'id'"),
        ):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as directory:
                client = Mock()
                path = Path(directory) / "result.json"
                records = [self.records[0], {**self.records[1], **replacement}]
                with self.assertRaisesRegex(ValueError, expected):
                    run_summaries(records, self.templates, client=client, provider="openai",
                                  model="stub-model", output_path=path)
                client.chat.completions.create.assert_not_called()
                self.assertFalse(path.exists())

    def test_d50_requires_the_entity_placeholder(self):
        with self.assertRaisesRegex(ValueError, "DANH_SACH_THUC_THE"):
            validate_payload({"data": self.records, "prompts": [{"name": "D50", "text": "{document}"}]})

    def test_separate_upload_reports_missing_and_duplicate_guids(self):
        payload = {"data": self.records, "prompts": self.templates}
        first = {"guid": "VB001", "reference_entities": ["PTIT"]}
        with self.assertRaisesRegex(ValueError, "VB002"):
            validate_payload({**payload, "entity_data": [first]})
        with self.assertRaisesRegex(ValueError, "VB001.*trùng"):
            validate_payload({**payload, "entity_data": [first, first]})

    def test_render_only_substitutes_the_original_template(self):
        template = '{"config": 1}\n{VAN_BAN_NGUON}\n{DANH_SACH_THUC_THE}'
        text = render_prompt(template, "Gốc {DANH_SACH_THUC_THE}", ["Tên {document}"])
        self.assertEqual(text, '{"config": 1}\nGốc {DANH_SACH_THUC_THE}\n1. Tên {document}')

    def test_document_only_prompts_keep_existing_behavior(self):
        self.assertEqual(render_prompt("Nguồn {document}", "bài"), "Nguồn bài")
        self.assertEqual(render_prompt("Tóm tắt", "bài"), "Tóm tắt\n\nVăn bản cần tóm tắt:\nbài")
        records, _, _ = validate_payload({"data": {"document": "bài"}, "prompts": ["{document}"]})
        self.assertEqual(records, [{"document": "bài"}])

    def test_openrouter_http_path_saves_text_usage_and_entity_list(self):
        client = make_client("openrouter", "test-fixture")
        completion = {"choices": [{"message": {"content": "PTIT tổ chức hội thảo."},
                                   "finish_reason": "stop"}], "usage": {"total_tokens": 12}}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            client.opener, "open", side_effect=lambda *a, **k: io.BytesIO(json.dumps(completion).encode()),
        ) as send:
            output = run_summaries(self.records[:1], self.templates[:1], client=client, provider="openrouter",
                                   model="openai/gpt-6-luna", output_path=Path(directory) / "result.json")
        request = send.call_args.args[0]
        result = output["data"][0]["generated_summaries"][0]
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(json.loads(request.data)["messages"][1]["content"], result["request"]["user_prompt"])
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["usage"], {"total_tokens": 12})

    def test_openrouter_relay_error_stops_after_first_request(self):
        client = make_client("openrouter", "test-fixture")
        body = io.BytesIO(b'{"error":{"code":400,"message":"Request path cannot be relayed"}}')
        error = HTTPError(client.url, 400, "Bad Request", None, body)
        with tempfile.TemporaryDirectory() as directory, patch.object(client.opener, "open", side_effect=error) as send:
            output = run_summaries(self.records, self.templates, client=client, provider="openrouter",
                                   model="openai/gpt-6-luna", output_path=Path(directory) / "result.json")
        send.assert_called_once()
        self.assertEqual(output["run"]["status"], "failed")
        info = output["data"][0]["generated_summaries"][0]["error"]
        self.assertEqual(info["http_status"], 400)
        self.assertIn("Request path cannot be relayed", info["message"])

    def test_web_job_sends_exact_preview_and_exports_the_reference_list(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Tóm tắt mẫu."), finish_reason="stop")],
            usage=None,
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch("web_app.read_provider_configs", return_value={
                    "openai": {"api_key": "test-fixture", "models": ["stub-model"]},
                }), patch("web_app.make_client", return_value=client):
            jobs = Jobs(output_dir=directory)
            with create_server(0, jobs) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    self.check_web_job(server.server_port, client)
                finally:
                    server.shutdown()
                    thread.join(timeout=5)

    def check_web_job(self, port, client):
        def request(path, payload=None):
            body = None if payload is None else json.dumps(payload).encode("utf-8")
            url = f"http://127.0.0.1:{port}{path}"
            with urlopen(Request(url, data=body, headers={"Content-Type": "application/json"}), timeout=5) as response:
                return json.load(response)

        sample = request("/api/samples")
        records = [{key: value for key, value in row.items() if key != "reference_entities"}
                   for row in sample["data"]]
        entities = [{"guid": row["guid"], "reference_entities": row["reference_entities"]}
                    for row in reversed(sample["data"])]
        payload = {**sample, "data": records, "entity_data": entities, "provider": "openai", "model": "stub-model"}
        invalid = {**payload, "entity_data": entities[1:]}
        for endpoint in ("/api/validate", "/api/jobs"):
            with self.assertRaises(HTTPError) as error:
                request(endpoint, invalid)
            with error.exception as response:
                self.assertEqual(response.code, 400)
                self.assertIn("VB002", json.load(response)["error"])
        client.chat.completions.create.assert_not_called()

        preview = request("/api/validate", payload)
        self.assertEqual(preview["requests"], 4)
        client.chat.completions.create.assert_not_called()
        job = request("/api/jobs", payload)
        path = "/api/jobs/" + job["id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = request(path)
            if state["download_ready"]:
                break
            time.sleep(0.03)
        self.assertTrue(state["download_ready"], state)
        self.assertEqual(state["status"], "completed")
        self.assertNotIn("request", state["results"][0])
        saved = request(path + "/download")
        self.assertNotIn("test-fixture", json.dumps(saved))

        calls = iter(client.chat.completions.create.call_args_list)
        for row, row_preview, minimums in zip(saved["data"], preview["preview"], ((2, 3), (1, 2))):
            for prediction, rendered, minimum in zip(row["generated_summaries"], row_preview["rendered_prompts"], minimums):
                call = next(calls)
                recorded = prediction["request"]
                text = call.kwargs["messages"][1]["content"]
                self.assertEqual(recorded, {key: value for key, value in rendered.items() if key != "name"})
                self.assertEqual(recorded["user_prompt"], text)
                self.assertEqual(recorded["guid"], row["guid"])
                self.assertEqual(recorded["reference_entities"], row["reference_entities"])
                self.assertEqual(recorded["minimum_entities"], minimum)
                self.assertEqual(text.count(row["document"]), 1)
                self.assertIn("\n".join(f"{i}. {name}" for i, name in enumerate(row["reference_entities"], 1)), text)
                self.assertNotIn("{DANH_SACH_THUC_THE}", text)
                self.assertNotIn("{VAN_BAN_NGUON}", text)
        self.assertEqual(client.chat.completions.create.call_count, 4)


if __name__ == "__main__":
    unittest.main()

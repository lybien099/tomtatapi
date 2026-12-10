import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

import run_anthropic_batch as rab
from env_config import public_provider_configs, read_provider_configs


class FakeResponse:
    def __init__(self, status_code=200, json_data=None, text=""):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request("GET", "https://api.anthropic.com/test")
            resp = httpx.Response(self.status_code, request=req, text=self.text)
            raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=req, response=resp)


class AnthropicBatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent
        self.prompts_path = self.root / "prompts_d50_d100.json"

    def test_anthropic_registered_in_env_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("ANTHROPIC_API_KEY=sk-test\nANTHROPIC_MODELS=claude-haiku-5-5\n", encoding="utf-8")
            cfg = read_provider_configs(env_file)
            pub = public_provider_configs(env_file)
            self.assertEqual(cfg["anthropic"]["api_key"], "sk-test")
            self.assertEqual(cfg["anthropic"]["models"], ["claude-haiku-5-5"])
            self.assertTrue(pub["anthropic"]["ready"])

    def test_load_and_prepare_merges_csv_with_entities_and_preserves_abstract(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "data.csv"
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["guid", "title", "abstract", "document"])
            writer.writerow(["10", "Tiêu đề 10", "Tóm tắt chuẩn 10.", "Văn bản nguồn PTIT tại Hà Nội."])
            csv_path.write_text(buf.getvalue(), encoding="utf-8-sig")

            ent_path = tmp_dir / "entities.json"
            ent_path.write_text(
                json.dumps([{"guid": "10", "reference_entities": ["PTIT", "Hà Nội"]}], ensure_ascii=False),
                encoding="utf-8",
            )

            records, prompts, ent_name = rab.load_and_prepare_inputs(
                csv_path, self.prompts_path, ent_path, "document"
            )
            self.assertEqual(ent_name, "entities.json")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["title"], "Tiêu đề 10")
            self.assertEqual(records[0]["abstract"], "Tóm tắt chuẩn 10.")
            self.assertEqual(records[0]["reference_entities"], ["PTIT", "Hà Nội"])
            self.assertEqual([p["name"] for p in prompts], ["D50", "D100"])

    def test_build_message_params_thinking_and_temperature_validation(self):
        adaptive = rab.build_message_params("claude-haiku-5-5", 32768, "prompt")
        self.assertNotIn("thinking", adaptive)
        self.assertNotIn("temperature", adaptive)

        disabled = rab.build_message_params(
            "claude-haiku-5-5", 8192, "prompt", thinking_mode="disabled", temperature=0.0
        )
        self.assertEqual(disabled["thinking"], {"type": "disabled"})
        self.assertEqual(disabled["temperature"], 0.0)

        low_effort = rab.build_message_params("claude-haiku-5-5", 32768, "prompt", effort="low")
        self.assertEqual(low_effort["output_config"], {"effort": "low"})

        with self.assertRaisesRegex(ValueError, "xhigh/max"):
            rab.build_message_params("claude-haiku-5-5", 8192, "prompt", thinking_mode="disabled", effort="max")

        with self.assertRaisesRegex(ValueError, "temperature"):
            rab.build_message_params(
                "claude-haiku-5-5", 8192, "prompt", thinking_mode="enabled", thinking_budget=2048, temperature=0.0
            )

    def test_dry_run_does_not_call_api_or_write_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            env_file = tmp_dir / ".env"
            env_file.write_text("ANTHROPIC_MODELS=claude-haiku-5-5\n", encoding="utf-8")
            out_path = tmp_dir / "out.json"
            with patch.object(rab, "ENV_PATH", env_file), patch("httpx.Client") as client_cls:
                rab.main([
                    "--data", str(self.root / "data_sample.json"),
                    "--entity-data", "",
                    "--prompts", str(self.prompts_path),
                    "--output", str(out_path),
                    "--dry-run",
                ])
            client_cls.assert_not_called()
            self.assertFalse(out_path.exists())

    def test_batch_submit_poll_retry_and_resume_output_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            env_file = tmp_dir / ".env"
            env_file.write_text("ANTHROPIC_API_KEY=sk-test\nANTHROPIC_MODELS=claude-haiku-5-5\n", encoding="utf-8")

            csv_path = tmp_dir / "docs.csv"
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["guid", "title", "abstract", "document"])
            writer.writerow(["VB1", "Tin 1", "Tóm tắt người 1", "PTIT và VNPT hợp tác tại Hà Nội."])
            csv_path.write_text(buf.getvalue(), encoding="utf-8-sig")

            ent_path = tmp_dir / "entities.json"
            ent_path.write_text(
                json.dumps([{"guid": "VB1", "reference_entities": ["PTIT", "VNPT", "Hà Nội"]}], ensure_ascii=False),
                encoding="utf-8",
            )
            out_path = tmp_dir / "d50_d100_claude_batch.json"

            jsonl_results = "\n".join([
                json.dumps({
                    "custom_id": "d0_D50",
                    "result": {
                        "type": "succeeded",
                        "message": {
                            "content": [{"type": "text", "text": "PTIT và VNPT hợp tác tại Hà Nội."}],
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 100, "output_tokens": 25},
                        },
                    },
                }),
                json.dumps({
                    "custom_id": "d0_D100",
                    "result": {
                        "type": "succeeded",
                        "message": {
                            "content": [{"type": "text", "text": "Bị cắt"}],
                            "stop_reason": "max_tokens",
                            "usage": {"input_tokens": 100, "output_tokens": 32768},
                        },
                    },
                }),
            ])

            post_calls = []

            class FakeClient:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def post(self, url, headers=None, json=None, timeout=None):
                    post_calls.append((url, json))
                    if url == rab.ANTHROPIC_BATCH_URL:
                        return FakeResponse(200, {"id": "msgbatch_test_1", "processing_status": "in_progress"})
                    if url == rab.ANTHROPIC_MSG_URL:
                        return FakeResponse(200, {
                            "content": [{"type": "text", "text": "PTIT, VNPT hợp tác đầy đủ tại Hà Nội."}],
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 105, "output_tokens": 30},
                        })
                    raise AssertionError(f"Unexpected POST url: {url}")

                def get(self, url, headers=None, timeout=None):
                    if url == f"{rab.ANTHROPIC_BATCH_URL}/msgbatch_test_1":
                        return FakeResponse(200, {
                            "id": "msgbatch_test_1",
                            "processing_status": "ended",
                            "request_counts": {"succeeded": 2},
                            "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_test_1/results",
                        })
                    if url == "https://api.anthropic.com/v1/messages/batches/msgbatch_test_1/results":
                        return FakeResponse(200, text=jsonl_results)
                    raise AssertionError(f"Unexpected GET url: {url}")

            with patch.object(rab, "ENV_PATH", env_file), patch("httpx.Client", FakeClient):
                rab.main([
                    "--data", str(csv_path),
                    "--entity-data", str(ent_path),
                    "--prompts", str(self.prompts_path),
                    "--output", str(out_path),
                    "--poll-seconds", "0",
                ])

            self.assertEqual(len(post_calls), 2)
            batch_req_payload = post_calls[0][1]
            self.assertEqual(len(batch_req_payload["requests"]), 2)
            self.assertEqual(batch_req_payload["requests"][0]["params"]["model"], "claude-haiku-5-5")
            self.assertEqual(post_calls[1][1]["max_tokens"], 65536)

            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["run"]["provider"], "anthropic_batch")
            self.assertEqual(saved["run"]["successful_requests"], 2)
            self.assertEqual(saved["run"]["batch_history"][0]["retried_length"], 1)
            self.assertAlmostEqual(saved["run"]["batch_history"][0]["batch_est_usd"], 0.000024, places=6)

            row = saved["data"][0]
            self.assertEqual(row["title"], "Tin 1")
            self.assertEqual(row["abstract"], "Tóm tắt người 1")
            self.assertEqual(row["reference_entities"], ["PTIT", "VNPT", "Hà Nội"])

            d50, d100 = row["generated_summaries"]
            self.assertEqual(d50["prompt_name"], "D50")
            self.assertEqual(d50["status"], "success")
            self.assertEqual(d50["request"]["minimum_entities"], 2)
            self.assertEqual(d100["prompt_name"], "D100")
            self.assertEqual(d100["status"], "success")
            self.assertEqual(d100["summary"], "PTIT, VNPT hợp tác đầy đủ tại Hà Nội.")
            self.assertEqual(d100["request"]["minimum_entities"], 3)

            state_file = out_path.with_suffix(".batch_state.json")
            self.assertTrue(state_file.is_file())


if __name__ == "__main__":
    unittest.main()

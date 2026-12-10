"""Unit test offline cho run_d50_d100_openrouter.py."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from audit_summaries import audit_payload
from run_d50_d100_openrouter import (
    DEFAULT_MODEL,
    build_chat_payload,
    compute_pilot_estimate,
    load_and_prepare_inputs,
    load_or_init_result,
)


class OpenRouterD50D100Tests(unittest.TestCase):
    def test_build_chat_payload_low_effort_and_providers(self):
        payload = build_chat_payload(
            model=DEFAULT_MODEL,
            user_prompt="Noi dung test",
            max_tokens=16384,
            temperature=0.0,
            reasoning_effort="low",
            provider_order=["deepinfra/fp8/flex", "DeepInfra", "CoreWeave", "Novita"],
        )
        self.assertEqual(payload["model"], DEFAULT_MODEL)
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["max_tokens"], 16384)
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        self.assertEqual(
            payload["provider"],
            {"order": ["deepinfra/fp8/flex", "DeepInfra", "CoreWeave", "Novita"], "allow_fallbacks": True},
        )
        self.assertEqual(payload["usage"], {"include": True})
        self.assertEqual(payload["messages"][1]["content"], "Noi dung test")

    def test_load_inputs_merges_entities_and_resume_preserves_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "data.json"
            ent_path = root / "entities.json"
            prompts_path = root / "prompts.json"
            out_path = root / "out.json"

            data_path.write_text(
                json.dumps(
                    [
                        {"guid": "g1", "title": "T1", "document": "Hà Nội tổ chức hội nghị."},
                        {"guid": "g2", "title": "T2", "document": "Đà Nẵng phát triển du lịch."},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            ent_path.write_text(
                json.dumps(
                    [
                        {"guid": "g2", "reference_entities": ["Đà Nẵng"]},
                        {"guid": "g1", "reference_entities": ["Hà Nội"]},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            prompts_path.write_text(
                json.dumps(
                    {
                        "prompts": [
                            {"name": "D50", "text": "Tóm tắt {DANH_SACH_THUC_THE} từ {VAN_BAN_NGUON}"},
                            {"name": "D100", "text": "Tóm tắt đủ {DANH_SACH_THUC_THE} từ {VAN_BAN_NGUON}"},
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            records, prompts, ent_name = load_and_prepare_inputs(
                data_path, prompts_path, ent_path, "document", auto_entity_fallback=None
            )
            self.assertEqual(ent_name, "entities.json")
            self.assertEqual(records[0]["reference_entities"], ["Hà Nội"])

            # Pilot 1 văn bản đầu (g1) đã chạy xong D50=success, D100=needs_repair
            pilot_res = load_or_init_result(
                out_path,
                records[:1],
                prompts,
                model=DEFAULT_MODEL,
                data_filename="data.json",
                entity_filename="entities.json",
                prompt_filename="prompts.json",
                document_field="document",
                request_settings={"temperature": 0.0},
                resume=False,
            )
            pilot_res["data"][0]["generated_summaries"] = [
                {
                    "prompt_name": "D50",
                    "summary": (
                        "Hà Nội vừa tổ chức hội nghị tổng kết chương trình hợp tác phát triển kinh tế vùng với sự tham gia của nhiều địa phương lân cận. "
                        "Các đại biểu đã thảo luận về giải pháp thúc đẩy hạ tầng giao thông kết nối liên tỉnh và thu hút nguồn vốn đầu tư công nghệ cao. "
                        "Nhiều doanh nghiệp cũng đề xuất chính sách hỗ trợ chuyển đổi số cho khối sản xuất vừa và nhỏ trong giai đoạn tới. "
                        "Kết thúc phiên làm việc, lãnh đạo thành phố thống nhất lộ trình triển khai các dự án trọng điểm ngay trong quý ba năm nay."
                    ),
                    "status": "success",
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.0005,
                              "completion_tokens_details": {"reasoning_tokens": 300},
                              "cost_details": {"upstream_inference_prompt_cost": 0.0001, "upstream_inference_completions_cost": 0.0004}},
                },
                {
                    "prompt_name": "D100",
                    "summary": "Lỗi cũ",
                    "status": "needs_repair",
                },
            ]
            out_path.write_text(json.dumps(pilot_res, ensure_ascii=False), encoding="utf-8")

            # Resume với toàn bộ 2 văn bản
            resumed = load_or_init_result(
                out_path,
                records,
                prompts,
                model=DEFAULT_MODEL,
                data_filename="data.json",
                entity_filename="entities.json",
                prompt_filename="prompts.json",
                document_field="document",
                request_settings={"temperature": 0.0},
                resume=True,
            )
            self.assertEqual(len(resumed["data"]), 2)
            self.assertEqual(resumed["run"]["total_requests"], 4)
            self.assertEqual(resumed["run"]["successful_requests"], 1)
            self.assertEqual(resumed["data"][0]["generated_summaries"][0]["status"], "success")
            self.assertEqual(resumed["data"][0]["generated_summaries"][1]["status"], "needs_repair")

            report = audit_payload(pilot_res)
            self.assertEqual(report["by_prompt"]["D50"]["hard_errors"], 0)
            self.assertEqual(report["by_prompt"]["D100"]["hard_errors"], 1)

    def test_compute_pilot_estimate_scales_by_length(self):
        prompts = [{"name": "D50", "text": "Tóm tắt {DANH_SACH_THUC_THE} từ {VAN_BAN_NGUON}"}]
        all_records = [
            {"guid": "g1", "document": "a" * 100, "reference_entities": ["X"]},
            {"guid": "g2", "document": "a" * 300, "reference_entities": ["X"]},
        ]
        pilot_payload = {
            "data": [
                {
                    "guid": "g1",
                    "document": "a" * 100,
                    "reference_entities": ["X"],
                    "generated_summaries": [
                        {
                            "prompt_name": "D50",
                            "status": "success",
                            "provider_used": "DeepInfra",
                            "usage": {
                                "prompt_tokens": 1000,
                                "completion_tokens": 500,
                                "cost": 0.001,
                                "prompt_tokens_details": {"cached_tokens": 0},
                                "completion_tokens_details": {"reasoning_tokens": 300},
                                "cost_details": {
                                    "upstream_inference_prompt_cost": 0.0002,
                                    "upstream_inference_completions_cost": 0.0008,
                                },
                            },
                        }
                    ],
                }
            ]
        }
        est = compute_pilot_estimate(pilot_payload, all_records, prompts, "document")
        self.assertEqual(est["pilot_docs"], 1)
        self.assertEqual(est["all_docs"], 2)
        self.assertGreater(est["by_prompt"]["D50"]["length_scale_factor"], 1.0)
        self.assertGreater(est["est_full_expected_usd"], 0.002)
        self.assertEqual(est["providers_used"], {"DeepInfra": 1})


if __name__ == "__main__":
    unittest.main()

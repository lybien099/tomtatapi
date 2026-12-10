"""Kiểm thử logic audit và merge cho run_slo_openrouter.py."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from run_slo_openrouter import (
    SLO_PROMPTS,
    audit_slo_payload,
    inspect_slo_entry,
    is_valid_slo_entry,
    merge_slo_into_merged_json,
    resolve_reasoning_retry_routing,
)


def make_text(words: int, end: str = ".", offset: int = 0) -> str:
    return " ".join(f"w{i + offset}" for i in range(words - 1)) + f" cuoi{end}"


def make_entry(pname: str, summary: str, rt: int = 100, status: str = "success", finish_reason: str = "stop") -> dict:
    return {
        "prompt_name": pname,
        "summary": summary,
        "status": status,
        "finish_reason": finish_reason,
        "provider_used": "DeepInfra",
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 200 + rt,
            "cost": 0.0005,
            "completion_tokens_details": {"reasoning_tokens": rt},
        },
    }


class TestSloOpenRouter(unittest.TestCase):
    def test_valid_entry_requires_rt(self):
        e_ok = make_entry("O1", make_text(98), rt=50)
        e_zero = make_entry("O1", make_text(98), rt=0)
        self.assertTrue(is_valid_slo_entry(e_ok, require_reasoning=True))
        self.assertFalse(is_valid_slo_entry(e_zero, require_reasoning=True))
        self.assertTrue(is_valid_slo_entry(e_zero, require_reasoning=False))

    def test_audit_o2_two_paragraphs_and_l50_min_words(self):
        e_o2_good = make_entry("O2", make_text(50, offset=0) + "\n\n" + make_text(48, offset=100))
        e_o2_one_para = make_entry("O2", make_text(98))
        e_o2_single_nl = make_entry("O2", make_text(50) + "\n" + make_text(48))
        self.assertEqual(inspect_slo_entry(e_o2_good, "O2"), [])
        self.assertIn("paragraph_count(1!=2)", inspect_slo_entry(e_o2_one_para, "O2"))
        self.assertIn("o2_missing_blank_line_between_paragraphs", inspect_slo_entry(e_o2_single_nl, "O2"))

        e_l50_25w = make_entry("L50", make_text(25))
        e_l50_10w = make_entry("L50", make_text(10))
        self.assertEqual(inspect_slo_entry(e_l50_25w, "L50"), [])
        self.assertIn("too_short(10w)", inspect_slo_entry(e_l50_10w, "L50"))

        payload = {
            "run": {"prompts": [{"name": p, "text": ""} for p in SLO_PROMPTS]},
            "data": [
                {
                    "guid": "1",
                    "generated_summaries": [
                        make_entry("S1", make_text(98)),
                        make_entry("S2", make_text(98)),
                        e_l50_25w,
                        make_entry("L150", make_text(120)),
                        make_entry("O1", make_text(98)),
                        e_o2_good,
                    ],
                }
            ],
        }
        rep = audit_slo_payload(payload)
        self.assertEqual(rep["hard_error_count"], 0)

    def test_merge_preserves_non_slo_and_creates_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ckpt_path = tdir / "ckpt.json"
            merged_path = tdir / "deepseek_merged.json"

            ckpt = {
                "run": {
                    "model": "deepseek/deepseek-v4.1-flash",
                    "started_at": "t0",
                    "finished_at": "t1",
                    "data_filename": "d.csv",
                    "prompt_filename": "p.json",
                    "request_settings": {"temperature": 0.0, "reasoning": {"effort": "low"}},
                },
                "data": [
                    {
                        "guid": "1",
                        "generated_summaries": [
                            make_entry(p, make_text(40) + ("\n\n" + make_text(40) if p == "O2" else ""), rt=123)
                            for p in SLO_PROMPTS
                        ],
                    }
                ],
            }
            merged = {
                "run": {"total_requests": 8, "successful_requests": 8, "failed_requests": 0},
                "data": [
                    {
                        "guid": "1",
                        "generated_summaries": [
                            make_entry("Baseline", "old baseline", rt=200),
                            make_entry("D50", "old d50", rt=300),
                            *[make_entry(p, "old " + p, rt=0) for p in SLO_PROMPTS],
                        ],
                    }
                ],
            }
            ckpt_path.write_text(json.dumps(ckpt), encoding="utf-8")
            merged_path.write_text(json.dumps(merged), encoding="utf-8")

            meta = merge_slo_into_merged_json(ckpt_path, merged_path)
            self.assertEqual(meta["replaced_count"], 6)
            backup_path = tdir / "deepseek_merged.json.backup_before_slo_patch.json"
            self.assertTrue(backup_path.exists())

            updated = json.loads(merged_path.read_text(encoding="utf-8"))
            by_name = {e["prompt_name"]: e for e in updated["data"][0]["generated_summaries"]}
            self.assertEqual(by_name["Baseline"]["summary"], "old baseline")
            self.assertEqual(by_name["D50"]["summary"], "old d50")
            for p in SLO_PROMPTS:
                self.assertEqual(by_name[p]["usage"]["completion_tokens_details"]["reasoning_tokens"], 123)
                self.assertNotEqual(by_name[p]["summary"], "old " + p)

    def test_reasoning_retry_routing_non_deepseek_does_not_lock_deepinfra(self):
        order_ds, fb_ds, _ = resolve_reasoning_retry_routing("deepseek/deepseek-v4.1-flash", ["Novita"], True)
        self.assertEqual(order_ds, ["DeepInfra"])
        self.assertFalse(fb_ds)

        order_gpt, fb_gpt, _ = resolve_reasoning_retry_routing("openai/gpt-6-luna", [], True)
        self.assertEqual(order_gpt, [])
        self.assertTrue(fb_gpt)


if __name__ == "__main__":
    unittest.main()

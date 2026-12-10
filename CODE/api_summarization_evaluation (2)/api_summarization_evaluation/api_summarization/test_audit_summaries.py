import unittest

import audit_summaries as aus


class AuditSummariesTests(unittest.TestCase):
    def test_valid_summary_passes_even_if_slightly_outside_95_105_words(self):
        entry = {
            "prompt_name": "D50",
            "status": "success",
            "summary": " ".join(f"w{i}" for i in range(112)) + ".",
        }
        self.assertEqual(aus.inspect_entry(entry), [])

    def test_detects_hard_content_and_format_errors(self):
        cases = [
            ({"prompt_name": "D50", "status": "error", "summary": "Nội dung đủ dài " * 15 + "."}, "status=error"),
            ({"prompt_name": "D50", "status": "success", "summary": "Quá ngắn."}, "too_short"),
            ({"prompt_name": "D50", "status": "success", "summary": " ".join(["chữ"] * 40)}, "unclosed_sentence"),
            ({"prompt_name": "D50", "status": "success", "summary": "Đoạn 1 " * 20 + ".\nĐoạn 2 " * 15 + "."}, "multi_paragraph"),
            ({"prompt_name": "D50", "status": "success", "summary": "Tóm tắt: " + " ".join(["nội"] * 40) + "."}, "prefix_label"),
            ({"prompt_name": "D50", "status": "success", "summary": "**Tiêu đề** " + " ".join(["chữ"] * 40) + "."}, "markdown_bold"),
            ({"prompt_name": "D50", "status": "success", "summary": " ".join(["chữ"] * 40) + ". (100 từ)"}, "word_count_note"),
            ({"prompt_name": "D50", "status": "success", "summary": "<van_ban_nguon> " + " ".join(["chữ"] * 40) + "."}, "xml_tag_leak"),
            ({"prompt_name": "D50", "status": "success", "summary": "Dưới đây là bản tóm tắt " + " ".join(["chữ"] * 40) + "."}, "boilerplate_or_refusal"),
            ({"prompt_name": "D100", "status": "success", "summary": "Bản tóm tắt này liên quan đến vụ việc " + " ".join(f"w{i}" for i in range(40)) + "."}, "boilerplate_or_refusal"),
            ({"prompt_name": "D50", "status": "success", "summary": "Câu lặp lại y hệt nhau hoàn toàn. Câu lặp lại y hệt nhau hoàn toàn. " + " ".join(["thêm"] * 30) + "."}, "duplicate_sentence"),
        ]
        for entry, expected in cases:
            reasons = aus.inspect_entry(entry)
            self.assertTrue(any(expected in r for r in reasons), (entry, reasons, expected))

    def test_audit_and_mark_errors_for_rerun_preserves_clean_items(self):
        good = " ".join(f"từ{i}" for i in range(98)) + "."
        bad = "Tóm tắt: bị cắt giữa chừng"
        payload = {
            "run": {"prompts": [{"name": "D50"}, {"name": "D100"}]},
            "data": [
                {
                    "guid": "1",
                    "reference_entities": ["A", "B"],
                    "generated_summaries": [
                        {"prompt_name": "D50", "status": "success", "summary": good},
                        {"prompt_name": "D100", "status": "success", "summary": bad},
                    ],
                }
            ],
        }
        report = aus.audit_payload(payload)
        self.assertEqual(report["hard_error_count"], 1)
        self.assertEqual(report["hard_errors"][0]["guid"], "1")
        self.assertEqual(report["hard_errors"][0]["prompt_name"], "D100")

        marked, updated = aus.mark_errors_for_rerun(payload, report["hard_errors"])
        self.assertEqual(marked, 1)
        self.assertEqual(updated["data"][0]["generated_summaries"][0]["status"], "success")
        self.assertEqual(updated["data"][0]["generated_summaries"][1]["status"], "needs_repair")


if __name__ == "__main__":
    unittest.main()

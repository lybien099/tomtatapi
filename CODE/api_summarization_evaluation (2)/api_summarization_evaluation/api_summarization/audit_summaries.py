"""Kiểm tra chất lượng kỹ thuật & lỗi viết nội dung cho file kết quả tóm tắt D50/D100.

Phân tách rõ:
1. Lỗi kỹ thuật / lỗi viết hỏng (hard errors) cần khắc phục chạy bù:
   - Thiếu bản tóm tắt, status != 'success', rỗng, hoặc quá ngắn (<30 từ) / quá dài (>250 từ).
   - Bị cắt ngang giữa câu (không kết thúc bằng dấu kết câu hợp lệ).
   - Tách nhiều hơn 1 đoạn văn (vi phạm định dạng một đoạn).
   - Dính tiêu đề, gạch đầu dòng, markdown bold (**), ghi chú số từ, XML tag nguồn, hoặc lời từ chối/mở đầu thừa.
   - Lặp câu hoặc lặp trigram nghiêm trọng (> 0.25).
2. Thống kê tuân thủ thực nghiệm (informational only, KHÔNG đánh dấu để chạy bù):
   - Tỷ lệ nằm trong 95–105 từ, tỷ lệ bảo toàn thực thể tham chiếu.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from api_summarizer import save_json

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "outputs_api" / "d50_d100_claude_batch.json"

VALID_ENDINGS = (".", "!", "?", "…", '"', "\u201d", "\u2019", ")")

HARD_FORMAT_PATTERNS: List[Tuple[str, str]] = [
    ("prefix_label", r"(?im)^\s*(tóm tắt|bản tóm tắt|summary)\s*:"),
    ("bullet_list", r"(?im)^\s*[-*•]\s+"),
    ("markdown_heading", r"(?im)^\s*#{1,6}\s+"),
    ("markdown_bold", r"\*\*"),
    ("word_count_note", r"(?i)(\b(số từ|word count)\s*:|\(\s*\d+\s*từ\s*\)\s*$)"),
    ("xml_tag_leak", r"</?(danh_sach_thuc_the|van_ban_nguon)>"),
    (
        "boilerplate_or_refusal",
        r"(?i)(^\s*(bản tóm tắt này|đây là bản tóm tắt)\b|dưới đây là bản tóm tắt|tôi không thể|xin lỗi,\s*tôi|here is (a |the )?summary|i cannot|i'm sorry|as an ai)",
    ),
]


def count_words(text: str) -> int:
    return len(text.split())


def count_paragraphs(text: str) -> int:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return len(lines)


def trigram_repeat_rate(text: str) -> float:
    tokens = re.findall(r"\b\w+(?:['’-]\w+)*\b", text.lower(), flags=re.UNICODE)
    if len(tokens) < 3:
        return 0.0
    trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    counts = Counter(trigrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(trigrams)


def has_duplicate_sentence(text: str) -> bool:
    sents = [s.strip().lower() for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if len(s.split()) >= 5]
    return len(sents) != len(set(sents))


def inspect_entry(entry: dict) -> List[str]:
    """Trả về danh sách mã lỗi kỹ thuật/viết hỏng của 1 summary entry."""
    reasons: List[str] = []
    if entry.get("status") != "success":
        reasons.append(f"status={entry.get('status')}")
    summary = (entry.get("summary") or "").strip()
    if not summary:
        reasons.append("empty_summary")
        return reasons

    words = count_words(summary)
    if words < 30:
        reasons.append(f"too_short({words}w)")
    elif words > 250:
        reasons.append(f"too_long({words}w)")

    if count_paragraphs(summary) != 1:
        reasons.append(f"multi_paragraph({count_paragraphs(summary)})")

    if not summary.endswith(VALID_ENDINGS):
        reasons.append("unclosed_sentence")

    for label, pattern in HARD_FORMAT_PATTERNS:
        if re.search(pattern, summary):
            reasons.append(label)

    if has_duplicate_sentence(summary):
        reasons.append("duplicate_sentence")
    elif trigram_repeat_rate(summary) > 0.25:
        reasons.append(f"trigram_repeat({trigram_repeat_rate(summary):.2f})")

    return reasons


def audit_payload(payload: dict, expected_prompts: Optional[List[str]] = None) -> dict:
    """Kiểm tra toàn bộ payload JSON đầu ra và tách riêng hard errors vs compliance stats."""
    prompt_names = expected_prompts or [
        p["name"] for p in payload.get("run", {}).get("prompts", []) if isinstance(p, dict) and "name" in p
    ]
    hard_errors: List[dict] = []
    by_prompt: Dict[str, dict] = {}

    for row in payload.get("data", []):
        guid = str(row.get("guid") or row.get("id") or "")
        ents = row.get("reference_entities") or []
        by_name = {g.get("prompt_name"): g for g in row.get("generated_summaries", [])}

        for pname in prompt_names:
            stats = by_prompt.setdefault(
                pname,
                {
                    "total": 0,
                    "hard_error_count": 0,
                    "words_95_105": 0,
                    "entity_thresh_met": 0,
                    "word_counts": [],
                },
            )
            stats["total"] += 1
            entry = by_name.get(pname)
            if entry is None:
                stats["hard_error_count"] += 1
                hard_errors.append({"guid": guid, "prompt_name": pname, "reasons": ["missing_entry"], "preview": ""})
                continue

            reasons = inspect_entry(entry)
            if reasons:
                stats["hard_error_count"] += 1
                hard_errors.append({
                    "guid": guid,
                    "prompt_name": pname,
                    "reasons": reasons,
                    "preview": (entry.get("summary") or "")[:140],
                })

            summary = (entry.get("summary") or "").strip()
            if summary:
                w = count_words(summary)
                stats["word_counts"].append(w)
                if 95 <= w <= 105:
                    stats["words_95_105"] += 1
                if ents and pname in {"D50", "D100"}:
                    norm_s = re.sub(r"\s+", " ", summary.lower()).strip()
                    matched = sum(1 for e in ents if re.sub(r"\s+", " ", e.lower()).strip() in norm_s)
                    req = math.ceil(0.5 * len(ents)) if pname == "D50" else len(ents)
                    if matched >= req:
                        stats["entity_thresh_met"] += 1

    summary_stats = {}
    for pname, st in by_prompt.items():
        wc = st["word_counts"]
        n = st["total"] or 1
        summary_stats[pname] = {
            "total": st["total"],
            "hard_errors": st["hard_error_count"],
            "mean_words": round(sum(wc) / len(wc), 2) if wc else 0.0,
            "pct_95_105": round(100.0 * st["words_95_105"] / n, 2),
            "pct_entity_thresh_raw_substr": round(100.0 * st["entity_thresh_met"] / n, 2),
        }

    return {
        "total_docs": len(payload.get("data", [])),
        "hard_error_count": len(hard_errors),
        "hard_errors": hard_errors,
        "by_prompt": summary_stats,
    }


def mark_errors_for_rerun(payload: dict, hard_errors: List[dict]) -> int:
    """Đánh dấu status='needs_repair' cho các cặp (guid, prompt_name) lỗi để run_anthropic_batch.py chạy bù."""
    bad_pairs = {(item["guid"], item["prompt_name"]): item["reasons"] for item in hard_errors}
    updated = copy.deepcopy(payload)
    marked = 0
    for row in updated.get("data", []):
        guid = str(row.get("guid") or row.get("id") or "")
        for g in row.get("generated_summaries", []):
            key = (guid, g.get("prompt_name"))
            if key in bad_pairs:
                g["status"] = "needs_repair"
                g["repair_reasons"] = bad_pairs[key]
                marked += 1
    return marked, updated


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra lỗi kỹ thuật & nội dung cho kết quả D50/D100.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="File JSON kết quả cần kiểm tra.")
    parser.add_argument("--mark-for-rerun", action="store_true", help="Đánh dấu các mục lỗi thành needs_repair để chạy bù.")
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    report = audit_payload(payload)

    print(f"[AUDIT] docs={report['total_docs']} | hard_errors={report['hard_error_count']}")
    for pname, st in report["by_prompt"].items():
        print(
            f"  - {pname}: total={st['total']} | hard_errors={st['hard_errors']} "
            f"| mean_words={st['mean_words']} | 95-105w={st['pct_95_105']}% "
            f"| entity_raw_substr={st['pct_entity_thresh_raw_substr']}%"
        )

    if report["hard_errors"]:
        print("[Chi tiết lỗi cần chạy bù]")
        for item in report["hard_errors"]:
            print(f"  guid={item['guid']} {item['prompt_name']}: {item['reasons']} | {item['preview']!r}")

        if args.mark_for_rerun:
            backup_path = in_path.with_suffix(".bak_before_repair.json")
            save_json(backup_path, payload)
            marked, updated = mark_errors_for_rerun(payload, report["hard_errors"])
            save_json(in_path, updated)
            print(f"Đã backup -> {backup_path.name} và đánh dấu {marked} mục status='needs_repair' trong {in_path.name}.")


if __name__ == "__main__":
    main()

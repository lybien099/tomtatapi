"""Chạy OpenRouter API cho 6 prompt nhóm S, L, O (S1, S2, L50, L150, O1, O2), audit kỹ thuật và merge vào deepseek_merged.json."""
from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

from api_summarizer import build_prompt_request, record_guid
from audit_summaries import (
    HARD_FORMAT_PATTERNS,
    VALID_ENDINGS,
    count_paragraphs,
    count_words,
    has_duplicate_sentence,
    trigram_repeat_rate,
)
from env_config import ENV_PATH, read_provider_configs
from patch_deepseek_baseline import atomic_save_json, get_reasoning_tokens
from run_d50_d100_openrouter import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDERS,
    FATAL_STATUS_CODES,
    RETRYABLE_STATUS_CODES,
    SYSTEM_PROMPT,
    call_openrouter_once,
    compute_pilot_estimate,
    fetch_openrouter_credits_and_pricing,
    load_and_prepare_inputs,
    load_or_init_result,
    make_headers,
    print_credit_report,
    print_estimate_report,
    recompute_run_counters,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(r"c:\Users\Bien\Desktop\BC_NCKH")
SLO_PROMPTS = ("S1", "S2", "L50", "L150", "O1", "O2")
DEFAULT_DATA_PATH = ROOT / "VietNews-Abs-Sum_first500_clean_Excel_UTF8_BOM.csv"
DEFAULT_PROMPTS_PATH = (
    REPO_ROOT / "CODE" / "api_summarization_evaluation" / "api_summarization" / "Data" / "prompts_group_slo.json"
)
DEFAULT_OUTPUT_PATH = ROOT / "outputs_api" / "slo_deepseek_v4_1_flash_low.json"
DEFAULT_MERGE_TARGET = (
    REPO_ROOT
    / "Fix_bai_bao"
    / "12 prompt fix evaluate temp"
    / "Danhgia"
    / "deepseek-flash"
    / "ouput"
    / "deepseek_merged.json"
)
BACKUP_SUFFIX = ".backup_before_slo_patch.json"


def resolve_reasoning_retry_routing(
    model: str, current_order: List[str], current_allow_fallbacks: bool
) -> Tuple[List[str], bool, str]:
    """Xác định provider routing khi retry lúc reasoning_tokens == 0."""
    if "deepseek" in model.lower():
        return ["DeepInfra"], False, "khóa DeepInfra"
    return list(current_order), current_allow_fallbacks, "giữ định tuyến mặc định"


def build_slo_payload(
    *,
    model: str,
    user_prompt: str,
    max_tokens: int,
    temperature: Optional[float],
    reasoning_effort: Optional[str],
    provider_order: List[str],
    allow_fallbacks: bool,
) -> dict:
    """Dựng JSON payload gửi OpenRouter có hỗ trợ allow_fallbacks cho retry DeepInfra."""
    payload: dict = {
        "model": model.strip(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": int(max_tokens),
        "usage": {"include": True},
    }
    if temperature is not None:
        payload["temperature"] = float(temperature)
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}
    if provider_order:
        payload["provider"] = {"order": list(provider_order), "allow_fallbacks": bool(allow_fallbacks)}
    return payload


def is_valid_slo_entry(entry: Optional[dict], *, require_reasoning: bool = True) -> bool:
    """Kiểm tra 1 bản ghi đã hoàn tất hợp lệ (có summary, finish_reason=stop, và rt>0 nếu bật reasoning)."""
    if not entry:
        return False
    s = entry.get("summary")
    if (
        entry.get("status") != "success"
        or entry.get("finish_reason") != "stop"
        or not isinstance(s, str)
        or not s.strip()
    ):
        return False
    if require_reasoning and get_reasoning_tokens(entry) <= 0:
        return False
    return True


def inspect_slo_entry(entry: dict, prompt_name: str, *, require_reasoning: bool = True) -> List[str]:
    """Kiểm tra lỗi kỹ thuật riêng cho từng prompt nhóm S, L, O (O2 yêu cầu đúng 2 đoạn)."""
    reasons: List[str] = []
    if entry.get("status") != "success":
        reasons.append(f"status={entry.get('status')}")
    if entry.get("finish_reason") != "stop":
        reasons.append(f"finish_reason={entry.get('finish_reason')}")
    if require_reasoning and get_reasoning_tokens(entry) <= 0:
        reasons.append("no_reasoning_tokens")

    summary = (entry.get("summary") or "").strip()
    if not summary:
        reasons.append("empty_summary")
        return reasons

    words = count_words(summary)
    min_words = 15 if prompt_name == "L50" else 30
    if words < min_words:
        reasons.append(f"too_short({words}w)")
    elif words > 250:
        reasons.append(f"too_long({words}w)")

    expected_paras = 2 if prompt_name == "O2" else 1
    actual_paras = count_paragraphs(summary)
    if actual_paras != expected_paras:
        reasons.append(f"paragraph_count({actual_paras}!={expected_paras})")
    elif prompt_name == "O2" and "\n\n" not in summary:
        reasons.append("o2_missing_blank_line_between_paragraphs")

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


def audit_slo_payload(
    payload: dict, expected_prompts: Optional[Tuple[str, ...]] = None, *, require_reasoning: bool = True
) -> dict:
    """Chạy audit kỹ thuật cho toàn bộ bản ghi trong file checkpoint O/S/L."""
    if expected_prompts is None:
        run_prompts = [p["name"] for p in payload.get("run", {}).get("prompts", []) if isinstance(p, dict) and "name" in p]
        expected_prompts = tuple(run_prompts) if run_prompts else SLO_PROMPTS
    hard_errors: List[dict] = []
    by_prompt: Dict[str, dict] = {}
    for row in payload.get("data", []):
        guid = str(record_guid(row))
        by_name = {g.get("prompt_name"): g for g in row.get("generated_summaries", [])}
        for pname in expected_prompts:
            st = by_prompt.setdefault(
                pname,
                {"total": 0, "hard_errors": 0, "zero_rt": 0, "word_counts": [], "para_ok": 0},
            )
            st["total"] += 1
            entry = by_name.get(pname)
            if entry is None:
                st["hard_errors"] += 1
                hard_errors.append({"guid": guid, "prompt_name": pname, "reasons": ["missing_entry"], "preview": ""})
                continue
            if get_reasoning_tokens(entry) <= 0:
                st["zero_rt"] += 1
            reasons = inspect_slo_entry(entry, pname, require_reasoning=require_reasoning)
            if reasons:
                st["hard_errors"] += 1
                hard_errors.append(
                    {
                        "guid": guid,
                        "prompt_name": pname,
                        "reasons": reasons,
                        "preview": (entry.get("summary") or "")[:140],
                    }
                )
            summary = (entry.get("summary") or "").strip()
            if summary:
                st["word_counts"].append(count_words(summary))
                exp_p = 2 if pname == "O2" else 1
                if count_paragraphs(summary) == exp_p:
                    st["para_ok"] += 1

    summary_stats = {}
    for pname, st in by_prompt.items():
        wc = st["word_counts"]
        n = st["total"] or 1
        summary_stats[pname] = {
            "total": st["total"],
            "hard_errors": st["hard_errors"],
            "zero_rt": st["zero_rt"],
            "min_words": min(wc) if wc else 0,
            "mean_words": round(sum(wc) / len(wc), 2) if wc else 0.0,
            "max_words": max(wc) if wc else 0,
            "pct_para_ok": round(100.0 * st["para_ok"] / n, 2),
        }
    return {
        "total_docs": len(payload.get("data", [])),
        "hard_error_count": len(hard_errors),
        "hard_errors": hard_errors,
        "by_prompt": summary_stats,
    }


def mark_slo_errors_for_rerun(payload: dict, hard_errors: List[dict]) -> Tuple[int, dict]:
    """Đánh dấu status='needs_repair' để --resume chỉ chạy lại các mục lỗi."""
    bad_pairs = {(item["guid"], item["prompt_name"]): item["reasons"] for item in hard_errors}
    updated = copy.deepcopy(payload)
    marked = 0
    for row in updated.get("data", []):
        guid = str(record_guid(row))
        for g in row.get("generated_summaries", []):
            key = (guid, g.get("prompt_name"))
            if key in bad_pairs:
                g["status"] = "needs_repair"
                g["repair_reasons"] = bad_pairs[key]
                marked += 1
    return marked, updated


def merge_slo_into_merged_json(
    checkpoint_path: Path,
    merged_target_path: Path,
    *,
    prompt_names: Optional[Tuple[str, ...]] = None,
    require_reasoning: bool = True,
) -> dict:
    """Backup deepseek_merged.json rồi thay đúng các prompt đã chạy (S/L/O) theo guid."""
    ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if prompt_names is None:
        run_prompts = [p["name"] for p in ckpt.get("run", {}).get("prompts", []) if isinstance(p, dict) and "name" in p]
        target_prompts = tuple(run_prompts) if run_prompts else SLO_PROMPTS
    else:
        target_prompts = tuple(prompt_names)
    ckpt_by_guid = {str(record_guid(row)): row for row in ckpt.get("data", [])}
    merged_doc = json.loads(merged_target_path.read_text(encoding="utf-8"))
    target_rows = merged_doc.get("data", [])
    if len(ckpt_by_guid) != len(target_rows):
        raise ValueError(
            f"Số văn bản không khớp: checkpoint có {len(ckpt_by_guid)}, merged có {len(target_rows)}."
        )

    providers_used: Counter = Counter()
    total_cost = 0.0
    retries_triggered = 0
    cleaned_by_guid: Dict[str, Dict[str, dict]] = {}

    for item in target_rows:
        g = str(record_guid(item))
        src_row = ckpt_by_guid.get(g)
        if src_row is None:
            raise ValueError(f"Thiếu guid={g} trong checkpoint {checkpoint_path}")
        by_pname = {e.get("prompt_name"): e for e in src_row.get("generated_summaries", [])}
        cleaned_by_guid[g] = {}
        for pname in target_prompts:
            raw_entry = by_pname.get(pname)
            if not is_valid_slo_entry(raw_entry, require_reasoning=require_reasoning):
                raise ValueError(f"guid={g}, prompt={pname} chưa đạt chuẩn hợp lệ để merge.")
            clean_entry = {
                "prompt_name": pname,
                "summary": raw_entry["summary"],
                "status": "success",
                "finish_reason": raw_entry["finish_reason"],
                "usage": raw_entry["usage"],
            }
            if raw_entry.get("provider_used"):
                clean_entry["provider_used"] = raw_entry["provider_used"]
                providers_used[str(raw_entry["provider_used"])] += 1
            total_cost += float((raw_entry.get("usage") or {}).get("cost") or 0.0)
            retries_triggered += int(raw_entry.get("reasoning_retry_count") or 0)
            cleaned_by_guid[g][pname] = clean_entry

    backup_path = merged_target_path.with_name(merged_target_path.name + BACKUP_SUFFIX)
    if not backup_path.exists():
        shutil.copy2(merged_target_path, backup_path)
        print(f"Đã tạo backup: {backup_path}")
    else:
        print(f"Backup đã tồn tại (giữ nguyên): {backup_path}")

    replaced = 0
    for item in target_rows:
        g = str(record_guid(item))
        gs_list = item.get("generated_summaries", [])
        seen = set()
        for idx, existing in enumerate(gs_list):
            pname = existing.get("prompt_name")
            if pname in cleaned_by_guid[g]:
                gs_list[idx] = copy.deepcopy(cleaned_by_guid[g][pname])
                seen.add(pname)
                replaced += 1
        if len(seen) != len(target_prompts):
            missing = sorted(set(target_prompts) - seen)
            raise ValueError(f"guid={g} thiếu prompt trong {merged_target_path}: {missing}")

    ckpt_run = ckpt.get("run", {})
    all_entries = [e for row in target_rows for e in row.get("generated_summaries", [])]
    merged_doc.setdefault("run", {})["total_requests"] = len(all_entries)
    merged_doc["run"]["successful_requests"] = sum(1 for e in all_entries if e.get("status") == "success")
    merged_doc["run"]["failed_requests"] = sum(1 for e in all_entries if e.get("status") != "success")
    merged_doc["run"]["slo_replace_meta"] = {
        "provider": "openrouter",
        "model": ckpt_run.get("model"),
        "status": "completed",
        "replaced_prompts": list(target_prompts),
        "replaced_count": replaced,
        "started_at": ckpt_run.get("started_at"),
        "resumed_at": ckpt_run.get("resumed_at"),
        "finished_at": ckpt_run.get("finished_at"),
        "data_filename": ckpt_run.get("data_filename"),
        "prompt_filename": ckpt_run.get("prompt_filename"),
        "document_field": ckpt_run.get("document_field", "document"),
        "request_settings": ckpt_run.get("request_settings"),
        "providers_used": dict(providers_used),
        "retries_triggered": retries_triggered,
        "total_cost": round(total_cost, 6),
        "merged_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_save_json(merged_target_path, merged_doc)
    print(f"Đã merge xong {replaced} bản ghi ({len(target_rows)} docs × {len(target_prompts)} prompts) vào: {merged_target_path}")
    return merged_doc["run"]["slo_replace_meta"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chạy OpenRouter API cho nhóm S, L, O với guard rt>0, audit và merge.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--prompts", default=str(DEFAULT_PROMPTS_PATH))
    parser.add_argument("--prompt-names", default="", help="Lọc tên prompt cần chạy/audit/merge, cách nhau bởi dấu phẩy (ví dụ: S1,S2,O1,O2).")
    parser.add_argument("--document-field", default="document")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--merge-target", default=str(DEFAULT_MERGE_TARGET))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--omit-temperature", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"],
        default="low",
    )
    parser.add_argument("--openrouter-providers", default=DEFAULT_PROVIDERS)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--max-cost", type=float, default=4.80)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-credits", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--mark-for-rerun", action="store_true")
    parser.add_argument("--merge", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers phải >= 1.")

    output_path = Path(args.output)
    require_reasoning = args.reasoning_effort != "none"
    selected_prompt_names = tuple(p.strip() for p in (args.prompt_names or "").split(",") if p.strip()) or None

    if args.audit:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        report = audit_slo_payload(payload, expected_prompts=selected_prompt_names, require_reasoning=require_reasoning)
        print(f"[AUDIT] docs={report['total_docs']} | hard_errors={report['hard_error_count']}")
        for pname, st in report["by_prompt"].items():
            print(
                f"  - {pname}: n={st['total']} | hard_errors={st['hard_errors']} | zero_rt={st['zero_rt']} "
                f"| words(min/mean/max)={st['min_words']}/{st['mean_words']}/{st['max_words']} | para_ok={st['pct_para_ok']}%"
            )
        if report["hard_errors"]:
            print("[Chi tiết lỗi]")
            for item in report["hard_errors"]:
                print(f"  guid={item['guid']} {item['prompt_name']}: {item['reasons']} | {item['preview']!r}")
            if args.mark_for_rerun:
                backup_path = output_path.with_suffix(".bak_before_repair.json")
                atomic_save_json(backup_path, payload)
                marked, updated = mark_slo_errors_for_rerun(payload, report["hard_errors"])
                atomic_save_json(output_path, updated)
                print(f"Đã backup -> {backup_path.name} và đánh dấu {marked} mục needs_repair.")
        return 0 if report["hard_error_count"] == 0 else 1

    if args.merge:
        merge_slo_into_merged_json(
            output_path, Path(args.merge_target), prompt_names=selected_prompt_names, require_reasoning=require_reasoning
        )
        return 0

    cfg = read_provider_configs(ENV_PATH).get("openrouter", {})
    api_key = cfg.get("api_key", "").strip()
    if not api_key and not args.estimate_only:
        raise ValueError("Chưa có OPENROUTER_API_KEY trong .env.")

    if args.check_credits:
        print_credit_report(fetch_openrouter_credits_and_pricing(api_key, args.model.strip()))
        return 0

    data_path = Path(args.data)
    prompts_path = Path(args.prompts)
    all_records, prompts, _ = load_and_prepare_inputs(
        data_path, prompts_path, None, args.document_field, auto_entity_fallback=None
    )
    if selected_prompt_names:
        selected_set = set(selected_prompt_names)
        prompts = [p for p in prompts if p["name"] in selected_set]
        if len(prompts) != len(selected_set):
            found = {p["name"] for p in prompts}
            raise ValueError(f"Không tìm thấy prompt trong {prompts_path}: {sorted(selected_set - found)}")

    if args.estimate_only:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        est = compute_pilot_estimate(payload, all_records, prompts, args.document_field)
        credits_info = fetch_openrouter_credits_and_pricing(api_key, args.model.strip()) if api_key else None
        print_estimate_report(est, credits_info)
        return 0

    selected_records = all_records[: args.max_docs] if args.max_docs else all_records
    provider_order = [p.strip() for p in (args.openrouter_providers or "").split(",") if p.strip()]
    temperature = None if args.omit_temperature else args.temperature

    request_settings = {
        "temperature": temperature,
        "max_tokens": args.max_tokens,
        "reasoning": {"effort": args.reasoning_effort},
        "provider": {"order": provider_order, "allow_fallbacks": True} if provider_order else None,
        "usage": {"include": True},
    }
    request_settings = {k: v for k, v in request_settings.items() if v is not None}

    result = load_or_init_result(
        output_path,
        selected_records,
        prompts,
        model=args.model,
        data_filename=data_path.name,
        entity_filename="",
        prompt_filename=prompts_path.name,
        document_field=args.document_field,
        request_settings=request_settings,
        resume=args.resume,
    )

    prompt_order = {p["name"]: idx for idx, p in enumerate(prompts)}
    pending_tasks = []
    for row_idx, row in enumerate(result["data"], 1):
        existing = {g.get("prompt_name"): g for g in row.get("generated_summaries", [])}
        for prompt in prompts:
            prev = existing.get(prompt["name"])
            if args.resume and is_valid_slo_entry(prev, require_reasoning=require_reasoning):
                continue
            pending_tasks.append((row_idx, row, prompt))

    print(
        f"[START] model={args.model.strip()} | docs={len(selected_records)}/{len(all_records)} | "
        f"pending={len(pending_tasks)}/{result['run']['total_requests']} | workers={args.workers} | delay={args.delay}"
    )
    if not pending_tasks:
        result["run"]["status"] = "completed_with_errors" if result["run"]["failed_requests"] else "completed"
        result["run"]["finished_at"] = datetime.now(timezone.utc).isoformat()
        atomic_save_json(output_path, result)
        est = compute_pilot_estimate(result, all_records, prompts, args.document_field)
        credits_info = fetch_openrouter_credits_and_pricing(api_key, args.model.strip())
        print_estimate_report(est, credits_info)
        return 0

    headers = make_headers(api_key)
    clients: List[httpx.Client] = []
    clients_lock = threading.Lock()
    thread_local = threading.local()
    rate_lock = threading.Lock()
    state_lock = threading.Lock()
    stop_event = threading.Event()
    next_allowed_at = 0.0
    run_t0 = time.monotonic()
    done_this_run = 0

    def get_client() -> httpx.Client:
        cli = getattr(thread_local, "client", None)
        if cli is None:
            cli = httpx.Client(timeout=180.0)
            thread_local.client = cli
            with clients_lock:
                clients.append(cli)
        return cli

    def acquire_slot() -> None:
        nonlocal next_allowed_at
        if args.delay <= 0:
            return
        with rate_lock:
            now = time.monotonic()
            slot = max(now, next_allowed_at)
            next_allowed_at = slot + args.delay
        wait_s = slot - time.monotonic()
        if wait_s > 0:
            time.sleep(wait_s)

    def process_one(row_idx: int, row: dict, prompt: dict) -> bool:
        nonlocal done_this_run
        if stop_event.is_set():
            return False
        acquire_slot()
        if stop_event.is_set():
            return False

        guid = str(record_guid(row) or row_idx)
        req_meta = build_prompt_request(prompt, row, args.document_field)
        entry: dict = {"prompt_name": prompt["name"], "summary": None, "status": "error"}
        with state_lock:
            cur_temp = request_settings.get("temperature")
        cur_max_tokens = args.max_tokens
        cur_order = list(provider_order)
        cur_fallbacks = True
        reasoning_retry_count = 0
        http_attempt = 0
        fatal = False
        cli = get_client()

        while True:
            if stop_event.is_set():
                return False
            body = build_slo_payload(
                model=args.model,
                user_prompt=req_meta["user_prompt"],
                max_tokens=cur_max_tokens,
                temperature=cur_temp,
                reasoning_effort=args.reasoning_effort,
                provider_order=cur_order,
                allow_fallbacks=cur_fallbacks,
            )
            try:
                status_code, resp_json = call_openrouter_once(cli, headers, body, timeout=180.0)
                if status_code != 200 or resp_json.get("error"):
                    err_obj = resp_json.get("error") if isinstance(resp_json, dict) else None
                    err_code = err_obj.get("code") if isinstance(err_obj, dict) else status_code
                    err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else f"HTTP {status_code}"
                    effective_code = status_code if status_code != 200 else (err_code if isinstance(err_code, int) else 500)
                    if effective_code == 400 and cur_temp is not None and "temperature" in err_msg.lower():
                        print("  [Cảnh báo] Endpoint không hỗ trợ temperature; bỏ temperature và thử lại...")
                        with state_lock:
                            request_settings.pop("temperature", None)
                            result["run"]["request_settings"] = copy.deepcopy(request_settings)
                        cur_temp = None
                        continue
                    if effective_code in RETRYABLE_STATUS_CODES and http_attempt < 3:
                        wait_s = 5 * (2 ** http_attempt)
                        http_attempt += 1
                        print(f"  [guid={guid} {prompt['name']} HTTP {effective_code}] Nghỉ {wait_s}s thử lại ({http_attempt}/3)...")
                        time.sleep(wait_s)
                        acquire_slot()
                        continue
                    entry["error"] = {"type": "OpenRouterHTTPError", "http_status": effective_code, "message": str(err_msg)[:300]}
                    fatal = effective_code in FATAL_STATUS_CODES
                    break

                choices = resp_json.get("choices") or []
                if not choices:
                    raise ValueError("OpenRouter trả về choices rỗng.")
                choice = choices[0]
                finish_reason = choice.get("finish_reason")
                msg = choice.get("message") or {}
                text = msg.get("content")

                if finish_reason == "length" and http_attempt < 2:
                    next_max = min(65536, max(cur_max_tokens * 2, 32768))
                    if next_max > cur_max_tokens:
                        http_attempt += 1
                        cur_max_tokens = next_max
                        print(f"  [guid={guid} {prompt['name']} length] Tăng max_tokens -> {next_max} và thử lại...")
                        acquire_slot()
                        continue

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"API không trả về nội dung tóm tắt (finish_reason={finish_reason}).")

                usage = resp_json.get("usage") or {}
                rt = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
                entry = {
                    "prompt_name": prompt["name"],
                    "summary": text.strip(),
                    "status": "success" if finish_reason == "stop" else "incomplete",
                    "finish_reason": finish_reason,
                    "provider_used": resp_json.get("provider"),
                    "usage": usage,
                    "reasoning_retry_count": reasoning_retry_count,
                }
                if finish_reason != "stop":
                    entry["error"] = "Kết quả chưa hoàn chỉnh; kiểm tra finish_reason."
                elif require_reasoning and rt <= 0:
                    if reasoning_retry_count < 2:
                        reasoning_retry_count += 1
                        cur_order, cur_fallbacks, route_note = resolve_reasoning_retry_routing(
                            args.model, cur_order, cur_fallbacks
                        )
                        print(
                            f"  [guid={guid} {prompt['name']} rt=0, prov={resp_json.get('provider')}] "
                            f"Retry reasoning #{reasoning_retry_count}/2 ({route_note})..."
                        )
                        acquire_slot()
                        continue
                    entry["status"] = "no_reasoning"
                    entry["error"] = {"type": "NoReasoningTokens", "message": "reasoning_tokens == 0 sau 2 lần retry."}
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if http_attempt < 3:
                    wait_s = 5 * (2 ** http_attempt)
                    http_attempt += 1
                    print(f"  [guid={guid} {prompt['name']} {type(exc).__name__}] Nghỉ {wait_s}s thử lại ({http_attempt}/3)...")
                    time.sleep(wait_s)
                    acquire_slot()
                    continue
                entry["error"] = {"type": type(exc).__name__, "http_status": None, "message": str(exc)[:300]}
                break
            except Exception as exc:
                entry["error"] = {"type": type(exc).__name__, "http_status": None, "message": str(exc)[:300]}
                break

        with state_lock:
            summaries = [g for g in row.get("generated_summaries", []) if g.get("prompt_name") != prompt["name"]]
            summaries.append(entry)
            summaries.sort(key=lambda g: prompt_order.get(g.get("prompt_name", ""), 999))
            row["generated_summaries"] = summaries
            total_cost = recompute_run_counters(result)
            done_this_run += 1
            atomic_save_json(output_path, result)

            u = entry.get("usage") or {}
            rt = get_reasoning_tokens(entry)
            print(
                f"[{result['run']['completed_requests']}/{result['run']['total_requests']}] "
                f"guid={guid} {prompt['name']} -> {entry['status']} "
                f"(in={u.get('prompt_tokens', 0)}, reas={rt}, out={u.get('completion_tokens', 0)}, "
                f"cost=${float(u.get('cost') or 0.0):.5f}, total=${total_cost:.4f}, prov={entry.get('provider_used', '-')})"
            )
            if fatal:
                stop_event.set()
                result["run"]["status"] = "failed"
                return True
            if args.max_cost is not None and total_cost >= args.max_cost:
                stop_event.set()
                result["run"]["status"] = "budget_reached"
                print(f"  [Ngưỡng chi phí] Đã đạt ${total_cost:.4f} >= ${args.max_cost:.2f}, dừng an toàn.")
                return True
        return False

    try:
        if args.workers == 1:
            for row_idx, row, prompt in pending_tasks:
                if process_one(row_idx, row, prompt):
                    break
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(process_one, row_idx, row, prompt) for row_idx, row, prompt in pending_tasks]
                for fut in futures:
                    if fut.result() or stop_event.is_set():
                        executor.shutdown(wait=True, cancel_futures=True)
                        break
        if result["run"]["status"] == "running":
            result["run"]["status"] = "completed_with_errors" if result["run"]["failed_requests"] else "completed"
    finally:
        elapsed_s = max(0.001, time.monotonic() - run_t0)
        result["run"]["finished_at"] = datetime.now(timezone.utc).isoformat()
        recompute_run_counters(result)
        atomic_save_json(output_path, result)
        for cli in clients:
            cli.close()

    rpm_measured = done_this_run / (elapsed_s / 60.0)
    est_full_minutes = (len(all_records) * len(prompts) - result["run"]["successful_requests"]) / rpm_measured if rpm_measured > 0 else 0.0
    print(
        f"\n[TIMING] Lượt này: {done_this_run} req trong {elapsed_s:.1f}s ({rpm_measured:.1f} req/phút) "
        f"| Dự kiến phần còn lại: ~{est_full_minutes:.1f} phút"
    )
    est = compute_pilot_estimate(result, all_records, prompts, args.document_field)
    credits_info = fetch_openrouter_credits_and_pricing(api_key, args.model.strip())
    print_estimate_report(est, credits_info)
    return 0 if result["run"]["failed_requests"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

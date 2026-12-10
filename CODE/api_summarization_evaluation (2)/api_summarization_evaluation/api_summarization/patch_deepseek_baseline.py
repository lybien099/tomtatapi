"""Chạy bù 352 mẫu Baseline (reasoning=true) bị thiếu reasoning_tokens và merge vào deepseek_merged.json."""
from __future__ import annotations

import argparse
import copy
import json
import os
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
from env_config import ENV_PATH, read_provider_configs
from run_d50_d100_openrouter import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDERS,
    FATAL_STATUS_CODES,
    RETRYABLE_STATUS_CODES,
    SYSTEM_PROMPT,
    call_openrouter_once,
    fetch_openrouter_credits_and_pricing,
    make_headers,
    print_credit_report,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(r"c:\Users\Bien\Desktop\BC_NCKH")
MERGED_TARGETS = [
    REPO_ROOT / "deepseek-flash" / "ouput" / "deepseek_merged.json",
    REPO_ROOT / "Final" / "12 prompt fix evaluate temp" / "deepseek-flash" / "ouput" / "deepseek_merged.json",
]
PRIMARY_SOURCE_PATH = MERGED_TARGETS[0]
DEFAULT_CHECKPOINT_PATH = ROOT / "outputs_api" / "baseline_patch_deepseek_v4_1_flash.json"
BACKUP_SUFFIX = ".backup_before_baseline_patch.json"


def atomic_save_json(path: Path, payload: dict) -> None:
    """Ghi JSON nguyên tử qua file tạm để tránh hỏng file nếu bị ngắt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def get_reasoning_tokens(entry: dict) -> int:
    u = entry.get("usage") or {}
    ctd = u.get("completion_tokens_details") or {}
    return int(ctd.get("reasoning_tokens") or 0)


def extract_baseline_prompt_and_targets(source_path: Path) -> Tuple[dict, List[dict], List[dict]]:
    """Đọc deepseek_merged.json, lấy prompt Baseline và danh sách item cần chạy bù (rt <= 0)."""
    doc = json.loads(source_path.read_text(encoding="utf-8"))
    prompts = doc.get("run", {}).get("prompts") or []
    baseline_prompt = next((p for p in prompts if p.get("name") == "Baseline"), None)
    if not baseline_prompt:
        raise ValueError(f"Không tìm thấy prompt 'Baseline' trong {source_path}")

    keep_items: List[dict] = []
    target_items: List[dict] = []
    for item in doc.get("data", []):
        b_entry = next((g for g in item.get("generated_summaries", []) if g.get("prompt_name") == "Baseline"), None)
        if b_entry is None:
            raise ValueError(f"guid={item.get('guid')} thiếu entry Baseline.")
        rt = get_reasoning_tokens(b_entry)
        if rt <= 0:
            target_items.append(item)
        else:
            keep_items.append(item)

    return baseline_prompt, target_items, keep_items


def build_baseline_payload(
    *,
    model: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    provider_order: List[str],
    allow_fallbacks: bool,
) -> dict:
    """Dựng JSON payload khớp đợt 25/11 (reasoning.enabled=true, temperature=0.0)."""
    payload: dict = {
        "model": model.strip(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "reasoning": {"enabled": True},
        "usage": {"include": True},
    }
    if provider_order:
        payload["provider"] = {"order": list(provider_order), "allow_fallbacks": allow_fallbacks}
    return payload


def is_valid_patched_entry(entry: Optional[dict]) -> bool:
    if not entry:
        return False
    s = entry.get("summary")
    return (
        entry.get("status") == "success"
        and entry.get("finish_reason") == "stop"
        and isinstance(s, str)
        and bool(s.strip())
        and get_reasoning_tokens(entry) > 0
    )


def recompute_checkpoint_counters(state: dict) -> float:
    entries = list((state.get("entries_by_guid") or {}).values())
    state["run"]["completed_requests"] = len(entries)
    state["run"]["successful_requests"] = sum(1 for e in entries if is_valid_patched_entry(e))
    state["run"]["failed_requests"] = sum(1 for e in entries if not is_valid_patched_entry(e))
    total_cost = sum(float((e.get("usage") or {}).get("cost") or 0.0) for e in entries)
    state["run"]["total_cost"] = round(total_cost, 6)
    state["run"]["retries_triggered"] = sum(int(e.get("reasoning_retry_count") or 0) for e in entries)
    return total_cost


def load_or_init_checkpoint(
    checkpoint_path: Path,
    *,
    model: str,
    baseline_prompt: dict,
    target_items: List[dict],
    request_settings: dict,
    resume: bool,
) -> dict:
    target_guids = [str(record_guid(it)) for it in target_items]
    if resume and checkpoint_path.is_file():
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        state["run"]["status"] = "running"
        state["run"]["resumed_at"] = datetime.now(timezone.utc).isoformat()
        state["run"]["target_guids"] = target_guids
        state["run"]["total_requests"] = len(target_guids)
        state["run"]["request_settings"] = request_settings
        recompute_checkpoint_counters(state)
        atomic_save_json(checkpoint_path, state)
        return state

    state = {
        "run": {
            "provider": "openrouter",
            "model": model.strip(),
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "source_file": str(PRIMARY_SOURCE_PATH),
            "prompt": baseline_prompt,
            "request_settings": request_settings,
            "target_guids": target_guids,
            "total_requests": len(target_guids),
            "completed_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "retries_triggered": 0,
            "total_cost": 0.0,
        },
        "entries_by_guid": {},
    }
    atomic_save_json(checkpoint_path, state)
    return state


def run_dry_run(source_path: Path, checkpoint_path: Path) -> int:
    baseline_prompt, target_items, keep_items = extract_baseline_prompt_and_targets(source_path)
    keep_guids = [str(record_guid(it)) for it in keep_items]
    target_guids = [str(record_guid(it)) for it in target_items]
    print("=== DRY RUN CHECK ===")
    print(f"  Source: {source_path}")
    print(f"  Total docs: {len(keep_items) + len(target_items)}")
    print(f"  Prompt: {baseline_prompt['name']} (chars={len(baseline_prompt['text'])})")
    print(f"  Keep (rt > 0): {len(keep_guids)} docs | range={keep_guids[0]}..{keep_guids[-1]}")
    print(f"  Target (rt <= 0): {len(target_guids)} docs | range={target_guids[0]}..{target_guids[-1]}")
    print(f"  Checkpoint path: {checkpoint_path}")
    if len(keep_guids) != 148 or len(target_guids) != 352:
        print("  [ERROR] Số lượng keep/target không khớp 148 / 352!")
        return 1
    return 0


def run_merge(source_path: Path, checkpoint_path: Path) -> int:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")

    _, target_items, _ = extract_baseline_prompt_and_targets(source_path)
    target_guids = [str(record_guid(it)) for it in target_items]

    ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    entries_by_guid: Dict[str, dict] = ckpt.get("entries_by_guid") or {}

    invalid = [g for g in target_guids if not is_valid_patched_entry(entries_by_guid.get(g))]
    if invalid:
        raise ValueError(
            f"Chưa thể merge: còn {len(invalid)}/{len(target_guids)} mẫu chưa đạt "
            f"(status='success', finish_reason='stop', reasoning_tokens>0). Ví dụ: {invalid[:10]}"
        )

    providers_counter = Counter(str(entries_by_guid[g].get("provider_used") or "-") for g in target_guids)
    total_patch_cost = round(
        sum(float((entries_by_guid[g].get("usage") or {}).get("cost") or 0.0) for g in target_guids),
        6,
    )
    retries_triggered = sum(int(entries_by_guid[g].get("reasoning_retry_count") or 0) for g in target_guids)

    patch_meta = {
        "provider": "openrouter",
        "model": ckpt["run"]["model"],
        "status": "completed",
        "patched_prompt": "Baseline",
        "patched_count": len(target_guids),
        "patched_guids_range": f"{target_guids[0]}..{target_guids[-1]}",
        "started_at": ckpt["run"].get("started_at"),
        "finished_at": ckpt["run"].get("finished_at") or datetime.now(timezone.utc).isoformat(),
        "request_settings": ckpt["run"].get("request_settings"),
        "providers_used": dict(providers_counter),
        "retries_triggered": retries_triggered,
        "total_cost": total_patch_cost,
    }

    for merged_path in MERGED_TARGETS:
        if not merged_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file đích: {merged_path}")
        backup_path = merged_path.with_name(merged_path.stem + BACKUP_SUFFIX)
        if not backup_path.exists():
            shutil.copy2(merged_path, backup_path)
            print(f"Đã tạo backup: {backup_path}")
        else:
            print(f"Backup đã tồn tại (giữ nguyên): {backup_path}")

        doc = json.loads(merged_path.read_text(encoding="utf-8"))
        replaced = 0
        for item in doc.get("data", []):
            g = str(record_guid(item))
            if g not in entries_by_guid:
                continue
            new_entry = copy.deepcopy(entries_by_guid[g])
            # Chuẩn hóa field sạch giống entry JSON chính (giữ lại usage, finish_reason, status, summary, prompt_name)
            clean_entry = {
                "prompt_name": "Baseline",
                "summary": new_entry["summary"],
                "status": "success",
                "finish_reason": new_entry["finish_reason"],
                "usage": new_entry["usage"],
            }
            if new_entry.get("provider_used"):
                clean_entry["provider_used"] = new_entry["provider_used"]

            gs_list = item.get("generated_summaries", [])
            found = False
            for idx, existing in enumerate(gs_list):
                if existing.get("prompt_name") == "Baseline":
                    gs_list[idx] = clean_entry
                    found = True
                    break
            if not found:
                raise ValueError(f"Không tìm thấy Baseline trong {merged_path} cho guid={g}")
            replaced += 1

        if replaced != len(target_guids):
            raise ValueError(f"{merged_path}: chỉ thay {replaced}/{len(target_guids)} mẫu.")

        doc.setdefault("run", {})["baseline_patch_meta"] = patch_meta
        atomic_save_json(merged_path, doc)
        print(f"Đã merge xong {replaced} mẫu Baseline vào: {merged_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chạy bù 352 mẫu Baseline thiếu reasoning_tokens trên OpenRouter.")
    parser.add_argument("--source", default=str(PRIMARY_SOURCE_PATH))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--openrouter-providers", default=DEFAULT_PROVIDERS)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--max-cost", type=float, default=0.80)
    parser.add_argument("--limit", type=int, default=None, help="Chỉ chạy tối đa N mẫu chưa hoàn tất (pilot).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-credits", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--merge", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    source_path = Path(args.source)
    checkpoint_path = Path(args.checkpoint)

    if args.dry_run:
        return run_dry_run(source_path, checkpoint_path)
    if args.merge:
        return run_merge(source_path, checkpoint_path)

    cfg = read_provider_configs(ENV_PATH).get("openrouter", {})
    api_key = cfg.get("api_key", "").strip()
    if not api_key:
        raise ValueError("Chưa có OPENROUTER_API_KEY trong .env.")

    if args.check_credits:
        info = fetch_openrouter_credits_and_pricing(api_key, args.model.strip())
        print_credit_report(info)
        return 0

    if args.workers < 1:
        raise ValueError("--workers phải >= 1.")

    baseline_prompt, target_items, _ = extract_baseline_prompt_and_targets(source_path)
    provider_order = [p.strip() for p in (args.openrouter_providers or "").split(",") if p.strip()]
    request_settings = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "reasoning": {"enabled": True},
        "provider": {"order": provider_order, "allow_fallbacks": True} if provider_order else None,
        "usage": {"include": True},
    }

    state = load_or_init_checkpoint(
        checkpoint_path,
        model=args.model,
        baseline_prompt=baseline_prompt,
        target_items=target_items,
        request_settings=request_settings,
        resume=args.resume,
    )

    entries_by_guid: Dict[str, dict] = state["entries_by_guid"]
    pending_items: List[dict] = []
    for item in target_items:
        g = str(record_guid(item))
        if args.resume and is_valid_patched_entry(entries_by_guid.get(g)):
            continue
        pending_items.append(item)

    if args.limit is not None:
        pending_items = pending_items[: args.limit]

    print(
        f"Tổng mục tiêu: {len(target_items)} | Đã hợp lệ: {len(target_items) - len(pending_items) if args.limit is None else sum(1 for it in target_items if is_valid_patched_entry(entries_by_guid.get(str(record_guid(it)))))} "
        f"| Sẽ chạy lượt này: {len(pending_items)}"
    )
    if not pending_items:
        print("Không còn mẫu nào cần chạy.")
        return 0

    headers = make_headers(api_key)
    state_lock = threading.Lock()
    rate_lock = threading.Lock()
    stop_event = threading.Event()
    next_allowed_at = 0.0
    thread_local = threading.local()
    clients: List[httpx.Client] = []
    clients_lock = threading.Lock()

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

    def process_item(item: dict) -> bool:
        if stop_event.is_set():
            return False
        acquire_slot()
        if stop_event.is_set():
            return False

        guid = str(record_guid(item))
        req_meta = build_prompt_request(baseline_prompt, item, "document")
        cli = get_client()

        cur_max_tokens = args.max_tokens
        reasoning_retry_count = 0
        cur_order = list(provider_order)
        cur_fallbacks = True
        fatal = False
        entry: dict = {"prompt_name": "Baseline", "summary": None, "status": "error"}

        # Tối đa 4 lần thử cho lỗi mạng/HTTP/length + tối đa 2 lần retry riêng cho guard reasoning_tokens==0
        http_attempt = 0
        while True:
            if stop_event.is_set():
                return False
            body = build_baseline_payload(
                model=args.model,
                user_prompt=req_meta["user_prompt"],
                max_tokens=cur_max_tokens,
                temperature=args.temperature,
                provider_order=cur_order,
                allow_fallbacks=cur_fallbacks,
            )
            try:
                status_code, resp_json = call_openrouter_once(cli, headers, body, timeout=180.0)
                if status_code != 200 or resp_json.get("error"):
                    err_obj = resp_json.get("error") if isinstance(resp_json, dict) else None
                    err_code = err_obj.get("code") if isinstance(err_obj, dict) else status_code
                    err_msg = (
                        err_obj.get("message", str(err_obj))
                        if isinstance(err_obj, dict)
                        else f"HTTP {status_code}"
                    )
                    effective_code = (
                        status_code if status_code != 200 else (err_code if isinstance(err_code, int) else 500)
                    )
                    if effective_code in RETRYABLE_STATUS_CODES and http_attempt < 3:
                        wait_s = 5 * (2 ** http_attempt)
                        http_attempt += 1
                        print(f"  [guid={guid} HTTP {effective_code}] Nghỉ {wait_s}s thử lại ({http_attempt}/3)...")
                        time.sleep(wait_s)
                        acquire_slot()
                        continue
                    entry["error"] = {
                        "type": "OpenRouterHTTPError",
                        "http_status": effective_code,
                        "message": str(err_msg)[:300],
                    }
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
                        print(f"  [guid={guid} length] Tăng max_tokens -> {next_max} và thử lại...")
                        acquire_slot()
                        continue

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Nội dung trả về rỗng (finish_reason={finish_reason}).")

                usage = resp_json.get("usage") or {}
                rt = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)

                entry = {
                    "prompt_name": "Baseline",
                    "summary": text.strip(),
                    "status": "success" if finish_reason == "stop" else "incomplete",
                    "finish_reason": finish_reason,
                    "provider_used": resp_json.get("provider"),
                    "usage": usage,
                    "reasoning_retry_count": reasoning_retry_count,
                }

                if finish_reason == "stop" and rt <= 0:
                    if reasoning_retry_count < 2:
                        reasoning_retry_count += 1
                        cur_order = ["DeepInfra"]
                        cur_fallbacks = False
                        print(
                            f"  [guid={guid} rt=0, prov={resp_json.get('provider')}] "
                            f"Retry reasoning #{reasoning_retry_count}/2 khóa DeepInfra..."
                        )
                        acquire_slot()
                        continue
                    entry["status"] = "no_reasoning"
                    entry["error"] = {
                        "type": "NoReasoningTokens",
                        "message": "reasoning_tokens == 0 sau 2 lần retry DeepInfra.",
                    }
                break

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if http_attempt < 3:
                    wait_s = 5 * (2 ** http_attempt)
                    http_attempt += 1
                    print(f"  [guid={guid} {type(exc).__name__}] Nghỉ {wait_s}s thử lại ({http_attempt}/3)...")
                    time.sleep(wait_s)
                    acquire_slot()
                    continue
                entry["error"] = {"type": type(exc).__name__, "http_status": None, "message": str(exc)[:300]}
                break
            except Exception as exc:
                entry["error"] = {"type": type(exc).__name__, "http_status": None, "message": str(exc)[:300]}
                break

        with state_lock:
            state["entries_by_guid"][guid] = entry
            total_cost = recompute_checkpoint_counters(state)
            atomic_save_json(checkpoint_path, state)

            rt = get_reasoning_tokens(entry)
            u = entry.get("usage") or {}
            w = len((entry.get("summary") or "").split())
            print(
                f"[{state['run']['successful_requests']}/{state['run']['total_requests']}] "
                f"guid={guid} -> {entry['status']} (w={w}, reas={rt}, out={u.get('completion_tokens', 0)}, "
                f"cost=${float(u.get('cost') or 0.0):.5f}, total=${total_cost:.4f}, prov={entry.get('provider_used', '-')})"
            )
            if fatal:
                stop_event.set()
                state["run"]["status"] = "failed"
                return True
            if args.max_cost is not None and total_cost >= args.max_cost:
                stop_event.set()
                state["run"]["status"] = "budget_reached"
                print(f"  [Ngưỡng chi phí] Đã đạt ${total_cost:.4f} >= ${args.max_cost:.2f}, dừng an toàn.")
                return True
        return False

    try:
        if args.workers == 1:
            for item in pending_items:
                if process_item(item):
                    break
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(process_item, item) for item in pending_items]
                for fut in futures:
                    if fut.result() or stop_event.is_set():
                        executor.shutdown(wait=True, cancel_futures=True)
                        break
        if state["run"]["status"] == "running":
            all_ok = all(is_valid_patched_entry(entries_by_guid.get(str(record_guid(it)))) for it in target_items)
            state["run"]["status"] = "completed" if all_ok else "partial_or_errors"
    finally:
        state["run"]["finished_at"] = datetime.now(timezone.utc).isoformat()
        total_cost = recompute_checkpoint_counters(state)
        atomic_save_json(checkpoint_path, state)
        for cli in clients:
            cli.close()

    ok_count = sum(1 for it in target_items if is_valid_patched_entry(entries_by_guid.get(str(record_guid(it)))))
    print(f"\nKết thúc lượt chạy: {ok_count}/{len(target_items)} mẫu hợp lệ | total_cost=${total_cost:.4f}")
    return 0 if ok_count == len(target_items) else 1


if __name__ == "__main__":
    raise SystemExit(main())

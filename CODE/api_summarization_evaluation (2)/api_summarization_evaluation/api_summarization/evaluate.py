"""Module đánh giá chất lượng tóm tắt đa chiều cho API Summarization.

Kế thừa toàn bộ logic, công thức và tham số đánh giá từ baseline notebook load.ipynb:
1. ROUGE (1, 2, L) và SacreBLEU cho từng prompt so với human reference summary.
2. BertScore theo 3 nhóm đối chiếu (Prompt vs Summary, Prompt vs Document, Summary vs Document).
3. Đánh giá bản tóm tắt con người so với văn bản gốc.
4. Đánh giá bản tóm tắt AI so với văn bản gốc.
5. Phân tích tương quan Pearson và Spearman giữa bản người và bản AI.
6. Tính toán chỉ số chất lượng văn bản nâng cao (Quality Metrics: n-gram lặp, câu lặp,
   chuyển tiếp mạch lạc, điểm tổng hợp Overall Score).
7. Xuất 3 biểu đồ trực quan hóa định dạng PNG chất lượng cao (300 DPI).

Tất cả đường dẫn và tham số được nạp tự động từ .env và hỗ trợ tham số dòng lệnh CLI.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Chạy headless, không mở cửa sổ GUI gây nghẽn tiến trình
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sacrebleu
import torch
from bert_score import score as bert_score
from rouge_score import rouge_scorer
from scipy.stats import pearsonr, spearmanr

# Đảm bảo mã hóa UTF-8 khi in trên console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load_env_config(base_dir: Optional[Path] = None) -> Dict[str, str]:
    """Nạp cấu hình đánh giá từ file .env cục bộ mà không cần thư viện ngoài.

    Args:
        base_dir: Thư mục chứa file .env. Mặc định là thư mục chứa script này.

    Returns:
        Dict chứa các giá trị cấu hình tương ứng.
    """
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent

    env_path = base_dir / ".env"
    configs: Dict[str, str] = {}
    if env_path.exists():
        with env_path.open("r", encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    configs[key.strip()] = val.strip().strip("'\"")

    # Fallback biến môi trường hệ thống
    for key in ["EVAL_INPUT_JSON", "EVAL_DATASET_PATH", "EVAL_OUTPUT_DIR", "EVAL_BERT_MODEL"]:
        if key not in configs and key in os.environ:
            configs[key] = os.environ[key].strip()

    return configs


def parse_csv_file(file_path: Path) -> List[Dict[str, str]]:
    """Đọc và chuẩn hóa file CSV dữ liệu nguồn (hỗ trợ UTF-8 BOM và tự nhận diện delimiter)."""
    with file_path.open("r", encoding="utf-8-sig", errors="replace") as f:
        content = f.read().lstrip("\ufeff")

    if not content.strip():
        return []

    csv.field_size_limit(25 * 1024 * 1024)
    first_line = content.splitlines()[0]
    delimiter = max((",", ";", "\t"), key=lambda d: len(next(csv.reader([first_line], delimiter=d), [])))
    reader = csv.reader(io.StringIO(content, newline=""), delimiter=delimiter)
    headers = [h.strip() for h in next(reader, [])]
    rows = []
    for values in reader:
        if not values or all(not v.strip() for v in values):
            continue
        row = dict(zip(headers, [v.strip() for v in values]))
        rows.append(row)
    return rows


def load_dataset_lookup(dataset_path: Optional[Path]) -> Dict[str, Dict[str, str]]:
    """Tải dataset gốc để làm từ điển tra cứu theo id/guid."""
    if not dataset_path or not dataset_path.exists():
        return {}

    lookup: Dict[str, Dict[str, str]] = {}
    ext = dataset_path.suffix.lower()
    if ext == ".csv":
        rows = parse_csv_file(dataset_path)
    elif ext in {".json", ".jsonl"}:
        with dataset_path.open("r", encoding="utf-8-sig", errors="replace") as f:
            if ext == ".jsonl":
                rows = [json.loads(line) for line in f if line.strip()]
            else:
                data = json.load(f)
                rows = data.get("data", data) if isinstance(data, dict) else data
    else:
        return {}

    for row in rows:
        key = str(row.get("guid") or row.get("id") or "").strip()
        if key:
            lookup[key] = row
    return lookup


def prepare_evaluation_dataframe(
    json_path: Path,
    dataset_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """Đọc file JSON kết quả tóm tắt, chuẩn hóa thành DataFrame cho đánh giá.

    Args:
        json_path: Đường dẫn đến file JSON tóm tắt (ví dụ summaries_openai_...json).
        dataset_path: Đường dẫn dataset gốc (tùy chọn) để ghép thêm thông tin.

    Returns:
        Tuple gồm (DataFrame chuẩn hóa, danh sách tên các cột prompt, thông tin metadata của lượt chạy).
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file JSON input: {json_path.resolve()}")

    with json_path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)

    run_meta = payload.get("run", {})
    records = payload.get("data", [])
    if not records and isinstance(payload, list):
        records = payload

    if not records:
        raise ValueError(f"File JSON không chứa danh sách bản ghi tóm tắt: {json_path}")

    dataset_lookup = load_dataset_lookup(dataset_path) if dataset_path else {}

    # Lấy danh sách tên prompt dự kiến
    prompts_meta = run_meta.get("prompts", [])
    expected_prompt_names = [p["name"] for p in prompts_meta if isinstance(p, dict) and "name" in p]

    flat_rows: List[Dict[str, Any]] = []
    discovered_prompts: set[str] = set()

    doc_field_pref = run_meta.get("document_field", "article")

    for idx, item in enumerate(records, 1):
        item_id = str(item.get("guid") or item.get("id") or idx).strip()
        title = str(item.get("title") or "").strip()

        # Tìm trường văn bản gốc (document)
        document = str(item.get(doc_field_pref) or item.get("document") or item.get("article") or "").strip()
        # Tìm trường tóm tắt người (human summary)
        summary = str(item.get("abstract") or item.get("summary") or "").strip()

        # Nếu còn thiếu trong JSON input, tra cứu từ dataset gốc
        if item_id in dataset_lookup:
            orig = dataset_lookup[item_id]
            if not document:
                document = str(orig.get(doc_field_pref) or orig.get("document") or orig.get("article") or "").strip()
            if not summary:
                summary = str(orig.get("abstract") or orig.get("summary") or "").strip()
            if not title:
                title = str(orig.get("title") or "").strip()

        row: Dict[str, Any] = {
            "id": item_id,
            "title": title,
            "document": document,
            "summary": summary,
        }

        # Trích xuất các bản tóm tắt AI
        gen_summaries = item.get("generated_summaries", [])
        if isinstance(gen_summaries, list):
            for gen in gen_summaries:
                p_name = gen.get("prompt_name") or f"p{len(discovered_prompts)}"
                discovered_prompts.add(p_name)
                # Nếu request gặp lỗi, đánh dấu ERROR: để bộ đánh giá loại trừ như baseline
                if gen.get("status") == "error":
                    row[p_name] = f"ERROR: {gen.get('summary', 'api error')}"
                else:
                    row[p_name] = str(gen.get("summary") or "").strip()

        flat_rows.append(row)

    df = pd.DataFrame(flat_rows)
    for col in ["id", "title", "document", "summary"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    # Thứ tự ưu tiên của danh sách prompt
    prompt_cols: List[str] = []
    for name in expected_prompt_names:
        if name in df.columns and name not in prompt_cols:
            prompt_cols.append(name)
    for name in sorted(discovered_prompts):
        if name in df.columns and name not in prompt_cols:
            prompt_cols.append(name)

    for p_col in prompt_cols:
        df[p_col] = df[p_col].fillna("").astype(str)

    return df, prompt_cols, run_meta


# ==============================================================================
# HÀM BỔ TRỢ ĐO ĐẠC NÂNG CAO (BASELINE QUALITY METRICS TỪ NOTEBOOK LOAD.IPYNB)
# ==============================================================================

def tokenize_words(text: Any) -> List[str]:
    """Tách danh sách từ, hỗ trợ tiếng Việt có dấu và từ ghép."""
    return re.findall(r"\b\w+(?:['’-]\w+)*\b", str(text).lower(), flags=re.UNICODE)


def split_sentences(text: Any) -> List[str]:
    """Tách các câu dựa theo dấu câu kết thúc (. ? ! hoặc xuống dòng)."""
    parts = re.split(r"(?<=[.!?])\s+|[\r\n]+", str(text).strip())
    return [p.strip() for p in parts if p.strip()]


def calculate_repeated_ngram_rate(text: str, n: int = 3) -> float:
    """Tính tỷ lệ lặp lại n-gram (mặc định trigram)."""
    tokens = tokenize_words(text)
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(ngrams) if ngrams else 0.0


def compute_token_cosine_similarity(left: str, right: str) -> float:
    """Tính Cosine Similarity từ vựng giữa hai chuỗi."""
    left_counts, right_counts = Counter(tokenize_words(left)), Counter(tokenize_words(right))
    vocabulary = set(left_counts) | set(right_counts)
    if not vocabulary:
        return 0.0
    dot = sum(left_counts[token] * right_counts[token] for token in vocabulary)
    left_norm = math.sqrt(sum(v * v for v in left_counts.values()))
    right_norm = math.sqrt(sum(v * v for v in right_counts.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def calculate_sentence_redundancy(text: str, threshold: float = 0.80) -> float:
    """Tính tỷ lệ câu lặp ngữ nghĩa hoặc tương đồng từ vựng cao (threshold >= 0.80)."""
    items = split_sentences(text)
    if len(items) < 2:
        return 0.0
    similarities = [
        compute_token_cosine_similarity(items[i], items[j])
        for i in range(len(items))
        for j in range(i + 1, len(items))
    ]
    return sum(v >= threshold for v in similarities) / len(similarities) if similarities else 0.0


def calculate_transition_coherence(text: str) -> float:
    """Tính tính mạch lạc chuyển đoạn (độ tương đồng trung bình giữa các câu liền kề)."""
    items = split_sentences(text)
    if len(items) < 2:
        return 1.0 if items else 0.0
    return float(np.mean([
        compute_token_cosine_similarity(items[i], items[i + 1])
        for i in range(len(items) - 1)
    ]))


def minmax_scale(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Chuẩn hóa Min-Max chuỗi số liệu về khoảng 0.0 - 1.0."""
    values = pd.to_numeric(series, errors="coerce")
    low, high = values.min(), values.max()
    if pd.isna(low) or high == low:
        result = pd.Series(1.0, index=series.index)
    else:
        result = (values - low) / (high - low)
    return result if higher_is_better else 1.0 - result


# ==============================================================================
# PIPELINE ĐÁNH GIÁ TRUNG TÂM (EVALUATION PIPELINE)
# ==============================================================================

def run_evaluation(
    df: pd.DataFrame,
    prompt_cols: List[str],
    output_dir: Path,
    bert_model: str = "xlm-roberta-base",
) -> Dict[str, Any]:
    """Thực hiện đầy đủ các giai đoạn đánh giá theo baseline load.ipynb."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    df_detailed = df.copy()

    # --------------------------------------------------------------------------
    # 1. ROUGE & BLEU: Mỗi prompt vs Human Summary
    # --------------------------------------------------------------------------
    print("\n[EVALUATE][1/7] Đánh giá ROUGE & BLEU: Prompt vs Human Summary...")
    summary_records = []
    for p_col in prompt_cols:
        valid_mask = (
            df[p_col].str.strip().ne("")
            & ~df[p_col].str.startswith("ERROR:")
            & df["summary"].str.strip().ne("")
        )
        candidates = df.loc[valid_mask, p_col].tolist()
        references = df.loc[valid_mask, "summary"].tolist()
        valid_indices = df.index[valid_mask]

        if not candidates:
            print(f"  - [{p_col}]: Không có dữ liệu hợp lệ. Bỏ qua.")
            continue

        r1_list, r2_list, rl_list, bleu_list = [], [], [], []
        for cand, ref in zip(candidates, references):
            scores = scorer.score(ref, cand)
            r1_list.append(scores["rouge1"].fmeasure * 100)
            r2_list.append(scores["rouge2"].fmeasure * 100)
            rl_list.append(scores["rougeL"].fmeasure * 100)
            bleu_list.append(sacrebleu.sentence_bleu(cand, [ref]).score)

        df_detailed.loc[valid_indices, f"{p_col}_ROUGE-1"] = r1_list
        df_detailed.loc[valid_indices, f"{p_col}_ROUGE-2"] = r2_list
        df_detailed.loc[valid_indices, f"{p_col}_ROUGE-L"] = rl_list
        df_detailed.loc[valid_indices, f"{p_col}_BLEU"] = bleu_list

        summary_records.append({
            "Prompt": p_col,
            "Số mẫu đánh giá": len(candidates),
            "ROUGE-1 (F1)": round(float(np.mean(r1_list)), 2),
            "ROUGE-2 (F1)": round(float(np.mean(r2_list)), 2),
            "ROUGE-L (F1)": round(float(np.mean(rl_list)), 2),
            "BLEU": round(float(np.mean(bleu_list)), 2),
        })
        print(f"  + [{p_col}] ({len(candidates)} mẫu) -> R1: {np.mean(r1_list):.2f}, R2: {np.mean(r2_list):.2f}, RL: {np.mean(rl_list):.2f}, BLEU: {np.mean(bleu_list):.2f}")

    df_summary = pd.DataFrame(summary_records)
    summary_csv = output_dir / "evaluation_summary.csv"
    df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # 2. BertScore: 3 nhóm đối chiếu chuẩn
    # --------------------------------------------------------------------------
    print(f"\n[EVALUATE][2/7] Đánh giá BertScore với model '{bert_model}'...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  + Thiết bị BertScore: {device.upper()}")

    comparison_specs = []
    for p_col in prompt_cols:
        comparison_specs.append((f"{p_col} vs original summary", p_col, "summary"))
        comparison_specs.append((f"{p_col} vs original text", p_col, "document"))
    comparison_specs.append(("original summary vs original text", "summary", "document"))

    bertscore_rows = []
    for comp_name, cand_col, ref_col in comparison_specs:
        valid_mask = (
            df[cand_col].str.strip().ne("")
            & df[ref_col].str.strip().ne("")
            & ~df[cand_col].str.startswith("ERROR:")
        )
        candidates = df.loc[valid_mask, cand_col].tolist()
        references = df.loc[valid_mask, ref_col].tolist()
        valid_indices = df.index[valid_mask]

        if not candidates:
            continue

        print(f"  + Đang tính [{comp_name}] ({len(candidates)} mẫu)...")
        try:
            P, R, F1 = bert_score(
                candidates,
                references,
                model_type=bert_model,
                device=device,
                verbose=False,
                batch_size=4,
            )
            p_vals = (P.detach().cpu().numpy() * 100).tolist()
            r_vals = (R.detach().cpu().numpy() * 100).tolist()
            f1_vals = (F1.detach().cpu().numpy() * 100).tolist()
        except Exception as exc:
            print(f"    [BertScore Lỗi] {exc}")
            p_vals = [np.nan] * len(candidates)
            r_vals = [np.nan] * len(candidates)
            f1_vals = [np.nan] * len(candidates)

        for row_idx, p_v, r_v, f1_v in zip(valid_indices, p_vals, r_vals, f1_vals):
            row = df.loc[row_idx]
            bertscore_rows.append({
                "id": row.get("id", row_idx),
                "Comparison": comp_name,
                "Candidate column": cand_col,
                "Reference column": ref_col,
                "BertScore-P": p_v,
                "BertScore-R": r_v,
                "BertScore-F1": f1_v,
            })

        df_detailed.loc[valid_indices, f"{comp_name}_BertScore-P"] = p_vals
        df_detailed.loc[valid_indices, f"{comp_name}_BertScore-R"] = r_vals
        df_detailed.loc[valid_indices, f"{comp_name}_BertScore-F1"] = f1_vals

    bertscore_df = pd.DataFrame(bertscore_rows)
    bertscore_csv = output_dir / "bertscore_comparisons.csv"
    bertscore_df.to_csv(bertscore_csv, index=False, encoding="utf-8-sig")

    detailed_csv = output_dir / "output_with_scores.csv"
    df_detailed.to_csv(detailed_csv, index=False, encoding="utf-8-sig")

    # Bổ sung BERTScore-F1 vào bảng summary tổng hợp (đối chiếu Prompt vs Human Summary)
    if not bertscore_df.empty and not df_summary.empty:
        vs_summary_mask = bertscore_df["Comparison"].str.endswith(" vs original summary")
        bert_means = (
            bertscore_df[vs_summary_mask]
            .groupby("Candidate column")["BertScore-F1"]
            .mean()
            .to_dict()
        )
        df_summary["BERTScore-F1"] = df_summary["Prompt"].map(bert_means).round(2)
        df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # 3. Đánh giá Human Summary vs Document gốc
    # --------------------------------------------------------------------------
    print("\n[EVALUATE][3/7] Đánh giá Human Summary vs Document gốc...")
    human_valid = df["summary"].str.strip().ne("") & df["document"].str.strip().ne("")
    human_records = []
    for _, row in df.loc[human_valid].iterrows():
        cand = row["summary"]
        ref = row["document"]
        scores = scorer.score(ref, cand)
        bleu = sacrebleu.sentence_bleu(cand, [ref]).score
        human_records.append({
            "id": row.get("id", ""),
            "title": row.get("title", ""),
            "ROUGE-1 (F1)": scores["rouge1"].fmeasure * 100,
            "ROUGE-2 (F1)": scores["rouge2"].fmeasure * 100,
            "ROUGE-L (F1)": scores["rougeL"].fmeasure * 100,
            "BLEU": bleu,
        })
    human_df = pd.DataFrame(human_records)
    human_csv = output_dir / "human_summary_evaluation.csv"
    human_df.to_csv(human_csv, index=False, encoding="utf-8-sig")
    print(f"  + Đã đánh giá {len(human_df)} bản tóm tắt của con người so với văn bản gốc.")

    # --------------------------------------------------------------------------
    # 4. Đánh giá AI Summaries vs Document gốc
    # --------------------------------------------------------------------------
    print("\n[EVALUATE][4/7] Đánh giá AI Summaries vs Document gốc...")
    ai_records = []
    for p_col in prompt_cols:
        p_mask = (
            df[p_col].str.strip().ne("")
            & ~df[p_col].str.startswith("ERROR:")
            & df["document"].str.strip().ne("")
        )
        for _, row in df.loc[p_mask].iterrows():
            cand = row[p_col]
            ref = row["document"]
            scores = scorer.score(ref, cand)
            bleu = sacrebleu.sentence_bleu(cand, [ref]).score
            ai_records.append({
                "Prompt": p_col,
                "id": row.get("id", ""),
                "title": row.get("title", ""),
                "ROUGE-1 (F1)": scores["rouge1"].fmeasure * 100,
                "ROUGE-2 (F1)": scores["rouge2"].fmeasure * 100,
                "ROUGE-L (F1)": scores["rougeL"].fmeasure * 100,
                "BLEU": bleu,
            })
    ai_df = pd.DataFrame(ai_records)
    ai_csv = output_dir / "ai_summary_evaluation.csv"
    ai_df.to_csv(ai_csv, index=False, encoding="utf-8-sig")
    print(f"  + Đã đánh giá {ai_df['Prompt'].nunique() if not ai_df.empty else 0} prompt AI trên {len(ai_df)} bản ghi so với văn bản gốc.")

    # --------------------------------------------------------------------------
    # 5. Phân tích tương quan Pearson & Spearman giữa Human và AI
    # --------------------------------------------------------------------------
    print("\n[EVALUATE][5/7] Phân tích tương quan Human vs AI...")
    metrics_to_corr = ["ROUGE-1 (F1)", "ROUGE-2 (F1)", "ROUGE-L (F1)", "BLEU"]
    corr_rows = []
    if not human_df.empty and not ai_df.empty:
        human_mean = human_df.groupby("id")[metrics_to_corr].mean().add_suffix("_human")
        ai_mean = ai_df.groupby("id")[metrics_to_corr].mean().add_suffix("_ai")
        merged_corr = human_mean.join(ai_mean, how="inner").dropna()
        if len(merged_corr) >= 2:
            for metric in metrics_to_corr:
                x = merged_corr[f"{metric}_human"]
                y = merged_corr[f"{metric}_ai"]
                try:
                    pr = pearsonr(x, y).statistic
                except Exception:
                    pr = np.nan
                try:
                    sr = spearmanr(x, y).statistic
                except Exception:
                    sr = np.nan
                corr_rows.append({
                    "Metric": metric,
                    "Pearson r": round(float(pr), 3) if pd.notna(pr) else np.nan,
                    "Spearman rho": round(float(sr), 3) if pd.notna(sr) else np.nan,
                    "Số mẫu": len(merged_corr),
                })
    corr_df = pd.DataFrame(corr_rows)
    corr_csv = output_dir / "summary_correlation.csv"
    corr_df.to_csv(corr_csv, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # 6. Quality Metrics nâng cao (Độ dài, lặp, mạch lạc, Overall score)
    # --------------------------------------------------------------------------
    print("\n[EVALUATE][6/7] Tính toán Quality Metrics nâng cao...")
    length_rows = []
    for p_col in prompt_cols:
        valid_mask = (
            df["document"].str.strip().ne("")
            & df[p_col].str.strip().ne("")
            & ~df[p_col].str.startswith("ERROR:")
        )
        for _, row in df.loc[valid_mask, ["document", p_col]].iterrows():
            doc_words = tokenize_words(row["document"])
            sum_words = tokenize_words(row[p_col])
            doc_count = len(doc_words)
            sum_count = len(sum_words)
            comp_ratio = sum_count / doc_count if doc_count else np.nan
            reduction = (1 - comp_ratio) * 100 if pd.notna(comp_ratio) else np.nan
            length_rows.append({
                "Prompt": p_col,
                "Word count": sum_count,
                "Sentence count": len(split_sentences(row[p_col])),
                "Document word count": doc_count,
                "Compression ratio": comp_ratio,
                "Reduction percentage": reduction,
                "Repeated trigram rate": calculate_repeated_ngram_rate(row[p_col], 3),
                "Repeated sentence rate": calculate_sentence_redundancy(row[p_col]),
                "Unique word ratio": len(set(sum_words)) / sum_count if sum_count else np.nan,
                "Transition coherence": calculate_transition_coherence(row[p_col]),
            })

    length_detail_df = pd.DataFrame(length_rows)
    quality_detail_csv = output_dir / "prompt_quality_detail.csv"
    length_detail_df.to_csv(quality_detail_csv, index=False, encoding="utf-8-sig")

    quality_summary_df = pd.DataFrame()
    if not length_detail_df.empty and not ai_df.empty and not bertscore_df.empty:
        length_summary = length_detail_df.groupby("Prompt", as_index=False).mean(numeric_only=True)
        content_ai = ai_df.groupby("Prompt", as_index=False)[metrics_to_corr].mean()
        bert_doc = bertscore_df[bertscore_df["Reference column"].eq("document")].copy()
        bert_doc["Prompt"] = bert_doc["Candidate column"]
        bert_mean = bert_doc.groupby("Prompt", as_index=False)[["BertScore-P", "BertScore-R", "BertScore-F1"]].mean()

        quality = content_ai.merge(bert_mean, on="Prompt", how="inner").merge(length_summary, on="Prompt", how="inner")
        if not quality.empty:
            content_metrics = ["ROUGE-1 (F1)", "ROUGE-2 (F1)", "ROUGE-L (F1)", "BLEU", "BertScore-P", "BertScore-R", "BertScore-F1"]
            norm_content = pd.DataFrame({m: minmax_scale(quality[m]) for m in content_metrics})
            quality["Content score"] = norm_content.mean(axis=1) * 100
            quality["Conciseness score"] = (
                0.40 * minmax_scale(quality["Repeated trigram rate"], False)
                + 0.30 * minmax_scale(quality["Repeated sentence rate"], False)
                + 0.30 * minmax_scale(quality["Unique word ratio"], True)
            ) * 100
            quality["Coherence score"] = minmax_scale(quality["Transition coherence"], True) * 100
            quality["Overall score"] = (
                0.60 * quality["Content score"]
                + 0.20 * quality["Conciseness score"]
                + 0.20 * quality["Coherence score"]
            )
            quality_summary_df = quality.sort_values("Overall score", ascending=False)
            quality_csv = output_dir / "prompt_quality_metrics.csv"
            quality_summary_df.to_csv(quality_csv, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # 7. Trực quan hóa & Xuất biểu đồ PNG (300 DPI)
    # --------------------------------------------------------------------------
    print("\n[EVALUATE][7/7] Tạo các biểu đồ trực quan hóa...")
    generate_charts(output_dir, bertscore_df, df_summary, human_df, ai_df, corr_df)

    print(f"\n[EVALUATE] Hoàn tất đánh giá toàn diện! Báo cáo được lưu tại:\n  👉 {output_dir.resolve()}")
    return {
        "summary": df_summary,
        "bertscore": bertscore_df,
        "human_eval": human_df,
        "ai_eval": ai_df,
        "correlation": corr_df,
        "quality_metrics": quality_summary_df,
    }


def generate_charts(
    output_dir: Path,
    bertscore_df: pd.DataFrame,
    df_summary: pd.DataFrame,
    human_df: pd.DataFrame,
    ai_df: pd.DataFrame,
    corr_df: pd.DataFrame,
) -> None:
    """Tạo và lưu 3 biểu đồ trực quan hóa đúng như baseline trong notebook load.ipynb."""
    # Biểu đồ 1: BertScore B1 vs B2 (so sánh với văn bản gốc)
    if not bertscore_df.empty:
        try:
            b_df = bertscore_df[bertscore_df["Reference column"].eq("document")].copy()
            if not b_df.empty:
                cols = ["BertScore-P", "BertScore-R", "BertScore-F1"]
                b_df[cols] = b_df[cols].apply(pd.to_numeric, errors="coerce")
                means = b_df.groupby("Comparison", sort=False)[cols].mean().dropna(how="all")

                b1_name = "original summary vs original text"
                b2_names = [n for n in means.index if n != b1_name]
                ordered = ([b1_name] if b1_name in means.index else []) + b2_names
                means = means.loc[ordered]

                labels = [
                    "B1: original summary" if n == b1_name else f"B2: {n.split(' vs original text')[0]}"
                    for n in means.index
                ]
                plot_data = means.copy()
                plot_data.index = labels

                fig, ax = plt.subplots(figsize=(14, 7), dpi=180)
                plot_data.plot(
                    kind="bar",
                    ax=ax,
                    color=["#4C78A8", "#F58518", "#54A24B"],
                    edgecolor="black",
                    linewidth=0.7,
                )
                ax.set_title("BertScore: Original Summary vs Prompt Summaries\nCompared with the Original Text", fontsize=14, fontweight="bold", pad=15)
                ax.set_xlabel("Comparison group", fontsize=11, fontweight="bold")
                ax.set_ylabel("Average BertScore (0–100)", fontsize=11, fontweight="bold")
                ax.set_ylim(0, 100)
                ax.tick_params(axis="x", rotation=25)
                ax.grid(axis="y", linestyle="--", alpha=0.45)
                ax.legend(["BertScore-P", "BertScore-R", "BertScore-F1"], title="Metric", loc="lower right")

                for container in ax.containers:
                    ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8)

                plt.tight_layout()
                img1_path = output_dir / "bertscore_B1_vs_B2_original_text.png"
                fig.savefig(img1_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"  + Đã lưu biểu đồ: {img1_path.name}")
        except Exception as exc:
            print(f"  - Lỗi khi vẽ biểu đồ BertScore B1 vs B2: {exc}")

    # Biểu đồ 2: So sánh ROUGE, BLEU, BERTScore giữa các prompt
    if not df_summary.empty:
        try:
            metrics = ["ROUGE-1 (F1)", "ROUGE-2 (F1)", "ROUGE-L (F1)", "BLEU", "BERTScore-F1"]
            valid_metrics = [m for m in metrics if m in df_summary.columns]
            prompts = df_summary["Prompt"].tolist()
            n_prompts = len(prompts)
            n_metrics = len(valid_metrics)

            if n_prompts > 0 and n_metrics > 0:
                fig = plt.figure(figsize=(12, 6.5), dpi=180)
                colors = plt.cm.Set2(np.linspace(0, 1, max(n_prompts, 3)))
                x = np.arange(n_metrics)
                bar_width = 0.8 / n_prompts

                for i, prompt_name in enumerate(prompts):
                    row_vals = df_summary.loc[df_summary["Prompt"] == prompt_name, valid_metrics].iloc[0]
                    vals = pd.to_numeric(row_vals, errors="coerce").to_numpy(dtype=float)
                    offset = (i - n_prompts / 2 + 0.5) * bar_width
                    bars = plt.bar(
                        x + offset,
                        vals,
                        width=bar_width,
                        label=prompt_name,
                        color=colors[i],
                        edgecolor="black",
                        linewidth=0.8,
                        alpha=0.9,
                    )
                    for bar in bars:
                        h = bar.get_height()
                        if np.isfinite(h) and h > 0:
                            plt.annotate(
                                f"{h:.1f}",
                                xy=(bar.get_x() + bar.get_width() / 2, h),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha="center",
                                va="bottom",
                                fontsize=8.5,
                                fontweight="bold",
                            )

                plt.title("So Sánh Hiệu Suất Tóm Tắt Giữa Các Prompt (ROUGE, BLEU, BERTScore)", fontsize=14, fontweight="bold", pad=15)
                plt.xlabel("Chỉ Số Đánh Giá (Metrics)", fontsize=12, fontweight="bold", labelpad=10)
                plt.ylabel("Điểm Đánh Giá (Thang điểm 0 - 100)", fontsize=12, fontweight="bold", labelpad=10)
                plt.xticks(x, valid_metrics, fontsize=11, fontweight="bold")
                plt.ylim(0, 110)
                plt.legend(title="Các Prompt", title_fontsize=11, fontsize=10, loc="upper left", frameon=True, shadow=True)
                plt.grid(axis="y", linestyle="--", alpha=0.6)

                plt.tight_layout()
                img2_path = output_dir / "chart_prompt_comparison.png"
                fig.savefig(img2_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"  + Đã lưu biểu đồ: {img2_path.name}")
        except Exception as exc:
            print(f"  - Lỗi khi vẽ biểu đồ so sánh Prompt: {exc}")

    # Biểu đồ 3: Biểu đồ kép điểm trung bình và tương quan Pearson / Spearman
    if not human_df.empty and not ai_df.empty and not corr_df.empty:
        try:
            metrics_sub = ["ROUGE-1 (F1)", "ROUGE-2 (F1)", "ROUGE-L (F1)", "BLEU"]
            h_mean = human_df[metrics_sub].mean()
            a_mean = ai_df.groupby("Prompt")[metrics_sub].mean()

            fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=150)
            comp_df = pd.concat([h_mean.rename("Bản người"), a_mean.T], axis=1)
            palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
            comp_df.plot(kind="bar", ax=axes[0], color=palette[: len(comp_df.columns)])
            axes[0].set_title("Điểm trung bình so với bản gốc", fontsize=12, fontweight="bold")
            axes[0].set_xlabel("Chỉ số", fontweight="bold")
            axes[0].set_ylabel("Điểm", fontweight="bold")
            axes[0].tick_params(axis="x", rotation=25)
            axes[0].grid(axis="y", linestyle="--", alpha=0.4)
            axes[0].legend(title="Nguồn tóm tắt")

            # Panel 2: Tương quan
            corr_plot = corr_df.set_index("Metric")[["Pearson r", "Spearman rho"]]
            corr_plot.plot(kind="bar", ax=axes[1], color=["#72B7B2", "#B279A2"])
            axes[1].set_title("Tương quan điểm bản người và AI", fontsize=12, fontweight="bold")
            axes[1].set_xlabel("Chỉ số", fontweight="bold")
            axes[1].set_ylabel("Hệ số tương quan", fontweight="bold")
            axes[1].set_ylim(-1.05, 1.05)
            axes[1].tick_params(axis="x", rotation=25)
            axes[1].grid(axis="y", linestyle="--", alpha=0.4)

            fig.tight_layout()
            img3_path = output_dir / "summary_comparison_and_correlation.png"
            fig.savefig(img3_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"  + Đã lưu biểu đồ: {img3_path.name}")
        except Exception as exc:
            print(f"  - Lỗi khi vẽ biểu đồ tương quan: {exc}")


# ==============================================================================
# HÀM ENTRYPOINT CHÍNH
# ==============================================================================

def main() -> None:
    """Entrypoint dòng lệnh chạy quy trình đánh giá."""
    parser = argparse.ArgumentParser(description="Đánh giá chất lượng tóm tắt đa chiều (Baseline load.ipynb)")
    parser.add_argument("--input", "-i", type=str, help="Đường dẫn file JSON input tóm tắt")
    parser.add_argument("--dataset", "-d", type=str, help="Đường dẫn dataset gốc (CSV/JSON)")
    parser.add_argument("--output-dir", "-o", type=str, help="Thư mục xuất kết quả")
    parser.add_argument("--model", "-m", type=str, help="Mô hình HuggingFace dùng cho BertScore")
    parser.add_argument("--version-dir", type=str, help="Tên thư mục phiên bản cụ thể (mặc định tự tạo theo timestamp)")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    env_cfg = load_env_config(base_dir)

    # 1. Xác định đường dẫn file JSON input
    raw_input = args.input or env_cfg.get("EVAL_INPUT_JSON") or "summaries_openai_20260930_140725_ddc8be95.json"
    input_json_path = Path(raw_input)
    if not input_json_path.is_absolute():
        input_json_path = base_dir / input_json_path

    # 2. Xác định đường dẫn dataset gốc (nếu có)
    raw_dataset = args.dataset or env_cfg.get("EVAL_DATASET_PATH")
    dataset_path = Path(raw_dataset) if raw_dataset else None
    if dataset_path and not dataset_path.is_absolute():
        dataset_path = base_dir / dataset_path

    # 3. Xác định thư mục output cha và thư mục phiên bản con
    raw_output = args.output_dir or env_cfg.get("EVAL_OUTPUT_DIR") or "evaluate"
    output_parent = Path(raw_output)
    if not output_parent.is_absolute():
        output_parent = base_dir / output_parent

    version_folder = args.version_dir or f"version_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = output_parent / version_folder

    # 4. Xác định mô hình BertScore
    bert_model = args.model or env_cfg.get("EVAL_BERT_MODEL") or "xlm-roberta-base"

    print("=" * 70)
    print("🚀 BẮT ĐẦU QUY TRÌNH ĐÁNH GIÁ CHẤT LƯỢNG TÓM TẮT")
    print(f"  + File JSON Input : {input_json_path.resolve()}")
    if dataset_path and dataset_path.exists():
        print(f"  + Dataset Gốc     : {dataset_path.resolve()}")
    print(f"  + Thư Mục Kết Quả : {run_dir.resolve()}")
    print(f"  + Model BertScore : {bert_model}")
    print("=" * 70)

    # Chuẩn hóa dữ liệu
    df, prompt_cols, run_meta = prepare_evaluation_dataframe(input_json_path, dataset_path)
    print(f"  + Đã nạp {len(df)} văn bản với {len(prompt_cols)} prompts: {prompt_cols}")

    # Chạy quy trình đánh giá
    results = run_evaluation(df, prompt_cols, run_dir, bert_model)

    # Hiển thị bảng tóm tắt ngắn gọn
    if "summary" in results and not results["summary"].empty:
        print("\n=== BẢNG TỔNG HỢP HIỆU NĂNG TÓM TẮT (ROUGE & BLEU & BERTSCORE) ===")
        print(results["summary"].to_string(index=False))

    if "quality_metrics" in results and not results["quality_metrics"].empty:
        print("\n=== BẢNG TỔNG HỢP CHẤT LƯỢNG VĂN BẢN (QUALITY METRICS & OVERALL SCORE) ===")
        display_cols = [c for c in ["Prompt", "Word count", "Sentence count", "Compression ratio", "Content score", "Conciseness score", "Coherence score", "Overall score"] if c in results["quality_metrics"].columns]
        print(results["quality_metrics"][display_cols].round(3).to_string(index=False))

    print("\n✅ ĐÁNH GIÁ HOÀN TẤT THÀNH CÔNG!")


if __name__ == "__main__":
    main()

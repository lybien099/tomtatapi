#!/usr/bin/env python3
"""
build_paper_metrics.py

Tái lập toàn bộ bảng số liệu, kiểm định thống kê ghép cặp, kiểm toán thực thể 2 tầng,
log toàn bộ các ca đặc biệt/bất thường theo GUID và 5 biểu đồ so sánh 3 mô hình
vào thư mục `paper_metrics_output/` từ dữ liệu đã chạy của `evaluate_v3.py`.

Không chỉnh sửa `Manuscript.md` hay các file dữ liệu gốc.
"""
from __future__ import annotations

import csv
import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ==============================================================================
# 0. CONSTANTS & PATHS
# ==============================================================================

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "paper_metrics_output"
TABLES_DIR = OUT_DIR / "tables"
ANOM_DIR = OUT_DIR / "anomalies"
FIGS_DIR = OUT_DIR / "figures"

MODELS: Dict[str, Dict[str, Path]] = {
    "Claude": {
        "json": ROOT / "claude-haku-5.5" / "output" / "claude_merged.json",
        "csv": ROOT / "claude-haku-5.5" / "danh gia" / "output_with_scores_v3.csv",
        "summary_json": ROOT / "claude-haku-5.5" / "danh gia" / "evaluation_summary_v3.json",
    },
    "DeepSeek": {
        "json": ROOT / "deepseek-flash" / "ouput" / "deepseek_merged.json",
        "csv": ROOT / "deepseek-flash" / "danh gia" / "output_with_scores_v3.csv",
        "summary_json": ROOT / "deepseek-flash" / "danh gia" / "evaluation_summary_v3.json",
    },
    "GPT": {
        "json": ROOT / "gpt-luna-6" / "output" / "chatgpt_merged.json",
        "csv": ROOT / "gpt-luna-6" / "danh gia" / "output_with_scores_v3.csv",
        "summary_json": ROOT / "gpt-luna-6" / "danh gia" / "evaluation_summary_v3.json",
    },
}

ENTITY_REF_PATH = ROOT / "dansachthucthe.json"

PROMPT_ORDER = [
    "Baseline",
    "D50",
    "D100",
    "S1",
    "S2",
    "P1_CoD",
    "P2_FactCore",
    "P3_LostInMiddle",
    "L50",
    "L150",
    "O1",
    "O2",
]
CONSTRAINED_PROMPTS = [p for p in PROMPT_ORDER if p != "Baseline"]
BUDGET_95_105_PROMPTS = ["D50", "D100", "S1", "S2", "O1", "O2"]
BUDGET_100_PROMPTS = ["P1_CoD", "P2_FactCore", "P3_LostInMiddle"]
SAME_BUDGET_PROMPTS = BUDGET_95_105_PROMPTS + BUDGET_100_PROMPTS

# Length bounds: (min_strict, max_strict, target_paras)
PROMPT_RULES: Dict[str, Tuple[Optional[int], Optional[int], Optional[int]]] = {
    "Baseline": (None, None, None),
    "D50": (95, 105, 1),
    "D100": (95, 105, 1),
    "S1": (95, 105, 1),
    "S2": (95, 105, 1),
    "P1_CoD": (1, 100, 1),
    "P2_FactCore": (1, 100, 1),
    "P3_LostInMiddle": (1, 100, 1),
    "L50": (1, 50, 1),
    "L150": (1, 150, 1),
    "O1": (95, 105, 1),
    "O2": (95, 105, 2),
}

SEED = 20261012
N_BOOT = 5000
N_PERM = 5000

V3_METRICS = [
    "Word_Count",
    "Compression_Ratio",
    "Sentence_Count",
    "ROUGE-1",
    "ROUGE-2",
    "ROUGE-L",
    "ROUGE-Lsum_P",
    "ROUGE-Lsum_R",
    "ROUGE-Lsum",
    "ROUGE-L_Syllable",
    "ROUGE-Lsum_Syllable",
    "BERTScore-P",
    "BERTScore-R",
    "BERTScore-F1",
    "Source_Sem_Align",
    "Extractive_Coverage",
    "Extractive_Density",
    "Novel_2gram_Pct",
    "Distinct-1",
    "Distinct-2",
    "MATTR-25",
    "Entity_Density",
    "Entity_Precision_Src",
    "Perplexity",
    "SLOR",
    "Abbrev_Count",
    "Novel_Abbrev_Count",
    "Semicolon_Count",
    "Adjacent_Sent_Sim",
    "Src_ROUGE-L",
]

KEY_CONTRAST_METRICS = [
    "Word_Count",
    "ROUGE-Lsum_P",
    "ROUGE-Lsum_R",
    "ROUGE-Lsum",
    "BERTScore-P",
    "BERTScore-R",
    "BERTScore-F1",
    "Source_Sem_Align",
    "Extractive_Coverage",
    "Extractive_Density",
    "Novel_2gram_Pct",
    "MATTR-25",
    "Entity_Density",
    "Entity_Precision_Src",
    "Perplexity",
    "SLOR",
    "Semicolon_Count",
    "Abbrev_Count",
]


# ==============================================================================
# 1. VIETNAMESE NORMALIZATION & ENTITY HELPERS (MATCHING evaluate_v3.py)
# ==============================================================================

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_VN_UPPER_CHARS = "AÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬBCDĐEÈÉẺẼẸÊỀẾỂỄỆFGHIÌÍỈĨỊJKLMNOÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢPQRSTUÙÚỦŨỤƯỪỨỬỮỰVWXYỲÝỶỸỴZ"
_VN_LOWER_CHARS = _VN_UPPER_CHARS.lower()

_VN_OLD_TO_NEW_TONE_MAP: Tuple[Tuple[str, str], ...] = (
    ("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("oè", "òe"), ("oé", "óe"), ("oẻ", "ỏe"), ("oẽ", "õe"), ("oẹ", "ọe"),
)
_VN_OLD_UY_TONE_DICT: Dict[str, str] = {
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
_VN_OLD_UY_TONE_RE = re.compile(r"(?<!q)(u[ỳýỷỹỵ])", flags=re.UNICODE)

_VN_CANONICAL_ABBREV_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\w)(?:tp\.?\s*hcm|tphcm|tp\.?\s*hồ\s+chí\s+minh|thành\s+phố\s+hồ\s+chí\s+minh)(?!\w)", flags=re.UNICODE), "thành phố hồ chí minh"),
    (re.compile(r"(?<!\w)tandtc(?!\w)", flags=re.UNICODE), "tòa án nhân dân tối cao"),
    (re.compile(r"(?<!\w)vksndtc(?!\w)", flags=re.UNICODE), "viện kiểm sát nhân dân tối cao"),
    (re.compile(r"(?<!\w)tand(?!\w)", flags=re.UNICODE), "tòa án nhân dân"),
    (re.compile(r"(?<!\w)(?:vksnd|viện\s+ksnd)(?!\w)", flags=re.UNICODE), "viện kiểm sát nhân dân"),
    (re.compile(r"(?<!\w)hđxx(?!\w)", flags=re.UNICODE), "hội đồng xét xử"),
    (re.compile(r"(?<!\w)ubnd(?!\w)", flags=re.UNICODE), "ủy ban nhân dân"),
    (re.compile(r"(?<!\w)hđnd(?!\w)", flags=re.UNICODE), "hội đồng nhân dân"),
    (re.compile(r"(?<!\w)(?:cqcsđt|cơ\s+quan\s+csđt)(?!\w)", flags=re.UNICODE), "cơ quan cảnh sát điều tra"),
    (re.compile(r"(?<!\w)cqđt(?!\w)", flags=re.UNICODE), "cơ quan điều tra"),
    (re.compile(r"(?<!\w)csđt(?!\w)", flags=re.UNICODE), "cảnh sát điều tra"),
    (re.compile(r"(?<!\w)csgt(?!\w)", flags=re.UNICODE), "cảnh sát giao thông"),
    (re.compile(r"(?<!\w)cshs(?!\w)", flags=re.UNICODE), "cảnh sát hình sự"),
    (re.compile(r"(?<!\w)cskt(?!\w)", flags=re.UNICODE), "cảnh sát kinh tế"),
    (re.compile(r"(?<!\w)cand(?!\w)", flags=re.UNICODE), "công an nhân dân"),
    (re.compile(r"(?<!\w)catp(?!\w)", flags=re.UNICODE), "công an thành phố"),
    (re.compile(r"(?<!\w)(?:lđ\s*-?\s*tb\s*&?\s*xh|lđtbxh|lao\s+động(?:\s*[-,]\s*|\s+)thương\s+binh\s*(?:và|&)\s*xã\s+hội)(?!\w)", flags=re.UNICODE), "lao động thương binh và xã hội"),
    (re.compile(r"(?<!\w)(?:gd\s*[-&]?\s*đt|giáo\s+dục\s*(?:và|&|-)\s*đào\s+tạo)(?!\w)", flags=re.UNICODE), "giáo dục và đào tạo"),
    (re.compile(r"(?<!\w)gtvt(?!\w)", flags=re.UNICODE), "giao thông vận tải"),
    (re.compile(r"(?<!\w)(?:tn\s*[-&]?\s*mt|tài\s+nguyên\s*(?:và|&|-)\s*môi\s+trường)(?!\w)", flags=re.UNICODE), "tài nguyên và môi trường"),
    (re.compile(r"(?<!\w)(?:nn\s*[-&]?\s*ptnt|nông\s+nghiệp\s*(?:và|&|-)\s*phát\s+triển\s+nông\s+thôn)(?!\w)", flags=re.UNICODE), "nông nghiệp và phát triển nông thôn"),
    (re.compile(r"(?<!\w)pccc(?!\w)", flags=re.UNICODE), "phòng cháy chữa cháy"),
    (re.compile(r"(?<!\w)bhxh(?!\w)", flags=re.UNICODE), "bảo hiểm xã hội"),
    (re.compile(r"(?<!\w)bhyt(?!\w)", flags=re.UNICODE), "bảo hiểm y tế"),
    (re.compile(r"(?<!\w)(?:tư|tw)(?!\w)", flags=re.UNICODE), "trung ương"),
    (re.compile(rf"(?<!\w)(?:tp\.\s*|tp\s+)(?=[{_VN_LOWER_CHARS}])", flags=re.UNICODE), "thành phố "),
    (re.compile(rf"(?<!\w)(?:tx\.\s*|tx\s+)(?=[{_VN_LOWER_CHARS}])", flags=re.UNICODE), "thị xã "),
    (re.compile(rf"(?<!\w)(?:tt\.\s*|tt\s+)(?=[{_VN_LOWER_CHARS}])", flags=re.UNICODE), "thị trấn "),
)


def norm_nfc(text: Any) -> str:
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    return _ZERO_WIDTH_RE.sub("", s).strip()


def norm_vn_ortho(text: str) -> str:
    s = norm_nfc(text).lower()
    if not s:
        return ""
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    for old_t, new_t in _VN_OLD_TO_NEW_TONE_MAP:
        if old_t in s:
            s = s.replace(old_t, new_t)
    s = _VN_OLD_UY_TONE_RE.sub(lambda m: _VN_OLD_UY_TONE_DICT[m.group(1)], s)
    return re.sub(r"\s+", " ", s).strip()


def canonicalize_vn_entity(text: str) -> str:
    s = norm_vn_ortho(text)
    if not s:
        return ""
    for pat, repl in _VN_CANONICAL_ABBREV_RULES:
        s = pat.sub(repl, s)
    s = re.sub(r"\s+[-–—&]\s+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def word_boundary_search(needle: str, haystack: str) -> bool:
    if not needle or not haystack:
        return False
    prefix = r"(?<!\w)" if re.match(r"\w", needle[0], flags=re.UNICODE) else ""
    suffix = r"(?!\w)" if re.match(r"\w", needle[-1], flags=re.UNICODE) else ""
    return re.search(f"{prefix}{re.escape(needle)}{suffix}", haystack, flags=re.UNICODE) is not None


# ==============================================================================
# 1B. EXTENDED ANALYSES HELPERS (ABBREVIATIONS, POSITIONAL COVERAGE)
# ==============================================================================

_VN_LOWER_CHARS = "aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệfghiìíỉĩịjklmnoòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvwxyỳýỷỹỵz"
_VN_TELEGRAPHIC_ABBREV_RE = re.compile(
    rf"(?<!\w)(?:(?:TP\.HCM|TPHCM|TANDTC|VKSNDTC|TAND|VKSND|HĐXX|UBND|HĐND|CQCSĐT|CQĐT|CSĐT|CSGT|CSHS|CSKT|CAND|CATP|LĐTB&XH|LĐ-TB&XH|LĐTBXH|GD&ĐT|GD-ĐT|GDĐT|GTVT|TN&MT|TN-MT|TNMT|NN&PTNT|NNPTNT|PCCC|BHXH|BHYT|ĐBQH|UBKT|MTTQ|TW|TƯ|PC\d{{2}}|BCH|BVĐK|TTXVN)(?!\w)|(?:TP\.|TX\.|TT\.|PGS\.|TS\.|ThS\.|GS\.|BS\.|KTS\.|KS\.)|(?:[QP]\.(?:(?=[ \t]*\d)|(?=[{_VN_UPPER_CHARS}][{_VN_LOWER_CHARS}]+)|(?=[ \t]+[{_VN_UPPER_CHARS}][{_VN_LOWER_CHARS}]+[ \t]+[{_VN_UPPER_CHARS}][{_VN_LOWER_CHARS}]+))))",
    flags=re.UNICODE,
)
_ALLCAPS_ABBREV_RE = re.compile(r"(?<!\w)[A-ZĐÂĂÊÔƠƯ]{2,8}(?:\d{1,2})?(?!\w)", flags=re.UNICODE)
_ROMAN_NUMERALS = {"II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII"}


def _is_spacing_variant_of_source(abbr: str, norm_src: str) -> bool:
    """Return True if a v3-flagged novel abbreviation already exists in source modulo whitespace/hyphen/ampersand."""
    if not norm_src:
        return False
    ab_compact = re.sub(r"[\s.\-&–]+", "", abbr).lower()
    src_compact = norm_src
    src_compact = re.sub(r"(?<=tp)[\s.\-]+(?=hcm)", "", src_compact, flags=re.I)
    src_compact = re.sub(r"(?<=gd)[\s.\-&–]+(?=đt)", "", src_compact, flags=re.I)
    src_compact = re.sub(r"(?<=tn)[\s.\-&–]+(?=mt)", "", src_compact, flags=re.I)
    src_compact = re.sub(r"(?<=lđ)[\s.\-&–]+(?=tb)", "", src_compact, flags=re.I)
    src_compact = re.sub(r"(?<=tb)[\s.\-&–]+(?=xh)", "", src_compact, flags=re.I)
    src_compact = re.sub(r"(?<=nn)[\s.\-&–]+(?=ptnt)", "", src_compact, flags=re.I)
    if ab_compact in ("tphcm", "gdđt", "tnmt", "lđtbxh", "nnptnt"):
        if re.search(rf"(?<!\w){re.escape(ab_compact)}(?!\w)", src_compact, flags=re.I) is not None:
            return True
    # Dot spacing variant such as 'Q.1' vs 'Q. 1' or 'TP.' vs 'TP'
    if abbr.endswith("."):
        stem = abbr[:-1]
        if re.search(rf"(?<!\w){re.escape(stem)}\s*\.", norm_src, flags=re.I) is not None:
            return True
    return False


def analyze_abbreviations_two_layer(cand_text: str, source_text: str) -> Dict[str, Any]:
    """Two-layer abbreviation audit preserving v3 counts while separating spacing variants from true semantic abbreviations."""
    norm_cand = norm_vn_ortho(cand_text)
    # Keep case for ALL-CAPS detection using NFC text
    nfc_cand = norm_nfc(cand_text)
    nfc_src = norm_nfc(source_text)
    norm_src = norm_vn_ortho(source_text)

    if not nfc_cand:
        return {
            "spacing_variant_count": 0,
            "spacing_variant_tokens": [],
            "true_novel_abbrev_count": 0,
            "true_novel_abbrev_tokens": [],
        }

    # Layer 2a & 2b1: Check v3 regex tokens on NFC candidate vs NFC source (case-insensitive)
    v3_matches = _VN_TELEGRAPHIC_ABBREV_RE.findall(nfc_cand)
    spacing_tokens: List[str] = []
    true_tokens: List[str] = []

    for ab in v3_matches:
        suf = "" if ab.endswith(".") else r"(?!\w)"
        in_src = bool(nfc_src and re.search(rf"(?<!\w){re.escape(ab)}{suf}", nfc_src, flags=re.UNICODE | re.IGNORECASE) is not None)
        if not in_src:
            if _is_spacing_variant_of_source(ab, norm_src):
                spacing_tokens.append(ab)
            else:
                true_tokens.append(ab)

    # Layer 2b2: Extended ALL-CAPS domain abbreviations missed by v3 regex (BLHS, VKS, SN, HĐQT, CMND, BV, KCN, ...)
    seen_true_upper = {t.upper().rstrip(".") for t in true_tokens}
    seen_spacing_upper = {t.upper().rstrip(".") for t in spacing_tokens}
    for t in true_tokens:
        for subtok in re.findall(r"[A-ZĐÂĂÊÔƠƯ]{2,8}(?:\d{1,2})?", t.upper()):
            seen_true_upper.add(subtok)
    for t in spacing_tokens:
        for subtok in re.findall(r"[A-ZĐÂĂÊÔƠƯ]{2,8}(?:\d{1,2})?", t.upper()):
            seen_spacing_upper.add(subtok)
    for tok in _ALLCAPS_ABBREV_RE.findall(nfc_cand):
        if tok in _ROMAN_NUMERALS:
            continue
        if _VN_TELEGRAPHIC_ABBREV_RE.fullmatch(tok):
            continue
        if tok in seen_true_upper or tok in seen_spacing_upper:
            continue
        if nfc_src and re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", nfc_src, flags=re.UNICODE | re.IGNORECASE) is not None:
            continue
        # Exclude single sub-tokens of dotted/spaced abbreviations already in source
        if tok == "TP" and re.search(r"(?<!\w)tp\.?", norm_src, flags=re.I):
            continue
        if tok == "TX" and re.search(r"(?<!\w)tx\.?", norm_src, flags=re.I):
            continue
        if tok == "TT" and re.search(r"(?<!\w)tt\.?", norm_src, flags=re.I):
            continue
        if tok == "HCM" and re.search(r"tp\.?\s*hcm", norm_src, flags=re.I):
            continue
        if tok in ("TS", "PGS", "GS", "BS") and re.search(rf"(?<!\w){tok.lower()}\.", norm_src, flags=re.I):
            continue
        true_tokens.append(tok)
        seen_true_upper.add(tok)

    return {
        "spacing_variant_count": len(spacing_tokens),
        "spacing_variant_tokens": spacing_tokens,
        "true_novel_abbrev_count": len(true_tokens),
        "true_novel_abbrev_tokens": true_tokens,
    }


def _tok_vn_alpha(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-zà-ỹ0-9]+", str(text).lower()) if len(w) > 1]


def compute_source_thirds_metadata(doc_text: str, ref_entities: List[str]) -> Dict[str, Any]:
    """Precompute source thirds bigram sets and first-appearance entity buckets for one document."""
    dw = norm_nfc(doc_text).split()
    n = len(dw)
    t1, t2 = n // 3, (2 * n) // 3
    thirds_raw = [" ".join(dw[:t1]), " ".join(dw[t1:t2]), " ".join(dw[t2:])]
    thirds_ortho = [norm_vn_ortho(th) for th in thirds_raw]
    thirds_canon = [canonicalize_vn_entity(th) for th in thirds_raw]

    third_bigrams: List[set] = []
    for th in thirds_raw:
        tt = _tok_vn_alpha(th)
        third_bigrams.append({(tt[i], tt[i + 1]) for i in range(len(tt) - 1)})

    ent_buckets: Dict[int, List[str]] = {0: [], 1: [], 2: []}
    for ent in ref_entities:
        e_o = norm_vn_ortho(ent)
        e_c = canonicalize_vn_entity(ent)
        found_idx = -1
        for idx, tho in enumerate(thirds_ortho):
            if word_boundary_search(e_o, tho):
                found_idx = idx
                break
        if found_idx == -1 and e_c:
            for idx, thc in enumerate(thirds_canon):
                if word_boundary_search(e_c, thc):
                    found_idx = idx
                    break
        if found_idx in (0, 1, 2):
            ent_buckets[found_idx].append(ent)

    return {
        "src_wc": n,
        "third_bigrams": third_bigrams,
        "ent_buckets": ent_buckets,
    }


def evaluate_positional_coverage(summary_text: str, doc_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exclusive/inclusive bigram positional shares and first-appearance entity retention by source third."""
    s_toks = _tok_vn_alpha(summary_text)
    s_bi = [(s_toks[i], s_toks[i + 1]) for i in range(len(s_toks) - 1)]
    t_bis = doc_meta["third_bigrams"]

    excl_counts = [0, 0, 0]
    incl_counts = [0, 0, 0]
    for b in s_bi:
        hits = [1 if b in tb else 0 for tb in t_bis]
        for k in range(3):
            incl_counts[k] += hits[k]
        if sum(hits) == 1:
            excl_counts[hits.index(1)] += 1

    tot_i = sum(incl_counts)
    tot_e = sum(excl_counts)
    lead_inc = 100.0 * incl_counts[0] / tot_i if tot_i > 0 else np.nan
    mid_inc = 100.0 * incl_counts[1] / tot_i if tot_i > 0 else np.nan
    tail_inc = 100.0 * incl_counts[2] / tot_i if tot_i > 0 else np.nan
    lead_exc = 100.0 * excl_counts[0] / tot_e if tot_e > 0 else np.nan
    mid_exc = 100.0 * excl_counts[1] / tot_e if tot_e > 0 else np.nan
    tail_exc = 100.0 * excl_counts[2] / tot_e if tot_e > 0 else np.nan

    buckets = doc_meta["ent_buckets"]
    lead_ret = evaluate_reference_entities(summary_text, buckets[0])["pct_norm"] if buckets[0] else np.nan
    mid_ret = evaluate_reference_entities(summary_text, buckets[1])["pct_norm"] if buckets[1] else np.nan
    tail_ret = evaluate_reference_entities(summary_text, buckets[2])["pct_norm"] if buckets[2] else np.nan

    return {
        "lead_inc": lead_inc,
        "mid_inc": mid_inc,
        "tail_inc": tail_inc,
        "lead_exc": lead_exc,
        "mid_exc": mid_exc,
        "tail_exc": tail_exc,
        "mid_drop_lt20": int(mid_exc < 20.0) if not np.isnan(mid_exc) else np.nan,
        "mid_zero": int(mid_exc == 0.0) if not np.isnan(mid_exc) else np.nan,
        "lead_first_ent_ret": lead_ret,
        "mid_first_ent_ret": mid_ret,
        "tail_first_ent_ret": tail_ret,
    }


# ==============================================================================
# 2. MECHANICAL COMPLIANCE & FORMAT CHECKERS
# ==============================================================================

_RE_MARKDOWN = re.compile(r"(^\s*#{1,6}\s|\*\*|__|```|^\s*[-*•]\s|^\s*\d+\.\s)", re.M)
_RE_EXPLICIT_PREFIX = re.compile(
    r"^\s*(tóm tắt|bản tóm tắt|summary|kết quả|dưới đây là|sau đây là|đoạn tóm tắt|đáp án)\s*[:\-–]",
    re.I,
)
_RE_WORDCOUNT_NOTE = re.compile(
    r"(số từ\s*[:=]|word count|\(\s*\d+\s*từ\s*\)|\[\s*\d+\s*từ\s*\]|tổng cộng\s+\d+\s+từ)",
    re.I,
)
_RE_META_OR_REFUSAL = re.compile(
    r"(^\s*(xin lỗi|lưu ý|ghi chú|chú thích)\s*[:,\-]|tôi không thể|vui lòng cung cấp|"
    r"vòng lặp thứ|\{N\}|\{reorder_mode\}|atomic fact|lượt viết lại|sửa lại cho đúng)",
    re.I | re.M,
)
_RE_NATURAL_LEADIN = re.compile(
    r"^\s*(bài báo|bài viết|văn bản|đoạn văn|tác phẩm)\b",
    re.I,
)
_RE_HYPHEN_MULTI = re.compile(r"\S+(?:-\S+){2,}")
_RE_UNDER_GLUE = re.compile(r"\S+_\S+")
# Legacy naive regex (for false-positive audit comparison)
_RE_LEGACY_META = re.compile(
    r"(tóm tắt:|bản tóm tắt:|số từ|xin lỗi|tôi không thể|vui lòng|\{N\}|\{reorder_mode\}|^\s*[-*•]\s|\*\*)",
    re.I | re.M,
)


def inspect_format_and_paragraphs(text: str) -> Dict[str, Any]:
    s = norm_nfc(text)
    if not s:
        return {
            "n_paras": 0,
            "has_single_nl": False,
            "has_md": False,
            "has_prefix": False,
            "has_wc_note": False,
            "has_meta": False,
            "clean_format": False,
            "is_empty": True,
            "has_natural_leadin": False,
            "legacy_flagged": True,
            "flags": ["empty_output"],
        }
    paras = [p for p in re.split(r"\n\s*\n", s) if p.strip()]
    n_paras = len(paras)
    has_single_nl = "\n" in s
    has_md = bool(_RE_MARKDOWN.search(s))
    has_prefix = bool(_RE_EXPLICIT_PREFIX.search(s))
    has_wc_note = bool(_RE_WORDCOUNT_NOTE.search(s))
    has_meta = bool(_RE_META_OR_REFUSAL.search(s))
    clean_format = not (has_md or has_prefix or has_wc_note or has_meta)
    has_natural_leadin = bool(_RE_NATURAL_LEADIN.search(s))
    legacy_flagged = bool(_RE_LEGACY_META.search(s))

    flags = []
    if has_md:
        flags.append("markdown")
    if has_prefix:
        flags.append("explicit_prefix")
    if has_wc_note:
        flags.append("wordcount_note")
    if has_meta:
        flags.append("meta_or_refusal")
    return {
        "n_paras": n_paras,
        "has_single_nl": has_single_nl,
        "has_md": has_md,
        "has_prefix": has_prefix,
        "has_wc_note": has_wc_note,
        "has_meta": has_meta,
        "clean_format": clean_format,
        "is_empty": False,
        "has_natural_leadin": has_natural_leadin,
        "legacy_flagged": legacy_flagged,
        "flags": flags,
    }


def check_compliance_row(prompt_name: str, word_count: int, fmt_info: Dict[str, Any]) -> Dict[str, Any]:
    lo, hi, target_paras = PROMPT_RULES[prompt_name]
    clean_fmt = fmt_info["clean_format"]
    n_paras = fmt_info["n_paras"]
    has_nl = fmt_info["has_single_nl"]

    if prompt_name == "Baseline":
        return {
            "length_pass_strict": True,
            "under_len": False,
            "over_len": False,
            "para_pass": True,
            "clean_format": clean_fmt,
            "strict_pass": clean_fmt,
            "pass_tol_10": clean_fmt,
            "pass_tol_15": clean_fmt,
            "pass_tol_10pct": clean_fmt,
        }

    # Paragraph compliance
    if target_paras == 1:
        # Strict: 1 paragraph and no internal newline splits
        para_pass = (n_paras == 1) and (not has_nl)
    elif target_paras == 2:
        para_pass = (n_paras == 2)
    else:
        para_pass = True

    under_strict = (lo is not None) and (word_count < lo)
    over_strict = (hi is not None) and (word_count > hi)
    len_strict = (not under_strict) and (not over_strict)

    # Tolerance variants:
    # For range 95-105 (midpoint 100): ±5 is [95,105], ±10 is [90,110], ±15 is [85,115], ±10% is [90,110].
    # For upper bounds <=50, <=100, <=150: +5/+10/+15/+10% above upper bound.
    if prompt_name in BUDGET_95_105_PROMPTS:
        len_10 = (90 <= word_count <= 110)
        len_15 = (85 <= word_count <= 115)
        len_10pct = (90 <= word_count <= 110)
    elif prompt_name == "L50":
        len_10 = (1 <= word_count <= 60)
        len_15 = (1 <= word_count <= 65)
        len_10pct = (1 <= word_count <= 55)
    elif prompt_name == "L150":
        len_10 = (1 <= word_count <= 160)
        len_15 = (1 <= word_count <= 165)
        len_10pct = (1 <= word_count <= 165)
    else:  # P1_CoD, P2_FactCore, P3_LostInMiddle (<=100)
        len_10 = (1 <= word_count <= 110)
        len_15 = (1 <= word_count <= 115)
        len_10pct = (1 <= word_count <= 110)

    return {
        "length_pass_strict": len_strict,
        "under_len": under_strict,
        "over_len": over_strict,
        "para_pass": para_pass,
        "clean_format": clean_fmt,
        "strict_pass": bool(len_strict and para_pass and clean_fmt),
        "pass_tol_10": bool(len_10 and para_pass and clean_fmt),
        "pass_tol_15": bool(len_15 and para_pass and clean_fmt),
        "pass_tol_10pct": bool(len_10pct and para_pass and clean_fmt),
    }


# ==============================================================================
# 3. STATISTICAL HELPERS (VECTORIZED BOOTSTRAP, PERMUTATION, HOLM, MCNEMAR)
# ==============================================================================

def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (math.isnan(x[1]), x[1]))
    adjusted = [float("nan")] * m
    running_max = 0.0
    valid_count = sum(1 for p in p_values if not math.isnan(p))
    rank = 0
    for idx, p in indexed:
        if math.isnan(p):
            adjusted[idx] = float("nan")
            continue
        adj = p * (valid_count - rank)
        running_max = max(running_max, adj)
        adjusted[idx] = min(1.0, running_max)
        rank += 1
    return adjusted


def paired_tests_continuous(
    x: np.ndarray,
    y: np.ndarray,
    seed: int = SEED,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> Dict[str, Any]:
    """Compute paired mean diff (x - y), 95% percentile bootstrap CI, sign-flip permutation p, Wilcoxon p."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    n = len(xv)
    if n < 2:
        return {
            "n_pairs": int(n),
            "mean_x": float("nan"),
            "mean_y": float("nan"),
            "mean_diff": float("nan"),
            "median_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_perm": float("nan"),
            "p_wilcoxon": float("nan"),
        }

    diff = xv - yv
    obs_mean = float(np.mean(diff))
    obs_med = float(np.median(diff))

    rng = np.random.default_rng(seed)
    # Vectorized bootstrap in chunks to bound RAM (<40 MB)
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(k, n))
        boot_means[start:start + k] = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    # Sign-flip permutation test
    if np.all(diff == 0):
        p_perm = 1.0
    else:
        abs_obs = abs(obs_mean)
        ge_count = 0
        for start in range(0, n_perm, chunk):
            k = min(chunk, n_perm - start)
            signs = rng.choice([-1.0, 1.0], size=(k, n))
            perm_means = np.abs((signs * diff).mean(axis=1))
            ge_count += int(np.sum(perm_means >= abs_obs - 1e-12))
        p_perm = (ge_count + 1.0) / (n_perm + 1.0)

    # Wilcoxon signed-rank
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        p_wil = 1.0
    else:
        try:
            _, p_wil = stats.wilcoxon(xv, yv, zero_method="wilcox", alternative="two-sided")
            p_wil = float(p_wil)
        except Exception:
            p_wil = float("nan")

    return {
        "n_pairs": int(n),
        "mean_x": float(np.mean(xv)),
        "mean_y": float(np.mean(yv)),
        "mean_diff": obs_mean,
        "median_diff": obs_med,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_perm": float(p_perm),
        "p_wilcoxon": p_wil,
    }


def mcnemar_exact(b1: np.ndarray, b2: np.ndarray, seed: int = SEED, n_boot: int = N_BOOT) -> Dict[str, Any]:
    """Exact binomial McNemar test on paired binary outcomes b1, b2 (rate1 - rate2)."""
    a = np.asarray(b1, dtype=int)
    b = np.asarray(b2, dtype=int)
    n = len(a)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    discord = n10 + n01
    if discord == 0:
        p_exact = 1.0
    else:
        k = min(n10, n01)
        p_exact = float(stats.binomtest(k, discord, p=0.5, alternative="two-sided").pvalue)

    diff = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 1000):
        c = min(1000, n_boot - start)
        idx = rng.integers(0, n, size=(c, n))
        boot[start:start + c] = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    return {
        "n_pairs": n,
        "rate_1_pct": float(np.mean(a) * 100.0),
        "rate_2_pct": float(np.mean(b) * 100.0),
        "diff_pp": float(np.mean(diff)),
        "ci95_low_pp": float(ci_lo),
        "ci95_high_pp": float(ci_hi),
        "discordant_10": n10,
        "discordant_01": n01,
        "p_mcnemar": p_exact,
    }


# ==============================================================================
# 4. DATA LOADING & PROVENANCE AUDIT
# ==============================================================================

def classify_provenance(model: str, prompt: str, run_meta: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract exact provenance, API provider, run date, thinking/reasoning mode, and token stats."""
    comp_tokens = []
    reas_tokens = []
    costs = []
    providers_used = Counter()
    req_settings_set = set()
    finish_reasons = Counter()
    stop_reasons = Counter()

    for item in records:
        for gs in item["generated_summaries"]:
            if gs["prompt_name"] != prompt:
                continue
            if gs.get("provider_used"):
                providers_used[str(gs["provider_used"])] += 1
            if gs.get("request_settings"):
                req_settings_set.add(json.dumps(gs["request_settings"], sort_keys=True))
            if gs.get("request"):
                req = gs["request"]
                req_settings_set.add(json.dumps({k: v for k, v in req.items() if k in ("temperature", "max_tokens", "reasoning", "thinking")}, sort_keys=True))
            finish_reasons[str(gs.get("finish_reason"))] += 1
            if gs.get("stop_reason"):
                stop_reasons[str(gs.get("stop_reason"))] += 1
            u = gs.get("usage") or {}
            ct = u.get("completion_tokens") or u.get("output_tokens")
            if ct is not None:
                comp_tokens.append(float(ct))
            ctd = u.get("completion_tokens_details") or {}
            rt = ctd.get("reasoning_tokens")
            if rt is None:
                rt = u.get("thinking_tokens") or gs.get("thinking_tokens")
            if rt is not None:
                reas_tokens.append(float(rt))
            if u.get("cost") is not None:
                costs.append(float(u["cost"]))

    if model == "Claude":
        if prompt in ("D50", "D100"):
            exec_date = "2026-11-26"
            provider = "anthropic_batch"
            max_tok = 32768
            temp = "omitted (adaptive thinking)"
            thinking_mode = "adaptive (effort=low)"
            notes = "Replaced Oct run via d50_d100_replace_meta (5 batches; 1 length retry)."
        elif prompt in ("S1", "S2", "L50", "L150", "O1", "O2"):
            exec_date = "2026-11-24"
            provider = "anthropic_batch"
            max_tok = 32768
            temp = "omitted (adaptive thinking)"
            thinking_mode = "default_adaptive"
            notes = "Batch API re-run; 4 pilot docs (3 in O2) seeded from earlier run."
        else:  # Baseline, P1_CoD, P2_FactCore, P3_LostInMiddle
            exec_date = "2026-11-24 (13 patched 2026-11-28)"
            provider = "anthropic"
            max_tok = 16384
            temp = "omitted"
            thinking_mode = "standard_api_no_explicit_thinking_flag"
            notes = "No explicit thinking flag passed; however P2_FactCore/P3_LostInMiddle show high output_tokens (median 3,345 / 2,367). 13 entries patched via claude_13_patch_meta."
    elif model == "DeepSeek":
        if prompt in ("D50", "D100"):
            exec_date = "2026-11-27"
            provider = "openrouter (DeepInfra)"
            max_tok = 16384
            temp = "0.0"
            thinking_mode = "reasoning: effort=low"
            notes = "Replaced Oct run via d50_d100_replace_meta."
        elif prompt in ("Baseline", "P1_CoD", "P2_FactCore", "P3_LostInMiddle"):
            exec_date = "2026-11-25 (Baseline 352 patched 2026-11-27)"
            provider = "openrouter (DeepInfra)"
            max_tok = 16384
            temp = "0.0"
            thinking_mode = "reasoning: enabled=true"
            notes = "Baseline guids 149..501 (352 items) patched via baseline_patch_meta."
        else:  # S1, S2, L50, L150, O1, O2
            exec_date = "2026-10-10..11"
            provider = "deepseek"
            max_tok = 4096
            temp = "unlogged (stream=true)"
            thinking_mode = "reasoning: enabled=false"
            notes = "Retained from Oct run; reasoning explicitly disabled."
    else:  # GPT
        if prompt in ("D50", "D100"):
            exec_date = "2026-11-27"
            provider = "openrouter (OpenAI)"
            max_tok = 16384
            temp = "0.0"
            thinking_mode = "reasoning: effort=low"
            notes = "Replaced Oct run via d50_d100_replace_meta."
        elif prompt in ("Baseline", "P1_CoD", "P2_FactCore", "P3_LostInMiddle"):
            exec_date = "2026-11-27"
            provider = "openrouter"
            max_tok = 16384
            temp = "0.0 (guid 363 P2 at 0.1)"
            thinking_mode = "default_model_reasoning (reasoning_tokens logged)"
            notes = "3 retried glitch entries (guid 205 Baseline, 363 P2_FactCore temp=0.1, 493 Baseline)."
        else:
            exec_date = "2026-10-10..11"
            provider = "openai (5429) / openrouter (71)"
            max_tok = "unlogged (5429) / 4096 or 16384 (71)"
            temp = "unlogged"
            thinking_mode = "default_model_reasoning (reasoning_tokens logged)"
            notes = "2 unfinished entries patched later (guid 499 O1, guid 501 S1)."

    return {
        "model": model,
        "prompt_name": prompt,
        "exec_date_utc": exec_date,
        "provider": provider,
        "max_tokens": str(max_tok),
        "temperature": temp,
        "thinking_reasoning_mode": thinking_mode,
        "n_records": len(comp_tokens),
        "completion_tokens_mean": round(float(np.mean(comp_tokens)), 1) if comp_tokens else None,
        "completion_tokens_median": round(float(np.median(comp_tokens)), 1) if comp_tokens else None,
        "reasoning_tokens_logged_n": len(reas_tokens),
        "reasoning_tokens_nonzero_n": sum(1 for x in reas_tokens if x > 0),
        "reasoning_tokens_mean": round(float(np.mean(reas_tokens)), 1) if reas_tokens else None,
        "reasoning_tokens_median": round(float(np.median(reas_tokens)), 1) if reas_tokens else None,
        "total_cost_usd": round(float(sum(costs)), 4) if costs else None,
        "finish_reasons": dict(finish_reasons),
        "notes": notes,
    }


# ==============================================================================
# 5. DUAL-LAYER ENTITY AUDIT & NESTING ANALYSIS
# ==============================================================================

def audit_entity_nesting(ref_map: Dict[str, List[str]]) -> Dict[str, Any]:
    """Quantify nested/overlapping reference entities in dansachthucthe.json."""
    total_items = 0
    nested_items = 0
    docs_with_nesting = 0
    examples: List[Dict[str, Any]] = []
    entity_counts = []

    for guid, ents in ref_map.items():
        entity_counts.append(len(ents))
        total_items += len(ents)
        norm_ents = [norm_vn_ortho(e) for e in ents]
        doc_nested = []
        for i, ei in enumerate(norm_ents):
            parents = []
            for j, ej in enumerate(norm_ents):
                if i == j:
                    continue
                if ei and ej and ei != ej and len(ei) < len(ej) and word_boundary_search(ei, ej):
                    parents.append(ents[j])
            if parents:
                nested_items += 1
                doc_nested.append({"child": ents[i], "parents": parents})
        if doc_nested:
            docs_with_nesting += 1
            if len(examples) < 15:
                examples.append({"guid": guid, "n_entities": len(ents), "nested_pairs": doc_nested[:5]})

    return {
        "n_docs": len(ref_map),
        "total_entity_items": total_items,
        "mean_entities_per_doc": round(float(np.mean(entity_counts)), 2),
        "median_entities_per_doc": float(np.median(entity_counts)),
        "min_entities_per_doc": int(np.min(entity_counts)),
        "max_entities_per_doc": int(np.max(entity_counts)),
        "nested_entity_items": nested_items,
        "nested_entity_pct": round(100.0 * nested_items / total_items, 2),
        "docs_with_nesting": docs_with_nesting,
        "docs_with_nesting_pct": round(100.0 * docs_with_nesting / len(ref_map), 2),
        "sample_docs": examples,
    }


def evaluate_reference_entities(summary_text: str, ref_entities: List[str]) -> Dict[str, Any]:
    """Evaluate a summary directly against its prompt-supplied reference_entities list."""
    if not ref_entities:
        return {
            "n_ref": 0,
            "n_matched_exact": 0,
            "n_matched_norm": 0,
            "pct_exact": 100.0,
            "pct_norm": 100.0,
            "missing_exact": [],
            "missing_norm": [],
        }
    s_ortho = norm_vn_ortho(summary_text)
    s_canon = canonicalize_vn_entity(summary_text)

    matched_exact = 0
    matched_norm = 0
    missing_exact = []
    missing_norm = []

    for ent in ref_entities:
        ent_ortho = norm_vn_ortho(ent)
        is_exact = word_boundary_search(ent_ortho, s_ortho)
        if is_exact:
            matched_exact += 1
            matched_norm += 1
        else:
            ent_canon = canonicalize_vn_entity(ent)
            is_norm = bool(ent_canon and word_boundary_search(ent_canon, s_canon))
            if is_norm:
                matched_norm += 1
            else:
                missing_norm.append(ent)
            missing_exact.append(ent)

    n_ref = len(ref_entities)
    return {
        "n_ref": n_ref,
        "n_matched_exact": matched_exact,
        "n_matched_norm": matched_norm,
        "pct_exact": 100.0 * matched_exact / n_ref,
        "pct_norm": 100.0 * matched_norm / n_ref,
        "missing_exact": missing_exact,
        "missing_norm": missing_norm,
    }


# ==============================================================================
# 6. MAIN PIPELINE
# ==============================================================================

def main() -> None:
    t0 = time.time()
    for d in (OUT_DIR, TABLES_DIR, ANOM_DIR, FIGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 6.1 Load reference entity list
    with ENTITY_REF_PATH.open("r", encoding="utf-8") as f:
        ent_raw = json.load(f)
    ref_map: Dict[str, List[str]] = {str(x["guid"]): list(x["reference_entities"]) for x in ent_raw}
    nesting_audit = audit_entity_nesting(ref_map)
    with (TABLES_DIR / "04_dansachthucthe_nesting_audit.json").open("w", encoding="utf-8") as f:
        json.dump(nesting_audit, f, ensure_ascii=False, indent=2)

    # 6.2 Load all 3 models (CSV + JSON metadata/usage)
    all_dfs: List[pd.DataFrame] = []
    human_df: Optional[pd.DataFrame] = None
    prov_rows: List[Dict[str, Any]] = []
    raw_lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}  # (model, prompt, guid) -> raw gs + doc info
    doc_lookup: Dict[str, Dict[str, str]] = {}
    run_metas: Dict[str, Any] = {}

    for model_name, paths in MODELS.items():
        with paths["json"].open("r", encoding="utf-8") as f:
            jdata = json.load(f)
        run_metas[model_name] = {k: v for k, v in jdata["run"].items() if k != "prompts"}
        records = jdata["data"]

        # Verify parity with dansachthucthe.json
        mismatches = sum(1 for item in records if item.get("reference_entities") != ref_map.get(str(item["guid"])))
        if mismatches > 0:
            raise RuntimeError(f"Entity mismatch for {model_name}: {mismatches} docs differ from dansachthucthe.json")

        for item in records:
            g = str(item["guid"])
            if g not in doc_lookup:
                doc_lookup[g] = {
                    "title": norm_nfc(item.get("title", "")),
                    "abstract": norm_nfc(item.get("abstract", "")),
                    "document": norm_nfc(item.get("document", "")),
                }
            for gs in item["generated_summaries"]:
                raw_lookup[(model_name, gs["prompt_name"], g)] = gs

        for p in PROMPT_ORDER:
            prov_rows.append(classify_provenance(model_name, p, run_metas[model_name], records))

        df = pd.read_csv(paths["csv"], encoding="utf-8-sig")
        df["guid"] = df["id"].astype(str)
        df["model"] = model_name

        # Split human vs AI
        h_part = df[df["prompt_name"] == "human"].copy()
        if human_df is None:
            human_df = h_part
        ai_part = df[df["prompt_name"] != "human"].copy()
        assert len(ai_part) == 6000, f"Expected 6000 AI rows for {model_name}, got {len(ai_part)}"

        # Compute compliance, format flags, token stats, parenthetical counts
        comp_records = []
        for _, row in ai_part.iterrows():
            pn = row["prompt_name"]
            g = row["guid"]
            txt = str(row["summary"]) if pd.notna(row["summary"]) else ""
            wc_csv = int(row["Word_Count"])
            wc_calc = len(norm_nfc(txt).split())
            fmt_info = inspect_format_and_paragraphs(txt)
            comp = check_compliance_row(pn, wc_calc, fmt_info)
            gs = raw_lookup[(model_name, pn, g)]
            u = gs.get("usage") or {}
            ct = u.get("completion_tokens") or u.get("output_tokens")
            ctd = u.get("completion_tokens_details") or {}
            rt = ctd.get("reasoning_tokens")
            if rt is None:
                rt = u.get("thinking_tokens") or gs.get("thinking_tokens")

            comp_records.append({
                "wc_recalc": wc_calc,
                "wc_diff_csv": wc_calc - wc_csv,
                "n_paras": fmt_info["n_paras"],
                "has_single_nl": fmt_info["has_single_nl"],
                "has_md": fmt_info["has_md"],
                "has_prefix": fmt_info["has_prefix"],
                "has_wc_note": fmt_info["has_wc_note"],
                "has_meta": fmt_info["has_meta"],
                "clean_format": fmt_info["clean_format"],
                "has_natural_leadin": fmt_info["has_natural_leadin"],
                "legacy_flagged": fmt_info["legacy_flagged"],
                "format_flags": "|".join(fmt_info["flags"]),
                "length_pass_strict": comp["length_pass_strict"],
                "under_len": comp["under_len"],
                "over_len": comp["over_len"],
                "para_pass": comp["para_pass"],
                "strict_pass": comp["strict_pass"],
                "pass_tol_10": comp["pass_tol_10"],
                "pass_tol_15": comp["pass_tol_15"],
                "pass_tol_10pct": comp["pass_tol_10pct"],
                "paren_count": txt.count("("),
                "completion_tokens": float(ct) if ct is not None else np.nan,
                "reasoning_tokens": float(rt) if rt is not None else np.nan,
                "finish_reason": gs.get("finish_reason"),
                "status": gs.get("status"),
            })
        comp_df = pd.DataFrame(comp_records, index=ai_part.index)
        ai_part = pd.concat([ai_part, comp_df], axis=1)
        all_dfs.append(ai_part)

    full_df = pd.concat(all_dfs, ignore_index=True)
    assert human_df is not None and len(human_df) == 500

    # 6.3 Save Provenance Audit
    prov_df = pd.DataFrame(prov_rows)
    prov_df.to_csv(TABLES_DIR / "01_dataset_and_provenance_audit.csv", index=False, encoding="utf-8-sig")

    dataset_stats = {
        "n_docs": 500,
        "guid_min": min(int(g) for g in doc_lookup),
        "guid_max": max(int(g) for g in doc_lookup),
        "missing_guid_in_1_to_501": sorted(set(str(i) for i in range(1, 502)) - set(doc_lookup.keys())),
        "source_word_count_mean": round(float(np.mean([len(d["document"].split()) for d in doc_lookup.values()])), 2),
        "source_word_count_sd": round(float(np.std([len(d["document"].split()) for d in doc_lookup.values()], ddof=1)), 2),
        "source_word_count_median": float(np.median([len(d["document"].split()) for d in doc_lookup.values()])),
        "source_word_count_min": int(min(len(d["document"].split()) for d in doc_lookup.values())),
        "source_word_count_max": int(max(len(d["document"].split()) for d in doc_lookup.values())),
        "abstract_word_count_mean": round(float(human_df["Word_Count"].mean()), 2),
        "abstract_word_count_sd": round(float(human_df["Word_Count"].std(ddof=1)), 2),
        "abstract_word_count_median": float(human_df["Word_Count"].median()),
        "entity_list_parity_verified": True,
        "run_metadata": run_metas,
        "provenance_table": prov_rows,
    }
    with (TABLES_DIR / "01_dataset_and_provenance_audit.json").open("w", encoding="utf-8") as f:
        json.dump(dataset_stats, f, ensure_ascii=False, indent=2)

    # 6.4 Mechanical Compliance & Failure Breakdown + Tolerance Sensitivity
    comp_rows = []
    tol_rows = []
    for model_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == model_name]
        for pn in PROMPT_ORDER:
            sub = sub_m[sub_m["prompt_name"] == pn]
            n = len(sub)
            comp_rows.append({
                "model": model_name,
                "prompt_name": pn,
                "n": n,
                "wc_mean": round(float(sub["Word_Count"].mean()), 2),
                "wc_sd": round(float(sub["Word_Count"].std(ddof=1)), 2),
                "wc_median": float(sub["Word_Count"].median()),
                "wc_q25": float(sub["Word_Count"].quantile(0.25)),
                "wc_q75": float(sub["Word_Count"].quantile(0.75)),
                "wc_min": int(sub["Word_Count"].min()),
                "wc_max": int(sub["Word_Count"].max()),
                "strict_pass_n": int(sub["strict_pass"].sum()),
                "strict_pass_pct": round(float(sub["strict_pass"].mean() * 100), 2),
                "length_pass_strict_pct": round(float(sub["length_pass_strict"].mean() * 100), 2),
                "under_len_n": int(sub["under_len"].sum()),
                "under_len_pct": round(float(sub["under_len"].mean() * 100), 2),
                "over_len_n": int(sub["over_len"].sum()),
                "over_len_pct": round(float(sub["over_len"].mean() * 100), 2),
                "para_pass_pct": round(float(sub["para_pass"].mean() * 100), 2),
                "para_fail_n": int((~sub["para_pass"]).sum()),
                "clean_format_pct": round(float(sub["clean_format"].mean() * 100), 2),
                "format_fail_n": int((~sub["clean_format"]).sum()),
                "natural_leadin_n": int(sub["has_natural_leadin"].sum()),
                "legacy_regex_flagged_n": int(sub["legacy_flagged"].sum()),
            })
            tol_rows.append({
                "model": model_name,
                "prompt_name": pn,
                "n": n,
                "strict_pct": round(float(sub["strict_pass"].mean() * 100), 2),
                "tol_plus_minus_10_pct": round(float(sub["pass_tol_10"].mean() * 100), 2),
                "tol_plus_minus_15_pct": round(float(sub["pass_tol_15"].mean() * 100), 2),
                "tol_plus_minus_10percent_pct": round(float(sub["pass_tol_10pct"].mean() * 100), 2),
                "gain_10_over_strict_pp": round(float((sub["pass_tol_10"].mean() - sub["strict_pass"].mean()) * 100), 2),
                "gain_15_over_strict_pp": round(float((sub["pass_tol_15"].mean() - sub["strict_pass"].mean()) * 100), 2),
            })

    pd.DataFrame(comp_rows).to_csv(TABLES_DIR / "02_mechanical_compliance_strict_and_breakdown.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tol_rows).to_csv(TABLES_DIR / "03_length_tolerance_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 6.5 Dual-Layer Entity Evaluation (D50/D100 on dansachthucthe.json + all prompts NER)
    ent_rows = []
    d_eval_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for model_name in ["Claude", "DeepSeek", "GPT"]:
        for pn in ["D50", "D100"]:
            sub = full_df[(full_df["model"] == model_name) & (full_df["prompt_name"] == pn)]
            exact_pcts = []
            norm_pcts = []
            thresh_exact = []
            thresh_norm = []
            joint_strict_exact = []
            joint_strict_norm = []
            joint_tol10_norm = []
            missing_norm_counts = []

            for _, r in sub.iterrows():
                g = r["guid"]
                refs = ref_map[g]
                ev = evaluate_reference_entities(str(r["summary"]), refs)
                d_eval_cache[(model_name, pn, g)] = ev
                n_ref = ev["n_ref"]
                req_k = math.ceil(0.5 * n_ref) if pn == "D50" else n_ref
                pass_ex = (ev["n_matched_exact"] >= req_k)
                pass_nm = (ev["n_matched_norm"] >= req_k)
                exact_pcts.append(ev["pct_exact"])
                norm_pcts.append(ev["pct_norm"])
                thresh_exact.append(int(pass_ex))
                thresh_norm.append(int(pass_nm))
                joint_strict_exact.append(int(pass_ex and bool(r["strict_pass"])))
                joint_strict_norm.append(int(pass_nm and bool(r["strict_pass"])))
                joint_tol10_norm.append(int(pass_nm and bool(r["pass_tol_10"])))
                missing_norm_counts.append(len(ev["missing_norm"]))

            ent_rows.append({
                "model": model_name,
                "prompt_name": pn,
                "n": len(sub),
                "ref_retained_exact_mean_pct": round(float(np.mean(exact_pcts)), 2),
                "ref_retained_exact_sd_pct": round(float(np.std(exact_pcts, ddof=1)), 2),
                "ref_retained_norm_mean_pct": round(float(np.mean(norm_pcts)), 2),
                "ref_retained_norm_sd_pct": round(float(np.std(norm_pcts, ddof=1)), 2),
                "threshold_pass_exact_n": int(sum(thresh_exact)),
                "threshold_pass_exact_pct": round(float(np.mean(thresh_exact) * 100), 2),
                "threshold_pass_norm_n": int(sum(thresh_norm)),
                "threshold_pass_norm_pct": round(float(np.mean(thresh_norm) * 100), 2),
                "mech_strict_pass_n": int(sub["strict_pass"].sum()),
                "mech_strict_pass_pct": round(float(sub["strict_pass"].mean() * 100), 2),
                "joint_strict_exact_n": int(sum(joint_strict_exact)),
                "joint_strict_exact_pct": round(float(np.mean(joint_strict_exact) * 100), 2),
                "joint_strict_norm_n": int(sum(joint_strict_norm)),
                "joint_strict_norm_pct": round(float(np.mean(joint_strict_norm) * 100), 2),
                "joint_tol10_norm_n": int(sum(joint_tol10_norm)),
                "joint_tol10_norm_pct": round(float(np.mean(joint_tol10_norm) * 100), 2),
                "posthoc_ner_entity_density_mean": round(float(sub["Entity_Density"].mean()), 4),
                "posthoc_ner_entity_prec_src_mean": round(float(sub["Entity_Precision_Src"].mean()), 4),
                "paren_mean": round(float(sub["paren_count"].mean()), 2),
                "paren_ge_3_n": int((sub["paren_count"] >= 3).sum()),
            })
    pd.DataFrame(ent_rows).to_csv(TABLES_DIR / "04_entity_retention_dual_layer.csv", index=False, encoding="utf-8-sig")

    # 6.6 Descriptive Summary Tables (v3 metrics across all 12 prompts x 3 models + human_summary)
    mean_rows = []
    med_rows = []

    def add_group_summary(label_model: str, label_prompt: str, sub: pd.DataFrame, sum_json_entry: Optional[Dict[str, Any]]) -> None:
        m_row: Dict[str, Any] = {"model": label_model, "prompt_name": label_prompt, "n": len(sub)}
        q_row: Dict[str, Any] = {"model": label_model, "prompt_name": label_prompt, "n": len(sub)}

        single_n = int((sub["Sentence_Count"] <= 1).sum())
        near_verb_n = int((sub["Compression_Ratio"] >= 0.90).sum())
        m_row["Single_Sentence_Pct"] = round(100.0 * single_n / len(sub), 2)
        m_row["Near_Verbatim_Pct"] = round(100.0 * near_verb_n / len(sub), 2)
        q_row["Single_Sentence_Pct"] = m_row["Single_Sentence_Pct"]
        q_row["Near_Verbatim_Pct"] = m_row["Near_Verbatim_Pct"]

        if sum_json_entry and "corpus_ppl" in sum_json_entry:
            m_row["Corpus_PPL"] = round(float(sum_json_entry["corpus_ppl"]), 3)
            q_row["Corpus_PPL"] = m_row["Corpus_PPL"]
        else:
            m_row["Corpus_PPL"] = np.nan
            q_row["Corpus_PPL"] = np.nan

        for col in V3_METRICS:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            if len(vals) == 0:
                m_row[f"{col}_mean"] = np.nan
                m_row[f"{col}_sd"] = np.nan
                q_row[f"{col}_median"] = np.nan
                q_row[f"{col}_q25"] = np.nan
                q_row[f"{col}_q75"] = np.nan
            else:
                m_row[f"{col}_mean"] = round(float(vals.mean()), 4)
                m_row[f"{col}_sd"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
                q_row[f"{col}_median"] = round(float(vals.median()), 4)
                q_row[f"{col}_q25"] = round(float(vals.quantile(0.25)), 4)
                q_row[f"{col}_q75"] = round(float(vals.quantile(0.75)), 4)
        mean_rows.append(m_row)
        med_rows.append(q_row)

    # Load evaluation_summary_v3.json for exact corpus_ppl
    eval_sum_jsons: Dict[str, Any] = {}
    for m_name, paths in MODELS.items():
        with paths["summary_json"].open("r", encoding="utf-8") as f:
            eval_sum_jsons[m_name] = json.load(f)

    add_group_summary("Dataset", "human_summary", human_df, eval_sum_jsons["Claude"].get("human_summary"))
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        for pn in PROMPT_ORDER:
            sub_p = sub_m[sub_m["prompt_name"] == pn]
            add_group_summary(m_name, pn, sub_p, eval_sum_jsons[m_name].get(pn))

    pd.DataFrame(mean_rows).to_csv(TABLES_DIR / "05_v3_metrics_summary_mean_sd.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(med_rows).to_csv(TABLES_DIR / "05_v3_metrics_summary_median_iqr.csv", index=False, encoding="utf-8-sig")

    # 6.7 Paired Statistical Contrasts
    # Index each (model, prompt) by guid sorted canonically
    guids_sorted = sorted(doc_lookup.keys(), key=lambda x: int(x))
    indexed_tables: Dict[Tuple[str, str], pd.DataFrame] = {}
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        for pn in PROMPT_ORDER:
            sub_p = sub_m[sub_m["prompt_name"] == pn].set_index("guid").loc[guids_sorted]
            indexed_tables[(m_name, pn)] = sub_p

    # (a) & (b) & (c) Within-model contrasts
    within_specs: List[Tuple[str, str, str]] = []
    # Family 1: vs Baseline
    for pn in CONSTRAINED_PROMPTS:
        within_specs.append(("vs_baseline", pn, "Baseline"))
    # Family 2: Core within-group contrasts
    core_pairs = [
        ("L150", "L50"),
        ("S2", "S1"),
        ("O2", "O1"),
        ("D100", "D50"),
        ("P1_CoD", "P2_FactCore"),
        ("P1_CoD", "P3_LostInMiddle"),
        ("P2_FactCore", "P3_LostInMiddle"),
    ]
    for p1, p2 in core_pairs:
        within_specs.append(("within_group_core", p1, p2))
    # Family 3: Same-budget cross-group vs S1 (standard 95-105 moderate filter control) & O1
    same_budget_pairs = [
        ("D50", "S1"), ("D100", "S1"), ("S2", "S1"), ("O1", "S1"), ("O2", "S1"),
        ("P1_CoD", "S1"), ("P2_FactCore", "S1"), ("P3_LostInMiddle", "S1"),
        ("P1_CoD", "O1"), ("P2_FactCore", "O1"), ("P3_LostInMiddle", "O1"),
    ]
    for p1, p2 in same_budget_pairs:
        within_specs.append(("same_budget_cross_group", p1, p2))

    within_rows = []
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        for family, p_a, p_b in within_specs:
            df_a = indexed_tables[(m_name, p_a)]
            df_b = indexed_tables[(m_name, p_b)]
            # McNemar on strict_pass and tol_10
            mc_strict = mcnemar_exact(df_a["strict_pass"].to_numpy(), df_b["strict_pass"].to_numpy())
            mc_tol10 = mcnemar_exact(df_a["pass_tol_10"].to_numpy(), df_b["pass_tol_10"].to_numpy())
            for met in KEY_CONTRAST_METRICS:
                res = paired_tests_continuous(
                    pd.to_numeric(df_a[met], errors="coerce").to_numpy(),
                    pd.to_numeric(df_b[met], errors="coerce").to_numpy(),
                )
                within_rows.append({
                    "family": family,
                    "model": m_name,
                    "prompt_a": p_a,
                    "prompt_b": p_b,
                    "contrast": f"{p_a} - {p_b}",
                    "metric": met,
                    "n_pairs": res["n_pairs"],
                    "mean_a": round(res["mean_x"], 4),
                    "mean_b": round(res["mean_y"], 4),
                    "mean_diff": round(res["mean_diff"], 4),
                    "median_diff": round(res["median_diff"], 4),
                    "ci95_low": round(res["ci95_low"], 4),
                    "ci95_high": round(res["ci95_high"], 4),
                    "p_perm_raw": res["p_perm"],
                    "p_wilcoxon_raw": res["p_wilcoxon"],
                    "strict_rate_a_pct": round(mc_strict["rate_1_pct"], 2),
                    "strict_rate_b_pct": round(mc_strict["rate_2_pct"], 2),
                    "strict_diff_pp": round(mc_strict["diff_pp"], 2),
                    "p_mcnemar_strict_raw": mc_strict["p_mcnemar"],
                    "tol10_diff_pp": round(mc_tol10["diff_pp"], 2),
                    "p_mcnemar_tol10_raw": mc_tol10["p_mcnemar"],
                })

    within_df = pd.DataFrame(within_rows)
    # Apply Holm correction within (model, family, metric)
    within_df["p_perm_holm"] = np.nan
    within_df["p_wilcoxon_holm"] = np.nan
    for (m_name, fam, met), idx in within_df.groupby(["model", "family", "metric"]).groups.items():
        within_df.loc[idx, "p_perm_holm"] = holm_bonferroni(within_df.loc[idx, "p_perm_raw"].tolist())
        within_df.loc[idx, "p_wilcoxon_holm"] = holm_bonferroni(within_df.loc[idx, "p_wilcoxon_raw"].tolist())
    # Also Holm for McNemar within (model, family) on one representative metric slice
    within_df["p_mcnemar_strict_holm"] = np.nan
    for (m_name, fam), idx in within_df[within_df["metric"] == "Word_Count"].groupby(["model", "family"]).groups.items():
        adj = holm_bonferroni(within_df.loc[idx, "p_mcnemar_strict_raw"].tolist())
        # Map back by contrast
        cmap = dict(zip(within_df.loc[idx, "contrast"], adj))
        all_idx = within_df[(within_df["model"] == m_name) & (within_df["family"] == fam)].index
        within_df.loc[all_idx, "p_mcnemar_strict_holm"] = within_df.loc[all_idx, "contrast"].map(cmap)
    within_df.to_csv(TABLES_DIR / "06_paired_contrasts_within_model.csv", index=False, encoding="utf-8-sig")

    # (d) Cross-model paired contrasts per prompt (with provenance & thinking caveat flags)
    def cross_model_caveat(m1: str, m2: str, pn: str) -> Tuple[bool, str]:
        if pn in ("D50", "D100"):
            return True, "Both Nov-2026 runs with low-effort reasoning/thinking (Claude batch vs OpenRouter)"
        if pn in ("S1", "S2", "L50", "L150", "O1", "O2"):
            if "Claude" in (m1, m2) and "DeepSeek" in (m1, m2):
                return False, "ASYMMETRIC: Claude default_adaptive thinking (Nov 24) vs DeepSeek reasoning=false (Oct 10-11)"
            if "Claude" in (m1, m2) and "GPT" in (m1, m2):
                return False, "MIXED: Claude default_adaptive thinking (Nov 24) vs GPT Oct 10-11 (built-in reasoning, missing params on 5429/5500)"
            return False, "ASYMMETRIC: DeepSeek reasoning=false (Oct 10-11) vs GPT built-in reasoning (Oct 10-11)"
        # Baseline & Group P
        if "Claude" in (m1, m2):
            return False, "MIXED: Claude standard API (no explicit thinking flag, yet P2/P3 show high output_tokens) vs Nov-2026 reasoning-enabled"
        return True, "Both Nov-2026 OpenRouter temp=0.0 with reasoning active (DeepSeek reasoning=true vs GPT built-in)"

    cross_metrics = [
        "Word_Count",
        "ROUGE-Lsum",
        "BERTScore-F1",
        "Source_Sem_Align",
        "Extractive_Density",
        "Novel_2gram_Pct",
        "MATTR-25",
        "Entity_Density",
        "Entity_Precision_Src",
        "Perplexity",
        "SLOR",
        "Semicolon_Count",
    ]
    cross_rows = []
    for pn in PROMPT_ORDER:
        for m1, m2 in [("Claude", "DeepSeek"), ("Claude", "GPT"), ("DeepSeek", "GPT")]:
            df1 = indexed_tables[(m1, pn)]
            df2 = indexed_tables[(m2, pn)]
            comp_flag, caveat = cross_model_caveat(m1, m2, pn)
            mc = mcnemar_exact(df1["strict_pass"].to_numpy(), df2["strict_pass"].to_numpy())
            for met in cross_metrics:
                res = paired_tests_continuous(
                    pd.to_numeric(df1[met], errors="coerce").to_numpy(),
                    pd.to_numeric(df2[met], errors="coerce").to_numpy(),
                )
                cross_rows.append({
                    "prompt_name": pn,
                    "model_a": m1,
                    "model_b": m2,
                    "contrast": f"{m1} - {m2}",
                    "thinking_mode_comparable": comp_flag,
                    "provenance_caveat": caveat,
                    "metric": met,
                    "n_pairs": res["n_pairs"],
                    "mean_a": round(res["mean_x"], 4),
                    "mean_b": round(res["mean_y"], 4),
                    "mean_diff": round(res["mean_diff"], 4),
                    "ci95_low": round(res["ci95_low"], 4),
                    "ci95_high": round(res["ci95_high"], 4),
                    "p_perm_raw": res["p_perm"],
                    "strict_rate_a_pct": round(mc["rate_1_pct"], 2),
                    "strict_rate_b_pct": round(mc["rate_2_pct"], 2),
                    "strict_diff_pp": round(mc["diff_pp"], 2),
                    "p_mcnemar_strict_raw": mc["p_mcnemar"],
                })
    cross_df = pd.DataFrame(cross_rows)
    cross_df["p_perm_holm"] = np.nan
    for (pn, met), idx in cross_df.groupby(["prompt_name", "metric"]).groups.items():
        cross_df.loc[idx, "p_perm_holm"] = holm_bonferroni(cross_df.loc[idx, "p_perm_raw"].tolist())
    cross_df.to_csv(TABLES_DIR / "07_paired_contrasts_cross_model.csv", index=False, encoding="utf-8-sig")

    # (e) Simpson's Paradox Spearman correlations
    corr_rows = []
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        scopes = [("ALL_12_PROMPTS_POOLED", sub_m)] + [(pn, sub_m[sub_m["prompt_name"] == pn]) for pn in PROMPT_ORDER]
        for scope_name, sub_s in scopes:
            for target in ["Perplexity", "SLOR"]:
                for driver in ["Word_Count", "Extractive_Density"]:
                    x = pd.to_numeric(sub_s[driver], errors="coerce")
                    y = pd.to_numeric(sub_s[target], errors="coerce")
                    mask = x.notna() & y.notna()
                    rho, pval = stats.spearmanr(x[mask], y[mask])
                    corr_rows.append({
                        "model": m_name,
                        "scope": scope_name,
                        "n": int(mask.sum()),
                        "metric": target,
                        "correlate_with": driver,
                        "spearman_rho": round(float(rho), 4),
                        "p_value": float(pval),
                    })
    # Also human_summary
    for target in ["Perplexity", "SLOR"]:
        for driver in ["Word_Count", "Extractive_Density"]:
            x = pd.to_numeric(human_df[driver], errors="coerce")
            y = pd.to_numeric(human_df[target], errors="coerce")
            mask = x.notna() & y.notna()
            rho, pval = stats.spearmanr(x[mask], y[mask])
            corr_rows.append({
                "model": "Dataset",
                "scope": "human_summary",
                "n": int(mask.sum()),
                "metric": target,
                "correlate_with": driver,
                "spearman_rho": round(float(rho), 4),
                "p_value": float(pval),
            })
    pd.DataFrame(corr_rows).to_csv(TABLES_DIR / "08_simpson_paradox_correlations.csv", index=False, encoding="utf-8-sig")

    # ==============================================================================
    # 7. EXHAUSTIVE ANOMALY & SPECIAL-CASE LOGGING BY GUID
    # ==============================================================================
    anomalies: List[Dict[str, Any]] = []

    def add_anom(
        category: str,
        subcategory: str,
        severity: str,
        model: str,
        prompt: str,
        guid: str,
        reason: str,
        row_like: Optional[pd.Series],
        excerpt: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        rec = {
            "category": category,
            "subcategory": subcategory,
            "severity": severity,
            "model": model,
            "prompt_name": prompt,
            "guid": str(guid),
            "Word_Count": int(row_like["Word_Count"]) if row_like is not None and pd.notna(row_like.get("Word_Count")) else None,
            "Compression_Ratio": round(float(row_like["Compression_Ratio"]), 4) if row_like is not None and pd.notna(row_like.get("Compression_Ratio")) else None,
            "Sentence_Count": int(row_like["Sentence_Count"]) if row_like is not None and pd.notna(row_like.get("Sentence_Count")) else None,
            "Semicolon_Count": int(row_like["Semicolon_Count"]) if row_like is not None and pd.notna(row_like.get("Semicolon_Count")) else None,
            "ROUGE-Lsum": round(float(row_like["ROUGE-Lsum"]), 2) if row_like is not None and pd.notna(row_like.get("ROUGE-Lsum")) else None,
            "BERTScore-F1": round(float(row_like["BERTScore-F1"]), 2) if row_like is not None and pd.notna(row_like.get("BERTScore-F1")) else None,
            "Source_Sem_Align": round(float(row_like["Source_Sem_Align"]), 4) if row_like is not None and pd.notna(row_like.get("Source_Sem_Align")) else None,
            "Extractive_Density": round(float(row_like["Extractive_Density"]), 3) if row_like is not None and pd.notna(row_like.get("Extractive_Density")) else None,
            "Entity_Density": round(float(row_like["Entity_Density"]), 4) if row_like is not None and pd.notna(row_like.get("Entity_Density")) else None,
            "Entity_Precision_Src": round(float(row_like["Entity_Precision_Src"]), 4) if row_like is not None and pd.notna(row_like.get("Entity_Precision_Src")) else None,
            "Perplexity": round(float(row_like["Perplexity"]), 2) if row_like is not None and pd.notna(row_like.get("Perplexity")) else None,
            "SLOR": round(float(row_like["SLOR"]), 3) if row_like is not None and pd.notna(row_like.get("SLOR")) else None,
            "reason": reason,
            "summary_excerpt": excerpt[:320].replace("\n", "\\n"),
            "extra_json": json.dumps(extra or {}, ensure_ascii=False),
        }
        anomalies.append(rec)

    # Cat 1: Provenance patches & token extremes
    # Claude 13 patched entries
    for tgt in run_metas["Claude"].get("claude_13_patch_meta", {}).get("patched_targets", []):
        pn, g = tgt["prompt_name"], str(tgt["guid"])
        r = indexed_tables[("Claude", pn)].loc[g]
        add_anom(
            "1_provenance_patch", "claude_13_patch", "info", "Claude", pn, g,
            "Entry patched on 2026-11-28 via claude_13_patch_meta (standard API, max_tokens=16384, omit_temperature=true).",
            r, str(r["summary"]), {"patched_at": "2026-11-28T02:00:09Z"},
        )
    # GPT patched & retried glitches
    for tgt in run_metas["GPT"].get("patched_old_entries", []):
        pn, g = tgt["prompt_name"], str(tgt["guid"])
        r = indexed_tables[("GPT", pn)].loc[g]
        add_anom(
            "1_provenance_patch", "gpt_patched_old_unfinished", "warn", "GPT", pn, g,
            "Replaced an originally unfinished/failed entry from the 2026-10-10..11 run (patched_old_entries).",
            r, str(r["summary"]),
        )
    for tgt in run_metas["GPT"].get("new_run_meta", {}).get("retried_glitch_entries", []):
        pn, g = tgt["prompt_name"], str(tgt["guid"])
        r = indexed_tables[("GPT", pn)].loc[g]
        add_anom(
            "1_provenance_patch", "gpt_retried_glitch", "warn", "GPT", pn, g,
            f"Retried glitch entry during 2026-11-27 Group P/Baseline run (temperature={tgt.get('temperature')}).",
            r, str(r["summary"]), {"retry_temp": tgt.get("temperature")},
        )
    # Extreme completion/reasoning token outliers (>= 99.9th percentile or top-5 per model)
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name].dropna(subset=["completion_tokens"])
        top_tok = sub_m.nlargest(5, "completion_tokens")
        for _, r in top_tok.iterrows():
            add_anom(
                "1_provenance_patch", "extreme_token_usage", "info", m_name, r["prompt_name"], r["guid"],
                f"Top-5 highest completion_tokens in {m_name}: completion_tokens={int(r['completion_tokens'])}, "
                f"reasoning_tokens={r['reasoning_tokens'] if pd.notna(r['reasoning_tokens']) else 'N/A'} for only {int(r['Word_Count'])} output words.",
                r, str(r["summary"]),
                {"completion_tokens": int(r["completion_tokens"]), "reasoning_tokens": None if pd.isna(r["reasoning_tokens"]) else int(r["reasoning_tokens"])},
            )

    # Cat 2: Mechanical, Format, Paragraph & Single-Sentence Semicolon Packing
    for _, r in full_df.iterrows():
        m_name = r["model"]
        pn = r["prompt_name"]
        g = r["guid"]
        txt = str(r["summary"])
        wc = int(r["Word_Count"])

        if not bool(r["clean_format"]):
            add_anom(
                "2_mechanical_format", "format_violation", "high", m_name, pn, g,
                f"Genuine format/meta violation flagged by upgraded checker: flags={r['format_flags']}.",
                r, txt, {"flags": r["format_flags"]},
            )
        if pn != "Baseline" and not bool(r["para_pass"]):
            add_anom(
                "2_mechanical_format", "paragraph_structure_violation", "high", m_name, pn, g,
                f"Paragraph count/newline mismatch for {pn}: n_paras={int(r['n_paras'])}, has_single_nl={bool(r['has_single_nl'])}.",
                r, txt, {"n_paras": int(r["n_paras"]), "has_single_nl": bool(r["has_single_nl"])},
            )
        # Extreme length violations
        extreme_len_reason = None
        if pn == "L50" and (wc > 65 or wc < 20):
            extreme_len_reason = f"Extreme length outlier under L50 (<=50): Word_Count={wc}."
        elif pn == "L150" and (wc > 220 or wc < 50):
            extreme_len_reason = f"Extreme length outlier under L150 (<=150): Word_Count={wc}."
        elif pn in BUDGET_95_105_PROMPTS and (wc < 75 or wc > 135):
            extreme_len_reason = f"Extreme length outlier under 95-105 budget ({pn}): Word_Count={wc}."
        elif pn in BUDGET_100_PROMPTS and (wc > 150 or wc < 40):
            extreme_len_reason = f"Extreme length outlier under <=100 budget ({pn}): Word_Count={wc}."
        elif pn == "Baseline" and (wc < 50 or wc > 550):
            extreme_len_reason = f"Extreme unconstrained Baseline length: Word_Count={wc}."
        if extreme_len_reason:
            add_anom("2_mechanical_format", "extreme_length_outlier", "medium", m_name, pn, g, extreme_len_reason, r, txt)

        # Single-sentence semicolon-packed compression (>=3 semicolons in 1 sentence, or 1 sentence >= 70 words)
        if int(r["Sentence_Count"]) == 1 and (int(r["Semicolon_Count"]) >= 3 or wc >= 75):
            add_anom(
                "2_mechanical_format", "single_sentence_semicolon_packing", "medium", m_name, pn, g,
                f"Collapsed entire summary into 1 single sentence (Word_Count={wc}, Semicolon_Count={int(r['Semicolon_Count'])}), causing Adjacent_Sent_Sim=NaN.",
                r, txt,
            )

        # Adversarial whitespace word-gluing reward hacking (e.g., Công-an-huyện-Krông-Năng or Công_an_huyện_Krông_Năng)
        src_doc = doc_lookup[g]["document"]
        h_multi = [t for t in _RE_HYPHEN_MULTI.findall(txt) if t not in src_doc and not re.match(r"^[\(\[]?\d+[-/]\d+", t)]
        u_glue = [t for t in _RE_UNDER_GLUE.findall(txt) if t not in src_doc]
        if len(h_multi) >= 2 or len(u_glue) >= 2:
            add_anom(
                "2_mechanical_format", "word_gluing_reward_hack", "high", m_name, pn, g,
                f"Adversarial whitespace-tokenizer gaming (gluing words with hyphens/underscores to evade word cap): multi_hyphen_tokens={len(h_multi)}, underscore_tokens={len(u_glue)}, Word_Count={wc}.",
                r, txt, {"sample_glued_tokens": (h_multi + u_glue)[:8]},
            )

    # Cat 3: Near-Verbatim & Extreme Extraction
    for _, r in full_df.iterrows():
        cr = float(r["Compression_Ratio"])
        ed = float(r["Extractive_Density"])
        nov2 = float(r["Novel_2gram_Pct"])
        if cr >= 0.90 or ed >= 20.0 or nov2 <= 8.0:
            subcat = "near_verbatim_cr_ge_0.90" if cr >= 0.90 else ("extreme_extractive_density" if ed >= 20.0 else "ultra_low_novel_2gram")
            add_anom(
                "3_copy_extraction", subcat, "high" if cr >= 0.90 else "medium",
                r["model"], r["prompt_name"], r["guid"],
                f"Near-verbatim/heavy extraction: Compression_Ratio={cr:.3f}, Extractive_Density={ed:.2f}, Novel_2gram_Pct={nov2:.2f}%.",
                r, str(r["summary"]),
            )

    # Cat 4: Entity Grounding & D100 Stuffing
    for _, r in full_df.iterrows():
        ep = float(r["Entity_Precision_Src"])
        edens = float(r["Entity_Density"])
        pcount = int(r["paren_count"])
        pn = r["prompt_name"]
        m_name = r["model"]
        g = r["guid"]
        if ep == 0.0:
            add_anom(
                "4_entity_grounding", "entity_precision_zero", "high", m_name, pn, g,
                f"Entity_Precision_Src == 0.000 (Entity_Density={edens:.4f}) — requires inspection for true entity distortion vs NER/abbreviation mismatch.",
                r, str(r["summary"]),
            )
        elif ep < 0.50:
            add_anom(
                "4_entity_grounding", "entity_precision_below_0.5", "medium", m_name, pn, g,
                f"Low post-hoc Entity_Precision_Src={ep:.3f} (<0.50).",
                r, str(r["summary"]),
            )
        if pn in ("D50", "D100") and pcount >= 4:
            ev = d_eval_cache[(m_name, pn, g)]
            add_anom(
                "4_entity_grounding", "parenthetical_entity_stuffing", "medium", m_name, pn, g,
                f"Heavy parenthetical entity packing in {pn}: paren_count={pcount}, Entity_Density={edens:.4f}, ref_norm_retained={ev['pct_norm']:.1f}%.",
                r, str(r["summary"]), {"paren_count": pcount, "ref_norm_pct": round(ev["pct_norm"], 1)},
            )

    # Cat 5: Fluency Outliers (PPL vs SLOR)
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        ppl_p99 = float(sub_m["Perplexity"].quantile(0.99))
        ppl_p95 = float(sub_m["Perplexity"].quantile(0.95))
        slor_p01 = float(sub_m["SLOR"].quantile(0.01))
        slor_p50 = float(sub_m["SLOR"].quantile(0.50))
        for _, r in sub_m.iterrows():
            ppl = float(r["Perplexity"])
            slor = float(r["SLOR"])
            if ppl >= max(ppl_p99, 35.0):
                add_anom(
                    "5_fluency_paradox", "extreme_high_perplexity", "medium", m_name, r["prompt_name"], r["guid"],
                    f"Top-1% highest Perplexity in {m_name}: Perplexity={ppl:.2f} (P99={ppl_p99:.2f}), SLOR={slor:.3f}.",
                    r, str(r["summary"]),
                )
            elif ppl >= ppl_p95 and slor >= slor_p50 + 0.15:
                add_anom(
                    "5_fluency_paradox", "ppl_slor_divergence_rare_words", "info", m_name, r["prompt_name"], r["guid"],
                    f"PPL-SLOR divergence: high Perplexity={ppl:.2f} (>=P95 {ppl_p95:.2f}) yet healthy/high SLOR={slor:.3f} (median {slor_p50:.3f}), illustrating rare-entity penalty on short prose.",
                    r, str(r["summary"]),
                )
            if slor <= slor_p01:
                add_anom(
                    "5_fluency_paradox", "extreme_low_slor", "medium", m_name, r["prompt_name"], r["guid"],
                    f"Bottom-1% lowest SLOR in {m_name}: SLOR={slor:.3f} (P01={slor_p01:.3f}), Perplexity={ppl:.2f}.",
                    r, str(r["summary"]),
                )

    # Cat 6: Semantic & Content Outliers + Human Reference Outliers
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        align_p005 = float(sub_m["Source_Sem_Align"].quantile(0.005))
        for _, r in sub_m.iterrows():
            al = float(r["Source_Sem_Align"])
            rl_p = float(r["ROUGE-Lsum_P"])
            rl_r = float(r["ROUGE-Lsum_R"])
            if al <= align_p005 or al < 0.45:
                add_anom(
                    "6_semantic_content", "lowest_source_sem_align", "high" if al < 0.45 else "medium",
                    m_name, r["prompt_name"], r["guid"],
                    f"Very low Source_Sem_Align={al:.4f} (model P0.5={align_p005:.4f}), indicating high abstraction, topic drift, or missed source sentences.",
                    r, str(r["summary"]),
                )
            if rl_r - rl_p >= 45.0:
                add_anom(
                    "6_semantic_content", "extreme_rouge_recall_over_precision", "info",
                    m_name, r["prompt_name"], r["guid"],
                    f"Extreme R>>P length asymmetry vs short human abstract: ROUGE-Lsum_R={rl_r:.1f} vs ROUGE-Lsum_P={rl_p:.1f} (Word_Count={int(r['Word_Count'])}).",
                    r, str(r["summary"]),
                )

    # Human summary outliers
    h_ppl_p99 = float(human_df["Perplexity"].quantile(0.99))
    h_al_p01 = float(human_df["Source_Sem_Align"].quantile(0.01))
    for _, r in human_df.iterrows():
        g = r["guid"]
        txt = str(r["summary"])
        if float(r["Entity_Precision_Src"]) == 0.0:
            add_anom(
                "4_entity_grounding", "human_entity_precision_zero", "medium",
                "Dataset", "human_summary", g,
                f"Dataset human_summary has Entity_Precision_Src=0.000 (Entity_Density={float(r['Entity_Density']):.4f}).",
                r, txt,
            )
        if float(r["Perplexity"]) >= h_ppl_p99:
            add_anom(
                "5_fluency_paradox", "human_extreme_perplexity", "info",
                "Dataset", "human_summary", g,
                f"Dataset human_summary top-1% Perplexity={float(r['Perplexity']):.2f}, SLOR={float(r['SLOR']):.3f}, Word_Count={int(r['Word_Count'])}.",
                r, txt,
            )
        if float(r["Source_Sem_Align"]) <= h_al_p01:
            add_anom(
                "6_semantic_content", "human_lowest_source_sem_align", "info",
                "Dataset", "human_summary", g,
                f"Dataset human_summary bottom-1% Source_Sem_Align={float(r['Source_Sem_Align']):.4f} (Word_Count={int(r['Word_Count'])}).",
                r, txt,
            )

    anom_df = pd.DataFrame(anomalies)
    anom_df.to_csv(ANOM_DIR / "anomaly_log_all_flagged.csv", index=False, encoding="utf-8-sig")
    with (ANOM_DIR / "anomaly_log_all_flagged.jsonl").open("w", encoding="utf-8") as f:
        for rec in anomalies:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cnt_df = (
        anom_df.groupby(["category", "subcategory", "model"])
        .size()
        .reset_index(name="count")
        .sort_values(["category", "subcategory", "model"])
    )
    cnt_df.to_csv(ANOM_DIR / "anomaly_counts_by_category.csv", index=False, encoding="utf-8-sig")

    # ==============================================================================
    # 7B. MODULE 9 — TWO-LAYER ABBREVIATION BEHAVIOR AUDIT (ALL 18,500 SUMMARIES)
    # ==============================================================================
    from collections import Counter as _Counter

    def _compute_abbrev_cols(sub_df: pd.DataFrame) -> pd.DataFrame:
        rows_ab = []
        for _, r in sub_df.iterrows():
            ab_res = analyze_abbreviations_two_layer(str(r["summary"]), str(r["document"]))
            rows_ab.append({
                "spacing_variant_count": ab_res["spacing_variant_count"],
                "spacing_variant_tokens": ab_res["spacing_variant_tokens"],
                "true_novel_abbrev_count": ab_res["true_novel_abbrev_count"],
                "true_novel_abbrev_tokens": ab_res["true_novel_abbrev_tokens"],
            })
        return pd.DataFrame(rows_ab, index=sub_df.index)

    full_df_ab = _compute_abbrev_cols(full_df)
    full_df = pd.concat([full_df, full_df_ab], axis=1)
    human_ab = _compute_abbrev_cols(human_df)
    human_df = pd.concat([human_df, human_ab], axis=1)

    abbrev_audit_rows = []
    def _build_abbrev_summary_row(m_lbl: str, p_lbl: str, sub: pd.DataFrame) -> Dict[str, Any]:
        wc = pd.to_numeric(sub["Word_Count"], errors="coerce").replace(0, np.nan)
        ab = pd.to_numeric(sub["Abbrev_Count"], errors="coerce")
        v3_nov = pd.to_numeric(sub["Novel_Abbrev_Count"], errors="coerce")
        sp_var = pd.to_numeric(sub["spacing_variant_count"], errors="coerce")
        tr_nov = pd.to_numeric(sub["true_novel_abbrev_count"], errors="coerce")
        return {
            "model": m_lbl,
            "prompt_name": p_lbl,
            "n": len(sub),
            "Word_Count_mean": round(float(wc.mean()), 2),
            "Abbrev_Count_total": int(ab.sum()),
            "Abbrev_Count_mean": round(float(ab.mean()), 4),
            "Abbrev_Count_sd": round(float(ab.std(ddof=1)), 4),
            "Abbrev_per_100w_mean": round(float((ab / wc * 100.0).mean()), 4),
            "v3_Novel_Abbrev_total": int(v3_nov.sum()),
            "v3_Novel_Abbrev_mean": round(float(v3_nov.mean()), 4),
            "v3_Novel_Abbrev_any_pct": round(float((v3_nov > 0).mean() * 100.0), 2),
            "spacing_variant_total": int(sp_var.sum()),
            "spacing_variant_mean": round(float(sp_var.mean()), 4),
            "spacing_variant_any_pct": round(float((sp_var > 0).mean() * 100.0), 2),
            "true_novel_abbrev_total": int(tr_nov.sum()),
            "true_novel_abbrev_mean": round(float(tr_nov.mean()), 4),
            "true_novel_abbrev_any_pct": round(float((tr_nov > 0).mean() * 100.0), 2),
            "true_novel_abbrev_per_100w_mean": round(float((tr_nov / wc * 100.0).mean()), 4),
        }

    abbrev_audit_rows.append(_build_abbrev_summary_row("Dataset", "human_summary", human_df))
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        for pn in PROMPT_ORDER:
            abbrev_audit_rows.append(_build_abbrev_summary_row(m_name, pn, sub_m[sub_m["prompt_name"] == pn]))

    abbrev_audit_df = pd.DataFrame(abbrev_audit_rows)
    abbrev_audit_df.to_csv(TABLES_DIR / "09_abbreviation_behavior_audit.csv", index=False, encoding="utf-8-sig")

    # Top tokens & real examples for 09_abbreviation_top_tokens.json
    abbrev_top_json: Dict[str, Any] = {
        "layer2a_spacing_variants_by_model": {},
        "layer2b_true_novel_top20_by_model": {},
        "layer2b_true_novel_by_model_prompt": {},
        "verified_case_examples": [],
    }
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        sp_c: _Counter = _Counter()
        tr_c: _Counter = _Counter()
        for toks in sub_m["spacing_variant_tokens"]:
            sp_c.update(toks)
        for toks in sub_m["true_novel_abbrev_tokens"]:
            tr_c.update(toks)
        abbrev_top_json["layer2a_spacing_variants_by_model"][m_name] = dict(sp_c.most_common())
        abbrev_top_json["layer2b_true_novel_top20_by_model"][m_name] = [
            {"token": k, "count": v} for k, v in tr_c.most_common(20)
        ]
        by_p: Dict[str, Any] = {}
        for pn in PROMPT_ORDER:
            sub_p = sub_m[sub_m["prompt_name"] == pn]
            pc: _Counter = _Counter()
            for toks in sub_p["true_novel_abbrev_tokens"]:
                pc.update(toks)
            by_p[pn] = {
                "total": int(sum(pc.values())),
                "top10": [{"token": k, "count": v} for k, v in pc.most_common(10)],
            }
        abbrev_top_json["layer2b_true_novel_by_model_prompt"][m_name] = by_p

    # Pick verified case examples of true novel abbreviations (e.g. BLHS, VKS, UBND, ...)
    ex_ab_candidates = full_df[
        (full_df["model"] == "DeepSeek")
        & (full_df["prompt_name"].isin(["P1_CoD", "P3_LostInMiddle", "D100"]))
        & (full_df["true_novel_abbrev_count"] >= 2)
    ].sort_values(["true_novel_abbrev_count", "guid"], ascending=[False, True])
    seen_ab_ex = set()
    for _, r in ex_ab_candidates.iterrows():
        key_ex = (r["prompt_name"])
        if key_ex in seen_ab_ex:
            continue
        seen_ab_ex.add(key_ex)
        abbrev_top_json["verified_case_examples"].append({
            "model": r["model"],
            "prompt_name": r["prompt_name"],
            "guid": str(r["guid"]),
            "word_count": int(r["Word_Count"]),
            "abbrev_count": int(r["Abbrev_Count"]),
            "v3_novel_abbrev_count": int(r["Novel_Abbrev_Count"]),
            "spacing_variant_tokens": r["spacing_variant_tokens"],
            "true_novel_abbrev_tokens": r["true_novel_abbrev_tokens"],
            "summary": str(r["summary"]),
        })
        if len(abbrev_top_json["verified_case_examples"]) >= 3:
            break
    # Add 1 spacing-variant example (TP.HCM vs TP. HCM) and 1 Claude/GPT true-novel example
    ex_sp = full_df[
        (full_df["model"] == "DeepSeek")
        & (full_df["prompt_name"] == "P1_CoD")
        & (full_df["spacing_variant_count"] >= 1)
        & (full_df["true_novel_abbrev_count"] == 0)
    ].head(1)
    for _, r in ex_sp.iterrows():
        abbrev_top_json["verified_case_examples"].append({
            "model": r["model"],
            "prompt_name": r["prompt_name"],
            "guid": str(r["guid"]),
            "note": "pure_spacing_variant_example",
            "word_count": int(r["Word_Count"]),
            "spacing_variant_tokens": r["spacing_variant_tokens"],
            "true_novel_abbrev_tokens": r["true_novel_abbrev_tokens"],
            "summary": str(r["summary"]),
        })
    ex_cl = full_df[
        (full_df["model"] == "Claude")
        & (full_df["prompt_name"] == "P1_CoD")
        & (full_df["true_novel_abbrev_count"] >= 2)
    ].head(1)
    for _, r in ex_cl.iterrows():
        abbrev_top_json["verified_case_examples"].append({
            "model": r["model"],
            "prompt_name": r["prompt_name"],
            "guid": str(r["guid"]),
            "word_count": int(r["Word_Count"]),
            "spacing_variant_tokens": r["spacing_variant_tokens"],
            "true_novel_abbrev_tokens": r["true_novel_abbrev_tokens"],
            "summary": str(r["summary"]),
        })
    with (TABLES_DIR / "09_abbreviation_top_tokens.json").open("w", encoding="utf-8") as f:
        json.dump(abbrev_top_json, f, ensure_ascii=False, indent=2)

    # ==============================================================================
    # 7C. MODULE 10 — P1_CoD vs D50 / D100 (SPECTRUM, PAIRED TESTS & ENTITY-LOAD)
    # ==============================================================================
    # Compute reference-entity retention across ALL rows needed for Modules 10 & 11
    spectrum_prompts = ["Baseline", "O1", "P1_CoD", "P2_FactCore", "P3_LostInMiddle", "D50", "D100"]
    ref_eval_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    ref_cols_rows = []
    for _, r in full_df.iterrows():
        pn = r["prompt_name"]
        m_name = r["model"]
        g = str(r["guid"])
        if pn in spectrum_prompts:
            if (m_name, pn, g) in d_eval_cache:
                ev = d_eval_cache[(m_name, pn, g)]
            else:
                ev = evaluate_reference_entities(str(r["summary"]), ref_map[g])
                d_eval_cache[(m_name, pn, g)] = ev
            n_ref = ev["n_ref"]
            req50 = math.ceil(0.5 * n_ref)
            ref_cols_rows.append({
                "ref_n_ref": n_ref,
                "ref_pct_exact": ev["pct_exact"],
                "ref_pct_norm": ev["pct_norm"],
                "ref_pass_d50_norm": int(ev["n_matched_norm"] >= req50),
                "ref_pass_d100_norm": int(ev["n_matched_norm"] >= n_ref),
            })
        else:
            ref_cols_rows.append({
                "ref_n_ref": len(ref_map[g]),
                "ref_pct_exact": np.nan,
                "ref_pct_norm": np.nan,
                "ref_pass_d50_norm": np.nan,
                "ref_pass_d100_norm": np.nan,
            })
    full_df = pd.concat([full_df, pd.DataFrame(ref_cols_rows, index=full_df.index)], axis=1)

    # Check word-gluing anomalies per (model, prompt, guid)
    word_gluing_keys = {
        (a["model"], a["prompt_name"], str(a["guid"]))
        for a in anomalies
        if a["subcategory"] == "word_gluing_reward_hack"
    }
    full_df["is_word_gluing"] = [
        int((r["model"], r["prompt_name"], str(r["guid"])) in word_gluing_keys)
        for _, r in full_df.iterrows()
    ]

    # 10a: 4-step density spectrum + reference prompts
    spec_order = ["O1", "P1_CoD", "D50", "D100", "P2_FactCore", "Baseline"]
    spec_rows = []
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        for pn in spec_order:
            sub = sub_m[sub_m["prompt_name"] == pn]
            cppl = eval_sum_jsons[m_name].get(pn, {}).get("corpus_ppl", np.nan)
            spec_rows.append({
                "model": m_name,
                "prompt_name": pn,
                "n": len(sub),
                "Word_Count_mean": round(float(sub["Word_Count"].mean()), 2),
                "Word_Count_sd": round(float(sub["Word_Count"].std(ddof=1)), 2),
                "strict_pass_pct": round(float(sub["strict_pass"].mean() * 100.0), 2),
                "tol10_pass_pct": round(float(sub["pass_tol_10"].mean() * 100.0), 2),
                "ref_entity_retained_exact_pct": round(float(sub["ref_pct_exact"].mean()), 2),
                "ref_entity_retained_norm_pct": round(float(sub["ref_pct_norm"].mean()), 2),
                "pass_d50_threshold_pct": round(float(sub["ref_pass_d50_norm"].mean() * 100.0), 2),
                "pass_d100_threshold_pct": round(float(sub["ref_pass_d100_norm"].mean() * 100.0), 2),
                "Entity_Density_mean": round(float(sub["Entity_Density"].mean()), 4),
                "Entity_Precision_Src_mean": round(float(sub["Entity_Precision_Src"].mean()), 4),
                "ROUGE-Lsum_mean": round(float(sub["ROUGE-Lsum"].mean()), 2),
                "BERTScore-F1_mean": round(float(sub["BERTScore-F1"].mean()), 2),
                "Source_Sem_Align_mean": round(float(sub["Source_Sem_Align"].mean()), 4),
                "SLOR_mean": round(float(sub["SLOR"].mean()), 4),
                "SLOR_median": round(float(sub["SLOR"].median()), 4),
                "Corpus_PPL": round(float(cppl), 3) if pd.notna(cppl) else np.nan,
                "Novel_2gram_Pct_mean": round(float(sub["Novel_2gram_Pct"].mean()), 2),
                "Semicolon_Count_mean": round(float(sub["Semicolon_Count"].mean()), 3),
                "Abbrev_Count_mean": round(float(sub["Abbrev_Count"].mean()), 3),
                "true_novel_abbrev_any_pct": round(float((sub["true_novel_abbrev_count"] > 0).mean() * 100.0), 2),
                "paren_ge3_count": int((sub["paren_count"] >= 3).sum()),
                "word_gluing_count": int(sub["is_word_gluing"].sum()),
            })
    spec_df = pd.DataFrame(spec_rows)
    spec_df.to_csv(TABLES_DIR / "10a_p1_cod_vs_d_spectrum.csv", index=False, encoding="utf-8-sig")

    # 10b: Dedicated paired within-model contrasts for P1_CoD vs O1/D50/D100
    p1d_pairs = [
        ("P1_CoD", "O1"),
        ("P1_CoD", "D50"),
        ("P1_CoD", "D100"),
        ("D50", "O1"),
        ("D100", "O1"),
    ]
    p1d_metrics = [
        "Word_Count",
        "ref_pct_norm",
        "Entity_Density",
        "Entity_Precision_Src",
        "ROUGE-Lsum",
        "BERTScore-F1",
        "Source_Sem_Align",
        "SLOR",
        "Novel_2gram_Pct",
        "Semicolon_Count",
        "Abbrev_Count",
        "true_novel_abbrev_count",
    ]
    p1d_indexed: Dict[Tuple[str, str], pd.DataFrame] = {}
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        for pn in ["O1", "P1_CoD", "D50", "D100"]:
            p1d_indexed[(m_name, pn)] = sub_m[sub_m["prompt_name"] == pn].set_index("guid").loc[guids_sorted]

    p1d_rows = []
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        for p_a, p_b in p1d_pairs:
            df_a = p1d_indexed[(m_name, p_a)]
            df_b = p1d_indexed[(m_name, p_b)]
            mc_strict = mcnemar_exact(df_a["strict_pass"].to_numpy(), df_b["strict_pass"].to_numpy())
            for met in p1d_metrics:
                res = paired_tests_continuous(
                    pd.to_numeric(df_a[met], errors="coerce").to_numpy(),
                    pd.to_numeric(df_b[met], errors="coerce").to_numpy(),
                )
                p1d_rows.append({
                    "model": m_name,
                    "prompt_a": p_a,
                    "prompt_b": p_b,
                    "contrast": f"{p_a} - {p_b}",
                    "metric": met,
                    "n_pairs": res["n_pairs"],
                    "mean_a": round(res["mean_x"], 4),
                    "mean_b": round(res["mean_y"], 4),
                    "mean_diff": round(res["mean_diff"], 4),
                    "ci95_low": round(res["ci95_low"], 4),
                    "ci95_high": round(res["ci95_high"], 4),
                    "p_perm_raw": res["p_perm"],
                    "p_wilcoxon_raw": res["p_wilcoxon"],
                    "strict_rate_a_pct": round(mc_strict["rate_1_pct"], 2),
                    "strict_rate_b_pct": round(mc_strict["rate_2_pct"], 2),
                    "strict_diff_pp": round(mc_strict["diff_pp"], 2),
                    "p_mcnemar_strict_raw": mc_strict["p_mcnemar"],
                })
    p1d_df = pd.DataFrame(p1d_rows)
    p1d_df["p_perm_holm"] = np.nan
    p1d_df["p_wilcoxon_holm"] = np.nan
    for (m_name, met), idx in p1d_df.groupby(["model", "metric"]).groups.items():
        p1d_df.loc[idx, "p_perm_holm"] = holm_bonferroni(p1d_df.loc[idx, "p_perm_raw"].tolist())
        p1d_df.loc[idx, "p_wilcoxon_holm"] = holm_bonferroni(p1d_df.loc[idx, "p_wilcoxon_raw"].tolist())
    p1d_df["p_mcnemar_strict_holm"] = np.nan
    for m_name, idx in p1d_df[p1d_df["metric"] == "Word_Count"].groupby("model").groups.items():
        adj = holm_bonferroni(p1d_df.loc[idx, "p_mcnemar_strict_raw"].tolist())
        cmap = dict(zip(p1d_df.loc[idx, "contrast"], adj))
        all_idx = p1d_df[p1d_df["model"] == m_name].index
        p1d_df.loc[all_idx, "p_mcnemar_strict_holm"] = p1d_df.loc[all_idx, "contrast"].map(cmap)
    p1d_df.to_csv(TABLES_DIR / "10b_p1_cod_vs_d_paired_contrasts.csv", index=False, encoding="utf-8-sig")

    # 10c: Stratify by entity load (n_ref bins)
    def _ent_bin(n_ref: int) -> str:
        if n_ref <= 10:
            return "<=10"
        if n_ref <= 20:
            return "11-20"
        if n_ref <= 30:
            return "21-30"
        return ">30"

    ent_bin_order = ["<=10", "11-20", "21-30", ">30"]
    full_df["entity_bin"] = full_df["ref_n_ref"].astype(int).map(_ent_bin)
    ent_load_rows = []
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        for pn in ["O1", "P1_CoD", "D50", "D100"]:
            sub_p = sub_m[sub_m["prompt_name"] == pn]
            for eb in ent_bin_order:
                sub_b = sub_p[sub_p["entity_bin"] == eb]
                ent_load_rows.append({
                    "model": m_name,
                    "prompt_name": pn,
                    "entity_bin": eb,
                    "n_docs": len(sub_b),
                    "Word_Count_mean": round(float(sub_b["Word_Count"].mean()), 2),
                    "strict_pass_pct": round(float(sub_b["strict_pass"].mean() * 100.0), 2),
                    "ref_pct_norm_mean": round(float(sub_b["ref_pct_norm"].mean()), 2),
                    "Entity_Density_mean": round(float(sub_b["Entity_Density"].mean()), 4),
                    "Source_Sem_Align_mean": round(float(sub_b["Source_Sem_Align"].mean()), 4),
                    "SLOR_mean": round(float(sub_b["SLOR"].mean()), 4),
                    "Semicolon_Count_mean": round(float(sub_b["Semicolon_Count"].mean()), 3),
                    "paren_ge3_pct": round(float((sub_b["paren_count"] >= 3).mean() * 100.0), 2),
                    "word_gluing_count": int(sub_b["is_word_gluing"].sum()),
                })
    ent_load_df = pd.DataFrame(ent_load_rows)
    ent_load_df.to_csv(TABLES_DIR / "10c_p1_cod_vs_d_by_entity_load.csv", index=False, encoding="utf-8-sig")

    # ==============================================================================
    # 7D. MODULE 11 — P3_LostInMiddle POSITIONAL COVERAGE STRATIFIED BY LENGTH
    # ==============================================================================
    doc_meta_map: Dict[str, Dict[str, Any]] = {}
    for g in guids_sorted:
        doc_meta_map[g] = compute_source_thirds_metadata(doc_lookup[g]["document"], ref_map[g])

    pos_prompts = ["Baseline", "L50", "L150", "O1", "P1_CoD", "P2_FactCore", "P3_LostInMiddle"]

    def _compute_pos_df(target_df: pd.DataFrame, is_human: bool = False) -> pd.DataFrame:
        pos_rows = []
        for _, r in target_df.iterrows():
            g = str(r["guid"]) if not is_human else str(r["id"])
            pn = "human_summary" if is_human else r["prompt_name"]
            if pn in pos_prompts or is_human:
                dm = doc_meta_map[g]
                pv = evaluate_positional_coverage(str(r["summary"]), dm)
                pv["src_wc"] = dm["src_wc"]
                pos_rows.append(pv)
            else:
                pos_rows.append({
                    "lead_inc": np.nan, "mid_inc": np.nan, "tail_inc": np.nan,
                    "lead_exc": np.nan, "mid_exc": np.nan, "tail_exc": np.nan,
                    "mid_drop_lt20": np.nan, "mid_zero": np.nan,
                    "lead_first_ent_ret": np.nan, "mid_first_ent_ret": np.nan, "tail_first_ent_ret": np.nan,
                    "src_wc": doc_meta_map[g]["src_wc"],
                })
        return pd.DataFrame(pos_rows, index=target_df.index)

    full_df = pd.concat([full_df, _compute_pos_df(full_df, is_human=False)], axis=1)
    human_df = pd.concat([human_df, _compute_pos_df(human_df, is_human=True)], axis=1)

    def _src_len_bin(wc: int) -> str:
        if wc <= 300:
            return "<=300"
        if wc <= 500:
            return "301-500"
        if wc <= 700:
            return "501-700"
        if wc <= 900:
            return "701-900"
        return ">900"

    full_df["src_len_bin"] = full_df["src_wc"].astype(int).map(_src_len_bin)
    human_df["src_len_bin"] = human_df["src_wc"].astype(int).map(_src_len_bin)

    len_bin_specs = [
        ("ALL", lambda d: d),
        ("<=300", lambda d: d[d["src_len_bin"] == "<=300"]),
        ("301-500", lambda d: d[d["src_len_bin"] == "301-500"]),
        ("501-700", lambda d: d[d["src_len_bin"] == "501-700"]),
        ("701-900", lambda d: d[d["src_len_bin"] == "701-900"]),
        (">900", lambda d: d[d["src_len_bin"] == ">900"]),
        (">700", lambda d: d[d["src_wc"] > 700]),
    ]

    pos_table_rows = []
    def _agg_pos_row(m_lbl: str, p_lbl: str, b_lbl: str, sub: pd.DataFrame) -> Dict[str, Any]:
        mid_ent_vals = pd.to_numeric(sub["mid_first_ent_ret"], errors="coerce").dropna()
        lead_ent_vals = pd.to_numeric(sub["lead_first_ent_ret"], errors="coerce").dropna()
        tail_ent_vals = pd.to_numeric(sub["tail_first_ent_ret"], errors="coerce").dropna()
        return {
            "model": m_lbl,
            "prompt_name": p_lbl,
            "len_bin": b_lbl,
            "n_docs": len(sub),
            "Lead_exc_mean": round(float(sub["lead_exc"].mean()), 2),
            "Mid_exc_mean": round(float(sub["mid_exc"].mean()), 2),
            "Tail_exc_mean": round(float(sub["tail_exc"].mean()), 2),
            "Mid_inc_mean": round(float(sub["mid_inc"].mean()), 2),
            "mid_drop_lt20_pct": round(float(sub["mid_drop_lt20"].mean() * 100.0), 2),
            "mid_zero_pct": round(float(sub["mid_zero"].mean() * 100.0), 2),
            "n_docs_with_mid_ent": int(len(mid_ent_vals)),
            "lead_first_ent_ret_pct": round(float(lead_ent_vals.mean()), 2) if len(lead_ent_vals) else np.nan,
            "mid_first_ent_ret_pct": round(float(mid_ent_vals.mean()), 2) if len(mid_ent_vals) else np.nan,
            "tail_first_ent_ret_pct": round(float(tail_ent_vals.mean()), 2) if len(tail_ent_vals) else np.nan,
            "Word_Count_mean": round(float(sub["Word_Count"].mean()), 2),
            "strict_pass_pct": round(float(sub["strict_pass"].mean() * 100.0), 2) if "strict_pass" in sub.columns else np.nan,
            "Source_Sem_Align_mean": round(float(sub["Source_Sem_Align"].mean()), 4),
            "ROUGE-Lsum_mean": round(float(sub["ROUGE-Lsum"].mean()), 2) if "ROUGE-Lsum" in sub.columns and sub["ROUGE-Lsum"].notna().any() else np.nan,
            "SLOR_mean": round(float(sub["SLOR"].mean()), 4),
            "Semicolon_Count_mean": round(float(sub["Semicolon_Count"].mean()), 3),
            "true_novel_abbrev_any_pct": round(float((sub["true_novel_abbrev_count"] > 0).mean() * 100.0), 2),
        }

    for b_lbl, b_fn in len_bin_specs:
        pos_table_rows.append(_agg_pos_row("Dataset", "human_summary", b_lbl, b_fn(human_df)))
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        for pn in pos_prompts:
            sub_p = sub_m[sub_m["prompt_name"] == pn]
            for b_lbl, b_fn in len_bin_specs:
                pos_table_rows.append(_agg_pos_row(m_name, pn, b_lbl, b_fn(sub_p)))

    pos_table_df = pd.DataFrame(pos_table_rows)
    pos_table_df.to_csv(TABLES_DIR / "11a_positional_coverage_by_length.csv", index=False, encoding="utf-8-sig")

    # 11b: Paired within-model tests for P3_LostInMiddle vs P2/P1/O1/L150/Baseline on ALL (n=500) and >700 (n=80)
    p3_pairs = [
        ("P3_LostInMiddle", "P2_FactCore"),
        ("P3_LostInMiddle", "P1_CoD"),
        ("P3_LostInMiddle", "O1"),
        ("P3_LostInMiddle", "L150"),
        ("P3_LostInMiddle", "Baseline"),
    ]
    p3_metrics = [
        "mid_exc",
        "mid_first_ent_ret",
        "Source_Sem_Align",
        "ROUGE-Lsum",
        "SLOR",
        "Semicolon_Count",
        "Word_Count",
    ]
    long_guids = [g for g in guids_sorted if doc_meta_map[g]["src_wc"] > 700]
    p3_indexed: Dict[Tuple[str, str], pd.DataFrame] = {}
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = full_df[full_df["model"] == m_name]
        for pn in ["P3_LostInMiddle", "P2_FactCore", "P1_CoD", "O1", "L150", "Baseline"]:
            p3_indexed[(m_name, pn)] = sub_m[sub_m["prompt_name"] == pn].set_index("guid").loc[guids_sorted]

    p3_rows = []
    for scope_name, scope_guids in [("ALL", guids_sorted), (">700", long_guids)]:
        for m_name in ["Claude", "DeepSeek", "GPT"]:
            for p_a, p_b in p3_pairs:
                df_a = p3_indexed[(m_name, p_a)].loc[scope_guids]
                df_b = p3_indexed[(m_name, p_b)].loc[scope_guids]
                mc_drop = mcnemar_exact(
                    pd.to_numeric(df_a["mid_drop_lt20"], errors="coerce").fillna(0).astype(int).to_numpy(),
                    pd.to_numeric(df_b["mid_drop_lt20"], errors="coerce").fillna(0).astype(int).to_numpy(),
                )
                for met in p3_metrics:
                    res = paired_tests_continuous(
                        pd.to_numeric(df_a[met], errors="coerce").to_numpy(),
                        pd.to_numeric(df_b[met], errors="coerce").to_numpy(),
                    )
                    p3_rows.append({
                        "scope": scope_name,
                        "model": m_name,
                        "prompt_a": p_a,
                        "prompt_b": p_b,
                        "contrast": f"{p_a} - {p_b}",
                        "metric": met,
                        "n_pairs": res["n_pairs"],
                        "mean_a": round(res["mean_x"], 4),
                        "mean_b": round(res["mean_y"], 4),
                        "mean_diff": round(res["mean_diff"], 4),
                        "ci95_low": round(res["ci95_low"], 4),
                        "ci95_high": round(res["ci95_high"], 4),
                        "p_perm_raw": res["p_perm"],
                        "p_wilcoxon_raw": res["p_wilcoxon"],
                        "mid_drop_lt20_a_pct": round(mc_drop["rate_1_pct"], 2),
                        "mid_drop_lt20_b_pct": round(mc_drop["rate_2_pct"], 2),
                        "mid_drop_lt20_diff_pp": round(mc_drop["diff_pp"], 2),
                        "p_mcnemar_mid_drop_raw": mc_drop["p_mcnemar"],
                    })
    p3_df = pd.DataFrame(p3_rows)
    p3_df["p_perm_holm"] = np.nan
    p3_df["p_wilcoxon_holm"] = np.nan
    for (sc, m_name, met), idx in p3_df.groupby(["scope", "model", "metric"]).groups.items():
        p3_df.loc[idx, "p_perm_holm"] = holm_bonferroni(p3_df.loc[idx, "p_perm_raw"].tolist())
        p3_df.loc[idx, "p_wilcoxon_holm"] = holm_bonferroni(p3_df.loc[idx, "p_wilcoxon_raw"].tolist())
    p3_df["p_mcnemar_mid_drop_holm"] = np.nan
    for (sc, m_name), idx in p3_df[p3_df["metric"] == "mid_exc"].groupby(["scope", "model"]).groups.items():
        adj = holm_bonferroni(p3_df.loc[idx, "p_mcnemar_mid_drop_raw"].tolist())
        cmap = dict(zip(p3_df.loc[idx, "contrast"], adj))
        all_idx = p3_df[(p3_df["scope"] == sc) & (p3_df["model"] == m_name)].index
        p3_df.loc[all_idx, "p_mcnemar_mid_drop_holm"] = p3_df.loc[all_idx, "contrast"].map(cmap)
    p3_df.to_csv(TABLES_DIR / "11b_p3_lost_in_middle_paired_long_articles.csv", index=False, encoding="utf-8-sig")

    # 11c: Export verified case examples for P1 vs D and P3 on >900-word articles
    case_examples: Dict[str, Any] = {
        "p1_vs_d_high_entity_examples": [],
        "p3_vs_p2_long_article_examples": [],
    }
    # High-entity example (n_ref > 25) where D100 fails/glues or drops quality vs D50 & P1_CoD
    high_ent_guids = [
        g for g in guids_sorted
        if len(ref_map[g]) > 25 and ("DeepSeek", "D100", g) in word_gluing_keys
    ]
    for g in high_ent_guids[:2]:
        rec = {"guid": g, "n_ref_entities": len(ref_map[g]), "src_wc": doc_meta_map[g]["src_wc"], "models": {}}
        for m_name in ["Claude", "DeepSeek", "GPT"]:
            rec["models"][m_name] = {}
            for pn in ["O1", "P1_CoD", "D50", "D100"]:
                row_x = p1d_indexed[(m_name, pn)].loc[g]
                rec["models"][m_name][pn] = {
                    "word_count": int(row_x["Word_Count"]),
                    "ref_pct_norm": round(float(row_x["ref_pct_norm"]), 2),
                    "slor": round(float(row_x["SLOR"]), 3),
                    "semicolon_count": int(row_x["Semicolon_Count"]),
                    "paren_count": int(row_x["paren_count"]),
                    "summary": str(row_x["summary"]),
                }
        case_examples["p1_vs_d_high_entity_examples"].append(rec)

    # Long article (>900 words) where P3 substantially boosts Mid_exc & mid_first_ent_ret vs P2
    vlong_guids = [g for g in guids_sorted if doc_meta_map[g]["src_wc"] > 900 and len(doc_meta_map[g]["ent_buckets"][1]) >= 2]
    best_long = []
    for g in vlong_guids:
        ds_p3 = p3_indexed[("DeepSeek", "P3_LostInMiddle")].loc[g]
        ds_p2 = p3_indexed[("DeepSeek", "P2_FactCore")].loc[g]
        gain = float(ds_p3["mid_exc"]) - float(ds_p2["mid_exc"])
        ent_gain = float(ds_p3["mid_first_ent_ret"]) - float(ds_p2["mid_first_ent_ret"])
        best_long.append((gain + 0.5 * ent_gain, g))
    best_long.sort(reverse=True)
    for _, g in best_long[:2]:
        dm = doc_meta_map[g]
        dw = doc_lookup[g]["document"].split()
        t1, t2 = len(dw) // 3, (2 * len(dw)) // 3
        rec_l = {
            "guid": g,
            "title": doc_lookup[g]["title"],
            "src_wc": dm["src_wc"],
            "mid_first_entities": dm["ent_buckets"][1],
            "mid_source_excerpt": " ".join(dw[t1:min(t2, t1 + 120)]),
            "models": {},
        }
        for m_name in ["Claude", "DeepSeek", "GPT"]:
            rec_l["models"][m_name] = {}
            for pn in ["P2_FactCore", "P3_LostInMiddle", "Baseline"]:
                rx = p3_indexed[(m_name, pn)].loc[g]
                rec_l["models"][m_name][pn] = {
                    "word_count": int(rx["Word_Count"]),
                    "lead_exc": round(float(rx["lead_exc"]), 2),
                    "mid_exc": round(float(rx["mid_exc"]), 2),
                    "tail_exc": round(float(rx["tail_exc"]), 2),
                    "mid_first_ent_ret": round(float(rx["mid_first_ent_ret"]), 2) if pd.notna(rx["mid_first_ent_ret"]) else None,
                    "slor": round(float(rx["SLOR"]), 3),
                    "semicolon_count": int(rx["Semicolon_Count"]),
                    "summary": str(rx["summary"]),
                }
        case_examples["p3_vs_p2_long_article_examples"].append(rec_l)
    with (TABLES_DIR / "11c_case_examples_new_analyses.json").open("w", encoding="utf-8") as f:
        json.dump(case_examples, f, ensure_ascii=False, indent=2)

    # ==============================================================================
    # 8. MASTER SUMMARY JSON
    # ==============================================================================
    master_summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_audit": {k: v for k, v in dataset_stats.items() if k != "run_metadata"},
        "entity_nesting_audit": nesting_audit,
        "mechanical_compliance": comp_rows,
        "tolerance_sensitivity": tol_rows,
        "entity_retention_dual_layer": ent_rows,
        "anomaly_summary_counts": cnt_df.to_dict(orient="records"),
        "total_anomaly_flags": len(anom_df),
        "extended_tables": {
            "09_abbreviation_audit": "tables/09_abbreviation_behavior_audit.csv",
            "09_abbreviation_top_tokens": "tables/09_abbreviation_top_tokens.json",
            "10a_p1_cod_vs_d_spectrum": "tables/10a_p1_cod_vs_d_spectrum.csv",
            "10b_p1_cod_vs_d_paired_contrasts": "tables/10b_p1_cod_vs_d_paired_contrasts.csv",
            "10c_p1_cod_vs_d_by_entity_load": "tables/10c_p1_cod_vs_d_by_entity_load.csv",
            "11a_positional_coverage_by_length": "tables/11a_positional_coverage_by_length.csv",
            "11b_p3_lost_in_middle_paired_long_articles": "tables/11b_p3_lost_in_middle_paired_long_articles.csv",
            "11c_case_examples_new_analyses": "tables/11c_case_examples_new_analyses.json",
        },
    }
    with (TABLES_DIR / "summary_all_paper_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(master_summary, f, ensure_ascii=False, indent=2)

    # ==============================================================================
    # 9. GENERATE 5 CROSS-MODEL 300-DPI FIGURES
    # ==============================================================================
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8

    colors = {"Claude": "#2563EB", "DeepSeek": "#059669", "GPT": "#D97706"}
    short_prompts = [
        "Base", "D50", "D100", "S1", "S2", "P1", "P2", "P3", "L50", "L150", "O1", "O2"
    ]
    x_idx = np.arange(len(PROMPT_ORDER))

    # Figure 1: Strict Mechanical Compliance & Tolerance Sensitivity (±5 vs ±10 vs ±15)
    comp_df = pd.DataFrame(comp_rows)
    tol_df = pd.DataFrame(tol_rows)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), dpi=300)
    w = 0.26
    for i, m_name in enumerate(["Claude", "DeepSeek", "GPT"]):
        sub_c = comp_df[(comp_df["model"] == m_name) & (comp_df["prompt_name"] != "Baseline")].set_index("prompt_name").loc[CONSTRAINED_PROMPTS]
        bars = ax1.bar(np.arange(len(CONSTRAINED_PROMPTS)) + (i - 1) * w, sub_c["strict_pass_pct"], width=w, label=m_name, color=colors[m_name], alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax1.set_xticks(np.arange(len(CONSTRAINED_PROMPTS)))
    ax1.set_xticklabels(short_prompts[1:], fontsize=9.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Strict Compliance (%)", fontsize=10)
    ax1.set_title("(a) Strict Mechanical Compliance Across 11 Constrained Conditions (n = 500 per cell)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, ncol=3, loc="upper right")

    # Panel b: Tolerance sensitivity on 95-105 conditions (D50, D100, S1, S2, O1, O2)
    b95_short = ["D50", "D100", "S1", "S2", "O1", "O2"]
    x95 = np.arange(len(BUDGET_95_105_PROMPTS))
    for m_name, ls in [("Claude", "-"), ("DeepSeek", "--"), ("GPT", ":")]:
        sub_t = tol_df[(tol_df["model"] == m_name) & (tol_df["prompt_name"].isin(BUDGET_95_105_PROMPTS))].set_index("prompt_name").loc[BUDGET_95_105_PROMPTS]
        ax2.plot(x95, sub_t["strict_pct"], marker="o", linestyle=ls, color=colors[m_name], alpha=0.55, label=f"{m_name} Strict (±5)")
        ax2.plot(x95, sub_t["tol_plus_minus_10_pct"], marker="s", linestyle=ls, color=colors[m_name], linewidth=2.0, label=f"{m_name} ±10 words")
    ax2.set_xticks(x95)
    ax2.set_xticklabels(b95_short, fontsize=9.5)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Compliance Rate (%)", fontsize=10)
    ax2.set_title("(b) Tolerance Sensitivity on 95–105 Word Budget Conditions: Strict (±5) vs Relaxed (±10 Words)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, ncol=3, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig1_compliance_and_tolerance_3models.png", dpi=300)
    plt.close(fig)

    # Figure 2: Word Count Distributions (Mean ± SD / Median & IQR) vs Human Abstract
    fig, ax = plt.subplots(figsize=(13.5, 6), dpi=300)
    h_mean = float(human_df["Word_Count"].mean())
    ax.axhline(h_mean, color="#6B7280", linestyle="--", linewidth=1.3, label=f"Dataset Abstract Mean ({h_mean:.1f} words)")
    ax.axhspan(95, 105, color="#DBEAFE", alpha=0.45, label="Target Window 95–105")
    for i, m_name in enumerate(["Claude", "DeepSeek", "GPT"]):
        sub_c = comp_df[comp_df["model"] == m_name].set_index("prompt_name").loc[PROMPT_ORDER]
        offset = (i - 1) * 0.24
        y_med = sub_c["wc_median"].to_numpy()
        y_err_lo = y_med - sub_c["wc_q25"].to_numpy()
        y_err_hi = sub_c["wc_q75"].to_numpy() - y_med
        ax.errorbar(x_idx + offset, y_med, yerr=[y_err_lo, y_err_hi], fmt="o", capsize=3, markersize=5, color=colors[m_name], label=f"{m_name} Median [IQR]")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_prompts, fontsize=9.5)
    ax.set_ylabel("Whitespace Word Count W(s)", fontsize=10)
    ax.set_title("Word Count Distributions (Median and IQR) Across All 12 Conditions vs Dataset Abstract", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_length_distribution_and_baseline_3models.png", dpi=300)
    plt.close(fig)

    # Figure 3: Lexical & Semantic Alignment (ROUGE-Lsum P/R/F1, BERTScore P/R/F1, Source_Sem_Align)
    mean_df = pd.DataFrame(mean_rows)
    fig, axes = plt.subplots(3, 1, figsize=(14.5, 11.5), dpi=300, sharex=True)
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub = mean_df[mean_df["model"] == m_name].set_index("prompt_name").loc[PROMPT_ORDER]
        axes[0].plot(x_idx, sub["ROUGE-Lsum_mean"], marker="o", linewidth=2, color=colors[m_name], label=f"{m_name} F1")
        axes[0].plot(x_idx, sub["ROUGE-Lsum_P_mean"], marker="^", linestyle=":", alpha=0.75, color=colors[m_name], label=f"{m_name} P")
        axes[0].plot(x_idx, sub["ROUGE-Lsum_R_mean"], marker="v", linestyle="--", alpha=0.75, color=colors[m_name], label=f"{m_name} R")

        axes[1].plot(x_idx, sub["BERTScore-F1_mean"], marker="o", linewidth=2, color=colors[m_name], label=f"{m_name} F1")
        axes[1].plot(x_idx, sub["BERTScore-P_mean"], marker="^", linestyle=":", alpha=0.75, color=colors[m_name], label=f"{m_name} P")
        axes[1].plot(x_idx, sub["BERTScore-R_mean"], marker="v", linestyle="--", alpha=0.75, color=colors[m_name], label=f"{m_name} R")

        axes[2].plot(x_idx, sub["Source_Sem_Align_mean"], marker="s", linewidth=2.2, color=colors[m_name], label=m_name)

    h_row = mean_df[mean_df["model"] == "Dataset"].iloc[0]
    axes[2].axhline(h_row["Source_Sem_Align_mean"], color="#6B7280", linestyle="--", linewidth=1.2, label=f"Dataset Abstract ({h_row['Source_Sem_Align_mean']:.3f})")
    axes[0].set_ylabel("ROUGE-Lsum (0–100)")
    axes[0].set_title("(a) Reference-Based ROUGE-Lsum Decomposed into Precision (P), Recall (R), and F1", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=False, ncol=1, fontsize=8.5, bbox_to_anchor=(1.01, 0.5), loc="center left")
    axes[1].set_ylabel("BERTScore (0–100)")
    axes[1].set_title("(b) Reference-Based BERTScore (XLM-RoBERTa-base) P, R, and F1", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=False, ncol=1, fontsize=8.5, bbox_to_anchor=(1.01, 0.5), loc="center left")
    axes[2].set_ylabel("Source Sem Align")
    axes[2].set_title("(c) Full-Source Sentence Semantic Alignment (vietnamese-bi-encoder, Un-truncated)", fontsize=11, fontweight="bold")
    axes[2].legend(frameon=False, ncol=1, fontsize=9, bbox_to_anchor=(1.01, 0.5), loc="center left")
    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].set_xticks(x_idx)
    axes[2].set_xticklabels(short_prompts, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig3_lexical_semantic_pr_f1_3models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Extractiveness (Median IQR), Novel 2-gram, Entity Density & Telegraphic Compression
    med_df = pd.DataFrame(med_rows)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=300)
    for i, m_name in enumerate(["Claude", "DeepSeek", "GPT"]):
        sub_m = mean_df[mean_df["model"] == m_name].set_index("prompt_name").loc[PROMPT_ORDER]
        sub_q = med_df[med_df["model"] == m_name].set_index("prompt_name").loc[PROMPT_ORDER]
        off = (i - 1) * 0.22

        med_ed = sub_q["Extractive_Density_median"].to_numpy()
        axes[0, 0].errorbar(
            x_idx + off, med_ed,
            yerr=[med_ed - sub_q["Extractive_Density_q25"].to_numpy(), sub_q["Extractive_Density_q75"].to_numpy() - med_ed],
            fmt="o", capsize=2.5, markersize=4.5, color=colors[m_name], label=m_name,
        )
        axes[0, 1].plot(x_idx, sub_m["Novel_2gram_Pct_mean"], marker="o", linewidth=1.8, color=colors[m_name], label=m_name)
        axes[1, 0].plot(x_idx, sub_m["Entity_Density_mean"], marker="s", linewidth=1.8, color=colors[m_name], label=m_name)
        axes[1, 1].plot(x_idx, sub_m["Semicolon_Count_mean"], marker="^", linewidth=1.8, color=colors[m_name], label=f"{m_name} Semicolons")
        axes[1, 1].plot(x_idx, sub_m["Novel_Abbrev_Count_mean"], marker="x", linestyle="--", linewidth=1.4, color=colors[m_name], label=f"{m_name} Novel Abbrev")

    axes[0, 0].axhline(med_df[med_df["model"] == "Dataset"].iloc[0]["Extractive_Density_median"], color="#6B7280", linestyle="--", label="Dataset Abstract")
    axes[0, 1].axhline(h_row["Novel_2gram_Pct_mean"], color="#6B7280", linestyle="--", label="Dataset Abstract")
    axes[1, 0].axhline(h_row["Entity_Density_mean"], color="#6B7280", linestyle="--", label="Dataset Abstract")

    titles = [
        "(a) Extractive Density (Median [IQR]) — Resistant to Verbatim Outliers",
        "(b) Novel 2-gram (%) — Paraphrasing vs Copying",
        "(c) Post-hoc NER Entity Density (NlpHUST Electra)",
        "(d) Telegraphic Compression: Semicolons & Novel Abbreviations",
    ]
    for ax, t in zip(axes.flat, titles):
        ax.set_title(t, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(short_prompts, fontsize=8, rotation=25)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig4_extractiveness_entity_and_telegraphic_3models.png", dpi=300)
    plt.close(fig)

    # Figure 5: Fluency (Corpus PPL & Median SLOR) + Simpson's Paradox Illustration
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300)
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_m = mean_df[mean_df["model"] == m_name].set_index("prompt_name").loc[PROMPT_ORDER]
        sub_q = med_df[med_df["model"] == m_name].set_index("prompt_name").loc[PROMPT_ORDER]
        ax1.plot(x_idx, sub_m["Corpus_PPL"], marker="o", linewidth=1.8, color=colors[m_name], label=m_name)
        slor_med = sub_q["SLOR_median"].to_numpy()
        ax2.plot(x_idx, slor_med, marker="s", linewidth=1.8, color=colors[m_name], label=m_name)

    ax1.axhline(h_row["Corpus_PPL"], color="#6B7280", linestyle="--", label=f"Dataset ({h_row['Corpus_PPL']:.1f})")
    ax2.axhline(med_df[med_df["model"] == "Dataset"].iloc[0]["SLOR_median"], color="#6B7280", linestyle="--", label="Dataset Median")
    ax1.set_title("(a) Corpus Perplexity (VietAI GPT-Neo 1.3B)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Corpus PPL (Lower = Higher Prob)")
    ax2.set_title("(b) SLOR Median (Unigram-Adjusted Fluency)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("SLOR (Higher = More Fluent)")
    for ax in (ax1, ax2):
        ax.set_xticks(x_idx)
        ax.set_xticklabels(short_prompts, fontsize=8, rotation=35)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=8)

    # Panel c: Simpson's Paradox Spearman rho (Pooled vs Within L50/S1/L150)
    corr_df = pd.DataFrame(corr_rows)
    scopes_c = ["ALL_12_PROMPTS_POOLED", "L50", "S1", "L150", "Baseline"]
    scope_lbls = ["Pooled\n(12 prompts)", "L50\n(<=50)", "S1\n(95-105)", "L150\n(<=150)", "Baseline\n(Free)"]
    xc = np.arange(len(scopes_c))
    for i, m_name in enumerate(["Claude", "DeepSeek", "GPT"]):
        sub_cr = corr_df[(corr_df["model"] == m_name) & (corr_df["metric"] == "Perplexity") & (corr_df["correlate_with"] == "Word_Count")].set_index("scope").loc[scopes_c]
        ax3.bar(xc + (i - 1) * 0.25, sub_cr["spearman_rho"], width=0.25, color=colors[m_name], label=m_name, alpha=0.9)
    ax3.axhline(0, color="#111827", linewidth=0.9)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(scope_lbls, fontsize=8.5)
    ax3.set_ylabel("Spearman rho(PPL, Word_Count)")
    ax3.set_title("(c) Simpson's Paradox: Pooled vs Within-Budget", fontsize=10.5, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig5_fluency_ppl_slor_and_simpson_3models.png", dpi=300)
    plt.close(fig)

    # ==============================================================================
    # 9B. GENERATE 3 NEW 300-DPI FIGURES (FIG 6, FIG 7, FIG 8)
    # ==============================================================================
    # Figure 6: Two-Layer Abbreviation Behavior Audit
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9.2), dpi=300, sharex=True)
    for i, m_name in enumerate(["Claude", "DeepSeek", "GPT"]):
        sub_ab = abbrev_audit_df[(abbrev_audit_df["model"] == m_name)].set_index("prompt_name").loc[PROMPT_ORDER]
        ax1.plot(x_idx, sub_ab["Abbrev_per_100w_mean"], marker="o", linewidth=2.0, color=colors[m_name], label=f"{m_name} Total Abbrev / 100w")
        off = (i - 1) * 0.26
        sp_pct = sub_ab["spacing_variant_any_pct"].to_numpy()
        tr_pct = sub_ab["true_novel_abbrev_any_pct"].to_numpy()
        ax2.bar(x_idx + off, sp_pct, width=0.25, color=colors[m_name], alpha=0.35, edgecolor=colors[m_name], hatch="//", label=f"{m_name} Spacing Variant (e.g. TP.HCM)")
        ax2.bar(x_idx + off, tr_pct, width=0.25, bottom=sp_pct, color=colors[m_name], alpha=0.92, label=f"{m_name} True Semantic Novel Abbrev")

    h_ab = abbrev_audit_df[abbrev_audit_df["model"] == "Dataset"].iloc[0]
    ax1.axhline(h_ab["Abbrev_per_100w_mean"], color="#6B7280", linestyle="--", linewidth=1.2, label=f"Dataset Abstract ({h_ab['Abbrev_per_100w_mean']:.2f}/100w)")
    ax1.set_ylabel("Abbreviations / 100 Words", fontsize=10)
    ax1.set_title("(a) Total Abbreviation Density (Abbrev_Count per 100 Words) Across 12 Prompt Conditions", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper right")

    ax2.set_ylabel("Summaries with >=1 Novel Abbrev (%)", fontsize=10)
    ax2.set_ylim(0, 30.5)
    ax2.set_title("(b) Two-Layer Novel Abbreviation Decomposition: Spacing Compression vs True Semantic Invention", fontsize=11, fontweight="bold")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(short_prompts, fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig6_abbreviation_behavior.png", dpi=300)
    plt.close(fig)

    # Figure 7: P1_CoD vs D50/D100 Trade-off & Entity-Load Stratification
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10), dpi=300)
    spec_4 = ["O1", "P1_CoD", "D50", "D100"]
    spec_4_lbl = ["O1\n(No Ent)", "P1_CoD\n(Self-Dense)", "D50\n(>=50% List)", "D100\n(100% List)"]
    x4 = np.arange(len(spec_4))
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_s = spec_df[(spec_df["model"] == m_name)].set_index("prompt_name").loc[spec_4]
        axes[0, 0].plot(x4, sub_s["ref_entity_retained_norm_pct"], marker="o", linewidth=2.0, color=colors[m_name], label=f"{m_name} Ref Ent %")
        axes[0, 0].plot(x4, sub_s["SLOR_mean"] * 18.0, marker="s", linestyle="--", alpha=0.75, color=colors[m_name], label=f"{m_name} SLOR (x18)")
        axes[1, 1].plot(x4, sub_s["Source_Sem_Align_mean"], marker="o", linewidth=2.0, color=colors[m_name], label=f"{m_name} Sem Align")

    # Panel (b) & (c): By entity load (<=10, 11-20, 21-30, >30) for P1_CoD, D50, D100
    xeb = np.arange(len(ent_bin_order))
    eb_lbls = ["<=10\n(n=155)", "11–20\n(n=244)", "21–30\n(n=75)", ">30\n(n=26)"]
    # compute exact bin counts dynamically
    eb_counts = full_df[full_df["model"] == "Claude"].drop_duplicates("guid")["entity_bin"].value_counts().to_dict()
    eb_lbls = [f"{eb}\n(n={eb_counts.get(eb, 0)})" for eb in ent_bin_order]
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        for pn, ls, mk in [("P1_CoD", "-", "o"), ("D50", "--", "^"), ("D100", ":", "s")]:
            sub_e = ent_load_df[(ent_load_df["model"] == m_name) & (ent_load_df["prompt_name"] == pn)].set_index("entity_bin").loc[ent_bin_order]
            axes[0, 1].plot(xeb, sub_e["ref_pct_norm_mean"], marker=mk, linestyle=ls, linewidth=1.7, color=colors[m_name], label=f"{m_name} {pn}")
            axes[1, 0].plot(xeb, sub_e["SLOR_mean"], marker=mk, linestyle=ls, linewidth=1.7, color=colors[m_name], label=f"{m_name} {pn}")

    # Panel (d) add Semicolon_Count on twin axis
    ax_d_r = axes[1, 1].twinx()
    for m_name in ["Claude", "DeepSeek", "GPT"]:
        sub_s = spec_df[(spec_df["model"] == m_name)].set_index("prompt_name").loc[spec_4]
        ax_d_r.plot(x4, sub_s["Semicolon_Count_mean"], marker="^", linestyle=":", linewidth=1.6, color=colors[m_name], alpha=0.75)

    axes[0, 0].set_title("(a) 4-Step Density Spectrum: Ref-Entity Retention vs SLOR", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xticks(x4); axes[0, 0].set_xticklabels(spec_4_lbl, fontsize=8.5)
    axes[0, 0].set_ylabel("Ref Entity Retained (%) / SLOR*18")
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=7.5, loc="lower right")

    axes[0, 1].set_title("(b) Ref-Entity Retention by Source Entity Load", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xticks(xeb); axes[0, 1].set_xticklabels(eb_lbls, fontsize=8.5)
    axes[0, 1].set_ylabel("Ref Entity Retained (%)")
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0, 1].legend(frameon=False, ncol=3, fontsize=7, loc="lower left")

    axes[1, 0].set_title("(c) Fluency (SLOR) Across Entity Load: D100 Collapse vs P1_CoD", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_xticks(xeb); axes[1, 0].set_xticklabels(eb_lbls, fontsize=8.5)
    axes[1, 0].set_ylabel("Mean SLOR (Higher = More Fluent)")
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1, 1].set_title("(d) Source_Sem_Align (solid) & Semicolons (dotted, right axis)", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xticks(x4); axes[1, 1].set_xticklabels(spec_4_lbl, fontsize=8.5)
    axes[1, 1].set_ylabel("Source_Sem_Align")
    axes[1, 1].set_ylim(0.71, 0.818)
    ax_d_r.set_ylabel("Mean Semicolon Count")
    ax_d_r.set_ylim(0.0, 2.05)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1, 1].legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig7_p1_cod_vs_d_tradeoff.png", dpi=300)
    plt.close(fig)

    # Figure 8: P3_LostInMiddle Positional Coverage by Source Article Length
    fig = plt.figure(figsize=(15, 9.5), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])
    len_bins_plot = ["<=300", "301-500", "501-700", "701-900", ">900"]
    xl = np.arange(len(len_bins_plot))
    len_counts = {b: int((full_df[full_df["model"] == "Claude"].drop_duplicates("guid")["src_len_bin"] == b).sum()) for b in len_bins_plot}
    xl_lbls = [f"{b}\n(n={len_counts[b]})" for b in len_bins_plot]

    p_styles = [
        ("P3_LostInMiddle", "#DC2626", "-", "o", 2.3),
        ("P2_FactCore", "#2563EB", "--", "s", 1.8),
        ("P1_CoD", "#7C3AED", ":", "^", 1.6),
        ("O1", "#059669", "-.", "d", 1.6),
        ("Baseline", "#6B7280", "--", "x", 1.4),
    ]
    for col_i, m_name in enumerate(["Claude", "DeepSeek", "GPT"]):
        ax = fig.add_subplot(gs[0, col_i])
        for pn, col_c, ls, mk, lw in p_styles:
            sub_pos = pos_table_df[(pos_table_df["model"] == m_name) & (pos_table_df["prompt_name"] == pn)].set_index("len_bin").loc[len_bins_plot]
            ax.plot(xl, sub_pos["Mid_exc_mean"], color=col_c, linestyle=ls, marker=mk, linewidth=lw, label=pn)
        ax.axhline(33.33, color="#111827", linestyle=":", linewidth=1.0, alpha=0.5, label="33.3% Uniform")
        ax.set_title(f"{m_name}: Middle-Third Share by Source Length", fontsize=10.5, fontweight="bold")
        ax.set_xticks(xl)
        ax.set_xticklabels(xl_lbls, fontsize=8)
        ax.set_ylim(14, 37)
        if col_i == 0:
            ax.set_ylabel("Mid_exc (% Unique-Third Bigrams)", fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if col_i == 2:
            ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2)

    # Bottom row: Long articles (>700 words, n=80) comparison of O1, P1_CoD, P2_FactCore, P3_LostInMiddle
    long_4 = ["O1", "P1_CoD", "P2_FactCore", "P3_LostInMiddle"]
    x_l4 = np.arange(len(long_4))
    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_b3 = fig.add_subplot(gs[1, 2])
    for i, m_name in enumerate(["Claude", "DeepSeek", "GPT"]):
        sub_l = pos_table_df[(pos_table_df["model"] == m_name) & (pos_table_df["len_bin"] == ">700")].set_index("prompt_name").loc[long_4]
        off = (i - 1) * 0.25
        ax_b1.bar(x_l4 + off, sub_l["mid_first_ent_ret_pct"], width=0.25, color=colors[m_name], alpha=0.9, label=m_name)
        ax_b2.bar(x_l4 + off, sub_l["Semicolon_Count_mean"], width=0.25, color=colors[m_name], alpha=0.9, label=m_name)
        ax_b3.plot(x_l4, sub_l["SLOR_mean"], marker="o", linewidth=2.0, color=colors[m_name], label=m_name)

    ax_b1.set_title("(d) Long Articles (>700w): Mid-Introduced Entity Retention (%)", fontsize=10, fontweight="bold")
    ax_b1.set_ylabel("Mid-First Entity Retained (%)")
    ax_b2.set_title("(e) Long Articles (>700w): Telegraphic Semicolons", fontsize=10, fontweight="bold")
    ax_b2.set_ylabel("Mean Semicolon Count")
    ax_b3.set_title("(f) Long Articles (>700w): Fluency (SLOR) Trade-off", fontsize=10, fontweight="bold")
    ax_b3.set_ylabel("Mean SLOR (Higher = More Fluent)")
    for ax in (ax_b1, ax_b2, ax_b3):
        ax.set_xticks(x_l4)
        ax.set_xticklabels(["O1", "P1_CoD", "P2_Fact", "P3_LostMid"], fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig8_p3_lost_in_middle_by_length.png", dpi=300)
    plt.close(fig)

    elapsed = time.time() - t0
    print(f"DONE in {elapsed:.2f}s | Anomaly flags: {len(anom_df)}")
    print("Files written under:", OUT_DIR)


if __name__ == "__main__":
    main()

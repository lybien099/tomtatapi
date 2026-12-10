"""Module đánh giá chất lượng tóm tắt tiếng Việt đa chiều chuẩn hóa (V3).

Các nhóm chỉ số đánh giá chuẩn hóa khoa học:
1. Lexical & Structural Overlap vs Reference Abstract (ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum,
   ROUGE-L/Lsum Syllable):
   - Tách câu & tách từ tiếng Việt bằng VnCoreNLP (py_vncorenlp, annotators=["wseg"]) bảo vệ từ viết tắt.
   - Ghi nhận và báo cáo đầy đủ Precision, Recall, F1 (×100) ở cả bảng chi tiết và bảng tổng hợp nhằm
     kiểm soát thiên vị khớp độ dài khi abstract ngắn (~39 từ).
2. Source Extractiveness, Novelty & Near-Verbatim Flag (Candidate <-> Source Document):
   - Extractive Fragment Coverage & Density (Grusky et al., NAACL 2018 - Newsroom): đo tỷ lệ và độ dài
     đoạn sao chép nguyên văn từ bài gốc (báo cáo Density bằng Median [IQR] để chống ngoại lai lệch phải).
   - Novel 2-gram % (See et al., ACL 2017) và cờ ngoại lai Near-Verbatim % (Compression Ratio >= 0.90).
   - Src_ROUGE-1/2/L chỉ lưu ở tầng chẩn đoán chi tiết (diagnostic_archive), không đưa lên bảng chính.
3. Semantic Similarity (BERTScore vs Reference Abstract & Source Semantic Alignment):
   - BERTScore (P/R/F1) vs Abstract bằng xlm-roberta-base (không bị cắt cụt 512 tokens).
   - Sentence-to-Source Semantic Alignment bằng bkai-foundation-models/vietnamese-bi-encoder (đã tách từ
     VnCoreNLP) trên toàn bộ các câu của bài gốc, loại bỏ hoàn toàn lỗi cắt cụt 512 tokens của Src_BERTScore.
4. Compression, Length-Invariant Lexical Diversity & Telegraphic Strategy Diagnostics:
   - Word Count W(s) và Compression Ratio W(cand)/W(src) dùng đơn vị phân tách khoảng trắng, đồng bộ 100%
     với quy ước ngân sách độ dài của prompt và bài báo.
   - Distinct-1, Distinct-2 (Li et al., NAACL 2016) và MATTR-25 (Covington & McFall, 2010) bất biến độ dài.
   - Sentence_Count, Single-Sentence %, Abbrev_Count, Novel_Abbrev_Count và Semicolon_Count nhằm đo trực tiếp
     chiến lược nén viết tắt & văn phong điện báo khi ép ngân sách từ.
5. Entity Density & Entity Precision vs Source:
   - Entity Density (Adams et al., 2023 - Chain of Density) và Entity Precision vs Source (Nan et al., NAACL 2021)
     dùng PhoNLP (VinAIResearch/PhoNLP, 4 nhãn PERSON/ORGANIZATION/LOCATION/MISCELLANEOUS) trên câu đã tách từ VnCoreNLP;
     áp dụng gom cụm thực thể nhiều cách gọi (alias/coreference clustering) cho cả Entity_Density và Entity_Precision_Src
     (vd: "Nguyễn Văn A", "ông A", "NVA", "Nguyen V. A."; "TP.HCM", "TP. Hồ Chí Minh"; "KCN Vsip", "khu công nghiệp Vsip"),
     kèm cột chẩn đoán Entity_Density_Raw và danh sách cụm thực thể/thực thể chưa khớp trong output_detailed_v3.json.
6. Local Adjacent-Sentence Semantic Similarity (Diagnostic Archive):
   - Đo tương đồng ngữ nghĩa cục bộ giữa các câu kề (S_i, S_{i+1}) bằng vietnamese-bi-encoder sau khi tách câu
     & tách từ VnCoreNLP; giữ trong CSV chi tiết và hạ cấp vào diagnostic_archive do tỷ lệ 1 câu đơn cao.
7. True Perplexity & SLOR (Causal LM Sliding-Window):
   - Tính True Perplexity và SLOR (Syntactic Log-Odds Ratio; Kann et al., ACL 2018; Lau et al., 2017) bằng
     VietAI/gpt-neo-1.3B-vietnamese-news với cửa sổ trượt có stride; báo Sample Median [IQR] & Corpus PPL
     (lưu ý chỉ so sánh PPL/SLOR trong cùng ngân sách độ dài để tránh Nghịch lý Simpson).
8. Thống kê & Trực quan hóa:
   - Xuất các bảng Mean ± Std, Median [Q25–Q75], Numeric, JSON phân cấp và 5 biểu đồ PNG 300 DPI.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, field
from functools import lru_cache
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    from tqdm.auto import tqdm
except ImportError:
    class _DummyTqdm:
        """Fallback tối giản khi môi trường chưa cài đặt tqdm."""

        def __init__(self, iterable: Any = None, *args: Any, **kwargs: Any):
            self._iterable = iterable

        def __iter__(self) -> Any:
            return iter(self._iterable) if self._iterable is not None else iter(())

        def __enter__(self) -> "_DummyTqdm":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def update(self, n: int = 1) -> None:
            pass

    def tqdm(iterable: Any = None, *args: Any, **kwargs: Any) -> _DummyTqdm:
        return _DummyTqdm(iterable, *args, **kwargs)

if TYPE_CHECKING:
    import torch

# Đảm bảo in UTF-8 không lỗi font trên console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _get_torch() -> Any:
    """Import torch an toàn khi chạy môi trường CPU/unit test không có PyTorch."""
    try:
        import torch
        return torch
    except ImportError:
        return None


def free_gpu_memory() -> None:
    """Thu gom rác Python và giải phóng cache VRAM giữa các giai đoạn GPU."""
    gc.collect()
    torch_mod = _get_torch()
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        if hasattr(torch_mod.cuda, "ipc_collect"):
            torch_mod.cuda.ipc_collect()


def _cuda_autocast(device_str: str) -> Any:
    """Bật FP16 autocast khi chạy trên CUDA để tối ưu Tensor Core, bỏ qua trên CPU."""
    torch_mod = _get_torch()
    if torch_mod is not None and str(device_str).startswith("cuda") and torch_mod.cuda.is_available():
        if hasattr(torch_mod, "amp") and hasattr(torch_mod.amp, "autocast"):
            return torch_mod.amp.autocast("cuda", dtype=torch_mod.float16)
        return torch_mod.cuda.amp.autocast(dtype=torch_mod.float16)
    return contextlib.nullcontext()


def _reset_peak_vram() -> None:
    """Đặt lại bộ đếm VRAM đỉnh của CUDA trước mỗi giai đoạn."""
    torch_mod = _get_torch()
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats()


def _get_peak_vram_gb() -> Optional[float]:
    """Lấy mức VRAM đỉnh (GB) đã cấp phát trong giai đoạn hiện tại."""
    torch_mod = _get_torch()
    if torch_mod is not None and torch_mod.cuda.is_available():
        return round(float(torch_mod.cuda.max_memory_allocated() / (1024 ** 3)), 3)
    return None


# ==============================================================================
# 1. CẤU HÌNH & NẠP DỮ LIỆU
# ==============================================================================

def load_env_config(base_dir: Optional[Path] = None) -> Dict[str, str]:
    """Nạp cấu hình đánh giá từ file .env cục bộ."""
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
                    k, v = line.split("=", 1)
                    configs[k.strip()] = v.strip().strip("'\"")

    for k in [
        "EVAL_INPUT_JSON",
        "EVAL_DATASET_PATH",
        "EVAL_OUTPUT_DIR",
        "EVAL_BERT_MODEL",
        "EVAL_PPL_MODEL",
        "EVAL_VNCORENLP_DIR",
        "EVAL_PHONLP_DIR",
    ]:
        if k not in configs and k in os.environ:
            configs[k] = os.environ[k].strip()

    return configs


def load_input_data(
    json_path: Path, max_samples: Optional[int] = None
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """Đọc file JSON tóm tắt và chuẩn hóa thành DataFrame cho pipeline đánh giá."""
    if not json_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file input JSON: {json_path.resolve()}")

    with json_path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)

    run_meta = payload.get("run", {}) if isinstance(payload, dict) else {}
    records = payload.get("data", []) if isinstance(payload, dict) else []
    if not records and isinstance(payload, list):
        records = payload

    if max_samples and max_samples > 0:
        records = records[:max_samples]

    prompts_meta = run_meta.get("prompts", [])
    expected_prompts = [p["name"] for p in prompts_meta if isinstance(p, dict) and "name" in p]

    flat_rows: List[Dict[str, Any]] = []
    discovered_prompts: set[str] = set()
    doc_field = run_meta.get("document_field", "article")

    for idx, item in enumerate(records, 1):
        item_id = str(item.get("guid") or item.get("id") or idx).strip()
        title = str(item.get("title") or "").strip()
        document = str(item.get(doc_field) or item.get("document") or item.get("article") or "").strip()
        human_summary = str(item.get("abstract") or item.get("summary") or "").strip()

        row: Dict[str, Any] = {
            "id": item_id,
            "title": title,
            "document": document,
            "summary": human_summary,
        }

        gen_summaries = item.get("generated_summaries", [])
        if isinstance(gen_summaries, list):
            for g_idx, gen in enumerate(gen_summaries):
                p_name = gen.get("prompt_name") or f"prompt_{g_idx}"
                discovered_prompts.add(p_name)
                if gen.get("status") in {"error", "incomplete"}:
                    row[p_name] = f"ERROR: {gen.get('status')} - {gen.get('summary', 'api error')}"
                else:
                    row[p_name] = str(gen.get("summary") or "").strip()

        flat_rows.append(row)

    df = pd.DataFrame(flat_rows)
    for col in ["id", "title", "document", "summary"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    prompt_cols: List[str] = []
    for name in expected_prompts:
        if name in df.columns and name not in prompt_cols:
            prompt_cols.append(name)
    for name in sorted(discovered_prompts):
        if name in df.columns and name not in prompt_cols:
            prompt_cols.append(name)

    for p_col in prompt_cols:
        df[p_col] = df[p_col].fillna("").astype(str)

    return df, prompt_cols, run_meta


# ==============================================================================
# 2. XỬ LÝ VĂN BẢN, TÁCH CÂU AN TOÀN & TÁCH TỪ TIẾNG VIỆT (VnCoreNLP)
# ==============================================================================

_VNCORENLP_SEGMENTER: Any = None
_VNCORENLP_LOADED_DIR: Optional[Path] = None
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_NON_PUNCT_TOKEN_RE = re.compile(r"[^\W_]", flags=re.UNICODE)

_DOT_PLACEHOLDER = "\uE000"
_UNDERSCORE_PLACEHOLDER = "\uE001"

_VN_UPPER_CHARS = "AÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬBCDĐEÈÉẺẼẸÊỀẾỂỄỆFGHIÌÍỈĨỊJKLMNOÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢPQRSTUÙÚỦŨỤƯỪỨỬỮỰVWXYỲÝỶỸỴZ"
_VN_LOWER_CHARS = _VN_UPPER_CHARS.lower()

_ABBR_MULTI_RE = re.compile(
    r"\b(TP|PGS|TS|ThS|GS|BS|KTS|KS|CN|DS|TT|TX|Mr|Mrs|Ms|Dr|Prof|St)\.(?=[ \t]*\S)",
    flags=re.IGNORECASE,
)
_ABBR_NO_RE = re.compile(r"\b(No)\.(?=[ \t]*\d)")
_QP_ABBR_LOOKAHEAD = (
    rf"(?:(?=[ \t]*\d)"
    rf"|(?=[{_VN_UPPER_CHARS}][{_VN_LOWER_CHARS}]+)"
    rf"|(?=[ \t]+[{_VN_UPPER_CHARS}][{_VN_LOWER_CHARS}]+[ \t]+[{_VN_UPPER_CHARS}][{_VN_LOWER_CHARS}]+))"
)
_ABBR_SINGLE_RE = re.compile(rf"(?<!\w)([QP])\.{_QP_ABBR_LOOKAHEAD}", flags=re.UNICODE)


def _normalize_vietnamese_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC và loại bỏ ký tự ẩn zero-width/BOM."""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFC", str(text))
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    return normalized.strip()


def count_whitespace_words(text: str) -> int:
    """Đếm số đơn vị phân tách bởi khoảng trắng W(s) khớp với quy ước bài báo & prompt."""
    normalized = _normalize_vietnamese_text(text)
    if not normalized:
        return 0
    return len(normalized.split())


def _protect_abbreviations(text: str) -> str:
    """Bảo vệ dấu chấm viết tắt phổ biến (TP., PGS., TS., Q., P., ...) tránh cắt câu sai."""
    if not text:
        return ""
    protected = _ABBR_MULTI_RE.sub(lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}", text)
    protected = _ABBR_NO_RE.sub(lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}", protected)
    protected = _ABBR_SINGLE_RE.sub(lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}", protected)
    return protected


def _restore_abbreviations(text: str) -> str:
    """Khôi phục dấu chấm viết tắt từ placeholder."""
    if not text:
        return ""
    return text.replace(_DOT_PLACEHOLDER, ".")


def _ensure_java_home() -> Optional[str]:
    """Tự động phát hiện và thiết lập JAVA_HOME nếu chưa được cấu hình."""
    existing = os.environ.get("JAVA_HOME", "").strip()
    if existing and Path(existing).exists():
        return existing

    for bin_name in ("javac", "java"):
        bin_path = shutil.which(bin_name)
        if bin_path:
            resolved = Path(bin_path).resolve()
            candidate_home = resolved.parent.parent
            if (candidate_home / "bin").exists():
                os.environ["JAVA_HOME"] = str(candidate_home)
                return str(candidate_home)

    for candidate in [
        Path("/usr/lib/jvm/default-java"),
        *sorted(Path("/usr/lib/jvm").glob("java-*-openjdk*")),
    ]:
        if candidate.exists() and (candidate / "bin" / "java").exists():
            os.environ["JAVA_HOME"] = str(candidate)
            return str(candidate)

    return None


def init_vncorenlp_segmenter(
    save_dir: Optional[Path | str] = None,
    max_heap_size: str = "-Xmx2g",
) -> Any:
    """Khởi tạo singleton VnCoreNLP (chỉ dùng annotator 'wseg') và tự tải model nếu thiếu."""
    global _VNCORENLP_SEGMENTER, _VNCORENLP_LOADED_DIR

    raw_dir = save_dir or os.environ.get("EVAL_VNCORENLP_DIR") or (Path(__file__).resolve().parent / "vncorenlp")
    target_dir = Path(raw_dir).expanduser().resolve()

    if _VNCORENLP_SEGMENTER is not None:
        if _VNCORENLP_LOADED_DIR is not None and target_dir != _VNCORENLP_LOADED_DIR:
            print(
                f"  [VnCoreNLP Cảnh báo] JVM đang dùng model tại '{_VNCORENLP_LOADED_DIR}', "
                f"bỏ qua đường dẫn mới '{target_dir}'."
            )
        return _VNCORENLP_SEGMENTER

    java_home = _ensure_java_home()
    if not java_home and shutil.which("java") is None:
        raise RuntimeError(
            "Không tìm thấy Java Runtime (JRE/JDK 8+) để chạy VnCoreNLP (py_vncorenlp). "
            "Vui lòng cài đặt Java trước khi chạy:\n"
            "  - Linux / Colab / Kaggle: apt-get update && apt-get install -y default-jdk-headless\n"
            "  - Windows: cài JDK/JRE 11+ (Adoptium/Oracle) và thêm thư mục bin vào PATH hoặc thiết lập JAVA_HOME."
        )

    try:
        import py_vncorenlp
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài đặt thư viện 'py_vncorenlp'. Hãy chạy: pip install py_vncorenlp"
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    orig_cwd = os.getcwd()
    try:
        has_jar = any(target_dir.glob("VnCoreNLP-*.jar"))
        wseg_dir = target_dir / "models" / "wordsegmenter"
        has_wseg = wseg_dir.is_dir() and any(wseg_dir.iterdir())
        if not (has_jar and has_wseg):
            print(f"  [VnCoreNLP] Đang tải mô hình VnCoreNLP vào: {target_dir}")
            py_vncorenlp.download_model(save_dir=str(target_dir))

        print(f"  [VnCoreNLP] Khởi tạo RDRSegmenter (wseg) từ: {target_dir}")
        segmenter = py_vncorenlp.VnCoreNLP(
            annotators=["wseg"],
            save_dir=str(target_dir),
            max_heap_size=max_heap_size,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Không thể khởi tạo VnCoreNLP tại '{target_dir}': {exc}. "
            "Kiểm tra lại Java (java -version), biến JAVA_HOME hoặc quyền ghi thư mục model."
        ) from exc
    finally:
        os.chdir(orig_cwd)

    _VNCORENLP_SEGMENTER = segmenter
    _VNCORENLP_LOADED_DIR = target_dir
    _vncorenlp_raw_segment_cached.cache_clear()
    _segment_vietnamese_sentences_wseg_cached.cache_clear()
    _split_sentences_vietnamese_cached.cache_clear()
    _segment_vietnamese_words_cached.cache_clear()
    return _VNCORENLP_SEGMENTER


@lru_cache(maxsize=65536)
def _vncorenlp_raw_segment_cached(normalized_text: str) -> Tuple[str, ...]:
    """Gọi VnCoreNLP JVM đúng 1 lần cho mỗi văn bản và lưu kết quả tách câu/từ thô."""
    segmenter = init_vncorenlp_segmenter()
    paragraphs = [ln.strip() for ln in re.split(r"[\r\n]+", normalized_text) if ln.strip()]
    raw_sents: List[str] = []

    for para in paragraphs:
        protected = _protect_abbreviations(para).replace("_", _UNDERSCORE_PLACEHOLDER)
        for sent in segmenter.word_segment(protected):
            restored = _restore_abbreviations(str(sent)).strip()
            if restored:
                raw_sents.append(unicodedata.normalize("NFC", restored))

    return tuple(raw_sents)


@lru_cache(maxsize=65536)
def _segment_vietnamese_sentences_wseg_cached(normalized_text: str) -> Tuple[str, ...]:
    """Tách câu và tách từ ghép tiếng Việt bằng VnCoreNLP có bảo vệ viết tắt & gạch dưới gốc."""
    segmented_sentences: List[str] = []
    for sent in _vncorenlp_raw_segment_cached(normalized_text):
        restored = sent.replace(_UNDERSCORE_PLACEHOLDER, "_").strip()
        if restored and _NON_PUNCT_TOKEN_RE.search(restored):
            segmented_sentences.append(unicodedata.normalize("NFC", restored))
    return tuple(segmented_sentences)


def segment_vietnamese_sentences_wseg(text: str) -> List[str]:
    """Trả về danh sách câu đã tách từ ghép VnCoreNLP (dùng trực tiếp cho PhoBERT/Bi-Encoder)."""
    normalized = _normalize_vietnamese_text(text)
    if not normalized:
        return []
    return list(_segment_vietnamese_sentences_wseg_cached(normalized))


@lru_cache(maxsize=65536)
def _split_sentences_vietnamese_cached(normalized_text: str) -> Tuple[str, ...]:
    """Tách câu tiếng Việt đồng nhất theo ranh giới câu VnCoreNLP (đã khôi phục khoảng trắng)."""
    plain_sentences: List[str] = []
    for sent in _vncorenlp_raw_segment_cached(normalized_text):
        # Thay dấu nối từ ghép '_' của VnCoreNLP thành khoảng trắng trước khi khôi phục '_' gốc
        plain = sent.replace("_", " ").replace(_UNDERSCORE_PLACEHOLDER, "_").strip()
        if plain and _NON_PUNCT_TOKEN_RE.search(plain):
            plain_sentences.append(unicodedata.normalize("NFC", plain))
    return tuple(plain_sentences) if plain_sentences else (normalized_text,)


def split_sentences_vietnamese(text: str) -> List[str]:
    """Tách câu tiếng Việt đồng nhất theo ranh giới câu VnCoreNLP (đã khôi phục khoảng trắng)."""
    normalized = _normalize_vietnamese_text(text)
    if not normalized:
        return []
    return list(_split_sentences_vietnamese_cached(normalized))


@lru_cache(maxsize=65536)
def _segment_vietnamese_words_cached(normalized_text: str, lowercase: bool) -> Tuple[str, ...]:
    """Tách từ tiếng Việt bằng VnCoreNLP (có cache) trên văn bản đã chuẩn hóa NFC."""
    words: List[str] = []
    for sent in _vncorenlp_raw_segment_cached(normalized_text):
        restored_sent = sent.replace(_UNDERSCORE_PLACEHOLDER, "_")
        for raw_tok in restored_sent.split():
            tok = unicodedata.normalize("NFC", raw_tok).strip("_")
            if lowercase:
                tok = tok.lower()
            if tok and _NON_PUNCT_TOKEN_RE.search(tok):
                words.append(tok)
    return tuple(words)


def segment_vietnamese_words(text: str, lowercase: bool = False) -> List[str]:
    """Tách từ tiếng Việt sử dụng VnCoreNLP (py_vncorenlp, annotators=['wseg'])."""
    normalized = _normalize_vietnamese_text(text)
    if not normalized:
        return []
    return list(_segment_vietnamese_words_cached(normalized, lowercase))


class VietnameseRougeTokenizer:
    """Tokenizer tiếng Việt giữ dấu dùng VnCoreNLP (tách từ giữ hoa rồi mới lower + NFC) cho RougeScorer."""

    def tokenize(self, text: str) -> List[str]:
        return segment_vietnamese_words(text, lowercase=True)


class PreSegmentedRougeTokenizer:
    """Tokenizer nhẹ cho chuỗi đã tách từ ghép bằng VnCoreNLP (tránh gọi lại JVM và tách từ kép)."""

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        words: List[str] = []
        for raw_tok in str(text).split():
            tok = unicodedata.normalize("NFC", raw_tok).strip("_").lower()
            if tok and _NON_PUNCT_TOKEN_RE.search(tok):
                words.append(tok)
        return words


class UnicodeSyllableRougeTokenizer:
    """Tokenizer tách âm tiết tiếng Việt giữ nguyên dấu Unicode (chuẩn hóa NFC) cho RougeScorer."""

    def tokenize(self, text: str) -> List[str]:
        normalized = _normalize_vietnamese_text(text).lower()
        if not normalized:
            return []
        return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


# ==============================================================================
# 3. CÁC HÀM ĐO ĐẠC METRIC THUẦN PYTHON (EXTRACTIVENESS, DIVERSITY, COMPRESSION)
# ==============================================================================

def calculate_extractive_fragments(
    cand_tokens: List[str],
    src_tokens: List[str],
    src_positions: Optional[Dict[str, List[int]]] = None,
) -> Tuple[float, float]:
    """Tính Extractive Fragment Coverage & Density theo Grusky et al. (NAACL 2018 - Newsroom).

    Sử dụng chỉ mục vị trí trong src_tokens để tìm đoạn khớp liên tiếp dài nhất tại mọi
    vị trí xuất phát (tránh bỏ sót tiền tố trùng lặp).
    """
    if not cand_tokens or not src_tokens:
        return (float("nan"), float("nan"))

    if src_positions is None:
        src_positions = {}
        for idx, tok in enumerate(src_tokens):
            src_positions.setdefault(tok, []).append(idx)

    fragments: List[int] = []
    n_cand = len(cand_tokens)
    n_src = len(src_tokens)
    j = 0

    while j < n_cand:
        positions = src_positions.get(cand_tokens[j])
        if not positions:
            j += 1
            continue

        best_len = 0
        for i in positions:
            match_len = 0
            while (
                i + match_len < n_src
                and j + match_len < n_cand
                and src_tokens[i + match_len] == cand_tokens[j + match_len]
            ):
                match_len += 1
            if match_len > best_len:
                best_len = match_len

        if best_len > 0:
            fragments.append(best_len)
            j += best_len
        else:
            j += 1

    coverage = float(sum(fragments) / n_cand)
    density = float(sum(f * f for f in fragments) / n_cand)
    return (coverage, density)


def _build_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Tạo danh sách n-gram thuần Python không phụ thuộc nltk."""
    if n <= 0 or len(tokens) < n:
        return []
    if n == 1:
        return [(tok,) for tok in tokens]
    return list(zip(*(tokens[i:] for i in range(n))))


def calculate_novel_ngrams(
    cand_tokens: List[str],
    src_tokens: List[str],
    n: int = 2,
    src_ngrams: Optional[set[Tuple[str, ...]]] = None,
) -> float:
    """Tính tỷ lệ % n-gram mới không xuất hiện trong văn bản gốc (See et al., ACL 2017)."""
    if len(cand_tokens) < n or not src_tokens:
        return float("nan")
    cand_ngrams = _build_ngrams(cand_tokens, n)
    if not cand_ngrams:
        return float("nan")
    if src_ngrams is None:
        src_ngrams = set(_build_ngrams(src_tokens, n)) if len(src_tokens) >= n else set()
    novel_count = sum(1 for ng in cand_ngrams if ng not in src_ngrams)
    return float(100.0 * novel_count / len(cand_ngrams))


def calculate_distinct_ngrams(tokens: List[str], n: int = 1) -> float:
    """Tính chỉ số Distinct-n (Li et al., NAACL 2016); trả về NaN nếu số token < n."""
    if len(tokens) < n:
        return float("nan")
    if n == 1:
        return float(len(set(tokens)) / len(tokens))
    all_ngrams = _build_ngrams(tokens, n)
    if not all_ngrams:
        return float("nan")
    unique_ngrams = set(all_ngrams)
    return float(len(unique_ngrams) / len(all_ngrams))


def calculate_mattr(tokens: List[str], window_size: int = 25) -> float:
    """Tính Moving-Average Type-Token Ratio (Covington & McFall, 2010) bất biến độ dài O(N)."""
    if not tokens:
        return float("nan")
    n_tok = len(tokens)
    if n_tok <= window_size:
        return float(len(set(tokens)) / n_tok)

    counts: Dict[str, int] = {}
    for tok in tokens[:window_size]:
        counts[tok] = counts.get(tok, 0) + 1
    unique_count = len(counts)
    total_unique = unique_count

    for i in range(window_size, n_tok):
        out_tok = tokens[i - window_size]
        c_out = counts[out_tok] - 1
        if c_out == 0:
            del counts[out_tok]
            unique_count -= 1
        else:
            counts[out_tok] = c_out

        in_tok = tokens[i]
        c_in = counts.get(in_tok, 0)
        if c_in == 0:
            unique_count += 1
        counts[in_tok] = c_in + 1

        total_unique += unique_count

    n_windows = n_tok - window_size + 1
    return float(total_unique / (window_size * n_windows))


def calculate_compression_metrics(cand_text: str, source_text: str) -> Tuple[float, int, int]:
    """Tính Compression Ratio = W(cand) / W(src) bằng đơn vị phân tách khoảng trắng W(s)."""
    n_cand = count_whitespace_words(cand_text)
    n_src = count_whitespace_words(source_text)
    if n_src == 0:
        return (float("nan"), n_cand, 0)
    ratio = float(n_cand / n_src)
    return (ratio, n_cand, n_src)


_VN_OLD_TO_NEW_TONE_MAP: Tuple[Tuple[str, str], ...] = (
    ("oà", "òa"),
    ("oá", "óa"),
    ("oả", "ỏa"),
    ("oã", "õa"),
    ("oạ", "ọa"),
    ("oè", "òe"),
    ("oé", "óe"),
    ("oẻ", "ỏe"),
    ("oẽ", "õe"),
    ("oẹ", "ọe"),
)
_VN_OLD_UY_TONE_DICT: Dict[str, str] = {
    "uỳ": "ùy",
    "uý": "úy",
    "uỷ": "ủy",
    "uỹ": "ũy",
    "uỵ": "ụy",
}
_VN_OLD_UY_TONE_RE = re.compile(r"(?<!q)(u[ỳýỷỹỵ])", flags=re.UNICODE)

_VN_CANONICAL_ABBREV_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\w)(?:tp\.?\s*hcm|tphcm|tp\.?\s*hồ\s+chí\s+minh|thành\s+phố\s+hồ\s+chí\s+minh)(?!\w)", flags=re.UNICODE), "thành phố hồ chí minh"),
    (re.compile(r"(?<!\w)tandtc(?!\w)", flags=re.UNICODE), "tòa án nhân dân tối cao"),
    (re.compile(r"(?<!\w)vksndtc(?!\w)", flags=re.UNICODE), "viện kiểm sát nhân dân tối cao"),
    (re.compile(r"(?<!\w)tand(?!\w)", flags=re.UNICODE), "tòa án nhân dân"),
    (re.compile(r"(?<!\w)(?:vksnd|viện\s+ksnd)(?!\w)", flags=re.UNICODE), "viện kiểm sát nhân dân"),
    (re.compile(r"(?<!\w)vks(?!\w)", flags=re.UNICODE), "viện kiểm sát"),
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
    (re.compile(r"(?<!\w)qltt(?!\w)", flags=re.UNICODE), "quản lý thị trường"),
    (re.compile(r"(?<!\w)(?:sx\s*-\s*xnk|sxxnk)(?!\w)", flags=re.UNICODE), "sản xuất xuất nhập khẩu"),
    (re.compile(r"(?<!\w)(?:sx\s*-\s*tm|sxtm)(?!\w)", flags=re.UNICODE), "sản xuất thương mại"),
    (re.compile(r"(?<!\w)công\s+ty\s+cp(?!\w)", flags=re.UNICODE), "công ty cổ phần"),
    (re.compile(r"(?<!\w)clb(?!\w)", flags=re.UNICODE), "câu lạc bộ"),
    (
        re.compile(
            r"(?<!\w)(?:lđ\s*-?\s*tb\s*&?\s*xh|lđtbxh|lao\s+động(?:\s*[-,]\s*|\s+)thương\s+binh\s*(?:và|&)\s*xã\s+hội)(?!\w)",
            flags=re.UNICODE,
        ),
        "lao động thương binh và xã hội",
    ),
    (
        re.compile(
            r"(?<!\w)(?:gd\s*[-&]?\s*đt|giáo\s+dục\s*(?:và|&|-)\s*đào\s+tạo)(?!\w)",
            flags=re.UNICODE,
        ),
        "giáo dục và đào tạo",
    ),
    (re.compile(r"(?<!\w)gtvt(?!\w)", flags=re.UNICODE), "giao thông vận tải"),
    (
        re.compile(
            r"(?<!\w)(?:tn\s*[-&]?\s*mt|tài\s+nguyên\s*(?:và|&|-)\s*môi\s+trường)(?!\w)",
            flags=re.UNICODE,
        ),
        "tài nguyên và môi trường",
    ),
    (
        re.compile(
            r"(?<!\w)(?:nn\s*[-&]?\s*ptnt|nông\s+nghiệp\s*(?:và|&|-)\s*phát\s+triển\s+nông\s+thôn)(?!\w)",
            flags=re.UNICODE,
        ),
        "nông nghiệp và phát triển nông thôn",
    ),
    (re.compile(r"(?<!\w)pccc(?!\w)", flags=re.UNICODE), "phòng cháy chữa cháy"),
    (re.compile(r"(?<!\w)bhxh(?!\w)", flags=re.UNICODE), "bảo hiểm xã hội"),
    (re.compile(r"(?<!\w)bhyt(?!\w)", flags=re.UNICODE), "bảo hiểm y tế"),
    (re.compile(r"(?<!\w)kcn(?!\w)", flags=re.UNICODE), "khu công nghiệp"),
    (re.compile(r"(?<!\w)bvđk(?!\w)", flags=re.UNICODE), "bệnh viện đa khoa"),
    (re.compile(r"(?<!\w)ubkt(?!\w)", flags=re.UNICODE), "ủy ban kiểm tra"),
    (re.compile(r"(?<!\w)mttq(?!\w)", flags=re.UNICODE), "mặt trận tổ quốc"),
    (re.compile(r"(?<!\w)đbqh(?!\w)", flags=re.UNICODE), "đại biểu quốc hội"),
    (re.compile(r"(?<!\w)ttxvn(?!\w)", flags=re.UNICODE), "thông tấn xã việt nam"),
    (re.compile(r"(?<!\w)bch(?!\w)", flags=re.UNICODE), "ban chỉ huy"),
    (re.compile(r"(?<!\w)(?:tư|tw)(?!\w)", flags=re.UNICODE), "trung ương"),
    (re.compile(rf"(?<!\w)bv\.?\s+(?=[{_VN_LOWER_CHARS}0-9])", flags=re.UNICODE), "bệnh viện "),
    (re.compile(r"(?<!\w)q\.\s*(\d+)(?!\w)", flags=re.UNICODE), r"quận \1"),
    (re.compile(r"(?<!\w)p\.\s*(\d+)(?!\w)", flags=re.UNICODE), r"phường \1"),
    (re.compile(rf"(?<!\w)(?:tp\.\s*|tp\s+)(?=[{_VN_LOWER_CHARS}])", flags=re.UNICODE), "thành phố "),
    (re.compile(rf"(?<!\w)(?:tx\.\s*|tx\s+)(?=[{_VN_LOWER_CHARS}])", flags=re.UNICODE), "thị xã "),
    (re.compile(rf"(?<!\w)(?:tt\.\s*|tt\s+)(?=[{_VN_LOWER_CHARS}])", flags=re.UNICODE), "thị trấn "),
)

_INSTITUTIONAL_PREFIXES: Tuple[str, ...] = tuple(
    sorted(
        (
            "cơ quan cảnh sát điều tra",
            "cơ quan điều tra",
            "tòa án nhân dân tối cao",
            "viện kiểm sát nhân dân tối cao",
            "tòa án nhân dân cấp cao",
            "viện kiểm sát nhân dân cấp cao",
            "tòa án nhân dân",
            "viện kiểm sát nhân dân",
            "ủy ban nhân dân",
            "hội đồng nhân dân",
            "công an nhân dân",
            "công an thành phố",
            "công an",
            "cục quản lý thị trường",
            "chi cục thi hành án dân sự",
            "cục thi hành án dân sự",
            "thi hành án dân sự",
            "bộ đội biên phòng",
            "sở lao động thương binh và xã hội",
            "sở giáo dục và đào tạo",
            "sở giao thông vận tải",
            "sở tài nguyên và môi trường",
            "sở nông nghiệp và phát triển nông thôn",
            "sở văn hóa thể thao và du lịch",
            "sở kế hoạch và đầu tư",
            "sở tài chính",
            "sở công thương",
            "sở xây dựng",
            "sở tư pháp",
            "sở nội vụ",
            "sở y tế",
            "sở",
            "phòng",
            "bộ",
            "cục",
            "chi cục",
            "ban quản lý dự án",
            "ban quản lý",
            "ban",
            "câu lạc bộ phòng chống tội phạm",
            "câu lạc bộ",
            "bệnh viện",
            "ngân hàng",
            "eximbank",
            "vietcombank",
            "vietinbank",
            "agribank",
            "bidv",
        ),
        key=len,
        reverse=True,
    )
)

_ADMIN_LEVEL_PREFIX_RE = re.compile(
    r"^(?:tỉnh|thành phố|tp\.?|huyện|quận|thị xã|tx\.?|phường|xã|thị trấn|tt\.?)\s+",
    flags=re.UNICODE,
)
_ADMIN_LEVEL_TIER_RE = re.compile(
    r"^(tỉnh|thành phố|tp\.?|huyện|quận|thị xã|tx\.?|phường|xã|thị trấn|tt\.?)\s+(.+)$",
    flags=re.UNICODE,
)
_ADMIN_LEVEL_OPT_PATTERN = r"(?:(?:tỉnh|thành phố|tp\.?|huyện|quận|thị xã|tx\.?|phường|xã|thị trấn|tt\.?)\s+)?"
_ADMIN_LEVEL_WORDS = frozenset({"tỉnh", "thành phố", "tp", "huyện", "quận", "thị xã", "tx", "phường", "xã", "thị trấn", "tt"})
_ADMIN_TIER_MAP: Dict[str, str] = {
    "tỉnh": "tinh",
    "thành phố": "tp",
    "tp": "tp",
    "tp.": "tp",
    "huyện": "huyen",
    "quận": "quan",
    "thị xã": "tx",
    "tx": "tx",
    "tx.": "tx",
    "phường": "phuong",
    "xã": "xa",
    "thị trấn": "tt",
    "tt": "tt",
    "tt.": "tt",
}
_ADMIN_TIER_REGEX_MAP: Dict[str, str] = {
    "tinh": r"tỉnh",
    "tp": r"(?:thành phố|tp\.?)",
    "huyen": r"huyện",
    "quan": r"quận",
    "tx": r"(?:thị xã|tx\.?)",
    "phuong": r"phường",
    "xa": r"xã",
    "tt": r"(?:thị trấn|tt\.?)",
}
_DOTTED_INITIALS_TEXT_RE = re.compile(
    r"(?<!\w)([a-zà-ỹđ]\.(?:\s*[a-zà-ỹđ]\.)*\s*[a-zà-ỹđ]\.?)(?!\w)",
    flags=re.UNICODE,
)

_VN_TELEGRAPHIC_ABBREV_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?:TP\.HCM|TPHCM|TANDTC|VKSNDTC|TAND|VKSND|HĐXX|UBND|HĐND|"
    r"CQCSĐT|CQĐT|CSĐT|CSGT|CSHS|CSKT|CAND|CATP|"
    r"LĐTB&XH|LĐ-TB&XH|LĐTBXH|GD&ĐT|GD-ĐT|GDĐT|GTVT|"
    r"TN&MT|TN-MT|TNMT|NN&PTNT|NNPTNT|PCCC|BHXH|BHYT|"
    r"ĐBQH|UBKT|MTTQ|TW|TƯ|PC\d{2}|BCH|BVĐK|TTXVN|KCN)(?!\w)"
    r"|(?:TP\.|TX\.|TT\.|PGS\.|TS\.|ThS\.|GS\.|BS\.|KTS\.|KS\.)"
    rf"|(?:[QP]\.{_QP_ABBR_LOOKAHEAD})"
    r")",
    flags=re.UNICODE,
)


def _normalize_vietnamese_orthography(text: str) -> str:
    """Chuẩn hóa chữ viết tiếng Việt (NFC, lowercase, bỏ dấu cũ/mới, nháy đơn, gạch nối & dấu chấm viết tắt)."""
    s = _normalize_vietnamese_text(text).lower()
    if not s:
        return ""
    s = re.sub(r"[\u2018\u2019\u02bc]", "'", s)
    s = re.sub(r"(?<=\w)\s*'\s*(?=\w)", "'", s)
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    for old_tone, new_tone in _VN_OLD_TO_NEW_TONE_MAP:
        if old_tone in s:
            s = s.replace(old_tone, new_tone)
    s = _VN_OLD_UY_TONE_RE.sub(lambda m: _VN_OLD_UY_TONE_DICT[m.group(1)], s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _canonicalize_vietnamese_entity(text: str) -> str:
    """Chuẩn hóa 2 chiều các dạng viết tắt hành chính/pháp lý và dấu câu liên từ."""
    s = _normalize_vietnamese_orthography(text)
    if not s:
        return ""
    for pattern, repl in _VN_CANONICAL_ABBREV_RULES:
        s = pattern.sub(repl, s)
    s = re.sub(r"(?<=\w)\s*[-–—]\s*(?=\w)", " ", s)
    s = re.sub(r"\s+[-–—&]\s+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_admin_tier(text: str) -> Tuple[Optional[str], str]:
    """Tách cấp hành chính chuẩn ('tinh', 'tp', 'huyen', ...) và phần tên địa danh sạch."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return (None, "")
    m = _ADMIN_LEVEL_TIER_RE.match(s)
    if not m:
        return (None, s)
    raw_tier = m.group(1).strip().lower()
    rem = m.group(2).strip()
    if not rem or rem in _ADMIN_LEVEL_WORDS:
        return (None, s)
    tier = _ADMIN_TIER_MAP.get(raw_tier) or _ADMIN_TIER_MAP.get(raw_tier.rstrip("."))
    return (tier, rem)


def _normalize_dotted_initials_text(text: str) -> str:
    """Chuẩn hóa viết tắt chữ cái đầu có dấu chấm (vd: 'đ. n.a.' -> 'đ.n.a', 'l.t. d' -> 'l.t.d')."""
    if not text:
        return ""
    return _DOTTED_INITIALS_TEXT_RE.sub(
        lambda m: ".".join(re.findall(rf"[{_VN_LOWER_CHARS}]", m.group(1))),
        text,
    )


def _word_boundary_search(needle: str, haystack: str) -> bool:
    """Khớp chuỗi theo ranh giới từ Unicode trên văn bản đã chuẩn hóa."""
    if not needle or not haystack:
        return False
    prefix = r"(?<!\w)" if re.match(r"\w", needle[0], flags=re.UNICODE) else ""
    suffix = r"(?!\w)" if re.match(r"\w", needle[-1], flags=re.UNICODE) else ""
    return re.search(f"{prefix}{re.escape(needle)}{suffix}", haystack, flags=re.UNICODE) is not None


def _is_entity_grounded_in_source(
    ent: str,
    src_ents: set[str],
    src_norm_lower: str,
    src_canonical: str,
    src_ents_canonical: set[str],
    allow_institutional_split: bool = True,
    src_dotted_norm: Optional[str] = None,
) -> bool:
    """Kiểm chứng thực thể ứng viên trên nguồn qua 3 lớp an toàn (không tách tên người)."""
    if not ent:
        return False

    # Lớp 0 (fast path): khớp nguyên văn trên tập thực thể nguồn hoặc ranh giới từ gốc
    if ent in src_ents or _word_boundary_search(ent, src_norm_lower):
        return True

    # Lớp 1 & 2: chuẩn hóa bỏ dấu cũ/mới, khoảng trắng dấu chấm và từ điển viết tắt hành chính-pháp lý
    ent_canon = _canonicalize_vietnamese_entity(ent)
    if not ent_canon:
        return False
    if ent_canon in src_ents_canonical or _word_boundary_search(ent_canon, src_canonical):
        return True

    # Lớp 2b (Strict-safe): chuẩn hóa khoảng trắng trong viết tắt dấu chấm (Đ. N.A. <-> Đ.N.A.)
    if _DOTTED_INITIALS_TEXT_RE.search(ent):
        ent_dot = _normalize_dotted_initials_text(ent)
        s_dot = src_dotted_norm if src_dotted_norm is not None else _normalize_dotted_initials_text(src_norm_lower)
        if ent_dot and _word_boundary_search(ent_dot, s_dot):
            return True

    if not allow_institutional_split:
        return False

    # Lớp 3: chỉ tách tiền tố cơ quan/tổ chức + địa danh (tuyệt đối KHÔNG tách tên người)
    for prefix in _INSTITUTIONAL_PREFIXES:
        prefix_space = f"{prefix} "
        if ent_canon.startswith(prefix_space):
            remainder = ent_canon[len(prefix_space):].strip()
            ent_tier, clean_rem = _extract_admin_tier(remainder)
            if len(clean_rem) < 2 or clean_rem in _ADMIN_LEVEL_WORDS:
                continue

            if ent_tier is not None:
                tier_pat = _ADMIN_TIER_REGEX_MAP.get(ent_tier, re.escape(ent_tier))
                same_tier_pat = rf"(?<!\w){re.escape(prefix)}\s+{tier_pat}\s+{re.escape(clean_rem)}(?!\w)"
                bare_pat = rf"(?<!\w){re.escape(prefix)}\s+{re.escape(clean_rem)}(?!\w)"
                if re.search(same_tier_pat, src_canonical, flags=re.UNICODE) or re.search(
                    bare_pat, src_canonical, flags=re.UNICODE
                ):
                    return True

                # Chặn khớp chéo khi nguồn chỉ nêu cấp hành chính khác xung đột (vd: tỉnh vs TP./huyện)
                other_tier_pats = [
                    pat for t_key, pat in _ADMIN_TIER_REGEX_MAP.items() if t_key != ent_tier
                ]
                conflict_pat = (
                    rf"(?<!\w){re.escape(prefix)}\s+(?:{'|'.join(other_tier_pats)})\s+{re.escape(clean_rem)}(?!\w)"
                )
                if re.search(conflict_pat, src_canonical, flags=re.UNICODE):
                    continue
            else:
                # Khớp trực tiếp dạng "<cơ quan> [tỉnh/tp/...] <địa danh>" trong nguồn
                pattern = rf"(?<!\w){re.escape(prefix)}\s+{_ADMIN_LEVEL_OPT_PATTERN}{re.escape(clean_rem)}(?!\w)"
                if re.search(pattern, src_canonical, flags=re.UNICODE):
                    return True

            # Hoặc cả tên cơ quan chuẩn lẫn địa danh đều có mặt hợp lệ trong văn bản gốc
            if _word_boundary_search(prefix, src_canonical) and _word_boundary_search(clean_rem, src_canonical):
                return True
            continue

    return False


_KNOWN_ADMIN_ACRONYMS: frozenset[str] = frozenset(
    {
        "tphcm", "tand", "tandtc", "vksnd", "vksndtc", "vks", "hdxx", "ubnd", "hdnd",
        "cqcsdt", "cqdt", "csdt", "csgt", "cshs", "cskt", "cand", "catp",
        "ldtbxh", "gddt", "gtvt", "tnmt", "nnptnt", "pccc", "bhxh", "bhyt",
        "dbqh", "ubkt", "mttq", "tw", "tu", "bch", "bvdk", "ttxvn", "kcn",
        "tp", "tx", "tt", "pgs", "ths", "ts", "gs", "bs", "ks", "kts",
    }
)

_PERSON_HONORIFICS_MULTI: Tuple[str, ...] = tuple(
    sorted(
        (
            "phó giáo sư",
            "phó giám đốc",
            "phó trưởng phòng",
            "phó đội trưởng",
            "kiểm sát viên",
            "điều tra viên",
            "kiến trúc sư",
            "thượng tướng",
            "trung tướng",
            "thiếu tướng",
            "trưởng phòng",
            "đội trưởng",
            "đối tượng",
            "nạn nhân",
            "nghi phạm",
            "nghi can",
            "nhân chứng",
            "thẩm phán",
            "thượng tá",
            "thiếu tá",
            "trung tá",
            "thượng úy",
            "thiếu úy",
            "trung úy",
            "đại tướng",
            "giáo sư",
            "tiến sĩ",
            "thạc sĩ",
            "luật sư",
            "bác sĩ",
            "giám đốc",
            "chủ tịch",
            "thủ tướng",
            "bộ trưởng",
            "đồng chí",
            "đại tá",
            "đại úy",
            "bị can",
            "bị cáo",
            "kỹ sư",
            "bí thư",
        ),
        key=lambda x: (len(x.split()), len(x)),
        reverse=True,
    )
)

_PERSON_HONORIFICS_SINGLE: frozenset[str] = frozenset(
    {
        "ông", "bà", "anh", "chị", "cô", "chú", "bác", "em", "cháu", "cụ",
        "lão", "gã", "tên", "hắn", "y", "thầy", "sư",
        "mr", "mrs", "ms", "miss", "dr", "prof",
        "gs", "pgs", "ts", "ths", "bs", "ks", "kts", "ls",
    }
)

_ORG_INITIAL_STOPWORDS: frozenset[str] = frozenset({"và", "của", "tại", "ở"})
_PURE_UPPER_ACRONYM_RE = re.compile(rf"^[{_VN_UPPER_CHARS}]{{2,6}}$", flags=re.UNICODE)
_DOTTED_UPPER_ACRONYM_RE = re.compile(rf"^(?:[{_VN_UPPER_CHARS}]\.)+[{_VN_UPPER_CHARS}]?\.?$", flags=re.UNICODE)


def _strip_vietnamese_diacritics(text: str) -> str:
    """Bỏ dấu thanh và dấu mũ tiếng Việt (bao gồm đ/Đ -> d/D) để so khớp không dấu."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def _strip_vietnamese_diacritics_keep_d(text: str) -> str:
    """Bỏ dấu thanh/mũ nguyên âm nhưng GIỮ nguyên phân biệt đ/Đ và d/D (trả về chữ thường)."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
    nfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def _initial_letter_vn(token_norm: str) -> str:
    """Lấy chữ cái đầu viết thường của âm tiết tiếng Việt, giữ phân biệt đ != d."""
    s = _strip_vietnamese_diacritics_keep_d(token_norm).strip()
    return s[0] if s else ""


def _has_vietnamese_diacritics(text: str) -> bool:
    """Kiểm tra chuỗi có chứa dấu tiếng Việt hay không."""
    if not text:
        return False
    norm = unicodedata.normalize("NFC", str(text))
    return norm != _strip_vietnamese_diacritics(norm)


@dataclass(frozen=True)
class _EntityMention:
    """Biểu diễn một thực thể được PhoNLP trích xuất kèm nhãn loại và cờ danh xưng."""

    surface: str
    surface_lower: str
    entity_type: str
    has_honorific: bool = False


@dataclass
class _EntityCluster:
    """Cụm thực thể sau khi gom nhiều cách gọi khác nhau của cùng 1 thực thể."""

    entity_type: str
    canonical: str
    mentions: List[_EntityMention] = field(default_factory=list)

    def unique_aliases(self) -> List[str]:
        """Trả về danh sách bề mặt duy nhất (giữ thứ tự ổn định, loại trùng theo lowercase)."""
        seen: set[str] = set()
        aliases: List[str] = []
        for m in self.mentions:
            key = m.surface_lower
            if key not in seen:
                seen.add(key)
                aliases.append(m.surface)
        return sorted(aliases, key=lambda s: (-len(s), s))

    def to_dict(self) -> Dict[str, Any]:
        """Xuất cụm thực thể phục vụ kiểm toán trong output_detailed_v3.json."""
        return {
            "canonical": self.canonical,
            "type": self.entity_type,
            "aliases": self.unique_aliases(),
        }


def _select_best_representative(mentions: List[_EntityMention], entity_type: str) -> str:
    """Chọn tên đại diện chuẩn nhất: ưu tiên tên đầy đủ có dấu, không dính danh xưng, không viết tắt."""
    def _score(m: _EntityMention) -> Tuple[int, int, int, int, int, str]:
        surf = m.surface
        if entity_type == "PERSON":
            core, stripped = _strip_person_honorifics(surf)
            base = core if core else surf
            is_acronym = 1 if _is_pure_person_acronym(base) else 0
            words = base.split()
            full_words = sum(1 for w in words if len(w.rstrip(".")) > 1)
            has_diac = 1 if _has_vietnamese_diacritics(base) else 0
            no_honorific_in_span = 0 if (stripped or m.has_honorific) else 1
            return (1 - is_acronym, full_words, has_diac, len(base), no_honorific_in_span, base)
        canon = _canonicalize_vietnamese_entity(surf)
        is_acro = 1 if _is_pure_upper_acronym_str(surf) else 0
        has_diac = 1 if _has_vietnamese_diacritics(surf) else 0
        return (1 - is_acro, len(canon.split()), has_diac, len(surf), 0, surf)

    best = max(mentions, key=_score)
    if entity_type == "PERSON":
        core, _ = _strip_person_honorifics(best.surface)
        return core if core else best.surface
    return best.surface


def _is_pure_upper_acronym_str(text: str) -> bool:
    """Kiểm tra chuỗi có phải dạng viết tắt chữ hoa liên tiếp hoặc chấm (vd: NVA, N.V.A., KCN)."""
    s = unicodedata.normalize("NFC", str(text)).strip()
    if not s:
        return False
    if _PURE_UPPER_ACRONYM_RE.match(s):
        return True
    if _DOTTED_UPPER_ACRONYM_RE.match(s):
        letters = re.sub(r"\.", "", s)
        return 2 <= len(letters) <= 6
    return False


def _extract_compact_acronym(text: str) -> Optional[str]:
    """Trích xuất chuỗi chữ cái viết tắt viết thường (giữ phân biệt đ != d) nếu là acronym 2..6 ký tự."""
    s = unicodedata.normalize("NFC", str(text)).strip()
    if not _is_pure_upper_acronym_str(s):
        return None
    letters = _strip_vietnamese_diacritics_keep_d(re.sub(r"\.", "", s))
    if 2 <= len(letters) <= 6:
        return letters
    return None


def _is_pure_person_acronym(text: str) -> bool:
    """Kiểm tra acronym có thể là tên người viết tắt (loại trừ từ viết tắt hành chính)."""
    acro = _extract_compact_acronym(text)
    if not acro:
        return False
    return _strip_vietnamese_diacritics(acro) not in _KNOWN_ADMIN_ACRONYMS


def _strip_person_honorifics(surface: str) -> Tuple[str, bool]:
    """Tách các danh xưng/chức danh đứng đầu tên người nếu vẫn còn phần tên phía sau."""
    norm_surface = _normalize_vietnamese_text(surface)
    s = re.sub(r"\s+", " ", norm_surface).strip()
    if not s:
        return ("", False)

    stripped_any = False
    while True:
        s_lower = _normalize_vietnamese_orthography(s)
        matched = False
        for title in _PERSON_HONORIFICS_MULTI:
            if s_lower.startswith(title) and len(s_lower) > len(title) and s_lower[len(title)] in " .,-:/":
                rest = s[len(title):].lstrip(" .,-:/")
                if rest and _NON_PUNCT_TOKEN_RE.search(rest):
                    s = rest
                    stripped_any = True
                    matched = True
                    break
        if matched:
            continue

        parts = s.split(" ", 1)
        if len(parts) == 2 and _NON_PUNCT_TOKEN_RE.search(parts[1]):
            first_norm = _normalize_vietnamese_orthography(parts[0])
            sub_parts = [p for p in first_norm.split(".") if p]
            if sub_parts and all(p in _PERSON_HONORIFICS_SINGLE for p in sub_parts):
                s = parts[1].lstrip(" .,-:/")
                stripped_any = True
                continue
        break

    return (s, stripped_any)


def _parse_person_name(surface: str, has_honorific: bool = False) -> Dict[str, Any]:
    """Phân tích cấu trúc tên người (tokens gốc, không dấu, viết tắt đầu, acronym)."""
    core, stripped = _strip_person_honorifics(surface)
    eff_honorific = bool(has_honorific or stripped)
    raw_tokens: List[str] = []
    for raw_tok in core.split():
        cleaned = raw_tok.strip(",;:!?\"'()[]{}")
        if not cleaned or not _NON_PUNCT_TOKEN_RE.search(cleaned):
            continue
        if _DOTTED_UPPER_ACRONYM_RE.match(cleaned):
            letters = re.sub(r"\.", "", cleaned)
            if len(letters) >= 2:
                raw_tokens.extend(f"{ch}." for ch in letters)
                continue
        raw_tokens.append(cleaned)

    tokens_norm: List[str] = []
    tokens_folded: List[str] = []
    is_initial: List[bool] = []
    for tok in raw_tokens:
        had_dot = tok.endswith(".")
        clean_norm = _normalize_vietnamese_orthography(tok).rstrip(".")
        clean_folded = _strip_vietnamese_diacritics(clean_norm)
        if not clean_folded:
            continue
        tokens_norm.append(clean_norm)
        tokens_folded.append(clean_folded)
        is_initial.append(len(clean_folded) == 1 or (had_dot and len(clean_folded) <= 1))

    acronym = _extract_compact_acronym(core)
    if acronym and _strip_vietnamese_diacritics(acronym) in _KNOWN_ADMIN_ACRONYMS:
        acronym = None

    return {
        "core": core,
        "has_honorific": eff_honorific,
        "tokens_norm": tokens_norm,
        "tokens_folded": tokens_folded,
        "is_initial": is_initial,
        "acronym": acronym,
    }


def _tokens_compatible_vn(
    tok_a_norm: str,
    tok_a_folded: str,
    tok_b_norm: str,
    tok_b_folded: str,
    allow_initial: bool = True,
) -> Optional[str]:
    """Kiểm tra 2 âm tiết tên tiếng Việt (bất đối xứng: a=alias/cand, b=full/src).

    Trả về 'full', 'exact_initial', 'initial' hoặc None.
    Cấm chiều ngược lại (a dài > 1 khớp vào b viết tắt 1 chữ cái) để không nhận nhầm tên bịa đặt.
    Giữ phân biệt đ != d khi khớp viết tắt 1 chữ cái.
    """
    if not tok_a_folded or not tok_b_folded:
        return None
    if len(tok_a_folded) == 1 and len(tok_b_folded) == 1:
        if _initial_letter_vn(tok_a_norm) != _initial_letter_vn(tok_b_norm):
            return None
        return "exact_initial"
    if tok_a_folded == tok_b_folded:
        if _has_vietnamese_diacritics(tok_a_norm) and _has_vietnamese_diacritics(tok_b_norm):
            if tok_a_norm != tok_b_norm:
                return None
        return "full"
    if allow_initial and len(tok_a_folded) == 1 and len(tok_b_folded) > 1:
        if _initial_letter_vn(tok_a_norm) == _initial_letter_vn(tok_b_norm):
            return "initial"
    return None


def _match_abbreviated_sequence(alias_info: Dict[str, Any], full_info: Dict[str, Any]) -> bool:
    """Khớp tuần tự >= 2 thành phần tên có rút gọn (vd: 'Nguyen V. A.' <-> 'Nguyễn Văn A')."""
    a_norm, a_fold = alias_info["tokens_norm"], alias_info["tokens_folded"]
    f_norm, f_fold = full_info["tokens_norm"], full_info["tokens_folded"]
    if len(a_fold) < 2 or len(f_fold) < 2 or len(a_fold) > len(f_fold):
        return False

    first_res = _tokens_compatible_vn(a_norm[0], a_fold[0], f_norm[0], f_fold[0], allow_initial=True)
    last_res = _tokens_compatible_vn(a_norm[-1], a_fold[-1], f_norm[-1], f_fold[-1], allow_initial=True)
    if first_res is None or last_res is None:
        return False

    full_word_matches = int(first_res == "full") + int(last_res == "full")

    # Khớp các thành phần ở giữa theo thứ tự tăng dần
    f_idx = 1
    f_limit = len(f_fold) - 1
    for a_idx in range(1, len(a_fold) - 1):
        matched_mid = None
        while f_idx < f_limit:
            res = _tokens_compatible_vn(a_norm[a_idx], a_fold[a_idx], f_norm[f_idx], f_fold[f_idx], allow_initial=True)
            f_idx += 1
            if res is not None:
                matched_mid = res
                break
        if matched_mid is None:
            return False
        if matched_mid == "full":
            full_word_matches += 1

    # Yêu cầu hoặc khớp đủ số thành phần, hoặc có ít nhất 1 từ đầy đủ (tránh gộp N. A. bừa bãi)
    return len(a_fold) == len(f_fold) or full_word_matches >= 1


def _person_alias_matches_full(alias_info: Dict[str, Any], full_info: Dict[str, Any]) -> Optional[str]:
    """Kiểm tra alias người có khớp tên đầy đủ theo 5 luật chặt (P1-P5) hay không."""
    a_norm, a_fold = alias_info["tokens_norm"], alias_info["tokens_folded"]
    f_norm, f_fold = full_info["tokens_norm"], full_info["tokens_folded"]

    # P3: Viết tắt chữ cái đầu (NVA, N.V.A.)
    if alias_info["acronym"] is not None:
        acro = alias_info["acronym"]
        if full_info["acronym"] is not None:
            return "exact" if acro == full_info["acronym"] else None
        if len(f_norm) == len(acro) and len(f_norm) >= 2:
            full_initials = "".join(_initial_letter_vn(tok) for tok in f_norm)
            if acro == full_initials:
                return "acronym"
        return None

    # P5b: Danh xưng + 1 chữ cái khớp vào chữ cái cuối của acronym (vd: 'ông D.' <-> 'L.T.D.')
    if full_info["acronym"] is not None:
        if len(a_fold) == 1 and alias_info["has_honorific"] and len(full_info["acronym"]) >= 2:
            if _initial_letter_vn(a_norm[0]) == full_info["acronym"][-1]:
                return "honorific_exact_initial"
        return None

    if not a_fold or not f_fold:
        return None

    # P1: Khớp đầy đủ >= 2 thành phần (chịu được thiếu dấu tiếng Việt nhưng không sai dấu)
    if len(a_fold) == len(f_fold) and len(a_fold) >= 2:
        if all(
            _tokens_compatible_vn(an, af, fn, ff, allow_initial=False) in {"full", "exact_initial"}
            for an, af, fn, ff in zip(a_norm, a_fold, f_norm, f_fold)
        ):
            return "exact"

    # P2: Rút gọn thành phần theo thứ tự (Nguyen V. A. <-> Nguyễn Văn A)
    if len(a_fold) >= 2 and len(f_fold) >= 2 and _match_abbreviated_sequence(alias_info, full_info):
        return "abbrev"

    # P4: Hậu tố >= 2 thành phần (Hoàng A. <-> Nguyễn Văn Hoàng A.)
    if 2 <= len(a_fold) < len(f_fold):
        tail_n = f_norm[-len(a_fold):]
        tail_f = f_fold[-len(a_fold):]
        matches = [
            _tokens_compatible_vn(an, af, fn, ff, allow_initial=True)
            for an, af, fn, ff in zip(a_norm, a_fold, tail_n, tail_f)
        ]
        if all(m is not None for m in matches) and any(m == "full" for m in matches):
            return "suffix2"

    # P5: Ngoại lệ danh xưng + tên đơn (ông A, bà H., đối tượng Thương)
    if len(a_fold) == 1 and alias_info["has_honorific"] and len(f_fold) >= 2:
        res = _tokens_compatible_vn(a_norm[0], a_fold[0], f_norm[-1], f_fold[-1], allow_initial=True)
        if res == "exact_initial":
            return "honorific_exact_initial"
        if res == "full":
            return "honorific_single_full"
        if res == "initial":
            return "honorific_single_initial"

    # Hai tên đơn giống nhau
    if len(a_fold) == 1 and len(f_fold) == 1:
        if _tokens_compatible_vn(a_norm[0], a_fold[0], f_norm[0], f_fold[0], allow_initial=False) in {"full", "exact_initial"}:
            return "exact"

    return None


def _extract_org_initials(canon_str: str) -> set[str]:
    """Sinh các chuỗi viết tắt chữ cái đầu hợp lệ cho cụm ORG/LOC nhiều từ."""
    words = [w for w in canon_str.split() if w and _NON_PUNCT_TOKEN_RE.search(w)]
    if len(words) < 2:
        return set()

    initials: set[str] = set()
    all_init = _strip_vietnamese_diacritics("".join(w[0] for w in words)).lower()
    if 2 <= len(all_init) <= 8:
        initials.add(all_init)

    filtered = [w for w in words if w not in _ORG_INITIAL_STOPWORDS]
    if len(filtered) >= 2 and len(filtered) != len(words):
        filt_init = _strip_vietnamese_diacritics("".join(w[0] for w in filtered)).lower()
        if 2 <= len(filt_init) <= 8:
            initials.add(filt_init)

    return initials


def _strip_loc_admin_prefix(canon_str: str) -> Tuple[str, bool]:
    """Tách tiền tố cấp hành chính (tỉnh, huyện, xã, ...) khỏi địa danh đã chuẩn hóa."""
    stripped = _ADMIN_LEVEL_PREFIX_RE.sub("", canon_str).strip()
    if stripped and stripped != canon_str and stripped not in _ADMIN_LEVEL_WORDS:
        return (stripped, True)
    return (canon_str, False)


def _extract_institutional_parts(canon_str: str) -> Optional[Tuple[str, Optional[str], str]]:
    """Tách (tiền tố cơ quan, cấp hành chính hoặc None, phần địa danh sạch) cho ORGANIZATION."""
    for prefix in _INSTITUTIONAL_PREFIXES:
        prefix_space = f"{prefix} "
        if canon_str.startswith(prefix_space):
            remainder = canon_str[len(prefix_space):].strip()
            admin_tier, clean_rem = _extract_admin_tier(remainder)
            if len(clean_rem) >= 2 and clean_rem not in _ADMIN_LEVEL_WORDS:
                if prefix == "công an thành phố":
                    return ("công an", admin_tier or "tp", clean_rem)
                return (prefix, admin_tier, clean_rem)
    return None


def _canonical_org_loc_compatible(canon_a: str, canon_b: str) -> bool:
    """So khớp 2 chuỗi canonical ORG/LOC/MISC (hỗ trợ thiếu dấu nếu 1 bên không dấu)."""
    if not canon_a or not canon_b:
        return False
    if canon_a == canon_b:
        return True
    if not (_has_vietnamese_diacritics(canon_a) and _has_vietnamese_diacritics(canon_b)):
        return _strip_vietnamese_diacritics(canon_a) == _strip_vietnamese_diacritics(canon_b)
    return False


def _cluster_non_person_mentions(
    mentions: List[_EntityMention],
    entity_type: str,
) -> List[_EntityCluster]:
    """Gom cụm cho ORGANIZATION, LOCATION hoặc MISCELLANEOUS."""
    if not mentions:
        return []

    # Bước 1: Gom theo dạng chuẩn hóa canonical
    groups: List[Dict[str, Any]] = []
    for m in mentions:
        canon = _canonicalize_vietnamese_entity(m.surface)
        if not canon:
            canon = m.surface_lower
        placed = False
        for g in groups:
            if _canonical_org_loc_compatible(canon, g["canon"]):
                g["mentions"].append(m)
                if len(canon) > len(g["canon"]) or (
                    _has_vietnamese_diacritics(canon) and not _has_vietnamese_diacritics(g["canon"])
                ):
                    g["canon"] = canon
                placed = True
                break
        if not placed:
            groups.append({"canon": canon, "mentions": [m]})

    # Bước 2 (ORG): Gom cùng cấp hành chính; chỉ gộp dạng trần ("Công an Hạ Long") vào dạng có cấp
    # hành chính ("Công an TP. Hạ Long") NẾU DUY NHẤT (không gộp 'tỉnh' với 'TP./huyện/...')
    if entity_type == "ORGANIZATION" and len(groups) > 1:
        merged_org: List[Dict[str, Any]] = []
        inst_index: Dict[Tuple[str, Optional[str], str], int] = {}
        group_parts: List[Optional[Tuple[str, Optional[str], str]]] = []
        for g in groups:
            parts = _extract_institutional_parts(g["canon"])
            if parts is not None:
                key = (parts[0], parts[1], _strip_vietnamese_diacritics(parts[2]))
                if key in inst_index:
                    merged_org[inst_index[key]]["mentions"].extend(g["mentions"])
                    continue
                inst_index[key] = len(merged_org)
            merged_org.append(g)
            group_parts.append(parts)

        # Bước 2b: Hấp thụ dạng trần (admin_tier is None) vào nhóm có cấp hành chính nếu duy nhất
        absorbed_org: set[int] = set()
        for idx, parts in enumerate(group_parts):
            if parts is None or parts[1] is not None:
                continue
            rem_fold = _strip_vietnamese_diacritics(parts[2])
            tiered_matches = [
                t_idx
                for t_idx, t_parts in enumerate(group_parts)
                if t_idx != idx
                and t_parts is not None
                and t_parts[0] == parts[0]
                and t_parts[1] is not None
                and _strip_vietnamese_diacritics(t_parts[2]) == rem_fold
            ]
            if len(tiered_matches) == 1:
                merged_org[tiered_matches[0]]["mentions"].extend(merged_org[idx]["mentions"])
                absorbed_org.add(idx)
        groups = [g for idx, g in enumerate(merged_org) if idx not in absorbed_org]

    # Bước 3 (LOC): Gom địa danh trần ("Hưng Yên") vào địa danh có cấp hành chính ("tỉnh Hưng Yên") NẾU DUY NHẤT
    if entity_type == "LOCATION" and len(groups) > 1:
        prefixed_indices: List[int] = []
        core_map: List[Tuple[str, bool]] = []
        for idx, g in enumerate(groups):
            core, had_prefix = _strip_loc_admin_prefix(g["canon"])
            core_map.append((_strip_vietnamese_diacritics(core), had_prefix))
            if had_prefix:
                prefixed_indices.append(idx)

        absorbed: set[int] = set()
        for idx, g in enumerate(groups):
            core_fold, had_prefix = core_map[idx]
            if had_prefix:
                continue
            matches = [p_idx for p_idx in prefixed_indices if core_map[p_idx][0] == core_fold]
            if len(matches) == 1:
                groups[matches[0]]["mentions"].extend(g["mentions"])
                absorbed.add(idx)
        groups = [g for idx, g in enumerate(groups) if idx not in absorbed]

    # Bước 4 (ORG/LOC): Gom chữ viết tắt cục bộ (vd: "HAGL" <-> "Hoàng Anh Gia Lai") NẾU DUY NHẤT
    if entity_type in {"ORGANIZATION", "LOCATION"} and len(groups) > 1:
        full_groups = [
            (idx, _extract_org_initials(g["canon"]))
            for idx, g in enumerate(groups)
            if len(g["canon"].split()) >= 2 and not any(_is_pure_upper_acronym_str(m.surface) for m in g["mentions"])
        ]
        absorbed_acro: set[int] = set()
        for idx, g in enumerate(groups):
            if len(g["mentions"]) != 1:
                continue
            acro = _extract_compact_acronym(g["mentions"][0].surface)
            if not acro or acro in _KNOWN_ADMIN_ACRONYMS:
                continue
            matches = [f_idx for f_idx, inits in full_groups if acro in inits and f_idx != idx]
            if len(matches) == 1:
                groups[matches[0]]["mentions"].extend(g["mentions"])
                absorbed_acro.add(idx)
        groups = [g for idx, g in enumerate(groups) if idx not in absorbed_acro]

    return [
        _EntityCluster(
            entity_type=entity_type,
            canonical=_select_best_representative(g["mentions"], entity_type),
            mentions=g["mentions"],
        )
        for g in groups
    ]


def _cluster_person_mentions(mentions: List[_EntityMention]) -> List[_EntityCluster]:
    """Gom cụm thực thể PERSON theo chính sách Precision chặt + ngoại lệ danh xưng duy nhất."""
    if not mentions:
        return []

    parsed = [(m, _parse_person_name(m.surface, m.has_honorific)) for m in mentions]

    # Tách anchor (>= 2 từ đầy đủ, không phải acronym)
    anchor_items = [
        (m, info)
        for m, info in parsed
        if info["acronym"] is None
        and len(info["tokens_folded"]) >= 2
        and sum(1 for init in info["is_initial"] if not init) >= 2
    ]
    anchor_items.sort(
        key=lambda x: (
            len(x[1]["tokens_folded"]),
            1 if _has_vietnamese_diacritics(x[1]["core"]) else 0,
            len(x[1]["core"]),
        ),
        reverse=True,
    )

    anchor_clusters: List[Dict[str, Any]] = []
    for m, info in anchor_items:
        exact_matches = [
            idx for idx, ac in enumerate(anchor_clusters)
            if _person_alias_matches_full(info, ac["info"]) == "exact"
        ]
        if exact_matches:
            anchor_clusters[exact_matches[0]]["mentions"].append(m)
            continue

        suffix_matches = [
            idx for idx, ac in enumerate(anchor_clusters)
            if _person_alias_matches_full(info, ac["info"]) in {"abbrev", "suffix2"}
        ]
        if len(suffix_matches) == 1:
            anchor_clusters[suffix_matches[0]]["mentions"].append(m)
        else:
            anchor_clusters.append({"info": info, "mentions": [m]})

    # Gom các mention còn lại vào anchor nếu khớp duy nhất
    anchor_mention_ids = {id(m) for ac in anchor_clusters for m in ac["mentions"]}
    leftover: List[Tuple[_EntityMention, Dict[str, Any]]] = []
    for m, info in parsed:
        if id(m) in anchor_mention_ids:
            continue
        if not anchor_clusters:
            leftover.append((m, info))
            continue

        exact_hits = [
            idx for idx, ac in enumerate(anchor_clusters)
            if _person_alias_matches_full(info, ac["info"]) == "exact"
        ]
        if len(exact_hits) == 1:
            anchor_clusters[exact_hits[0]]["mentions"].append(m)
            continue

        exact_init_hits = [
            idx for idx, ac in enumerate(anchor_clusters)
            if _person_alias_matches_full(info, ac["info"]) in {"honorific_exact_initial", "honorific_single_full"}
        ]
        if len(exact_init_hits) == 1:
            anchor_clusters[exact_init_hits[0]]["mentions"].append(m)
            continue

        compat_hits = [
            idx for idx, ac in enumerate(anchor_clusters)
            if _person_alias_matches_full(info, ac["info"]) is not None
        ]
        if len(compat_hits) == 1:
            anchor_clusters[compat_hits[0]]["mentions"].append(m)
        else:
            leftover.append((m, info))

    # Gom các leftover giống hệt nhau (hoặc cùng tên đơn không xung đột dấu)
    leftover_clusters: List[Dict[str, Any]] = []
    for m, info in leftover:
        placed = False
        for lc in leftover_clusters:
            if _person_alias_matches_full(info, lc["info"]) == "exact":
                lc["mentions"].append(m)
                placed = True
                break
        if not placed:
            leftover_clusters.append({"info": info, "mentions": [m]})

    # Gom danh xưng + 1 chữ cái (vd 'ông D.') vào cụm acronym (vd 'L.T.D.') nếu khớp duy nhất
    if len(leftover_clusters) > 1:
        acro_indices = [
            idx for idx, lc in enumerate(leftover_clusters)
            if lc["info"].get("acronym") is not None
        ]
        absorbed_leftover: set[int] = set()
        for idx, lc in enumerate(leftover_clusters):
            l_info = lc["info"]
            if len(l_info["tokens_folded"]) == 1 and l_info["has_honorific"] and l_info.get("acronym") is None:
                matches = [
                    a_idx for a_idx in acro_indices
                    if a_idx != idx
                    and _person_alias_matches_full(l_info, leftover_clusters[a_idx]["info"]) == "honorific_exact_initial"
                ]
                if len(matches) == 1:
                    leftover_clusters[matches[0]]["mentions"].extend(lc["mentions"])
                    absorbed_leftover.add(idx)
        if absorbed_leftover:
            leftover_clusters = [
                lc for idx, lc in enumerate(leftover_clusters) if idx not in absorbed_leftover
            ]

    all_groups = anchor_clusters + leftover_clusters
    return [
        _EntityCluster(
            entity_type="PERSON",
            canonical=_select_best_representative(g["mentions"], "PERSON"),
            mentions=g["mentions"],
        )
        for g in all_groups
    ]


def _cluster_document_entities(mentions: List[_EntityMention]) -> List[_EntityCluster]:
    """Gom các cách gọi khác nhau của cùng 1 thực thể trong phạm vi một văn bản."""
    if not mentions:
        return []

    # Khử trùng lặp chính xác theo (surface_lower, entity_type, has_honorific)
    dedup_mentions: List[_EntityMention] = []
    seen_keys: set[Tuple[str, str, bool]] = set()
    for m in mentions:
        k = (m.surface_lower, m.entity_type, m.has_honorific)
        if k not in seen_keys:
            seen_keys.add(k)
            dedup_mentions.append(m)

    person_mentions = [m for m in dedup_mentions if m.entity_type == "PERSON"]
    other_by_type: Dict[str, List[_EntityMention]] = {
        "ORGANIZATION": [m for m in dedup_mentions if m.entity_type == "ORGANIZATION"],
        "LOCATION": [m for m in dedup_mentions if m.entity_type == "LOCATION"],
        "MISCELLANEOUS": [m for m in dedup_mentions if m.entity_type == "MISCELLANEOUS"],
    }

    # Cứu hộ acronym viết hoa tên người bị PhoNLP gắn nhầm nhãn ORG/MISC (vd: "NVA")
    person_clusters_pre = _cluster_person_mentions(person_mentions)
    person_full_infos = [
        (idx, _parse_person_name(pc.canonical, False))
        for idx, pc in enumerate(person_clusters_pre)
        if len(_parse_person_name(pc.canonical, False)["tokens_folded"]) >= 2
    ]

    if person_full_infos:
        org_loc_canons = {
            _canonicalize_vietnamese_entity(m.surface)
            for etype in ("ORGANIZATION", "LOCATION")
            for m in other_by_type[etype]
        }
        org_loc_inits: set[str] = set()
        for c_str in org_loc_canons:
            org_loc_inits.update(_extract_org_initials(c_str))

        rescued_any = False
        for etype in ("ORGANIZATION", "MISCELLANEOUS"):
            kept: List[_EntityMention] = []
            for m in other_by_type[etype]:
                if _is_pure_person_acronym(m.surface):
                    acro_info = _parse_person_name(m.surface, False)
                    acro = acro_info["acronym"]
                    if acro and acro not in org_loc_inits:
                        matches = [
                            p_idx for p_idx, p_info in person_full_infos
                            if _person_alias_matches_full(acro_info, p_info) == "acronym"
                        ]
                        if len(matches) == 1:
                            person_mentions.append(
                                _EntityMention(
                                    surface=m.surface,
                                    surface_lower=m.surface_lower,
                                    entity_type="PERSON",
                                    has_honorific=False,
                                )
                            )
                            rescued_any = True
                            continue
                kept.append(m)
            other_by_type[etype] = kept

        person_clusters_final = _cluster_person_mentions(person_mentions) if rescued_any else person_clusters_pre
    else:
        person_clusters_final = person_clusters_pre

    clusters: List[_EntityCluster] = []
    clusters.extend(person_clusters_final)
    for etype in ("ORGANIZATION", "LOCATION", "MISCELLANEOUS"):
        clusters.extend(_cluster_non_person_mentions(other_by_type[etype], etype))
    return clusters


def _cluster_matches_source_cluster(
    cand_cluster: _EntityCluster,
    src_cluster: _EntityCluster,
) -> Optional[str]:
    """Kiểm tra cụm ứng viên có khớp cụm nguồn không (trả về kiểu khớp hoặc None)."""
    if cand_cluster.entity_type == "PERSON" and src_cluster.entity_type == "PERSON":
        s_info = _parse_person_name(src_cluster.canonical, False)
        best_kind: Optional[str] = None
        for m in cand_cluster.mentions:
            c_info = _parse_person_name(m.surface, m.has_honorific)
            kind = _person_alias_matches_full(c_info, s_info)
            if kind == "exact":
                return "exact"
            if kind is not None and best_kind is None:
                best_kind = kind
        return best_kind

    # Cứu hộ acronym người (vd: PhoNLP ở cand gán nhầm "NVA" thành ORG/MISC, nhưng nguồn có PERSON "Nguyễn Văn A")
    if cand_cluster.entity_type in {"ORGANIZATION", "MISCELLANEOUS"} and src_cluster.entity_type == "PERSON":
        s_info = _parse_person_name(src_cluster.canonical, False)
        for m in cand_cluster.mentions:
            if _is_pure_person_acronym(m.surface):
                c_info = _parse_person_name(m.surface, False)
                if _person_alias_matches_full(c_info, s_info) == "acronym":
                    return "acronym_rescue"
        return None

    if cand_cluster.entity_type != src_cluster.entity_type:
        return None

    s_canon = _canonicalize_vietnamese_entity(src_cluster.canonical)
    for m in cand_cluster.mentions:
        c_canon = _canonicalize_vietnamese_entity(m.surface)
        if _canonical_org_loc_compatible(c_canon, s_canon):
            return "exact_canon"

        if cand_cluster.entity_type == "ORGANIZATION":
            c_inst = _extract_institutional_parts(c_canon)
            s_inst = _extract_institutional_parts(s_canon)
            if c_inst and s_inst and c_inst[0] == s_inst[0]:
                if _strip_vietnamese_diacritics(c_inst[2]) == _strip_vietnamese_diacritics(s_inst[2]):
                    if c_inst[1] == s_inst[1]:
                        return "inst_parts"
                    if c_inst[1] is None and s_inst[1] is not None:
                        return "inst_bare_to_tiered"
                    return None

        if cand_cluster.entity_type == "LOCATION":
            c_core, c_pref = _strip_loc_admin_prefix(c_canon)
            s_core, s_pref = _strip_loc_admin_prefix(s_canon)
            if not c_pref and s_pref and _strip_vietnamese_diacritics(c_core) == _strip_vietnamese_diacritics(s_core):
                return "loc_bare_to_prefixed"

        if cand_cluster.entity_type in {"ORGANIZATION", "LOCATION"}:
            acro = _extract_compact_acronym(m.surface)
            if acro and acro not in _KNOWN_ADMIN_ACRONYMS and acro in _extract_org_initials(s_canon):
                return "org_acronym"

    return None


def _resolve_and_ground_candidate_entities(
    cand_mentions: List[_EntityMention],
    src_clusters: List[_EntityCluster],
    src_ents_lower: set[str],
    src_norm_lower: str,
    src_canonical: str,
    src_ents_canonical: set[str],
    src_dotted_norm: Optional[str] = None,
) -> Tuple[List[_EntityCluster], List[Dict[str, Any]], int, int]:
    """Gom cụm thực thể ứng viên (kèm hợp nhất qua nguồn) và kiểm chứng trên nguồn.

    Trả về: (final_cand_clusters, unmatched_clusters_dicts, raw_unique_surface_count, grounded_count).
    """
    raw_unique_count = len({m.surface_lower for m in cand_mentions})
    if not cand_mentions:
        return ([], [], 0, 0)

    cand_clusters = _cluster_document_entities(cand_mentions)

    # Tìm ánh xạ duy nhất từ mỗi cụm candidate sang cụm nguồn để hỗ trợ hợp nhất ("NVA" + "ông A" -> 1 cụm)
    unique_src_target: List[Optional[int]] = [None] * len(cand_clusters)
    grounded_by_cluster: List[bool] = [False] * len(cand_clusters)

    for c_idx, c_clust in enumerate(cand_clusters):
        hits: List[Tuple[int, str]] = []
        for s_idx, s_clust in enumerate(src_clusters):
            kind = _cluster_matches_source_cluster(c_clust, s_clust)
            if kind is not None:
                hits.append((s_idx, kind))

        if not hits:
            continue

        # Luật cần tính duy nhất trong nguồn (acronym, suffix2, honorific_single, loc_bare_to_prefixed, org_acronym)
        exact_hits = [s_idx for s_idx, k in hits if k in {"exact", "exact_canon", "inst_parts"}]
        priority_hits = [
            s_idx for s_idx, k in hits if k in {"honorific_exact_initial", "honorific_single_full"}
        ]
        if len(exact_hits) == 1:
            unique_src_target[c_idx] = exact_hits[0]
            grounded_by_cluster[c_idx] = True
        elif exact_hits:
            grounded_by_cluster[c_idx] = True
        elif len(priority_hits) == 1:
            unique_src_target[c_idx] = priority_hits[0]
            grounded_by_cluster[c_idx] = True
        elif len(hits) == 1:
            unique_src_target[c_idx] = hits[0][0]
            grounded_by_cluster[c_idx] = True
        else:
            # Nhiều khớp nhưng chỉ có loại "abbrev" đa nghĩa -> không gộp, vẫn kiểm tra nếu có >=1 abbrev
            abbrev_hits = [s_idx for s_idx, k in hits if k == "abbrev"]
            if len(abbrev_hits) == 1:
                unique_src_target[c_idx] = abbrev_hits[0]
                grounded_by_cluster[c_idx] = True

    # Hợp nhất các cụm candidate cùng trỏ duy nhất về 1 cụm nguồn
    merged_clusters: List[_EntityCluster] = []
    merged_grounded: List[bool] = []
    src_to_merged_idx: Dict[int, int] = {}

    for c_idx, c_clust in enumerate(cand_clusters):
        target_s = unique_src_target[c_idx]
        rescued_person = (
            target_s is not None
            and src_clusters[target_s].entity_type == "PERSON"
            and c_clust.entity_type != "PERSON"
        )
        eff_type = "PERSON" if rescued_person else c_clust.entity_type

        if target_s is not None and target_s in src_to_merged_idx:
            m_idx = src_to_merged_idx[target_s]
            merged_clusters[m_idx].mentions.extend(c_clust.mentions)
            # Cập nhật lại loại/tên đại diện (ưu tiên PERSON nếu có rescue từ ORG/MISC)
            if merged_clusters[m_idx].entity_type != "PERSON" and eff_type == "PERSON":
                merged_clusters[m_idx].entity_type = "PERSON"
            merged_clusters[m_idx].canonical = _select_best_representative(
                merged_clusters[m_idx].mentions, merged_clusters[m_idx].entity_type
            )
            merged_grounded[m_idx] = merged_grounded[m_idx] or grounded_by_cluster[c_idx]
        else:
            if target_s is not None:
                src_to_merged_idx[target_s] = len(merged_clusters)
            merged_clusters.append(
                _EntityCluster(
                    entity_type=eff_type,
                    canonical=c_clust.canonical,
                    mentions=list(c_clust.mentions),
                )
            )
            merged_grounded.append(grounded_by_cluster[c_idx])

    # Fallback kiểm chứng bề mặt trên văn bản nguồn cho các cụm chưa khớp cụm nguồn
    unmatched_dicts: List[Dict[str, Any]] = []
    grounded_count = 0
    for clust, is_g in zip(merged_clusters, merged_grounded):
        if not is_g:
            allow_inst = clust.entity_type != "PERSON"
            for m in clust.mentions:
                if _is_entity_grounded_in_source(
                    ent=m.surface_lower,
                    src_ents=src_ents_lower,
                    src_norm_lower=src_norm_lower,
                    src_canonical=src_canonical,
                    src_ents_canonical=src_ents_canonical,
                    allow_institutional_split=allow_inst,
                    src_dotted_norm=src_dotted_norm,
                ):
                    is_g = True
                    break
        if is_g:
            grounded_count += 1
        else:
            unmatched_dicts.append(clust.to_dict())

    return (merged_clusters, unmatched_dicts, raw_unique_count, grounded_count)


def calculate_telegraphic_metrics(
    cand_text: str,
    source_text: str,
    norm_src: Optional[str] = None,
) -> Tuple[int, int, int]:
    """Đo chiến lược nén văn phong điện báo: (Abbrev_Count, Novel_Abbrev_Count, Semicolon_Count)."""
    norm_cand = _normalize_vietnamese_text(cand_text)
    if not norm_cand:
        return (0, 0, 0)

    resolved_norm_src = norm_src if norm_src is not None else _normalize_vietnamese_text(source_text)
    abbrevs = _VN_TELEGRAPHIC_ABBREV_RE.findall(norm_cand)
    abbrev_count = len(abbrevs)
    novel_abbrev_count = 0

    if abbrev_count > 0:
        for abbr in abbrevs:
            # Giữ nguyên khoảng trắng và dấu chấm bên trong để phân biệt 'TP.HCM' với 'TP. HCM',
            # đồng thời không yêu cầu (?!\w) sau dấu '.' để 'TP.' vẫn khớp 'TP.Hồ Chí Minh' trong nguồn.
            suffix = "" if abbr.endswith(".") else r"(?!\w)"
            if not resolved_norm_src or re.search(
                rf"(?<!\w){re.escape(abbr)}{suffix}",
                resolved_norm_src,
                flags=re.UNICODE | re.IGNORECASE,
            ) is None:
                novel_abbrev_count += 1

    semicolon_count = norm_cand.count(";")
    return (abbrev_count, novel_abbrev_count, semicolon_count)


# ==============================================================================
# 4. CÁC EVALUATOR CHUYÊN SÂU DỰA TRÊN DEEP LEARNING (GPU/CPU)
# ==============================================================================

@contextlib.contextmanager
def _torch_load_weights_only_false() -> Any:
    """Tạm thời đặt weights_only=False cho torch.load (tương thích PyTorch 2.6+ khi nạp phonlp.pt)."""
    torch_mod = _get_torch()
    if torch_mod is None:
        yield
        return
    orig_load = torch_mod.load

    def _patched_load(*args: Any, **kwargs: Any) -> Any:
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return orig_load(*args, **kwargs)

    torch_mod.load = _patched_load
    try:
        yield
    finally:
        torch_mod.load = orig_load


def _chunk_wseg_sentence_for_phonlp(
    wseg_sent: str,
    max_words: int = 80,
    max_chars: int = 360,
) -> List[str]:
    """Cắt câu đã tách từ ghép VnCoreNLP theo ranh giới từ để không vượt giới hạn 256 subwords của PhoBERT."""
    tokens = [tok for tok in re.sub(r"\s+", " ", str(wseg_sent)).strip().split(" ") if tok]
    if not tokens:
        return []

    chunks: List[str] = []
    cur_tokens: List[str] = []
    cur_chars = 0

    for tok in tokens:
        added_chars = len(tok) + (1 if cur_tokens else 0)
        if cur_tokens and (len(cur_tokens) >= max_words or cur_chars + added_chars > max_chars):
            chunks.append(" ".join(cur_tokens))
            cur_tokens = [tok]
            cur_chars = len(tok)
        else:
            cur_tokens.append(tok)
            cur_chars += added_chars

    if cur_tokens:
        chunks.append(" ".join(cur_tokens))
    return chunks


def _normalize_phonlp_ner_type(tag: str) -> Optional[str]:
    """Chuẩn hóa nhãn loại thực thể PhoNLP (PER/PERSON, ORG/ORGANIZATION, LOC/LOCATION, MISC/MISCELLANEOUS)."""
    if not tag:
        return None
    raw = str(tag).strip().upper()
    if raw == "O":
        return None
    if "-" in raw:
        _, raw_type = raw.split("-", 1)
    else:
        raw_type = raw
    mapping = {
        "PER": "PERSON",
        "PERSON": "PERSON",
        "ORG": "ORGANIZATION",
        "ORGANIZATION": "ORGANIZATION",
        "LOC": "LOCATION",
        "LOCATION": "LOCATION",
        "MISC": "MISCELLANEOUS",
        "MISCELLANEOUS": "MISCELLANEOUS",
    }
    return mapping.get(raw_type)


def _has_preceding_honorific(tokens: List[str], span_start: int) -> bool:
    """Kiểm tra 1-2 token đứng ngay trước span có phải danh xưng/chức danh người hay không."""
    if span_start <= 0:
        return False

    prev1 = _normalize_vietnamese_orthography(tokens[span_start - 1].replace("_", " ")).rstrip(".,:")
    if prev1 in _PERSON_HONORIFICS_SINGLE or prev1 in _PERSON_HONORIFICS_MULTI:
        return True

    if span_start >= 2:
        prev2 = _normalize_vietnamese_orthography(
            f"{tokens[span_start - 2].replace('_', ' ')} {tokens[span_start - 1].replace('_', ' ')}"
        ).rstrip(".,:")
        if prev2 in _PERSON_HONORIFICS_MULTI:
            return True

    return False


_PERSON_TRAILING_NON_ENTITY_POS: frozenset[str] = frozenset(
    {"V", "E", "R", "C", "P", "L", "T", "I", "CH", "X", "A"}
)

_GENERIC_NON_ENTITY_TERMS: frozenset[str] = frozenset(
    {
        "tỉnh", "thành phố", "tp", "huyện", "quận", "thị xã", "tx",
        "phường", "xã", "thị trấn", "tt", "thôn", "ấp", "xóm", "bản", "buôn", "tổ", "khu phố", "đội",
        "bệnh viện", "bv", "phòng", "công an", "sở", "bộ", "cục", "chi cục", "ban",
        "ủy ban", "ubnd", "hđnd", "tòa án", "toà án", "tand",
        "viện kiểm sát", "vksnd", "vks", "cơ quan", "đơn vị", "công ty",
        "tập đoàn", "ngân hàng", "trường", "quán", "chợ", "đường",
        "quốc lộ", "tỉnh lộ", "sân bay", "cảng", "trạm", "báo", "hãng",
    }
)

_GENERIC_NON_PERSON_TERMS: frozenset[str] = frozenset(
    {"đất", "nước", "người", "vụ", "án", "luật", "bộ luật"}
)

_PERSON_SINGLE_INITIAL_DOT_RE = re.compile(rf"^(?:[{_VN_UPPER_CHARS}]\.)+$", flags=re.UNICODE)
_PERSON_DASH_TRAILING_LOWER_RE = re.compile(
    rf"^(.*?\S)\s*[—–]\s*([{_VN_LOWER_CHARS}].*)$",
    flags=re.UNICODE,
)


def _normalize_phonlp_pos_tag(raw_pos: Any) -> str:
    """Chuẩn hóa nhãn POS từ PhoNLP (hỗ trợ cả chuỗi lẫn tuple/list lồng nhau)."""
    cur = raw_pos
    for _ in range(3):
        if isinstance(cur, (tuple, list)):
            cur = cur[0] if cur else ""
        else:
            break
    return str(cur or "").strip().upper()


def _clean_entity_surface(raw_joined: str, etype: str) -> str:
    """Làm sạch dấu nháy đơn, ngoặc mất cân bằng và dấu câu thừa ở biên thực thể."""
    s = unicodedata.normalize("NFC", str(raw_joined or ""))
    s = re.sub(r"(?<=\w)\s*([’'`])\s*(?=\w)", "'", s)
    s = re.sub(r"\s+([,.)\]])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Cắt ngoặc đơn/vuông mất cân bằng ở 2 đầu (vd: "Sơn Trà)" -> "Sơn Trà")
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1].rstrip()
    while s.startswith("(") and s.count("(") > s.count(")"):
        s = s[1:].lstrip()
    while s.endswith("]") and s.count("]") > s.count("["):
        s = s[:-1].rstrip()
    while s.startswith("[") and s.count("[") > s.count("]"):
        s = s[1:].lstrip()

    s = s.strip(",;:?!—–-\"'”“ ")

    if s.endswith("."):
        last_tok = s.split()[-1] if s.split() else ""
        keep_dot = etype == "PERSON" and bool(_PERSON_SINGLE_INITIAL_DOT_RE.match(last_tok))
        if not keep_dot:
            s = s[:-1].rstrip()

    return re.sub(r"\s+", " ", s).strip()


def _is_generic_non_entity(surface: str, etype: str) -> bool:
    """Kiểm tra danh từ hành chính/chung trần không kèm tên riêng (vd: 'tỉnh', 'bệnh viện', 'đất')."""
    norm = _normalize_vietnamese_orthography(surface).rstrip(".").strip()
    if not norm:
        return True
    if norm in _GENERIC_NON_ENTITY_TERMS:
        return True
    if etype != "PERSON" and norm in _GENERIC_NON_PERSON_TERMS:
        return True
    return False


def _extract_mentions_from_bio(
    tokens: List[str],
    ner_tags: List[str],
    pos_tags: Optional[List[str]] = None,
    diagnostics: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> List[_EntityMention]:
    """Tái tạo danh sách thực thể từ chuỗi BIO của PhoNLP, kèm cắt đuôi POS và lọc nhiễu."""
    mentions: List[_EntityMention] = []
    n = min(len(tokens), len(ner_tags))
    has_pos = pos_tags is not None and len(pos_tags) >= n
    i = 0

    while i < n:
        tag = str(ner_tags[i]).strip()
        etype = _normalize_phonlp_ner_type(tag)
        if etype is None:
            i += 1
            continue

        span_start = i
        span_tokens = [tokens[i]]
        span_pos = [_normalize_phonlp_pos_tag(pos_tags[i])] if has_pos else []
        i += 1
        while i < n:
            next_tag = str(ner_tags[i]).strip().upper()
            next_type = _normalize_phonlp_ner_type(next_tag)
            if next_type == etype and next_tag.startswith("I-"):
                span_tokens.append(tokens[i])
                if has_pos:
                    span_pos.append(_normalize_phonlp_pos_tag(pos_tags[i]))
                i += 1
            else:
                break

        orig_joined = re.sub(r"\s+", " ", " ".join(tok.replace("_", " ") for tok in span_tokens)).strip()
        trimmed_reasons: List[str] = []

        # Cắt động từ / giới từ / phó từ / dấu câu viết thường bị PhoNLP nuốt ở đuôi PERSON
        if etype == "PERSON" and len(span_tokens) >= 2:
            while len(span_tokens) >= 2:
                last_surf = span_tokens[-1].replace("_", " ").strip()
                is_lower_word = (
                    last_surf == last_surf.lower()
                    and any(ch.isalpha() for ch in last_surf)
                )
                if has_pos and span_pos:
                    last_pos = span_pos[-1]
                    if (is_lower_word and last_pos in _PERSON_TRAILING_NON_ENTITY_POS) or last_pos == "CH":
                        span_tokens.pop()
                        span_pos.pop()
                        trimmed_reasons.append(f"pos:{last_pos}")
                        continue
                elif is_lower_word:
                    span_tokens.pop()
                    trimmed_reasons.append("lowercase_fallback")
                    continue
                break

        raw_joined = " ".join(tok.replace("_", " ") for tok in span_tokens)
        if etype == "PERSON":
            m_dash = _PERSON_DASH_TRAILING_LOWER_RE.match(raw_joined)
            if m_dash:
                raw_joined = m_dash.group(1)
                trimmed_reasons.append("dash_lowercase")

        surface = _clean_entity_surface(raw_joined, etype)
        if trimmed_reasons and diagnostics is not None and surface != orig_joined:
            diagnostics.setdefault("pos_trimmed", []).append(
                {
                    "original": orig_joined,
                    "cleaned": surface,
                    "type": etype,
                    "reason": ",".join(trimmed_reasons),
                }
            )

        if not surface or not _NON_PUNCT_TOKEN_RE.search(surface):
            continue

        if _is_generic_non_entity(surface, etype):
            if diagnostics is not None:
                diagnostics.setdefault("filtered_generic", []).append(
                    {"surface": surface, "type": etype}
                )
            continue

        has_honorific = False
        if etype == "PERSON":
            _, stripped = _strip_person_honorifics(surface)
            has_honorific = stripped or _has_preceding_honorific(tokens, span_start)

        if len(surface) > 1 or (etype == "PERSON" and has_honorific):
            mentions.append(
                _EntityMention(
                    surface=surface,
                    surface_lower=_normalize_vietnamese_orthography(surface),
                    entity_type=etype,
                    has_honorific=has_honorific,
                )
            )

    return mentions


class NERDensityEvaluator:
    """Bộ trích xuất thực thể PhoNLP kèm gom cụm alias/coreference tính Entity Density & Entity Precision vs Source."""

    def __init__(
        self,
        phonlp_dir: Optional[str | Path] = None,
        device: str = "cuda",
        batch_size: int = 32,
    ):
        import torch

        self._torch = torch
        self.device_str = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.batch_size = max(1, int(batch_size))

        raw_dir = phonlp_dir or os.environ.get("EVAL_PHONLP_DIR") or (Path(__file__).resolve().parent / "phonlp")
        target_dir = Path(raw_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        try:
            import phonlp
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài đặt thư viện 'phonlp'. Hãy chạy: pip install phonlp"
            ) from exc

        print(
            f"  [NER] Khởi tạo mô hình PhoNLP từ: {target_dir} "
            f"(Thiết bị: {self.device_str.upper()}, batch_size={self.batch_size})"
        )
        try:
            model_file = target_dir / "phonlp.pt"
            if not model_file.exists():
                print(f"  [PhoNLP] Đang tải mô hình PhoNLP vào: {target_dir}")
                phonlp.download(save_dir=str(target_dir))

            with _torch_load_weights_only_false():
                self.model = phonlp.load(save_dir=str(target_dir))

            if hasattr(self.model, "to"):
                self.model.to(self.device_str)
            if hasattr(self.model, "use_cuda"):
                self.model.use_cuda = self.device_str == "cuda"
            if hasattr(self.model, "args") and isinstance(self.model.args, dict):
                self.model.args["cuda"] = self.device_str == "cuda"
            if hasattr(self.model, "eval"):
                self.model.eval()

            with torch.no_grad():
                smoke_ann = self.model.annotate(text="Tôi đang làm_việc tại VinAI .")
            smoke_tokens, _, smoke_tags = self._parse_phonlp_annotate_text_output(smoke_ann)
            if not smoke_tokens or len(smoke_tokens) != len(smoke_tags):
                raise RuntimeError(
                    f"Kết quả smoke-test PhoNLP không hợp lệ (tokens={len(smoke_tokens)}, tags={len(smoke_tags)})."
                )
        except Exception as exc:
            raise RuntimeError(
                f"Không thể khởi tạo PhoNLP tại '{target_dir}': {exc}. "
                "V3 yêu cầu fail-fast và không dùng fallback regex."
            ) from exc

        self._mentions_cache: Dict[str, List[_EntityMention]] = {}
        self._cleanup_diag_cache: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        self._src_info_cache: Dict[str, Tuple[List[_EntityCluster], set[str], str, str, set[str], str]] = {}

    def load_shared_mentions(self, cache: Optional[Dict[str, List[_EntityMention]]]) -> None:
        """Nạp cache mention đã tính sẵn (ví dụ 500 bài gốc & human_summary giữa các file JSON)."""
        if cache:
            self._mentions_cache.update(cache)

    def load_shared_cleanup_diagnostics(
        self, cache: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]]
    ) -> None:
        """Nạp cache chẩn đoán làm sạch NER đã tính sẵn."""
        if cache:
            self._cleanup_diag_cache.update(cache)

    def export_mentions_for_texts(self, texts: List[str]) -> Dict[str, List[_EntityMention]]:
        """Trích xuất phần cache mention của các văn bản dùng chung để tái sử dụng."""
        exported: Dict[str, List[_EntityMention]] = {}
        for text in texts:
            norm = _normalize_vietnamese_text(text)
            if norm and norm in self._mentions_cache and norm not in exported:
                exported[norm] = self._mentions_cache[norm]
        return exported

    def export_cleanup_diagnostics_for_texts(
        self, texts: List[str]
    ) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """Trích xuất phần cache chẩn đoán làm sạch NER của các văn bản dùng chung."""
        exported: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for text in texts:
            norm = _normalize_vietnamese_text(text)
            if norm and norm in self._cleanup_diag_cache and norm not in exported:
                exported[norm] = self._cleanup_diag_cache[norm]
        return exported

    @staticmethod
    def _parse_phonlp_conll_file(output_path: Path) -> List[Tuple[List[str], List[str], List[str]]]:
        """Đọc file CoNLL 6 cột của PhoNLP thành danh sách (tokens, pos_tags, ner_tags) theo từng câu."""
        sentences: List[Tuple[List[str], List[str], List[str]]] = []
        cur_tokens: List[str] = []
        cur_pos: List[str] = []
        cur_tags: List[str] = []

        with output_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    if cur_tokens:
                        sentences.append((cur_tokens, cur_pos, cur_tags))
                        cur_tokens = []
                        cur_pos = []
                        cur_tags = []
                    continue
                cols = stripped.split("\t")
                if len(cols) >= 4:
                    cur_tokens.append(cols[1])
                    cur_pos.append(_normalize_phonlp_pos_tag(cols[2]))
                    cur_tags.append(cols[3])

        if cur_tokens:
            sentences.append((cur_tokens, cur_pos, cur_tags))
        return sentences

    @staticmethod
    def _parse_phonlp_annotate_text_output(ann: Any) -> Tuple[List[str], List[str], List[str]]:
        """Chuẩn hóa kết quả trả về từ model.annotate(text=...) thành (tokens, pos_tags, ner_tags)."""
        if not ann or len(ann) < 3:
            return ([], [], [])
        words_raw = ann[0]
        pos_raw = ann[1] if len(ann) > 1 else []
        ner_raw = ann[2]
        if words_raw and isinstance(words_raw[0], list):
            tokens = [str(w) for sent in words_raw for w in sent]
            tags = [str(t) for sent in ner_raw for t in sent]
            if pos_raw and isinstance(pos_raw[0], list):
                pos_tags = [_normalize_phonlp_pos_tag(p) for sent in pos_raw for p in sent]
            else:
                pos_tags = []
        else:
            tokens = [str(w) for w in words_raw]
            tags = [str(t) for t in ner_raw]
            pos_tags = [_normalize_phonlp_pos_tag(p) for p in pos_raw] if pos_raw else []

        if len(pos_tags) != len(tokens):
            pos_tags = [""] * len(tokens)
        return (tokens, pos_tags, tags)

    def _run_phonlp_on_chunks(
        self,
        chunks: List[str],
        batch_size: int,
        desc: str = "PhoNLP NER",
    ) -> List[Tuple[List[str], List[str], List[str]]]:
        """Chạy PhoNLP theo batch thông qua input_file/output_file (fallback annotate(text=...) nếu lệch)."""
        if not chunks:
            return []

        torch = self._torch
        results: List[Tuple[List[str], List[str], List[str]]] = []
        group_size = 2048

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            batch_fallback_warned = 0
            with tqdm(total=len(chunks), desc=desc, unit="chunk", leave=False) as pbar:
                for g_idx, start in enumerate(range(0, len(chunks), group_size)):
                    sub_chunks = chunks[start : start + group_size]
                    in_file = tmp_path / f"in_{g_idx}.txt"
                    out_file = tmp_path / f"out_{g_idx}.txt"
                    with in_file.open("w", encoding="utf-8") as f:
                        for ch in sub_chunks:
                            f.write(ch.replace("\n", " ").strip() + "\n")

                    parsed_group: Optional[List[Tuple[List[str], List[str], List[str]]]] = None
                    fallback_reason = ""
                    try:
                        with torch.no_grad():
                            self.model.annotate(
                                input_file=str(in_file),
                                output_file=str(out_file),
                                batch_size=batch_size,
                            )
                        if out_file.exists():
                            candidate_parsed = self._parse_phonlp_conll_file(out_file)
                            if len(candidate_parsed) == len(sub_chunks):
                                parsed_group = candidate_parsed
                            else:
                                fallback_reason = (
                                    f"số câu output ({len(candidate_parsed)}) != số chunk ({len(sub_chunks)})"
                                )
                        else:
                            fallback_reason = "không tạo được output_file"
                    except Exception as exc:
                        fallback_reason = str(exc)
                        parsed_group = None

                    if parsed_group is None:
                        if batch_fallback_warned < 3:
                            print(
                                f"    [PhoNLP Cảnh báo] Batch file group {g_idx} fallback sang annotate(text=...): "
                                f"{fallback_reason}"
                            )
                            batch_fallback_warned += 1
                        parsed_group = []
                        consecutive_failures = 0
                        total_failures = 0
                        max_allowed_failures = max(5, int(0.1 * len(sub_chunks)))
                        with torch.no_grad():
                            for ch_idx, ch in enumerate(sub_chunks):
                                try:
                                    ann = self.model.annotate(text=ch)
                                    tokens, pos_tags, tags = self._parse_phonlp_annotate_text_output(ann)
                                    if not tokens or len(tokens) != len(tags):
                                        raise ValueError("Kết quả annotate(text=...) rỗng hoặc lệch độ dài tokens/tags.")
                                    parsed_group.append((tokens, pos_tags, tags))
                                    consecutive_failures = 0
                                except Exception as sub_exc:
                                    consecutive_failures += 1
                                    total_failures += 1
                                    if total_failures <= 5:
                                        print(f"    [PhoNLP Lỗi chunk {start + ch_idx}]: {sub_exc}")
                                    if consecutive_failures >= 5 or total_failures > max_allowed_failures:
                                        raise RuntimeError(
                                            f"PhoNLP thất bại quá ngưỡng cho phép trong fallback đơn lẻ "
                                            f"(consecutive={consecutive_failures}, total={total_failures}/{len(sub_chunks)}): "
                                            f"{sub_exc}"
                                        ) from sub_exc
                                    parsed_group.append(([], [], []))

                    results.extend(parsed_group)
                    pbar.update(len(sub_chunks))

        return results

    @staticmethod
    def _dedup_cleanup_diagnostics(diag: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
        """Khử trùng lặp danh sách chẩn đoán làm sạch NER để JSON gọn nhẹ."""
        pos_seen: set[Tuple[str, str, str, str]] = set()
        pos_list: List[Dict[str, Any]] = []
        for item in diag.get("pos_trimmed", []):
            key = (item.get("original", ""), item.get("cleaned", ""), item.get("type", ""), item.get("reason", ""))
            if key not in pos_seen:
                pos_seen.add(key)
                pos_list.append(item)

        gen_seen: set[Tuple[str, str]] = set()
        gen_list: List[Dict[str, Any]] = []
        for item in diag.get("filtered_generic", []):
            key = (item.get("surface", ""), item.get("type", ""))
            if key not in gen_seen:
                gen_seen.add(key)
                gen_list.append(item)

        return {"pos_trimmed": pos_list, "filtered_generic": gen_list}

    def precompute_entities_batched(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        desc: str = "PhoNLP NER",
    ) -> None:
        """Gom chunk câu tách từ ghép từ văn bản chưa có trong cache để suy luận batch trên PhoNLP."""
        bs = max(1, int(batch_size)) if batch_size is not None else self.batch_size
        uncached_norms: List[str] = []
        seen_norms: set[str] = set()

        for text in texts:
            norm = _normalize_vietnamese_text(text)
            if norm and norm not in self._mentions_cache and norm not in seen_norms:
                seen_norms.add(norm)
                uncached_norms.append(norm)

        if not uncached_norms:
            return

        mentions_by_norm: Dict[str, List[_EntityMention]] = {norm: [] for norm in uncached_norms}
        diag_by_norm: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
            norm: {"pos_trimmed": [], "filtered_generic": []} for norm in uncached_norms
        }
        chunk_owner_pairs: List[Tuple[str, str]] = []

        for norm in uncached_norms:
            for wseg_sent in segment_vietnamese_sentences_wseg(norm):
                for chunk in _chunk_wseg_sentence_for_phonlp(wseg_sent, max_words=80, max_chars=360):
                    chunk_owner_pairs.append((chunk, norm))

        if not chunk_owner_pairs:
            self._mentions_cache.update(mentions_by_norm)
            self._cleanup_diag_cache.update(diag_by_norm)
            return

        chunk_owner_pairs.sort(key=lambda pair: len(pair[0]))
        sorted_chunks = [pair[0] for pair in chunk_owner_pairs]
        sorted_owners = [pair[1] for pair in chunk_owner_pairs]

        parsed_outputs = self._run_phonlp_on_chunks(sorted_chunks, batch_size=bs, desc=desc)
        for owner, (tokens, pos_tags, tags) in zip(sorted_owners, parsed_outputs):
            if tokens and tags:
                mentions_by_norm[owner].extend(
                    _extract_mentions_from_bio(
                        tokens, tags, pos_tags=pos_tags, diagnostics=diag_by_norm[owner]
                    )
                )

        self._mentions_cache.update(mentions_by_norm)
        for norm, diag in diag_by_norm.items():
            self._cleanup_diag_cache[norm] = self._dedup_cleanup_diagnostics(diag)

    def extract_entity_mentions(self, text: str) -> List[_EntityMention]:
        """Trích xuất danh sách mention thực thể có nhãn từ PhoNLP (có cache)."""
        normalized = _normalize_vietnamese_text(text)
        if not normalized:
            return []
        if normalized in self._mentions_cache:
            return self._mentions_cache[normalized]

        chunks: List[str] = []
        for wseg_sent in segment_vietnamese_sentences_wseg(normalized):
            chunks.extend(_chunk_wseg_sentence_for_phonlp(wseg_sent, max_words=80, max_chars=360))

        mentions: List[_EntityMention] = []
        diag: Dict[str, List[Dict[str, Any]]] = {"pos_trimmed": [], "filtered_generic": []}
        for tokens, pos_tags, tags in self._run_phonlp_on_chunks(chunks, batch_size=self.batch_size, desc="PhoNLP"):
            if tokens and tags:
                mentions.extend(
                    _extract_mentions_from_bio(tokens, tags, pos_tags=pos_tags, diagnostics=diag)
                )

        self._mentions_cache[normalized] = mentions
        self._cleanup_diag_cache[normalized] = self._dedup_cleanup_diagnostics(diag)
        return mentions

    def extract_unique_entities(self, text: str) -> set[str]:
        """Trả về tập tên đại diện thực thể sau khi gom alias (tương thích ngược)."""
        mentions = self.extract_entity_mentions(text)
        clusters = _cluster_document_entities(mentions)
        return {c.canonical for c in clusters}

    def calculate_entity_metrics_detailed(
        self, cand_text: str, source_text: str
    ) -> Dict[str, Any]:
        """Tính đầy đủ chỉ số thực thể đã gom cụm alias và thông tin chẩn đoán."""
        words = segment_vietnamese_words(cand_text)
        total_tokens = len(words)
        cand_norm_key = _normalize_vietnamese_text(cand_text)
        if total_tokens == 0:
            return {
                "density": float("nan"),
                "density_raw": float("nan"),
                "precision": float("nan"),
                "n_canonical": 0,
                "n_raw": 0,
                "total_tokens": 0,
                "entity_clusters": [],
                "unmatched_entities": [],
                "ner_cleanup_diagnostics": {"pos_trimmed": [], "filtered_generic": []},
            }

        cand_mentions = self.extract_entity_mentions(cand_text)
        cand_cleanup_diag = self._cleanup_diag_cache.get(
            cand_norm_key, {"pos_trimmed": [], "filtered_generic": []}
        )
        if not cand_mentions:
            return {
                "density": 0.0,
                "density_raw": 0.0,
                "precision": float("nan"),
                "n_canonical": 0,
                "n_raw": 0,
                "total_tokens": total_tokens,
                "entity_clusters": [],
                "unmatched_entities": [],
                "ner_cleanup_diagnostics": {
                    "pos_trimmed": list(cand_cleanup_diag.get("pos_trimmed", [])),
                    "filtered_generic": list(cand_cleanup_diag.get("filtered_generic", [])),
                },
            }

        src_norm_key = _normalize_vietnamese_text(source_text)
        cached_src = self._src_info_cache.get(src_norm_key)
        if cached_src is None:
            src_mentions = self.extract_entity_mentions(source_text)
            src_clusters = _cluster_document_entities(src_mentions)
            src_ents_lower = {m.surface_lower for m in src_mentions}
            src_norm_ortho = _normalize_vietnamese_orthography(src_norm_key)
            src_canonical = _canonicalize_vietnamese_entity(src_norm_key)
            src_ents_canonical = {
                c for c in (_canonicalize_vietnamese_entity(m.surface) for m in src_mentions) if c
            }
            src_dotted_norm = _normalize_dotted_initials_text(src_norm_ortho)
            cached_src = (
                src_clusters,
                src_ents_lower,
                src_norm_ortho,
                src_canonical,
                src_ents_canonical,
                src_dotted_norm,
            )
            self._src_info_cache[src_norm_key] = cached_src

        (
            src_clusters,
            src_ents_lower,
            src_norm_ortho,
            src_canonical,
            src_ents_canonical,
            src_dotted_norm,
        ) = cached_src
        final_clusters, unmatched_dicts, n_raw_checked, grounded_count = _resolve_and_ground_candidate_entities(
            cand_mentions=cand_mentions,
            src_clusters=src_clusters,
            src_ents_lower=src_ents_lower,
            src_norm_lower=src_norm_ortho,
            src_canonical=src_canonical,
            src_ents_canonical=src_ents_canonical,
            src_dotted_norm=src_dotted_norm,
        )

        n_canonical = len(final_clusters)
        density = float(n_canonical / total_tokens)
        precision = float(grounded_count / n_canonical) if n_canonical > 0 else float("nan")

        return {
            "density": density,
            "density_raw": float(n_raw_checked / total_tokens),
            "precision": precision,
            "n_canonical": n_canonical,
            "n_raw": n_raw_checked,
            "total_tokens": total_tokens,
            "entity_clusters": [c.to_dict() for c in final_clusters],
            "unmatched_entities": unmatched_dicts,
            "ner_cleanup_diagnostics": {
                "pos_trimmed": list(cand_cleanup_diag.get("pos_trimmed", [])),
                "filtered_generic": list(cand_cleanup_diag.get("filtered_generic", [])),
            },
        }

    def calculate_entity_metrics(
        self, cand_text: str, source_text: str
    ) -> Tuple[float, float, int, int]:
        """Tính (entity_density, entity_precision_vs_source, canonical_entities_count, total_tokens_count)."""
        res = self.calculate_entity_metrics_detailed(cand_text, source_text)
        return (
            res["density"],
            res["precision"],
            res["n_canonical"],
            res["total_tokens"],
        )


class SentenceSemanticEvaluator:
    """Đo Adjacent-Sentence Semantic Similarity và Sentence-to-Source Semantic Alignment."""

    def __init__(
        self,
        model_name: str = "bkai-foundation-models/vietnamese-bi-encoder",
        device: str = "cuda",
        batch_size: int = 64,
    ):
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._F = F
        self.batch_size = max(1, int(batch_size))
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        print(
            f"  [SentenceSem] Khởi tạo Bi-Encoder: {model_name} "
            f"(Thiết bị: {self.device.upper()}, batch_size={self.batch_size})"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self._sent_emb_cache: Dict[str, torch.Tensor] = {}
        self._doc_emb_cache: Dict[str, Tuple[torch.Tensor, int]] = {}

    def embed_segmented_sentences(
        self, segmented_sentences: List[str], batch_size: Optional[int] = None
    ) -> torch.Tensor:
        """Trích xuất mean-pooled L2-normalized embeddings (FP32) từ các câu đã tách từ VnCoreNLP."""
        torch = self._torch
        F = self._F
        bs = max(1, int(batch_size)) if batch_size is not None else self.batch_size
        if not segmented_sentences:
            hidden_size = int(getattr(self.model.config, "hidden_size", 768))
            return torch.empty((0, hidden_size), device=self.device, dtype=torch.float32)

        all_embs: List[torch.Tensor] = []
        with torch.inference_mode(), _cuda_autocast(self.device):
            for start in range(0, len(segmented_sentences), bs):
                batch = segmented_sentences[start : start + bs]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self.device)
                outputs = self.model(**encoded)
                hidden = outputs.last_hidden_state.float()
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                sum_emb = torch.sum(hidden * mask, dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                embeddings = sum_emb / sum_mask
                normalized = F.normalize(embeddings, p=2, dim=1)
                all_embs.append(normalized)

        return all_embs[0] if len(all_embs) == 1 else torch.cat(all_embs, dim=0)

    def precompute_sentence_embeddings(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        desc: str = "Bi-Encoder",
    ) -> None:
        """Nhúng toàn bộ câu duy nhất chưa có trong cache theo batch sắp xếp độ dài."""
        bs = max(1, int(batch_size)) if batch_size is not None else self.batch_size
        uncached_sents: List[str] = []
        seen_sents: set[str] = set()

        for text in texts:
            for sent in segment_vietnamese_sentences_wseg(text):
                if sent not in self._sent_emb_cache and sent not in seen_sents:
                    seen_sents.add(sent)
                    uncached_sents.append(sent)

        if not uncached_sents:
            return

        uncached_sents.sort(key=len)
        with tqdm(total=len(uncached_sents), desc=desc, unit="sent", leave=False) as pbar:
            for start in range(0, len(uncached_sents), bs):
                batch = uncached_sents[start : start + bs]
                embs = self.embed_segmented_sentences(batch, batch_size=bs)
                for sent, emb in zip(batch, embs):
                    self._sent_emb_cache[sent] = emb.clone()
                pbar.update(len(batch))

    def load_shared_cpu_embeddings(
        self, cpu_cache: Optional[Dict[str, torch.Tensor]], texts: List[str]
    ) -> None:
        """Nạp lên GPU các sentence embeddings đã tính sẵn cho tập văn bản dùng chung."""
        if not cpu_cache:
            return
        for text in texts:
            for sent in segment_vietnamese_sentences_wseg(text):
                if sent not in self._sent_emb_cache and sent in cpu_cache:
                    self._sent_emb_cache[sent] = cpu_cache[sent].to(self.device)

    def export_cpu_embeddings_for_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Xuất sentence embeddings về CPU cho các văn bản dùng chung giữa nhiều file JSON."""
        exported: Dict[str, torch.Tensor] = {}
        for text in texts:
            for sent in segment_vietnamese_sentences_wseg(text):
                if sent in self._sent_emb_cache and sent not in exported:
                    exported[sent] = self._sent_emb_cache[sent].detach().cpu()
        return exported

    def get_text_embeddings(self, text: str, cache_doc: bool = True) -> Tuple[torch.Tensor, int]:
        """Lấy ma trận embeddings (K, D) từ cache (chỉ nhúng bổ sung câu còn thiếu)."""
        torch = self._torch
        norm_key = _normalize_vietnamese_text(text)
        if not norm_key:
            hidden_size = int(getattr(self.model.config, "hidden_size", 768))
            return (torch.empty((0, hidden_size), device=self.device, dtype=torch.float32), 0)

        cached = self._doc_emb_cache.get(norm_key)
        if cached is not None:
            return cached

        sents = segment_vietnamese_sentences_wseg(norm_key)
        num_sents = len(sents)
        if num_sents == 0:
            hidden_size = int(getattr(self.model.config, "hidden_size", 768))
            res = (torch.empty((0, hidden_size), device=self.device, dtype=torch.float32), 0)
            if cache_doc:
                self._doc_emb_cache[norm_key] = res
            return res

        missing = list(dict.fromkeys(s for s in sents if s not in self._sent_emb_cache))
        if missing:
            missing_embs = self.embed_segmented_sentences(missing)
            for s, emb in zip(missing, missing_embs):
                self._sent_emb_cache[s] = emb.clone()

        stacked = torch.stack([self._sent_emb_cache[s] for s in sents], dim=0)
        res = (stacked, num_sents)
        if cache_doc:
            self._doc_emb_cache[norm_key] = res
        return res

    def calculate_metrics_pair(self, cand_text: str, source_text: str) -> Tuple[float, int, float]:
        """Tính đồng thời (adjacent_sim, num_cand_sents, source_alignment) chỉ với 1 lần tra cứu."""
        torch = self._torch
        cand_embs, num_sents = self.get_text_embeddings(cand_text, cache_doc=False)
        if num_sents <= 1:
            adj_sim = float("nan")
        else:
            adj_sim = float((cand_embs[:-1] * cand_embs[1:]).sum(dim=1).mean().item())

        if num_sents == 0:
            return (adj_sim, 0, float("nan"))

        src_embs, num_src_sents = self.get_text_embeddings(source_text, cache_doc=True)
        if num_src_sents == 0:
            return (adj_sim, num_sents, float("nan"))

        sim_matrix = torch.matmul(cand_embs, src_embs.T)
        src_align = float(sim_matrix.max(dim=1).values.mean().item())
        return (adj_sim, num_sents, src_align)

    def calculate_adjacent_similarity(self, text: str) -> Tuple[float, int]:
        """Tính Cosine Similarity trung bình giữa các cặp câu liên tiếp (S_i, S_{i+1}); NaN nếu <= 1 câu."""
        embeddings, num_sents = self.get_text_embeddings(text)
        if num_sents <= 1:
            return (float("nan"), num_sents)
        adj_sim = float((embeddings[:-1] * embeddings[1:]).sum(dim=1).mean().item())
        return (adj_sim, num_sents)

    def calculate_source_alignment(self, cand_text: str, source_text: str) -> float:
        """Tính mean_i max_j cos(c_i, d_j) trên toàn bộ câu văn bản gốc (không cắt cụt 512 tokens)."""
        torch = self._torch
        cand_embs, num_cand = self.get_text_embeddings(cand_text)
        if num_cand == 0:
            return float("nan")
        src_embs, num_src = self.get_text_embeddings(source_text)
        if num_src == 0:
            return float("nan")
        sim_matrix = torch.matmul(cand_embs, src_embs.T)
        return float(sim_matrix.max(dim=1).values.mean().item())


class CausalPerplexityEvaluator:
    """Bộ đo True Perplexity & SLOR dùng Base Causal LM tiếng Việt (FP32 + CUDA autocast + dynamic batching)."""

    def __init__(
        self,
        model_name: str = "VietAI/gpt-neo-1.3B-vietnamese-news",
        device: str = "cuda",
        batch_size: int = 16,
        max_tokens_per_batch: int = 4096,
    ):
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._F = F
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.batch_size = max(1, int(batch_size))
        self.max_tokens_per_batch = max(256, int(max_tokens_per_batch))
        print(
            f"  [PPL/SLOR] Khởi tạo Base Causal LM: {model_name} "
            f"(Thiết bị: {self.device.upper()}, weights=FP32, "
            f"autocast={'FP16' if self.device == 'cuda' else 'OFF'}, batch_size={self.batch_size})"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else (self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0)
        )
        max_pos = getattr(self.model.config, "max_position_embeddings", 2048) or 2048
        self.max_length = min(int(max_pos), 1024)
        self.stride = max(1, self.max_length // 2)
        self._ppl_cache: Dict[str, Tuple[float, float, int, float]] = {}
        self._unigram_log_probs: Optional[np.ndarray] = None
        self._unigram_total_tokens: int = 0
        self._unigram_corpus_docs: int = 0
        self._unigram_alpha: float = 1.0
        self._corpus_signature: str = ""

    def _tokenize_no_trunc_batched(
        self, texts: List[str], chunk_size: int = 256
    ) -> List[Optional[List[int]]]:
        """Tokenize theo lô không cắt cụt và không phát cảnh báo model_max_length."""
        if not texts:
            return []
        orig_max_len = getattr(self.tokenizer, "model_max_length", None)
        results: List[Optional[List[int]]] = []
        try:
            self.tokenizer.model_max_length = int(1e9)
            for start in range(0, len(texts), chunk_size):
                sub_texts = texts[start : start + chunk_size]
                try:
                    encoded = self.tokenizer(sub_texts, truncation=False)["input_ids"]
                    results.extend(encoded)
                except Exception:
                    for item_text in sub_texts:
                        try:
                            results.append(self.tokenizer(item_text, truncation=False)["input_ids"])
                        except Exception as exc:
                            print(f"    [PPL Lỗi tokenize]: {exc}")
                            results.append(None)
        finally:
            if orig_max_len is not None:
                self.tokenizer.model_max_length = orig_max_len
        return results

    def fit_unigram_distribution(self, corpus_texts: List[str], alpha: float = 1.0) -> None:
        """Ước lượng phân phối unigram làm phẳng Laplace trên tập văn bản nguồn (phục vụ tính SLOR)."""
        unique_norms = list(dict.fromkeys(_normalize_vietnamese_text(t) for t in corpus_texts if _normalize_vietnamese_text(t)))
        if not unique_norms:
            self._unigram_log_probs = None
            self._unigram_total_tokens = 0
            self._unigram_corpus_docs = 0
            self._corpus_signature = ""
            self._ppl_cache.clear()
            return

        self._corpus_signature = hashlib.sha256("\n".join(sorted(unique_norms)).encode("utf-8")).hexdigest()

        vocab_size = max(
            int(getattr(self.model.config, "vocab_size", 0) or 0),
            int(len(self.tokenizer)),
        )
        token_seqs: List[List[int]] = []
        max_id = -1
        for ids in self._tokenize_no_trunc_batched(unique_norms):
            if ids:
                token_seqs.append(ids)
                cur_max = max(ids)
                if cur_max > max_id:
                    max_id = cur_max

        vocab_size = max(vocab_size, max_id + 1)
        counts = np.zeros(vocab_size, dtype=np.float64)
        total_tokens = 0
        for ids in token_seqs:
            arr = np.asarray(ids, dtype=np.int64)
            counts += np.bincount(arr, minlength=vocab_size)
            total_tokens += len(ids)

        alpha_val = max(1e-9, float(alpha))
        denom = float(total_tokens) + alpha_val * float(vocab_size)
        self._unigram_log_probs = np.log((counts + alpha_val) / denom)
        self._unigram_total_tokens = int(total_tokens)
        self._unigram_corpus_docs = len(token_seqs)
        self._unigram_alpha = alpha_val
        self._ppl_cache.clear()
        print(
            f"  [SLOR] Đã khớp phân phối unigram trên {self._unigram_corpus_docs} văn bản nguồn "
            f"({self._unigram_total_tokens:,} tokens, vocab={vocab_size:,}, alpha={alpha_val})."
        )

    def _compute_slor(self, target_token_ids: List[int], nll_sum: float, total_scored: int) -> float:
        """Tính Syntactic Log-Odds Ratio (Kann et al., ACL 2018; Lau et al., 2017)."""
        if (
            self._unigram_log_probs is None
            or total_scored <= 0
            or not math.isfinite(nll_sum)
            or len(target_token_ids) != total_scored
        ):
            return float("nan")
        arr = np.asarray(target_token_ids, dtype=np.int64)
        if np.any(arr < 0) or np.any(arr >= len(self._unigram_log_probs)):
            return float("nan")
        uni_logp_sum = float(self._unigram_log_probs[arr].sum())
        slor = (-float(nll_sum) - uni_logp_sum) / float(total_scored)
        return round(float(slor), 4) if math.isfinite(slor) else float("nan")

    def _score_single_sliding_window(self, input_ids: torch.Tensor) -> Tuple[float, float, int, float]:
        """Tính PPL & SLOR cửa sổ trượt có stride với loss FP32 và kiểm tra hữu hạn."""
        torch = self._torch
        F = self._F
        seq_len = int(input_ids.size(1))
        if seq_len < 2:
            return (float("nan"), 0.0, 0, float("nan"))

        nll_sum = 0.0
        total_scored = 0
        prev_end_loc = 0
        scored_token_ids: List[int] = []

        with torch.inference_mode():
            for begin_loc in range(0, seq_len, self.stride):
                end_loc = min(begin_loc + self.max_length, seq_len)
                trg_len = end_loc - prev_end_loc
                sub_ids = input_ids[:, begin_loc:end_loc].to(self.device)
                target_ids = sub_ids.clone()
                if trg_len < sub_ids.size(1):
                    target_ids[:, :-trg_len] = -100

                shift_labels = target_ids[:, 1:]
                valid_mask = shift_labels != -100
                num_scored = int(valid_mask.sum().item())
                if num_scored > 0:
                    with _cuda_autocast(self.device):
                        logits = self.model(sub_ids, use_cache=False).logits
                    shift_logits = logits[:, :-1, :].float()
                    window_nll = float(
                        F.cross_entropy(
                            shift_logits.reshape(-1, shift_logits.size(-1)),
                            shift_labels.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        ).item()
                    )
                    if not math.isfinite(window_nll):
                        return (float("nan"), 0.0, 0, float("nan"))
                    nll_sum += window_nll
                    total_scored += num_scored
                    scored_token_ids.extend(shift_labels[valid_mask].detach().cpu().tolist())

                prev_end_loc = end_loc
                if end_loc == seq_len:
                    break

        if total_scored == 0 or not math.isfinite(nll_sum):
            return (float("nan"), 0.0, 0, float("nan"))

        mean_nll = min(nll_sum / total_scored, 20.0)
        ppl = round(float(math.exp(mean_nll)), 2)
        slor = self._compute_slor(scored_token_ids, nll_sum, total_scored)
        return (ppl, float(nll_sum), int(total_scored), slor)

    def calculate_ppl(self, text: str) -> Tuple[float, float, int, float]:
        """Tính (sample_ppl, total_nll, total_scored_tokens, slor) trên văn bản thô chuẩn hóa NFC."""
        norm_text = _normalize_vietnamese_text(text)
        if not norm_text:
            return (float("nan"), 0.0, 0, float("nan"))
        if norm_text in self._ppl_cache:
            return self._ppl_cache[norm_text]

        try:
            ids = self._tokenize_no_trunc_batched([norm_text])[0]
            if not ids or len(ids) < 2:
                res = (float("nan"), 0.0, 0, float("nan"))
            else:
                res = self._score_single_sliding_window(self._torch.tensor([ids], dtype=self._torch.long))
        except Exception as exc:
            print(f"    [PPL Lỗi tính toán]: {exc}")
            res = (float("nan"), 0.0, 0, float("nan"))

        self._ppl_cache[norm_text] = res
        return res

    def calculate_ppl_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        desc: str = "PPL/SLOR",
    ) -> List[Tuple[float, float, int, float]]:
        """Tính True Perplexity & SLOR theo dynamic micro-batch cho chuỗi <= max_length và sliding-window cho chuỗi dài."""
        torch = self._torch
        F = self._F
        max_bs = max(1, int(batch_size)) if batch_size is not None else self.batch_size

        norms = [_normalize_vietnamese_text(t) for t in texts]
        uncached_norms = list(dict.fromkeys(n for n in norms if n and n not in self._ppl_cache))

        if uncached_norms:
            short_items: List[Tuple[str, List[int]]] = []
            long_items: List[Tuple[str, List[int]]] = []

            for norm, ids in zip(uncached_norms, self._tokenize_no_trunc_batched(uncached_norms)):
                if ids is None or len(ids) < 2:
                    self._ppl_cache[norm] = (float("nan"), 0.0, 0, float("nan"))
                elif len(ids) <= self.max_length:
                    short_items.append((norm, ids))
                else:
                    long_items.append((norm, ids))

            short_items.sort(key=lambda item: len(item[1]))

            batches: List[List[Tuple[str, List[int]]]] = []
            cur_batch: List[Tuple[str, List[int]]] = []
            for item in short_items:
                seq_len = len(item[1])
                if cur_batch and (
                    len(cur_batch) >= max_bs
                    or seq_len * (len(cur_batch) + 1) > self.max_tokens_per_batch
                ):
                    batches.append(cur_batch)
                    cur_batch = [item]
                else:
                    cur_batch.append(item)
            if cur_batch:
                batches.append(cur_batch)

            total_uncached = len(short_items) + len(long_items)
            if total_uncached > 0:
                with tqdm(total=total_uncached, desc=desc, unit="sample", leave=False) as pbar:
                    for batch in batches:
                        input_ids_dev = attn_mask_dev = shift_labels = logits = shift_logits = token_losses = None
                        try:
                            max_t = max(len(ids) for _, ids in batch)
                            bsz = len(batch)
                            input_ids = torch.full(
                                (bsz, max_t), self.pad_token_id, dtype=torch.long
                            )
                            attn_mask = torch.zeros((bsz, max_t), dtype=torch.long)
                            labels = torch.full((bsz, max_t), -100, dtype=torch.long)

                            for b_idx, (_, ids) in enumerate(batch):
                                seq_len = len(ids)
                                t_ids = torch.tensor(ids, dtype=torch.long)
                                input_ids[b_idx, :seq_len] = t_ids
                                attn_mask[b_idx, :seq_len] = 1
                                labels[b_idx, :seq_len] = t_ids

                            input_ids_dev = input_ids.to(self.device)
                            attn_mask_dev = attn_mask.to(self.device)
                            shift_labels = labels[:, 1:].to(self.device)

                            with torch.inference_mode():
                                with _cuda_autocast(self.device):
                                    logits = self.model(
                                        input_ids=input_ids_dev,
                                        attention_mask=attn_mask_dev,
                                        use_cache=False,
                                    ).logits
                                shift_logits = logits[:, :-1, :].float()
                                token_losses = F.cross_entropy(
                                    shift_logits.reshape(-1, shift_logits.size(-1)),
                                    shift_labels.reshape(-1),
                                    ignore_index=-100,
                                    reduction="none",
                                ).reshape(bsz, max_t - 1)
                                sample_nlls = token_losses.sum(dim=1).detach().cpu().tolist()

                            del input_ids_dev, attn_mask_dev, shift_labels, logits, shift_logits, token_losses
                            for (norm, ids), nll_val in zip(batch, sample_nlls):
                                n_scored = len(ids) - 1
                                if n_scored > 0 and math.isfinite(nll_val):
                                    mean_nll = min(nll_val / n_scored, 20.0)
                                    ppl = round(float(math.exp(mean_nll)), 2)
                                    slor = self._compute_slor(ids[1:], nll_val, n_scored)
                                    self._ppl_cache[norm] = (ppl, float(nll_val), int(n_scored), slor)
                                else:
                                    self._ppl_cache[norm] = (float("nan"), 0.0, 0, float("nan"))
                        except Exception as exc:
                            del input_ids_dev, attn_mask_dev, shift_labels, logits, shift_logits, token_losses
                            free_gpu_memory()
                            print(f"    [PPL Lỗi batch]: {exc}")
                            for norm, ids in batch:
                                try:
                                    t_tensor = torch.tensor([ids], dtype=torch.long)
                                    self._ppl_cache[norm] = self._score_single_sliding_window(t_tensor)
                                except Exception:
                                    self._ppl_cache[norm] = (float("nan"), 0.0, 0, float("nan"))
                        pbar.update(len(batch))

                    for norm, ids in long_items:
                        try:
                            t_tensor = torch.tensor([ids], dtype=torch.long)
                            self._ppl_cache[norm] = self._score_single_sliding_window(t_tensor)
                        except Exception as exc:
                            print(f"    [PPL Lỗi mẫu dài]: {exc}")
                            self._ppl_cache[norm] = (float("nan"), 0.0, 0, float("nan"))
                        pbar.update(1)

        return [
            self._ppl_cache.get(n, (float("nan"), 0.0, 0, float("nan"))) if n else (float("nan"), 0.0, 0, float("nan"))
            for n in norms
        ]

    def get_cached_batch(self, texts: List[str]) -> List[Tuple[float, float, int, float]]:
        """Tra cứu trực tiếp kết quả PPL/SLOR từ cache sau khi đã chạy batch tổng."""
        return [
            self._ppl_cache.get(n, (float("nan"), 0.0, 0, float("nan"))) if n else (float("nan"), 0.0, 0, float("nan"))
            for n in (_normalize_vietnamese_text(t) for t in texts)
        ]

    def load_shared_ppl_cache(
        self, cache: Optional[Dict[str, Tuple[float, float, int, float]]]
    ) -> None:
        """Nạp cache PPL/SLOR đã tính sẵn cho cùng mô hình và cùng chữ ký tập bài gốc."""
        if cache:
            self._ppl_cache.update(cache)

    def export_ppl_for_texts(
        self, texts: List[str]
    ) -> Dict[str, Tuple[float, float, int, float]]:
        """Xuất cache PPL/SLOR cho các văn bản dùng chung (ví dụ human_summary)."""
        exported: Dict[str, Tuple[float, float, int, float]] = {}
        for text in texts:
            norm = _normalize_vietnamese_text(text)
            if norm and norm in self._ppl_cache and norm not in exported:
                exported[norm] = self._ppl_cache[norm]
        return exported


# ==============================================================================
# 5. THỐNG KÊ HỌC THUẬT & TRỰC QUAN HÓA BIỂU ĐỒ (VISUALIZATION ENGINE 300 DPI)
# ==============================================================================

def _calc_stats(arr: List[float], digits: int = 2) -> Dict[str, Any]:
    """Tính Mean, Std, Median, Q25, Q75, IQR và chuỗi định dạng báo cáo (bỏ NaN)."""
    clean = [float(v) for v in arr if pd.notna(v) and not np.isinf(v)]
    if not clean:
        return {
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "n_valid": 0,
            "mean_std_str": "N/A",
            "median_iqr_str": "N/A",
        }

    m = float(np.mean(clean))
    s = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    med = float(np.median(clean))
    q25 = float(np.percentile(clean, 25))
    q75 = float(np.percentile(clean, 75))
    iqr = float(q75 - q25)

    return {
        "mean": round(m, digits),
        "std": round(s, digits),
        "median": round(med, digits),
        "q25": round(q25, digits),
        "q75": round(q75, digits),
        "iqr": round(iqr, digits),
        "n_valid": len(clean),
        "mean_std_str": f"{m:.{digits}f} ± {s:.{digits}f}",
        "median_iqr_str": f"{med:.{digits}f} [{q25:.{digits}f}–{q75:.{digits}f}]",
    }


def _annotate_bars(ax: Any, rects: Any, fmt: str = "{:.1f}", fontsize: int = 7) -> None:
    """Ghi nhãn giá trị trên đầu cột biểu đồ."""
    for rect in rects:
        height = rect.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(
                fmt.format(height),
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize,
                rotation=45,
            )


def _safe_median_iqr_arrays(
    df_summary: pd.DataFrame,
    med_col: str,
    q25_col: str,
    q75_col: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chuẩn bị mảng median và yerr [med-q25, q75-med] an toàn khi có giá trị thiếu/NaN."""
    n = len(df_summary)
    if med_col not in df_summary.columns:
        zeros = np.zeros(n, dtype=float)
        return zeros, np.vstack([zeros, zeros])

    med = pd.to_numeric(df_summary[med_col], errors="coerce").to_numpy(dtype=float)
    q25 = (
        pd.to_numeric(df_summary[q25_col], errors="coerce").to_numpy(dtype=float)
        if q25_col in df_summary.columns
        else med.copy()
    )
    q75 = (
        pd.to_numeric(df_summary[q75_col], errors="coerce").to_numpy(dtype=float)
        if q75_col in df_summary.columns
        else med.copy()
    )

    valid = np.isfinite(med)
    med_clean = np.where(valid, med, 0.0)
    q25_clean = np.where(valid & np.isfinite(q25), q25, med_clean)
    q75_clean = np.where(valid & np.isfinite(q75), q75, med_clean)

    low_err = np.maximum(0.0, med_clean - q25_clean)
    high_err = np.maximum(0.0, q75_clean - med_clean)
    return med_clean, np.vstack([low_err, high_err])


def generate_v3_visualizations(
    output_dir: Path,
    df_summary: pd.DataFrame,
) -> None:
    """Tạo 5 biểu đồ trực quan hóa đa chiều PNG chất lượng cao 300 DPI."""
    if df_summary.empty:
        return

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]

    candidates = df_summary["Candidate"].tolist()
    ind = np.arange(len(candidates))

    # --- BIỂU ĐỒ 1: ROUGE-Lsum (P/R/F1) & BERTScore (P/R/F1) vs Abstract Tham Chiếu ---
    df_ref = df_summary[df_summary["Candidate"] != "human_summary"].copy()
    if not df_ref.empty:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
        ref_cands = df_ref["Candidate"].tolist()
        rx = np.arange(len(ref_cands))
        bw = 0.25

        # Panel trái: ROUGE-Lsum (P / R / F1)
        ax_r = axes[0]
        r_p = df_ref.get("ROUGE-Lsum (P)", pd.Series(0.0, index=df_ref.index)).fillna(0).tolist()
        r_r = df_ref.get("ROUGE-Lsum (R)", pd.Series(0.0, index=df_ref.index)).fillna(0).tolist()
        r_f = df_ref.get("ROUGE-Lsum (F1)", pd.Series(0.0, index=df_ref.index)).fillna(0).tolist()
        rects_p = ax_r.bar(rx - bw, r_p, bw, label="Precision (P)", color="#3498db")
        rects_r = ax_r.bar(rx, r_r, bw, label="Recall (R)", color="#2ecc71")
        rects_f = ax_r.bar(rx + bw, r_f, bw, label="F1", color="#e67e22")
        _annotate_bars(ax_r, rects_f, fmt="{:.1f}", fontsize=6.5)
        ax_r.set_title("ROUGE-Lsum (P / R / F1) vs Reference Abstract", fontweight="bold", fontsize=11.5)
        ax_r.set_ylabel("Thang Điểm (%)", fontsize=10)
        ax_r.set_xticks(rx)
        ax_r.set_xticklabels(ref_cands, rotation=28, ha="right", fontsize=8.5)
        ax_r.set_ylim(0, max([*r_p, *r_r, *r_f, 10.0]) * 1.15)
        ax_r.legend(fontsize=8.5)
        ax_r.grid(axis="y", linestyle="--", alpha=0.5)

        # Panel phải: BERTScore (P / R / F1)
        ax_b = axes[1]
        b_p = df_ref.get("BERTScore-P", pd.Series(0.0, index=df_ref.index)).fillna(0).tolist()
        b_r = df_ref.get("BERTScore-R", pd.Series(0.0, index=df_ref.index)).fillna(0).tolist()
        b_f = df_ref.get("BERTScore-F1", pd.Series(0.0, index=df_ref.index)).fillna(0).tolist()
        ax_b.bar(rx - bw, b_p, bw, label="BERTScore-P", color="#2980b9")
        ax_b.bar(rx, b_r, bw, label="BERTScore-R", color="#27ae60")
        rects_bf = ax_b.bar(rx + bw, b_f, bw, label="BERTScore-F1", color="#d35400")
        _annotate_bars(ax_b, rects_bf, fmt="{:.1f}", fontsize=6.5)
        non_zero_b = [v for v in (*b_p, *b_r, *b_f) if v > 0]
        y_low_b = max(0.0, min(non_zero_b) - 4.0) if non_zero_b else 0.0
        y_high_b = min(105.0, max(non_zero_b) + 6.0) if non_zero_b else 100.5
        ax_b.set_title("BERTScore (P / R / F1) vs Reference Abstract", fontweight="bold", fontsize=11.5)
        ax_b.set_ylabel("Thang Điểm (%)", fontsize=10)
        ax_b.set_xticks(rx)
        ax_b.set_xticklabels(ref_cands, rotation=28, ha="right", fontsize=8.5)
        ax_b.set_ylim(y_low_b, max(y_high_b, 100.5))
        ax_b.legend(fontsize=8.5)
        ax_b.grid(axis="y", linestyle="--", alpha=0.5)

        fig.suptitle(
            "Tách Bạch Precision / Recall / F1 Để Kiểm Soát Thiên Vị Khớp Độ Dài (vs Abstract ~39 từ)",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(output_dir / "chart_v3_lexical_semantic_vs_abstract.png", bbox_inches="tight")
        plt.close(fig)

    # --- BIỂU ĐỒ 2: Extractiveness (Grusky Median+IQR), Novel 2-gram %, Source Semantic Alignment ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=300)

    ax_cov = axes[0, 0]
    cov_vals = df_summary["Extractive Coverage"].fillna(0).tolist() if "Extractive Coverage" in df_summary.columns else [0] * len(candidates)
    ax_cov.bar(ind, cov_vals, width=0.55, color="#2980b9")
    ax_cov.set_title("Extractive Coverage (Grusky 2018 — Mean)", fontweight="bold", fontsize=11)
    ax_cov.set_ylabel("Tỷ lệ (0–1)", fontsize=9)
    ax_cov.set_xticks(ind)
    ax_cov.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_cov.grid(axis="y", linestyle="--", alpha=0.5)

    ax_dens = axes[0, 1]
    dens_med, dens_yerr = _safe_median_iqr_arrays(
        df_summary,
        "Extractive Density (Median)",
        "Extractive Density (Q25)",
        "Extractive Density (Q75)",
    )
    rects_dens = ax_dens.bar(
        ind,
        dens_med,
        width=0.55,
        color="#8e44ad",
        yerr=dens_yerr,
        capsize=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#4a235a"},
    )
    nv_col = "Near-Verbatim %"
    if nv_col in df_summary.columns:
        nv_vals = df_summary[nv_col].fillna(0).tolist()
        for idx_bar, (rect, nv) in enumerate(zip(rects_dens, nv_vals)):
            if nv > 0:
                y_anchor = rect.get_height() + float(dens_yerr[1, idx_bar])
                ax_dens.annotate(
                    f"NV:{nv:.1f}%",
                    xy=(rect.get_x() + rect.get_width() / 2, y_anchor),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#7b241c",
                    fontweight="bold",
                )
    ax_dens.set_title("Extractive Density (Median [IQR] — Chống Ngoại Lai Lệch Phải)", fontweight="bold", fontsize=10.5)
    ax_dens.set_ylabel("Độ dài bình phương chuẩn hóa", fontsize=9)
    ax_dens.set_xticks(ind)
    ax_dens.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_dens.grid(axis="y", linestyle="--", alpha=0.5)

    ax_nov = axes[1, 0]
    nov_vals = df_summary["Novel 2-gram %"].fillna(0).tolist() if "Novel 2-gram %" in df_summary.columns else [0] * len(candidates)
    ax_nov.bar(ind, nov_vals, width=0.55, color="#27ae60")
    ax_nov.set_title("Tỷ Lệ Bigram Mới (Novel 2-gram %)", fontweight="bold", fontsize=11)
    ax_nov.set_ylabel("% (0–100)", fontsize=9)
    ax_nov.set_xticks(ind)
    ax_nov.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_nov.grid(axis="y", linestyle="--", alpha=0.5)

    ax_sa = axes[1, 1]
    sa_vals = df_summary["Source Sem Align"].fillna(0).tolist() if "Source Sem Align" in df_summary.columns else [0] * len(candidates)
    ax_sa.bar(ind, sa_vals, width=0.55, color="#16a085")
    ax_sa.set_title("Độ Bám Sát Ngữ Nghĩa Nguồn (Full-Doc Bi-Encoder)", fontweight="bold", fontsize=11)
    ax_sa.set_ylabel("Mean Max Cosine", fontsize=9)
    ax_sa.set_xticks(ind)
    ax_sa.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_sa.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle(
        "Chẩn Đoán Mức Độ Trích Xuất, Diễn Đạt Mới & Bám Sát Nguồn (Không Cắt Cụt Bài Gốc)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "chart_v3_extractiveness_source_alignment.png", bbox_inches="tight")
    plt.close(fig)

    # --- BIỂU ĐỒ 3: Compression Ratio, Diversity (Distinct & MATTR-25), Entities ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=300)

    ax_c = axes[0, 0]
    comp = df_summary["Compression Ratio"].fillna(0).tolist()
    rects_c = ax_c.bar(ind, comp, width=0.55, color="#9b59b6")
    if nv_col in df_summary.columns:
        for rect, nv in zip(rects_c, df_summary[nv_col].fillna(0).tolist()):
            if nv > 0:
                ax_c.annotate(
                    f"NV:{nv:.1f}%",
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#7b241c",
                )
    ax_c.set_title("Tỷ Lệ Nén W(cand) / W(src) & Cờ Near-Verbatim (CR >= 0.90)", fontweight="bold", fontsize=10.5)
    ax_c.set_ylabel("Ratio")
    ax_c.set_xticks(ind)
    ax_c.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_c.grid(axis="y", linestyle="--", alpha=0.5)

    ax_d = axes[0, 1]
    w = 0.25
    d1 = df_summary["Distinct-1"].fillna(0).tolist()
    d2 = df_summary["Distinct-2"].fillna(0).tolist()
    mattr = df_summary["MATTR-25"].fillna(0).tolist()
    ax_d.bar(ind - w, d1, w, label="Distinct-1 (cùng ngân sách)", color="#3498db")
    ax_d.bar(ind, d2, w, label="Distinct-2 (cùng ngân sách)", color="#2ecc71")
    ax_d.bar(ind + w, mattr, w, label="MATTR-25 (bất biến độ dài)", color="#f39c12")
    ax_d.set_title("Đa Dạng Từ Vựng (Distinct-1/2 & MATTR-25 Bất Biến Độ Dài)", fontweight="bold", fontsize=10.5)
    ax_d.set_ylim(0, 1.15)
    ax_d.set_xticks(ind)
    ax_d.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_d.legend(fontsize=8)
    ax_d.grid(axis="y", linestyle="--", alpha=0.5)

    ax_ed = axes[1, 0]
    ed = df_summary["Entity Density"].fillna(0).tolist()
    ax_ed.bar(ind, ed, width=0.55, color="#e67e22")
    ax_ed.set_title("Mật Độ Thực Thể Chuẩn Hóa (PhoNLP + Gộp Alias)", fontweight="bold", fontsize=11)
    ax_ed.set_ylabel("Canonical Entities / VnCoreNLP Tokens")
    ax_ed.set_xticks(ind)
    ax_ed.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_ed.grid(axis="y", linestyle="--", alpha=0.5)

    ax_ep = axes[1, 1]
    ep = df_summary["Entity Prec vs Src"].fillna(0).tolist()
    ax_ep.bar(ind, ep, width=0.55, color="#d35400")
    ax_ep.set_title("Entity Precision vs Source (PhoNLP + Chuẩn Hóa & Alias)", fontweight="bold", fontsize=10.5)
    ax_ep.set_ylabel("Grounded Canonical / Cand Canonical")
    ax_ep.set_ylim(0, 1.1)
    ax_ep.set_xticks(ind)
    ax_ep.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_ep.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_dir / "chart_v3_compression_diversity_entities.png", bbox_inches="tight")
    plt.close(fig)

    # --- BIỂU ĐỒ 4: SLOR & True Perplexity (Corpus PPL + Median [IQR]) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)

    ax1 = axes[0]
    slor_med, slor_yerr = _safe_median_iqr_arrays(
        df_summary,
        "SLOR (Median)",
        "SLOR (Q25)",
        "SLOR (Q75)",
    )
    ax1.bar(
        ind,
        slor_med,
        width=0.55,
        color="#1abc9c",
        yerr=slor_yerr,
        capsize=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#0e6251"},
    )
    ax1.set_title("SLOR (Median [IQR], Kann et al. 2018 — Cao hơn là mượt hơn)", fontweight="bold", fontsize=10.5)
    ax1.axhline(0.0, color="#7f8c8d", linewidth=0.8, linestyle=":")
    ax1.set_xticks(ind)
    ax1.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax1.set_ylabel("SLOR (NLL_uni - NLL_LM) / token")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    ax2 = axes[1]
    w_p = 0.35
    cppl = df_summary["Corpus PPL"].fillna(0).tolist()
    ppl_med, ppl_yerr = _safe_median_iqr_arrays(
        df_summary,
        "Perplexity (Median)",
        "Perplexity (Q25)",
        "Perplexity (Q75)",
    )
    ax2.bar(ind - w_p / 2, cppl, w_p, label="Corpus-level PPL", color="#c0392b")
    ax2.bar(
        ind + w_p / 2,
        ppl_med,
        w_p,
        label="Sample Median PPL [IQR]",
        color="#e74c3c",
        alpha=0.82,
        yerr=ppl_yerr,
        capsize=2.5,
        error_kw={"elinewidth": 0.9, "ecolor": "#78281f"},
    )
    ax2.set_title("True Perplexity (Corpus & Median [IQR] — Thấp hơn là tự nhiên hơn)", fontweight="bold", fontsize=10.5)
    ax2.set_xticks(ind)
    ax2.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax2.set_ylabel("Perplexity")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle(
        "Độ Trôi Chảy Ngữ Pháp: SLOR & True Perplexity (Lưu ý: Chỉ so sánh trong cùng ngân sách độ dài để tránh Nghịch lý Simpson)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "chart_v3_continuity_perplexity.png", bbox_inches="tight")
    plt.close(fig)

    # --- BIỂU ĐỒ 5: Chiến Lược Nén Văn Phong Điện Báo & Sụp Đổ 1 Câu Đơn ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=300)

    ax_ab = axes[0, 0]
    ab_vals = df_summary["Abbrev Count"].fillna(0).tolist() if "Abbrev Count" in df_summary.columns else [0] * len(candidates)
    rects_ab = ax_ab.bar(ind, ab_vals, width=0.55, color="#34495e")
    _annotate_bars(ax_ab, rects_ab, fmt="{:.2f}", fontsize=7)
    ax_ab.set_title("Tổng Số Viết Tắt Hành Chính/Địa Danh (Abbrev Count / Bài)", fontweight="bold", fontsize=10.5)
    ax_ab.set_ylabel("Mean Count")
    ax_ab.set_xticks(ind)
    ax_ab.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_ab.grid(axis="y", linestyle="--", alpha=0.5)

    ax_nab = axes[0, 1]
    nab_vals = df_summary["Novel Abbrev Count"].fillna(0).tolist() if "Novel Abbrev Count" in df_summary.columns else [0] * len(candidates)
    rects_nab = ax_nab.bar(ind, nab_vals, width=0.55, color="#c0392b")
    _annotate_bars(ax_nab, rects_nab, fmt="{:.2f}", fontsize=7)
    ax_nab.set_title("Viết Tắt Mới Để Tiết Kiệm Từ (Novel Abbrev Count / Bài)", fontweight="bold", fontsize=10.5)
    ax_nab.set_ylabel("Mean Count (Không có nguyên dạng trong nguồn)")
    ax_nab.set_xticks(ind)
    ax_nab.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_nab.grid(axis="y", linestyle="--", alpha=0.5)

    ax_sc = axes[1, 0]
    sc_vals = df_summary["Semicolon Count"].fillna(0).tolist() if "Semicolon Count" in df_summary.columns else [0] * len(candidates)
    rects_sc = ax_sc.bar(ind, sc_vals, width=0.55, color="#8e44ad")
    _annotate_bars(ax_sc, rects_sc, fmt="{:.2f}", fontsize=7)
    ax_sc.set_title("Tần Suất Dấu Chấm Phẩy ';' Nén Mệnh Đề (Semicolon Count)", fontweight="bold", fontsize=10.5)
    ax_sc.set_ylabel("Mean Count")
    ax_sc.set_xticks(ind)
    ax_sc.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_sc.grid(axis="y", linestyle="--", alpha=0.5)

    ax_ss = axes[1, 1]
    ss_vals = df_summary["Single-Sentence %"].fillna(0).tolist() if "Single-Sentence %" in df_summary.columns else [0] * len(candidates)
    scnt_vals = df_summary["Sentence Count"].fillna(0).tolist() if "Sentence Count" in df_summary.columns else [0] * len(candidates)
    rects_ss = ax_ss.bar(ind, ss_vals, width=0.55, color="#e67e22")
    for rect, ss_v, sc_v in zip(rects_ss, ss_vals, scnt_vals):
        ax_ss.annotate(
            f"{ss_v:.1f}%\n({sc_v:.1f} câu)",
            xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    ax_ss.set_title("Tỷ Lệ Sụp Đổ 1 Câu Đơn (%) & Số Câu Trung Bình", fontweight="bold", fontsize=10.5)
    ax_ss.set_ylabel("Single-Sentence %")
    ax_ss.set_ylim(0, max([*ss_vals, 10.0]) * 1.22)
    ax_ss.set_xticks(ind)
    ax_ss.set_xticklabels(candidates, rotation=25, ha="right", fontsize=8.5)
    ax_ss.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle(
        "Chẩn Đoán Chiến Lược Nén Văn Phong Điện Báo (Viết Tắt, Dấu ';', Tách Câu)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "chart_v3_telegraphic_compression.png", bbox_inches="tight")
    plt.close(fig)

    print(f"  [VISUALIZATION] Đã xuất 5 biểu đồ PNG 300 DPI tại: {output_dir}")


# ==============================================================================
# 6. PIPELINE ĐÁNH GIÁ CHÍNH V3 (RUN EVALUATION V3)
# ==============================================================================

def run_evaluation_v3(
    df: pd.DataFrame,
    prompt_cols: List[str],
    output_dir: Path,
    bert_model: str = "xlm-roberta-base",
    ppl_model: str = "VietAI/gpt-neo-1.3B-vietnamese-news",
    device: str = "cuda",
    vncorenlp_dir: Optional[str | Path] = None,
    phonlp_dir: Optional[str | Path] = None,
    bi_encoder_model: str = "bkai-foundation-models/vietnamese-bi-encoder",
    ner_batch_size: int = 32,
    bi_encoder_batch_size: int = 64,
    ppl_batch_size: int = 16,
    bert_batch_size: int = 32,
    ppl_max_tokens_per_batch: int = 4096,
    shared_caches: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Thực thi quy trình đánh giá chất lượng tóm tắt tiếng Việt đa chiều V3 theo 6 giai đoạn tối ưu VRAM."""
    missing_pkgs: List[str] = []
    for pkg_name in ("torch", "transformers", "phonlp", "rouge_score", "bert_score"):
        try:
            __import__(pkg_name)
        except ImportError:
            missing_pkgs.append(pkg_name)
    if missing_pkgs:
        raise RuntimeError(
            "Thiếu thư viện bắt buộc để chạy pipeline đánh giá V3: "
            + ", ".join(missing_pkgs)
            + ". Vui lòng cài đặt: pip install "
            + " ".join(missing_pkgs).replace("rouge_score", "rouge-score").replace("bert_score", "bert-score")
        )

    import torch
    from bert_score import BERTScorer
    from rouge_score import rouge_scorer

    t_pipeline_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    env_config = load_env_config()

    resolved_vncorenlp_dir = vncorenlp_dir or env_config.get("EVAL_VNCORENLP_DIR")
    resolved_phonlp_dir = phonlp_dir or env_config.get("EVAL_PHONLP_DIR")
    init_vncorenlp_segmenter(save_dir=resolved_vncorenlp_dir)

    all_candidates = ["human_summary"] + prompt_cols
    print(f"\n[EVALUATE V3] Bắt đầu đánh giá trên {len(df)} mẫu văn bản.")
    print(f"  + Danh sách Candidate ({len(all_candidates)}): {all_candidates}")

    def get_cand_col(c_name: str) -> str:
        return "summary" if c_name == "human_summary" else c_name

    active_candidates: List[str] = []
    cand_data: Dict[str, Dict[str, Any]] = {}
    cand_metrics: Dict[str, Dict[str, Any]] = {}

    for cand_name in all_candidates:
        cand_col = get_cand_col(cand_name)
        valid_mask = (
            df[cand_col].str.strip().ne("")
            & ~df[cand_col].str.startswith("ERROR:")
            & df["document"].str.strip().ne("")
        )
        valid_indices = df.index[valid_mask]
        candidates_text = df.loc[valid_mask, cand_col].tolist()
        sources_text = df.loc[valid_mask, "document"].tolist()
        refs_text = df.loc[valid_mask, "summary"].tolist()

        if not candidates_text:
            print(f"  - Không có mẫu hợp lệ cho '{cand_name}'. Bỏ qua.")
            continue

        active_candidates.append(cand_name)
        cand_data[cand_name] = {
            "valid_indices": valid_indices,
            "candidates_text": candidates_text,
            "sources_text": sources_text,
            "refs_text": refs_text,
            "n_samples": len(candidates_text),
        }
        cand_metrics[cand_name] = {}

    if not active_candidates:
        raise RuntimeError("Không có candidate nào có mẫu hợp lệ để đánh giá.")

    # --------------------------------------------------------------------------
    # STAGE 1: CPU — ROUGE, Extractiveness, Novelty, Compression, Diversity
    # --------------------------------------------------------------------------
    t_stage = time.perf_counter()
    print("\n[STAGE 1/5] Tính ROUGE, Extractiveness, Compression & Lexical Diversity (CPU + VnCoreNLP)...")
    preseg_tokenizer = PreSegmentedRougeTokenizer()
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL", "rougeLsum"],
        use_stemmer=False,
        tokenizer=preseg_tokenizer,
    )
    scorer_src = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=False,
        tokenizer=preseg_tokenizer,
    )
    scorer_syllable = rouge_scorer.RougeScorer(
        ["rougeL", "rougeLsum"],
        use_stemmer=False,
        tokenizer=UnicodeSyllableRougeTokenizer(),
    )

    src_positions_cache: Dict[str, Dict[str, List[int]]] = {}
    src_bigrams_cache: Dict[str, set[Tuple[str, ...]]] = {}
    src_wseg_cache: Dict[str, str] = {}
    src_tokens_cache: Dict[str, List[str]] = {}
    src_norm_cache: Dict[str, str] = {}
    ref_wseg_cache: Dict[str, str] = {}
    ref_sents_cache: Dict[str, str] = {}
    for cdata in cand_data.values():
        for src in cdata["sources_text"]:
            norm_src = _normalize_vietnamese_text(src)
            if norm_src and norm_src not in src_positions_cache:
                s_toks = segment_vietnamese_words(norm_src, lowercase=True)
                pos_map: Dict[str, List[int]] = {}
                for idx_tok, tok in enumerate(s_toks):
                    pos_map.setdefault(tok, []).append(idx_tok)
                src_positions_cache[norm_src] = pos_map
                src_bigrams_cache[norm_src] = (
                    set(_build_ngrams(s_toks, 2)) if len(s_toks) >= 2 else set()
                )
                src_wseg_cache[norm_src] = " ".join(segment_vietnamese_sentences_wseg(norm_src))
                src_tokens_cache[norm_src] = s_toks
                src_norm_cache[src] = norm_src
        for ref in cdata["refs_text"]:
            norm_ref = _normalize_vietnamese_text(ref)
            if norm_ref and norm_ref not in ref_wseg_cache:
                ref_wseg_cache[norm_ref] = "\n".join(segment_vietnamese_sentences_wseg(norm_ref))
                ref_sents_cache[norm_ref] = "\n".join(split_sentences_vietnamese(norm_ref))

    for cand_name in tqdm(active_candidates, desc="Stage 1 (CPU)", unit="cand"):
        cdata = cand_data[cand_name]
        candidates_text = cdata["candidates_text"]
        sources_text = cdata["sources_text"]
        refs_text = cdata["refs_text"]
        cm = cand_metrics[cand_name]

        r1_p, r1_r, r1_f1 = [], [], []
        r2_p, r2_r, r2_f1 = [], [], []
        rl_p, rl_r, rl_f1 = [], [], []
        rls_p, rls_r, rls_f1 = [], [], []
        rl_syl_f1, rls_syl_f1 = [], []

        for cand, ref in zip(candidates_text, refs_text):
            norm_ref = _normalize_vietnamese_text(ref)
            if cand_name == "human_summary" or not norm_ref:
                for lst in (
                    r1_p, r1_r, r1_f1, r2_p, r2_r, r2_f1,
                    rl_p, rl_r, rl_f1, rls_p, rls_r, rls_f1,
                    rl_syl_f1, rls_syl_f1,
                ):
                    lst.append(np.nan)
            else:
                ref_wseg_str = ref_wseg_cache.get(norm_ref, "")
                cand_wseg_str = "\n".join(segment_vietnamese_sentences_wseg(cand))
                sc = scorer.score(ref_wseg_str, cand_wseg_str)

                ref_sents_str = ref_sents_cache.get(norm_ref, "")
                cand_sents_str = "\n".join(split_sentences_vietnamese(cand))
                sc_syl = scorer_syllable.score(ref_sents_str, cand_sents_str)

                r1_p.append(sc["rouge1"].precision * 100.0)
                r1_r.append(sc["rouge1"].recall * 100.0)
                r1_f1.append(sc["rouge1"].fmeasure * 100.0)
                r2_p.append(sc["rouge2"].precision * 100.0)
                r2_r.append(sc["rouge2"].recall * 100.0)
                r2_f1.append(sc["rouge2"].fmeasure * 100.0)
                rl_p.append(sc["rougeL"].precision * 100.0)
                rl_r.append(sc["rougeL"].recall * 100.0)
                rl_f1.append(sc["rougeL"].fmeasure * 100.0)
                rls_p.append(sc["rougeLsum"].precision * 100.0)
                rls_r.append(sc["rougeLsum"].recall * 100.0)
                rls_f1.append(sc["rougeLsum"].fmeasure * 100.0)
                rl_syl_f1.append(sc_syl["rougeL"].fmeasure * 100.0)
                rls_syl_f1.append(sc_syl["rougeLsum"].fmeasure * 100.0)

        src_r1_list, src_r2_list, src_rl_list = [], [], []
        cov_list, frag_dens_list, novel2_list = [], [], []
        word_counts, comp_ratios = [], []
        dist1_list, dist2_list, mattr25_list = [], [], []
        sent_counts, abbrev_counts, novel_abbrev_counts, semicolon_counts = [], [], [], []

        for cand, src in zip(candidates_text, sources_text):
            norm_src = src_norm_cache.get(src) or _normalize_vietnamese_text(src)
            cand_wseg_flat = " ".join(segment_vietnamese_sentences_wseg(cand))
            sc_src = scorer_src.score(src_wseg_cache.get(norm_src, ""), cand_wseg_flat)
            src_r1_list.append(sc_src["rouge1"].fmeasure * 100.0)
            src_r2_list.append(sc_src["rouge2"].fmeasure * 100.0)
            src_rl_list.append(sc_src["rougeL"].fmeasure * 100.0)

            c_toks = segment_vietnamese_words(cand, lowercase=True)
            s_toks = src_tokens_cache.get(norm_src) or segment_vietnamese_words(norm_src, lowercase=True)
            pos_map = src_positions_cache.get(norm_src)
            src_bigrams = src_bigrams_cache.get(norm_src)
            cov, fdens = calculate_extractive_fragments(c_toks, s_toks, src_positions=pos_map)
            cov_list.append(cov)
            frag_dens_list.append(fdens)
            novel2_list.append(calculate_novel_ngrams(c_toks, s_toks, n=2, src_ngrams=src_bigrams))

            ratio, w_cand, _ = calculate_compression_metrics(cand, src)
            word_counts.append(w_cand)
            comp_ratios.append(ratio)

            dist1_list.append(calculate_distinct_ngrams(c_toks, 1))
            dist2_list.append(calculate_distinct_ngrams(c_toks, 2))
            mattr25_list.append(calculate_mattr(c_toks, window_size=25))

            sent_counts.append(len(split_sentences_vietnamese(cand)))
            abbr_cnt, novel_abbr_cnt, semi_cnt = calculate_telegraphic_metrics(cand, src, norm_src=norm_src)
            abbrev_counts.append(abbr_cnt)
            novel_abbrev_counts.append(novel_abbr_cnt)
            semicolon_counts.append(semi_cnt)

        cm.update({
            "r1_p": r1_p, "r1_r": r1_r, "r1_f1": r1_f1,
            "r2_p": r2_p, "r2_r": r2_r, "r2_f1": r2_f1,
            "rl_p": rl_p, "rl_r": rl_r, "rl_f1": rl_f1,
            "rls_p": rls_p, "rls_r": rls_r, "rls_f1": rls_f1,
            "rl_syl_f1": rl_syl_f1, "rls_syl_f1": rls_syl_f1,
            "src_r1_list": src_r1_list, "src_r2_list": src_r2_list, "src_rl_list": src_rl_list,
            "cov_list": cov_list, "frag_dens_list": frag_dens_list, "novel2_list": novel2_list,
            "word_counts": word_counts, "comp_ratios": comp_ratios,
            "dist1_list": dist1_list, "dist2_list": dist2_list, "mattr25_list": mattr25_list,
            "sent_counts": sent_counts,
            "abbrev_counts": abbrev_counts,
            "novel_abbrev_counts": novel_abbrev_counts,
            "semicolon_counts": semicolon_counts,
        })
    print(f"  [STAGE 1/5 Hoàn tất] Thời gian: {time.perf_counter() - t_stage:.2f}s")

    # --------------------------------------------------------------------------
    # STAGE 2: GPU — Entity Density & Entity Precision vs Source (PhoNLP Batched)
    # --------------------------------------------------------------------------
    t_stage = time.perf_counter()
    _reset_peak_vram()
    print("\n[STAGE 2/5] Tính Entity Density & Entity Precision vs Source (PhoNLP Batched + Alias Clustering)...")
    ner_evaluator = NERDensityEvaluator(
        phonlp_dir=resolved_phonlp_dir,
        device=device,
        batch_size=ner_batch_size,
    )
    all_sources_unique = list(dict.fromkeys(src for c in active_candidates for src in cand_data[c]["sources_text"]))
    all_cands_unique = list(dict.fromkeys(cand for c in active_candidates for cand in cand_data[c]["candidates_text"]))
    shared_texts = (
        list(dict.fromkeys([*all_sources_unique, *cand_data.get("human_summary", {}).get("candidates_text", [])]))
        if shared_caches is not None
        else []
    )
    if shared_caches is not None:
        ner_evaluator.load_shared_mentions(shared_caches.get("ner_mentions"))
        ner_evaluator.load_shared_cleanup_diagnostics(shared_caches.get("ner_cleanup_diag"))
    ner_evaluator.precompute_entities_batched(all_sources_unique, desc="PhoNLP NER (Source Docs)")
    ner_evaluator.precompute_entities_batched(all_cands_unique, desc="PhoNLP NER (Candidates)")
    if shared_caches is not None:
        shared_caches.setdefault("ner_mentions", {}).update(
            ner_evaluator.export_mentions_for_texts(shared_texts)
        )
        shared_caches.setdefault("ner_cleanup_diag", {}).update(
            ner_evaluator.export_cleanup_diagnostics_for_texts(shared_texts)
        )

    for cand_name in tqdm(active_candidates, desc="Stage 2 (NER Metrics)", unit="cand"):
        cdata = cand_data[cand_name]
        ent_dens_list, ent_dens_raw_list, ent_prec_list = [], [], []
        ent_clusters_list, ent_unmatched_list, ent_cleanup_diag_list = [], [], []
        for cand, src in zip(cdata["candidates_text"], cdata["sources_text"]):
            eres = ner_evaluator.calculate_entity_metrics_detailed(cand, src)
            ent_dens_list.append(eres["density"])
            ent_dens_raw_list.append(eres["density_raw"])
            ent_prec_list.append(eres["precision"])
            ent_clusters_list.append(eres["entity_clusters"])
            ent_unmatched_list.append(eres["unmatched_entities"])
            ent_cleanup_diag_list.append(eres["ner_cleanup_diagnostics"])
        cand_metrics[cand_name]["ent_dens_list"] = ent_dens_list
        cand_metrics[cand_name]["ent_dens_raw_list"] = ent_dens_raw_list
        cand_metrics[cand_name]["ent_prec_list"] = ent_prec_list
        cand_metrics[cand_name]["ent_clusters_list"] = ent_clusters_list
        cand_metrics[cand_name]["ent_unmatched_list"] = ent_unmatched_list
        cand_metrics[cand_name]["ent_cleanup_diag_list"] = ent_cleanup_diag_list

    peak_vram = _get_peak_vram_gb()
    del ner_evaluator
    free_gpu_memory()
    print(
        f"  [STAGE 2/5 Hoàn tất] Thời gian: {time.perf_counter() - t_stage:.2f}s"
        + (f" | VRAM đỉnh: {peak_vram:.2f} GB" if peak_vram is not None else "")
    )

    # --------------------------------------------------------------------------
    # STAGE 3: GPU — Bi-Encoder (Adjacent Sim & Full-Doc Source Alignment)
    # --------------------------------------------------------------------------
    t_stage = time.perf_counter()
    _reset_peak_vram()
    print("\n[STAGE 3/5] Tính Adjacent-Sentence Sim & Source Semantic Alignment (Bi-Encoder Batched)...")
    sem_evaluator = SentenceSemanticEvaluator(
        model_name=bi_encoder_model,
        device=device,
        batch_size=bi_encoder_batch_size,
    )
    if shared_caches is not None:
        sem_evaluator.load_shared_cpu_embeddings(shared_caches.get("sent_embs_cpu"), shared_texts)
    sem_evaluator.precompute_sentence_embeddings(
        all_sources_unique + all_cands_unique,
        desc="Bi-Encoder (All Sentences)",
    )
    if shared_caches is not None:
        shared_caches.setdefault("sent_embs_cpu", {}).update(
            sem_evaluator.export_cpu_embeddings_for_texts(shared_texts)
        )

    for cand_name in tqdm(active_candidates, desc="Stage 3 (Bi-Encoder Metrics)", unit="cand"):
        cdata = cand_data[cand_name]
        adj_sim_list, src_align_list = [], []
        single_sent_count = 0
        for cand, src in zip(cdata["candidates_text"], cdata["sources_text"]):
            ssim, n_sents, salign = sem_evaluator.calculate_metrics_pair(cand, src)
            if n_sents <= 1:
                single_sent_count += 1
            adj_sim_list.append(ssim)
            src_align_list.append(salign)
        cand_metrics[cand_name]["adj_sim_list"] = adj_sim_list
        cand_metrics[cand_name]["src_align_list"] = src_align_list
        cand_metrics[cand_name]["single_sent_count"] = single_sent_count

    peak_vram = _get_peak_vram_gb()
    del sem_evaluator
    free_gpu_memory()
    print(
        f"  [STAGE 3/5 Hoàn tất] Thời gian: {time.perf_counter() - t_stage:.2f}s"
        + (f" | VRAM đỉnh: {peak_vram:.2f} GB" if peak_vram is not None else "")
    )

    # --------------------------------------------------------------------------
    # STAGE 4: GPU — True Perplexity & SLOR (Causal LM Dynamic Batched + Sliding-Window)
    # --------------------------------------------------------------------------
    t_stage = time.perf_counter()
    _reset_peak_vram()
    print("\n[STAGE 4/5] Tính True Perplexity & SLOR (Causal LM FP32 + Autocast Batched)...")
    ppl_evaluator = CausalPerplexityEvaluator(
        model_name=ppl_model,
        device=device,
        batch_size=ppl_batch_size,
        max_tokens_per_batch=ppl_max_tokens_per_batch,
    )
    ppl_evaluator.fit_unigram_distribution(df["document"].tolist(), alpha=1.0)
    ppl_sig_key = (ppl_model, ppl_evaluator._corpus_signature)
    if shared_caches is not None:
        ppl_evaluator.load_shared_ppl_cache(
            shared_caches.get("ppl_by_sig", {}).get(ppl_sig_key)
        )
    ppl_evaluator.calculate_ppl_batch(all_cands_unique, desc="PPL/SLOR (All Candidates)")
    if shared_caches is not None and "human_summary" in cand_data:
        shared_caches.setdefault("ppl_by_sig", {}).setdefault(ppl_sig_key, {}).update(
            ppl_evaluator.export_ppl_for_texts(cand_data["human_summary"]["candidates_text"])
        )

    for cand_name in active_candidates:
        cdata = cand_data[cand_name]
        ppl_results = ppl_evaluator.get_cached_batch(cdata["candidates_text"])
        ppl_list = []
        slor_list = []
        total_cand_nll = 0.0
        total_cand_tokens = 0
        for ppl_val, nll_val, n_scored, slor_val in ppl_results:
            ppl_list.append(ppl_val)
            slor_list.append(slor_val)
            if n_scored > 0 and math.isfinite(nll_val):
                total_cand_nll += nll_val
                total_cand_tokens += n_scored

        corpus_ppl = (
            round(float(math.exp(min(total_cand_nll / total_cand_tokens, 20.0))), 2)
            if total_cand_tokens > 0 and math.isfinite(total_cand_nll)
            else None
        )
        cand_metrics[cand_name]["ppl_list"] = ppl_list
        cand_metrics[cand_name]["slor_list"] = slor_list
        cand_metrics[cand_name]["corpus_ppl"] = corpus_ppl
        cand_metrics[cand_name]["total_cand_tokens"] = total_cand_tokens

    peak_vram = _get_peak_vram_gb()
    del ppl_evaluator
    free_gpu_memory()
    print(
        f"  [STAGE 4/5 Hoàn tất] Thời gian: {time.perf_counter() - t_stage:.2f}s"
        + (f" | VRAM đỉnh: {peak_vram:.2f} GB" if peak_vram is not None else "")
    )

    # --------------------------------------------------------------------------
    # STAGE 5: GPU — BERTScore vs Reference Abstract (Single-Pass FP32 Deduplicated)
    # --------------------------------------------------------------------------
    t_stage = time.perf_counter()
    _reset_peak_vram()
    print("\n[STAGE 5/5] Tính BERTScore vs Reference Abstract (BERTScorer single-pass FP32)...")
    resolved_bert_device = "cuda" if torch.cuda.is_available() and device == "cuda" else "cpu"
    non_human_cands = [c for c in active_candidates if c != "human_summary"]
    bert_scorer = (
        BERTScorer(
            model_type=bert_model,
            device=resolved_bert_device,
            batch_size=bert_batch_size,
        )
        if non_human_cands
        else None
    )

    for cand_name in active_candidates:
        n_samples = cand_data[cand_name]["n_samples"]
        cand_metrics[cand_name]["bert_p"] = [np.nan] * n_samples
        cand_metrics[cand_name]["bert_r"] = [np.nan] * n_samples
        cand_metrics[cand_name]["bert_f1"] = [np.nan] * n_samples

    if bert_scorer is not None:
        all_bert_meta: List[Tuple[str, int]] = []
        all_bert_cands: List[str] = []
        all_bert_refs: List[str] = []

        for cand_name in non_human_cands:
            cdata = cand_data[cand_name]
            for orig_pos, (cand_txt, ref_txt) in enumerate(
                zip(cdata["candidates_text"], cdata["refs_text"])
            ):
                if str(ref_txt).strip():
                    all_bert_meta.append((cand_name, orig_pos))
                    all_bert_cands.append(cand_txt)
                    all_bert_refs.append(ref_txt)

        if all_bert_cands:
            try:
                P, R, F1 = bert_scorer.score(
                    all_bert_cands,
                    all_bert_refs,
                    verbose=False,
                    batch_size=bert_batch_size,
                )
                p_vals = (P * 100.0).detach().cpu().tolist()
                r_vals = (R * 100.0).detach().cpu().tolist()
                f1_vals = (F1 * 100.0).detach().cpu().tolist()
                for (cand_name, orig_pos), p_v, r_v, f1_v in zip(
                    all_bert_meta, p_vals, r_vals, f1_vals
                ):
                    cand_metrics[cand_name]["bert_p"][orig_pos] = float(p_v)
                    cand_metrics[cand_name]["bert_r"][orig_pos] = float(r_v)
                    cand_metrics[cand_name]["bert_f1"][orig_pos] = float(f1_v)
            except Exception as exc:
                print(f"    [BERTScore Lỗi single-pass, chuyển fallback từng candidate]: {exc}")
                free_gpu_memory()
                for cand_name in tqdm(non_human_cands, desc="Stage 5 (BERTScore fallback)", unit="cand"):
                    cdata = cand_data[cand_name]
                    valid_ref_idx = [
                        idx for idx, ref in enumerate(cdata["refs_text"]) if str(ref).strip()
                    ]
                    if not valid_ref_idx:
                        continue
                    try:
                        sub_cands = [cdata["candidates_text"][i] for i in valid_ref_idx]
                        sub_refs = [cdata["refs_text"][i] for i in valid_ref_idx]
                        P, R, F1 = bert_scorer.score(
                            sub_cands,
                            sub_refs,
                            verbose=False,
                            batch_size=bert_batch_size,
                        )
                        p_vals = (P * 100.0).detach().cpu().tolist()
                        r_vals = (R * 100.0).detach().cpu().tolist()
                        f1_vals = (F1 * 100.0).detach().cpu().tolist()
                        for orig_pos, p_v, r_v, f1_v in zip(valid_ref_idx, p_vals, r_vals, f1_vals):
                            cand_metrics[cand_name]["bert_p"][orig_pos] = float(p_v)
                            cand_metrics[cand_name]["bert_r"][orig_pos] = float(r_v)
                            cand_metrics[cand_name]["bert_f1"][orig_pos] = float(f1_v)
                    except Exception as sub_exc:
                        print(f"    [BERTScore Lỗi - {cand_name}]: {sub_exc}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    peak_vram = _get_peak_vram_gb()
    if bert_scorer is not None:
        del bert_scorer
    free_gpu_memory()
    print(
        f"  [STAGE 5/5 Hoàn tất] Thời gian: {time.perf_counter() - t_stage:.2f}s"
        + (f" | VRAM đỉnh: {peak_vram:.2f} GB" if peak_vram is not None else "")
    )

    # --------------------------------------------------------------------------
    # STAGE 6: Tổng hợp bảng thống kê, xuất CSV/JSON & vẽ 5 biểu đồ 300 DPI
    # --------------------------------------------------------------------------
    t_stage = time.perf_counter()
    print("\n[STAGE 6] Tổng hợp bảng thống kê, xuất file báo cáo & vẽ biểu đồ...")
    academic_records: List[Dict[str, Any]] = []
    median_iqr_records: List[Dict[str, Any]] = []
    numeric_records: List[Dict[str, Any]] = []
    summary_json_dict: Dict[str, Any] = {}

    for cand_name in active_candidates:
        cdata = cand_data[cand_name]
        cm = cand_metrics[cand_name]
        n_samples = cdata["n_samples"]
        single_sent_count = cm["single_sent_count"]
        corpus_ppl = cm["corpus_ppl"]
        total_cand_tokens = cm["total_cand_tokens"]

        st = {
            "ROUGE-1_P": _calc_stats(cm["r1_p"], 2),
            "ROUGE-1_R": _calc_stats(cm["r1_r"], 2),
            "ROUGE-1": _calc_stats(cm["r1_f1"], 2),
            "ROUGE-2_P": _calc_stats(cm["r2_p"], 2),
            "ROUGE-2_R": _calc_stats(cm["r2_r"], 2),
            "ROUGE-2": _calc_stats(cm["r2_f1"], 2),
            "ROUGE-L_P": _calc_stats(cm["rl_p"], 2),
            "ROUGE-L_R": _calc_stats(cm["rl_r"], 2),
            "ROUGE-L": _calc_stats(cm["rl_f1"], 2),
            "ROUGE-Lsum_P": _calc_stats(cm["rls_p"], 2),
            "ROUGE-Lsum_R": _calc_stats(cm["rls_r"], 2),
            "ROUGE-Lsum": _calc_stats(cm["rls_f1"], 2),
            "ROUGE-L_Syllable": _calc_stats(cm["rl_syl_f1"], 2),
            "ROUGE-Lsum_Syllable": _calc_stats(cm["rls_syl_f1"], 2),
            "BERTScore-P": _calc_stats(cm["bert_p"], 2),
            "BERTScore-R": _calc_stats(cm["bert_r"], 2),
            "BERTScore-F1": _calc_stats(cm["bert_f1"], 2),
            "Extractive_Coverage": _calc_stats(cm["cov_list"], 3),
            "Extractive_Density": _calc_stats(cm["frag_dens_list"], 3),
            "Novel_2gram_Pct": _calc_stats(cm["novel2_list"], 2),
            "Source_Sem_Align": _calc_stats(cm["src_align_list"], 3),
            "Word_Count": _calc_stats(cm["word_counts"], 2),
            "Compression_Ratio": _calc_stats(cm["comp_ratios"], 3),
            "Distinct-1": _calc_stats(cm["dist1_list"], 3),
            "Distinct-2": _calc_stats(cm["dist2_list"], 3),
            "MATTR-25": _calc_stats(cm["mattr25_list"], 3),
            "Sentence_Count": _calc_stats(cm["sent_counts"], 2),
            "Abbrev_Count": _calc_stats(cm["abbrev_counts"], 2),
            "Novel_Abbrev_Count": _calc_stats(cm["novel_abbrev_counts"], 2),
            "Semicolon_Count": _calc_stats(cm["semicolon_counts"], 2),
            "Entity_Density": _calc_stats(cm["ent_dens_list"], 3),
            "Entity_Density_Raw": _calc_stats(cm["ent_dens_raw_list"], 3),
            "Entity_Precision_Src": _calc_stats(cm["ent_prec_list"], 3),
            "Adjacent_Sent_Sim": _calc_stats(cm["adj_sim_list"], 3),
            "Perplexity": _calc_stats(cm["ppl_list"], 2),
            "SLOR": _calc_stats(cm["slor_list"], 3),
            "Src_ROUGE-1": _calc_stats(cm["src_r1_list"], 2),
            "Src_ROUGE-2": _calc_stats(cm["src_r2_list"], 2),
            "Src_ROUGE-L": _calc_stats(cm["src_rl_list"], 2),
        }
        single_sent_pct = round(100.0 * single_sent_count / n_samples, 2) if n_samples else 0.0
        near_verbatim_count = sum(
            1 for r in cm["comp_ratios"] if pd.notna(r) and float(r) >= 0.90
        )
        near_verbatim_pct = round(100.0 * near_verbatim_count / n_samples, 2) if n_samples else 0.0

        academic_records.append({
            "Candidate": cand_name,
            "Số mẫu": n_samples,
            "ROUGE-1 (F1)": st["ROUGE-1"]["mean_std_str"],
            "ROUGE-2 (F1)": st["ROUGE-2"]["mean_std_str"],
            "ROUGE-L (F1)": st["ROUGE-L"]["mean_std_str"],
            "ROUGE-Lsum (P)": st["ROUGE-Lsum_P"]["mean_std_str"],
            "ROUGE-Lsum (R)": st["ROUGE-Lsum_R"]["mean_std_str"],
            "ROUGE-Lsum (F1)": st["ROUGE-Lsum"]["mean_std_str"],
            "ROUGE-L Syllable": st["ROUGE-L_Syllable"]["mean_std_str"],
            "ROUGE-Lsum Syllable": st["ROUGE-Lsum_Syllable"]["mean_std_str"],
            "BERTScore-P": st["BERTScore-P"]["mean_std_str"],
            "BERTScore-R": st["BERTScore-R"]["mean_std_str"],
            "BERTScore-F1": st["BERTScore-F1"]["mean_std_str"],
            "Extractive Coverage": st["Extractive_Coverage"]["mean_std_str"],
            "Extractive Density": st["Extractive_Density"]["mean_std_str"],
            "Density (Frag) Median [IQR]": st["Extractive_Density"]["median_iqr_str"],
            "Novel 2-gram %": st["Novel_2gram_Pct"]["mean_std_str"],
            "Near-Verbatim % (CR>=0.9)": f"{near_verbatim_pct:.2f}% ({near_verbatim_count}/{n_samples})",
            "Source Sem Align": st["Source_Sem_Align"]["mean_std_str"],
            "Word Count (W)": st["Word_Count"]["mean_std_str"],
            "Compression Ratio": st["Compression_Ratio"]["mean_std_str"],
            "Distinct-1": st["Distinct-1"]["mean_std_str"],
            "Distinct-2": st["Distinct-2"]["mean_std_str"],
            "MATTR-25": st["MATTR-25"]["mean_std_str"],
            "Sentence Count": st["Sentence_Count"]["mean_std_str"],
            "Single-Sentence %": f"{single_sent_pct:.2f}% ({single_sent_count}/{n_samples})",
            "Abbrev Count": st["Abbrev_Count"]["mean_std_str"],
            "Novel Abbrev Count": st["Novel_Abbrev_Count"]["mean_std_str"],
            "Semicolon Count": st["Semicolon_Count"]["mean_std_str"],
            "Entity Density": st["Entity_Density"]["mean_std_str"],
            "Entity Prec vs Src": st["Entity_Precision_Src"]["mean_std_str"],
            "SLOR (Mean±Std)": st["SLOR"]["mean_std_str"],
            "SLOR Median [IQR]": st["SLOR"]["median_iqr_str"],
            "Perplexity (Mean±Std)": st["Perplexity"]["mean_std_str"],
            "Corpus PPL": f"{corpus_ppl:.2f}" if corpus_ppl is not None else "N/A",
            "PPL Median [IQR]": st["Perplexity"]["median_iqr_str"],
        })

        median_iqr_records.append({
            "Candidate": cand_name,
            "Số mẫu": n_samples,
            "ROUGE-1 (F1)": st["ROUGE-1"]["median_iqr_str"],
            "ROUGE-2 (F1)": st["ROUGE-2"]["median_iqr_str"],
            "ROUGE-L (F1)": st["ROUGE-L"]["median_iqr_str"],
            "ROUGE-Lsum (P)": st["ROUGE-Lsum_P"]["median_iqr_str"],
            "ROUGE-Lsum (R)": st["ROUGE-Lsum_R"]["median_iqr_str"],
            "ROUGE-Lsum (F1)": st["ROUGE-Lsum"]["median_iqr_str"],
            "ROUGE-L Syllable": st["ROUGE-L_Syllable"]["median_iqr_str"],
            "ROUGE-Lsum Syllable": st["ROUGE-Lsum_Syllable"]["median_iqr_str"],
            "BERTScore-P": st["BERTScore-P"]["median_iqr_str"],
            "BERTScore-R": st["BERTScore-R"]["median_iqr_str"],
            "BERTScore-F1": st["BERTScore-F1"]["median_iqr_str"],
            "Extractive Coverage": st["Extractive_Coverage"]["median_iqr_str"],
            "Extractive Density": st["Extractive_Density"]["median_iqr_str"],
            "Novel 2-gram %": st["Novel_2gram_Pct"]["median_iqr_str"],
            "Near-Verbatim % (CR>=0.9)": f"{near_verbatim_pct:.2f}% ({near_verbatim_count}/{n_samples})",
            "Source Sem Align": st["Source_Sem_Align"]["median_iqr_str"],
            "Word Count (W)": st["Word_Count"]["median_iqr_str"],
            "Compression Ratio": st["Compression_Ratio"]["median_iqr_str"],
            "Distinct-1": st["Distinct-1"]["median_iqr_str"],
            "Distinct-2": st["Distinct-2"]["median_iqr_str"],
            "MATTR-25": st["MATTR-25"]["median_iqr_str"],
            "Sentence Count": st["Sentence_Count"]["median_iqr_str"],
            "Single-Sentence %": f"{single_sent_pct:.2f}% ({single_sent_count}/{n_samples})",
            "Abbrev Count": st["Abbrev_Count"]["median_iqr_str"],
            "Novel Abbrev Count": st["Novel_Abbrev_Count"]["median_iqr_str"],
            "Semicolon Count": st["Semicolon_Count"]["median_iqr_str"],
            "Entity Density": st["Entity_Density"]["median_iqr_str"],
            "Entity Prec vs Src": st["Entity_Precision_Src"]["median_iqr_str"],
            "SLOR (Median [IQR])": st["SLOR"]["median_iqr_str"],
            "Perplexity (Median [IQR])": st["Perplexity"]["median_iqr_str"],
            "Corpus PPL": f"{corpus_ppl:.2f}" if corpus_ppl is not None else "N/A",
        })

        numeric_records.append({
            "Candidate": cand_name,
            "Số mẫu": n_samples,
            "ROUGE-1 (F1)": st["ROUGE-1"]["mean"],
            "ROUGE-2 (F1)": st["ROUGE-2"]["mean"],
            "ROUGE-L (F1)": st["ROUGE-L"]["mean"],
            "ROUGE-Lsum (P)": st["ROUGE-Lsum_P"]["mean"],
            "ROUGE-Lsum (R)": st["ROUGE-Lsum_R"]["mean"],
            "ROUGE-Lsum (F1)": st["ROUGE-Lsum"]["mean"],
            "ROUGE-L Syllable": st["ROUGE-L_Syllable"]["mean"],
            "ROUGE-Lsum Syllable": st["ROUGE-Lsum_Syllable"]["mean"],
            "BERTScore-P": st["BERTScore-P"]["mean"],
            "BERTScore-R": st["BERTScore-R"]["mean"],
            "BERTScore-F1": st["BERTScore-F1"]["mean"],
            "Extractive Coverage": st["Extractive_Coverage"]["mean"],
            "Extractive Density": st["Extractive_Density"]["mean"],
            "Extractive Density (Median)": st["Extractive_Density"]["median"],
            "Extractive Density (Q25)": st["Extractive_Density"]["q25"],
            "Extractive Density (Q75)": st["Extractive_Density"]["q75"],
            "Novel 2-gram %": st["Novel_2gram_Pct"]["mean"],
            "Near-Verbatim %": near_verbatim_pct,
            "Source Sem Align": st["Source_Sem_Align"]["mean"],
            "Word Count (W)": st["Word_Count"]["mean"],
            "Compression Ratio": st["Compression_Ratio"]["mean"],
            "Distinct-1": st["Distinct-1"]["mean"],
            "Distinct-2": st["Distinct-2"]["mean"],
            "MATTR-25": st["MATTR-25"]["mean"],
            "Sentence Count": st["Sentence_Count"]["mean"],
            "Single-Sentence %": single_sent_pct,
            "Abbrev Count": st["Abbrev_Count"]["mean"],
            "Novel Abbrev Count": st["Novel_Abbrev_Count"]["mean"],
            "Semicolon Count": st["Semicolon_Count"]["mean"],
            "Entity Density": st["Entity_Density"]["mean"],
            "Entity Prec vs Src": st["Entity_Precision_Src"]["mean"],
            "SLOR (Mean)": st["SLOR"]["mean"],
            "SLOR (Median)": st["SLOR"]["median"],
            "SLOR (Q25)": st["SLOR"]["q25"],
            "SLOR (Q75)": st["SLOR"]["q75"],
            "Perplexity (Mean)": st["Perplexity"]["mean"],
            "Perplexity (Median)": st["Perplexity"]["median"],
            "Perplexity (Q25)": st["Perplexity"]["q25"],
            "Perplexity (Q75)": st["Perplexity"]["q75"],
            "Corpus PPL": corpus_ppl,
        })

        _diag_keys = {"Src_ROUGE-1", "Src_ROUGE-2", "Src_ROUGE-L", "Adjacent_Sent_Sim", "Entity_Density_Raw"}
        summary_json_dict[cand_name] = {
            "sample_count": n_samples,
            "single_sentence_count": single_sent_count,
            "single_sentence_pct": single_sent_pct,
            "near_verbatim_count": near_verbatim_count,
            "near_verbatim_pct": near_verbatim_pct,
            "corpus_ppl": corpus_ppl,
            "corpus_ppl_scored_tokens": total_cand_tokens,
            "metrics": {
                k: {kk: vv for kk, vv in v.items() if kk not in {"mean_std_str", "median_iqr_str"}}
                for k, v in st.items()
                if k not in _diag_keys
            },
            "diagnostic_archive": {
                dk: {kk: vv for kk, vv in st[dk].items() if kk not in {"mean_std_str", "median_iqr_str"}}
                for dk in ("Src_ROUGE-1", "Src_ROUGE-2", "Src_ROUGE-L", "Adjacent_Sent_Sim", "Entity_Density_Raw")
            },
        }

    # Xuất các bảng tổng hợp
    df_summary_academic = pd.DataFrame(academic_records)
    summary_csv = output_dir / "evaluation_summary_v3.csv"
    df_summary_academic.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    df_summary_median = pd.DataFrame(median_iqr_records)
    summary_median_csv = output_dir / "evaluation_summary_median_iqr_v3.csv"
    df_summary_median.to_csv(summary_median_csv, index=False, encoding="utf-8-sig")

    df_summary_numeric = pd.DataFrame(numeric_records)
    summary_numeric_csv = output_dir / "evaluation_summary_numeric_v3.csv"
    df_summary_numeric.to_csv(summary_numeric_csv, index=False, encoding="utf-8-sig")

    summary_json_path = output_dir / "evaluation_summary_v3.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_json_dict, f, ensure_ascii=False, indent=2)

    # Xuất bảng chi tiết từng mẫu (tra cứu O(1) theo pos_lookup thay vì .loc trên DataFrame lớn)
    flat_rows: List[Dict[str, Any]] = []
    json_articles: List[Dict[str, Any]] = []
    pos_lookup: Dict[str, Dict[Any, int]] = {
        cand_name: {idx: pos for pos, idx in enumerate(cand_data[cand_name]["valid_indices"])}
        for cand_name in active_candidates
    }

    def _get_val(cm: Dict[str, Any], pos: int, key: str, digits: int = 2) -> Optional[float]:
        arr = cm.get(key)
        if arr is not None and pos < len(arr):
            val = arr[pos]
            if pd.notna(val):
                return round(float(val), digits)
        return None

    def _get_int_val(cm: Dict[str, Any], pos: int, key: str) -> Optional[int]:
        arr = cm.get(key)
        if arr is not None and pos < len(arr):
            val = arr[pos]
            if pd.notna(val):
                return int(round(float(val)))
        return None

    for row_idx, orig_row in df.iterrows():
        item_id = str(orig_row.get("id", row_idx))
        title = str(orig_row.get("title", ""))
        document = str(orig_row.get("document", ""))
        article_summaries: List[Dict[str, Any]] = []

        if document.strip():
            for cand_name in active_candidates:
                pos = pos_lookup[cand_name].get(row_idx)
                if pos is None:
                    continue
                cand_col = get_cand_col(cand_name)
                summary_text = str(orig_row.get(cand_col, "")).strip()
                if not summary_text or summary_text.startswith("ERROR:"):
                    continue

                cm = cand_metrics[cand_name]
                p_display_name = "human" if cand_name == "human_summary" else cand_name
                scores_dict: Dict[str, Any] = {
                    "ROUGE-1_P": _get_val(cm, pos, "r1_p", 2),
                    "ROUGE-1_R": _get_val(cm, pos, "r1_r", 2),
                    "ROUGE-1": _get_val(cm, pos, "r1_f1", 2),
                    "ROUGE-2_P": _get_val(cm, pos, "r2_p", 2),
                    "ROUGE-2_R": _get_val(cm, pos, "r2_r", 2),
                    "ROUGE-2": _get_val(cm, pos, "r2_f1", 2),
                    "ROUGE-L_P": _get_val(cm, pos, "rl_p", 2),
                    "ROUGE-L_R": _get_val(cm, pos, "rl_r", 2),
                    "ROUGE-L": _get_val(cm, pos, "rl_f1", 2),
                    "ROUGE-Lsum_P": _get_val(cm, pos, "rls_p", 2),
                    "ROUGE-Lsum_R": _get_val(cm, pos, "rls_r", 2),
                    "ROUGE-Lsum": _get_val(cm, pos, "rls_f1", 2),
                    "ROUGE-L_Syllable": _get_val(cm, pos, "rl_syl_f1", 2),
                    "ROUGE-Lsum_Syllable": _get_val(cm, pos, "rls_syl_f1", 2),
                    "BERTScore-P": _get_val(cm, pos, "bert_p", 2),
                    "BERTScore-R": _get_val(cm, pos, "bert_r", 2),
                    "BERTScore-F1": _get_val(cm, pos, "bert_f1", 2),
                    "Extractive_Coverage": _get_val(cm, pos, "cov_list", 3),
                    "Extractive_Density": _get_val(cm, pos, "frag_dens_list", 3),
                    "Novel_2gram_Pct": _get_val(cm, pos, "novel2_list", 2),
                    "Source_Sem_Align": _get_val(cm, pos, "src_align_list", 3),
                    "Word_Count": _get_int_val(cm, pos, "word_counts"),
                    "Compression_Ratio": _get_val(cm, pos, "comp_ratios", 3),
                    "Distinct-1": _get_val(cm, pos, "dist1_list", 3),
                    "Distinct-2": _get_val(cm, pos, "dist2_list", 3),
                    "MATTR-25": _get_val(cm, pos, "mattr25_list", 3),
                    "Entity_Density": _get_val(cm, pos, "ent_dens_list", 3),
                    "Entity_Density_Raw": _get_val(cm, pos, "ent_dens_raw_list", 3),
                    "Entity_Precision_Src": _get_val(cm, pos, "ent_prec_list", 3),
                    "Adjacent_Sent_Sim": _get_val(cm, pos, "adj_sim_list", 3),
                    "Perplexity": _get_val(cm, pos, "ppl_list", 2),
                    "SLOR": _get_val(cm, pos, "slor_list", 4),
                    "Sentence_Count": _get_int_val(cm, pos, "sent_counts"),
                    "Abbrev_Count": _get_int_val(cm, pos, "abbrev_counts"),
                    "Novel_Abbrev_Count": _get_int_val(cm, pos, "novel_abbrev_counts"),
                    "Semicolon_Count": _get_int_val(cm, pos, "semicolon_counts"),
                    "Src_ROUGE-1": _get_val(cm, pos, "src_r1_list", 2),
                    "Src_ROUGE-2": _get_val(cm, pos, "src_r2_list", 2),
                    "Src_ROUGE-L": _get_val(cm, pos, "src_rl_list", 2),
                }

                flat_rows.append({
                    "id": item_id,
                    "title": title,
                    "document": document,
                    "prompt_name": p_display_name,
                    "summary": summary_text,
                    **scores_dict,
                })

                ent_clusters = cm.get("ent_clusters_list", [])
                ent_unmatched = cm.get("ent_unmatched_list", [])
                ent_cleanup_diag = cm.get("ent_cleanup_diag_list", [])
                article_summaries.append({
                    "prompt_name": p_display_name,
                    "summary": summary_text,
                    "scores": scores_dict,
                    "entity_clusters": ent_clusters[pos] if pos < len(ent_clusters) else [],
                    "unmatched_entities": ent_unmatched[pos] if pos < len(ent_unmatched) else [],
                    "ner_cleanup_diagnostics": (
                        ent_cleanup_diag[pos]
                        if pos < len(ent_cleanup_diag)
                        else {"pos_trimmed": [], "filtered_generic": []}
                    ),
                })

        json_articles.append({
            "id": item_id,
            "title": title,
            "document": document,
            "summaries": article_summaries,
        })

    df_flat = pd.DataFrame(flat_rows)
    detailed_csv = output_dir / "output_with_scores_v3.csv"
    df_flat.to_csv(detailed_csv, index=False, encoding="utf-8-sig")

    detailed_json = output_dir / "output_detailed_v3.json"
    with detailed_json.open("w", encoding="utf-8") as f:
        json.dump(json_articles, f, ensure_ascii=False, indent=2)

    print("\n[EVALUATE V3] Đang tạo biểu đồ trực quan hóa...")
    generate_v3_visualizations(output_dir, df_summary_numeric)
    print(f"  [STAGE 6 Hoàn tất] Thời gian: {time.perf_counter() - t_stage:.2f}s")

    print(f"\n[EVALUATE V3] Đã hoàn tất toàn bộ đánh giá V3 trong {time.perf_counter() - t_pipeline_start:.2f}s!")
    print(f"  -> Báo cáo học thuật (Mean ± Std CSV)   : {summary_csv.resolve()}")
    print(f"  -> Báo cáo trung vị (Median [IQR] CSV)  : {summary_median_csv.resolve()}")
    print(f"  -> Báo cáo tổng hợp số thuần (CSV)      : {summary_numeric_csv.resolve()}")
    print(f"  -> Báo cáo tổng hợp cấu trúc (JSON)     : {summary_json_path.resolve()}")
    print(f"  -> Báo cáo chi tiết từng mẫu (CSV)      : {detailed_csv.resolve()}")
    print(f"  -> Báo cáo chi tiết cấu trúc (JSON)     : {detailed_json.resolve()}")

    return {
        "summary_academic": df_summary_academic,
        "summary_median_iqr": df_summary_median,
        "summary_numeric": df_summary_numeric,
        "summary_json": summary_json_dict,
        "detailed_df": df_flat,
        "detailed_json": json_articles,
    }


# ==============================================================================
# 7. GIAO DIỆN DÒNG LỆNH (CLI)
# ==============================================================================

def main() -> None:
    """Điểm khởi chạy chính từ terminal."""
    base_dir = Path(__file__).resolve().parent
    env = load_env_config(base_dir)

    default_input = env.get("EVAL_INPUT_JSON", "summaries_openai_20260930_140725_ddc8be95.json")
    default_output = env.get("EVAL_OUTPUT_DIR", "evaluate_v3")
    default_bert = env.get("EVAL_BERT_MODEL", "xlm-roberta-base")
    default_ppl = env.get("EVAL_PPL_MODEL", "VietAI/gpt-neo-1.3B-vietnamese-news")
    default_vncorenlp = env.get("EVAL_VNCORENLP_DIR", str(base_dir / "vncorenlp"))
    default_phonlp = env.get("EVAL_PHONLP_DIR", str(base_dir / "phonlp"))

    parser = argparse.ArgumentParser(
        description="Đánh giá chất lượng tóm tắt tiếng Việt đa chiều V3 (VnCoreNLP, PhoNLP + Alias, Grusky Coverage/Density, Bi-Encoder, True PPL)."
    )
    parser.add_argument("--input-json", "-i", default=default_input, help="Đường dẫn file JSON tóm tắt.")
    parser.add_argument("--output-dir", "-o", default=default_output, help="Thư mục xuất báo cáo.")
    parser.add_argument("--bert-model", default=default_bert, help="Mô hình dùng cho BERTScore (mặc định xlm-roberta-base).")
    parser.add_argument("--ppl-model", default=default_ppl, help="Base Causal LM tính True Perplexity (mặc định VietAI/gpt-neo-1.3B-vietnamese-news).")
    parser.add_argument(
        "--phonlp-dir",
        default=default_phonlp,
        help="Thư mục chứa hoặc tự tải mô hình PhoNLP (phonlp.pt).",
    )
    parser.add_argument(
        "--bi-encoder-model",
        default="bkai-foundation-models/vietnamese-bi-encoder",
        help="Mô hình Bi-Encoder tiếng Việt (mặc định bkai-foundation-models/vietnamese-bi-encoder).",
    )
    parser.add_argument(
        "--vncorenlp-dir",
        default=default_vncorenlp,
        help="Thư mục chứa hoặc tự tải VnCoreNLP (VnCoreNLP-*.jar và models/).",
    )
    parser.add_argument("--ner-batch-size", type=int, default=32, help="Batch size cho NER (mặc định 32).")
    parser.add_argument("--bi-encoder-batch-size", type=int, default=64, help="Batch size cho Bi-Encoder (mặc định 64).")
    parser.add_argument("--ppl-batch-size", type=int, default=16, help="Batch size tối đa cho PPL (mặc định 16).")
    parser.add_argument("--ppl-max-tokens-per-batch", type=int, default=4096, help="Ngân sách token tối đa mỗi batch PPL (mặc định 4096).")
    parser.add_argument("--bert-batch-size", type=int, default=32, help="Batch size cho BERTScore (mặc định 32).")
    parser.add_argument("--max-samples", "-n", type=int, default=None, help="Số mẫu tối đa cần đánh giá (mặc định toàn bộ).")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Thiết bị thực thi.")

    args = parser.parse_args()

    input_path = Path(args.input_json)
    if not input_path.is_absolute():
        if input_path.exists():
            input_path = input_path.resolve()
        else:
            input_path = (base_dir / input_path).resolve()

    raw_vncorenlp = Path(args.vncorenlp_dir).expanduser()
    if raw_vncorenlp.is_absolute() or raw_vncorenlp.exists():
        vncorenlp_dir = raw_vncorenlp.resolve()
    else:
        vncorenlp_dir = (base_dir / raw_vncorenlp).resolve()

    raw_phonlp = Path(args.phonlp_dir).expanduser()
    if raw_phonlp.is_absolute() or raw_phonlp.exists():
        phonlp_dir = raw_phonlp.resolve()
    else:
        phonlp_dir = (base_dir / raw_phonlp).resolve()

    raw_out = Path(args.output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if raw_out.is_absolute():
        out_dir = raw_out
    elif str(raw_out).startswith("api_summarization") or Path.cwd().name == "api_summarization":
        out_dir = Path.cwd() / raw_out
    else:
        out_dir = base_dir / raw_out

    if out_dir.name in {"evaluate", "evaluate_v2", "evaluate_v3"}:
        out_dir = out_dir / f"version_{timestamp}"

    print("=== BẮT ĐẦU ĐÁNH GIÁ TÓM TẮT TIẾNG VIỆT V3 ===")
    print(f"  * File Input : {input_path}")
    print(f"  * Thư mục Out: {out_dir}")
    print(f"  * VnCoreNLP  : {vncorenlp_dir}")
    print(f"  * PhoNLP Dir : {phonlp_dir}")
    print(f"  * BERTScore  : {args.bert_model} (batch_size={args.bert_batch_size})")
    print(f"  * PPL Model  : {args.ppl_model} (batch_size={args.ppl_batch_size})")
    print(f"  * Bi-Encoder : {args.bi_encoder_model} (batch_size={args.bi_encoder_batch_size})")
    print(f"  * NER Batch  : {args.ner_batch_size} (PhoNLP)")
    print(f"  * Thiết bị   : {args.device.upper()}")

    df, prompt_cols, _ = load_input_data(input_path, max_samples=args.max_samples)
    print(f"  * Tổng số bài: {len(df)}")
    print(f"  * Các Prompt : {prompt_cols}")

    run_evaluation_v3(
        df=df,
        prompt_cols=prompt_cols,
        output_dir=out_dir,
        bert_model=args.bert_model,
        ppl_model=args.ppl_model,
        device=args.device,
        vncorenlp_dir=vncorenlp_dir,
        phonlp_dir=phonlp_dir,
        bi_encoder_model=args.bi_encoder_model,
        ner_batch_size=args.ner_batch_size,
        bi_encoder_batch_size=args.bi_encoder_batch_size,
        ppl_batch_size=args.ppl_batch_size,
        bert_batch_size=args.bert_batch_size,
        ppl_max_tokens_per_batch=args.ppl_max_tokens_per_batch,
    )


if __name__ == "__main__":
    main()

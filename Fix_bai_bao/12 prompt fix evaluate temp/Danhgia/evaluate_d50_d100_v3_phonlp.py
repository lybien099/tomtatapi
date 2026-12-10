"""Score archived VietNews D50/D100 V3 outputs with local PhoNLP.

Run with Python 3.12, PyTorch CPU, Transformers, py-vncorenlp, pyjnius, and
gdown, Matplotlib, and pandas. The PhoNLP repository, Java segmenter, and weights must be available
in the existing project. Use --java-home when Java is not on PATH.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from unicodedata import normalize

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
MODELS = {
    "Claude": ("claude-haku-5.5", "output/claude_merged.json"),
    "DeepSeek": ("deepseek-flash", "ouput/deepseek_merged.json"),
    "GPT": ("gpt-luna-6", "output/chatgpt_merged.json"),
}
PROMPTS = ("D50", "D100")
N_ARTICLES = 500
WEIGHTS_SHA256 = "3ea42a114ecc0ce34cac7d3f7b62e01c9db2e9cf2eda7ba7ae9fd0290f93fa11"
EXPECTED_SOURCE_SHA256 = "42c3650e2ba79a4e2a41a9cb932639561c41edb567710d624ec24fe0d8cc7f39"
MAX_SUBWORDS = 240
WINDOW_OVERLAP = 16
BOOTSTRAP_N = 5000
BOOTSTRAP_SEED = 20261201
ENTITY_BLOCK = re.compile(r"<danh_sach_thuc_the>\s*(.*?)\s*</danh_sach_thuc_the>", re.S)
ENTITY_NUMBER = re.compile(r"^\s*\d+\s*[.)\-:]\s*")


@dataclass(frozen=True)
class Article:
    text: str
    prompt_names: tuple[str, ...]
    source_ner_names: frozenset[str]


@dataclass(frozen=True)
class Output:
    model: str
    guid: str
    prompt: str
    text: str
    minimum: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def import_v3(path):
    spec = importlib.util.spec_from_file_location("archived_evaluate_v3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_inputs(v3_dir, rules):
    tables = v3_dir / "paper_metrics_output" / "tables"
    original = tables / "04_entity_retention_dual_layer.csv"
    mechanical = tables / "02_mechanical_compliance_strict_and_breakdown.csv"
    prompt_source = ROOT / "ket_qua/VietNews_500_D50_D100_input_clean.json"
    source_ner = ROOT / "ket_qua/VietNews_500_document_thuc_the_PhoNLP.csv"
    raw_source = v3_dir / "VietNews-Abs-Sum_first500_clean_Excel_UTF8_BOM.csv"
    require(file_sha(raw_source) == EXPECTED_SOURCE_SHA256, "Archived raw source hash changed")
    prompt_rows = load_json(prompt_source)
    source_rows = csv_rows(source_ner)
    raw_rows = csv_rows(raw_source)
    prompts = {str(row["guid"]): row for row in prompt_rows}
    raw = {str(row["guid"]): row["document"] for row in raw_rows}
    articles = {}
    for row in source_rows:
        guid = str(row["guid"])
        require(guid not in articles and guid in prompts and guid in raw, f"Invalid source GUID {guid}")
        prompt = prompts[guid]
        require(row["document"] == prompt["document"] == raw[guid], f"Source text differs for {guid}")
        names = tuple(prompt["reference_entities"])
        require(names and len(set(names)) == len(names), f"Empty or duplicate prompt names: {guid}")
        entities = frozenset(
            rules._normalize_vietnamese_text(item["text"]).lower()
            for item in json.loads(row["entities_json"])
        )
        articles[guid] = Article(row["document"], names, entities)
    require(
        len(articles) == len(prompts) == len(prompt_rows) == len(raw) == len(raw_rows) == N_ARTICLES,
        "Expected 500 unique articles in all source files",
    )
    outputs = []
    paths = [raw_source, source_ner, prompt_source, original, mechanical, v3_dir / "evaluate_v3.py"]
    for model, (folder, relative) in MODELS.items():
        path = v3_dir / folder / relative
        paths.append(path)
        seen = set()
        for row in load_json(path)["data"]:
            guid = str(row["guid"])
            require(guid not in seen and guid in articles, f"{model}: invalid GUID {guid}")
            seen.add(guid)
            article = articles[guid]
            require(row["document"] == article.text, f"{model}/{guid}: different source")
            require(tuple(row["reference_entities"]) == article.prompt_names, f"{model}/{guid}: changed list")
            summaries = [item for item in row["generated_summaries"] if item["prompt_name"] in PROMPTS]
            require(sorted(item["prompt_name"] for item in summaries) == sorted(PROMPTS), f"{model}/{guid}: missing or duplicate outputs")
            for item in summaries:
                prompt = item["prompt_name"]
                key = f"{model}/{prompt}/{guid}"
                request = item["request"]
                summary = item["summary"]
                require(isinstance(summary, str) and summary.strip(), f"{key}: empty output")
                require(item["status"] == "success" and item["finish_reason"] == "stop", f"{key}: incomplete output")
                require(str(request["guid"]) == guid, f"{key}: request GUID differs")
                require(tuple(request["reference_entities"]) == article.prompt_names, f"{key}: request names differ")
                blocks = ENTITY_BLOCK.findall(request["user_prompt"])
                require(len(blocks) == 1, f"{key}: expected one request entity block")
                names_in_prompt = tuple(ENTITY_NUMBER.sub("", line).strip() for line in blocks[0].splitlines() if line.strip())
                require(names_in_prompt == article.prompt_names, f"{key}: actual prompt list differs")
                target = len(names_in_prompt) if prompt == "D100" else math.ceil(len(names_in_prompt) / 2)
                require(int(request["minimum_entities"]) == target, f"{key}: request threshold differs")
                outputs.append(Output(model, guid, prompt, summary, target))
        require(seen == set(articles), f"{model}: incomplete article set")
    outputs.sort(key=lambda output: (list(MODELS).index(output.model), output.prompt, int(output.guid)))
    old = {(row["model"], row["prompt_name"]): row for row in csv_rows(original)}
    mech = {(row["model"], row["prompt_name"]): row for row in csv_rows(mechanical) if row["prompt_name"] in PROMPTS}
    return articles, outputs, old, mech, paths


def literal_pattern(name):
    if not name:
        raise ValueError("Empty entity after normalization")
    leading = r"(?<!\w)" if re.match(r"\w", name[0]) else ""
    trailing = r"(?!\w)" if re.match(r"\w", name[-1]) else ""
    return re.compile(leading + re.escape(name) + trailing)


def nonoverlap_count(normalized_names, text):
    candidates = []
    for index, name in enumerate(normalized_names):
        candidates.extend((m.start(), m.end(), index) for m in literal_pattern(name).finditer(text))
    selected = []
    used = set()
    for start, stop, index in sorted(candidates, key=lambda m: (m[0] - m[1], m[0], m[2])):
        if index not in used and all(stop <= left or right <= start for left, right in selected):
            selected.append((start, stop))
            used.add(index)
    return len(used)


def prompt_score(output, article, rules):
    exact = rules._normalize_vietnamese_text(output.text).lower()
    canonical = rules._canonicalize_vietnamese_entity(output.text)
    names_exact = [rules._normalize_vietnamese_text(name).lower() for name in article.prompt_names]
    names_norm = [rules._canonicalize_vietnamese_entity(name) for name in article.prompt_names]
    exact_matches = [i for i, name in enumerate(names_exact) if rules._word_boundary_search(name, exact)]
    norm_matches = [
        i for i, name in enumerate(names_norm)
        if i in exact_matches or rules._word_boundary_search(name, canonical)
    ]
    nonoverlap = nonoverlap_count(names_norm, canonical)
    word_count = rules.count_whitespace_words(output.text)
    mechanical = 95 <= word_count <= 105
    passed = len(norm_matches) >= output.minimum
    return {
        "model": output.model, "guid": output.guid, "prompt": output.prompt,
        "summary_sha256": text_sha(output.text), "word_count": word_count,
        "prompt_entity_count": len(names_exact), "required_entities": output.minimum,
        "retained_exact_n": len(exact_matches), "retained_norm_n": len(norm_matches),
        "retention_exact": len(exact_matches) / len(names_exact),
        "retention_norm": len(norm_matches) / len(names_exact),
        "threshold_exact": int(len(exact_matches) >= output.minimum),
        "threshold_norm": int(passed), "mechanical_strict": int(mechanical),
        "joint_exact": int(mechanical and len(exact_matches) >= output.minimum),
        "joint_norm": int(mechanical and passed), "retained_nonoverlap_n": nonoverlap,
        "retention_nonoverlap": nonoverlap / len(names_exact),
        "threshold_nonoverlap": int(nonoverlap >= output.minimum),
        "matched_prompt_indices_exact": json.dumps([i + 1 for i in exact_matches]),
        "matched_prompt_indices_norm": json.dumps([i + 1 for i in norm_matches]),
    }


def verify_mechanics(outputs, scores, mech, v3_dir, paths):
    for model, (folder, _) in MODELS.items():
        path = v3_dir / folder / "danh gia/output_with_scores_v3.csv"
        paths.append(path)
        saved = {}
        for row in csv_rows(path):
            if row["prompt_name"] not in PROMPTS:
                continue
            key = (str(row["id"]), row["prompt_name"])
            require(key not in saved, f"{path}: duplicate {key}")
            saved[key] = row
        require(len(saved) == 2 * N_ARTICLES, f"{path}: incomplete scores")
        for output, score in zip(outputs, scores, strict=True):
            if output.model != model:
                continue
            row = saved[(output.guid, output.prompt)]
            require(row["summary"].strip() == output.text.strip(), f"{model}/{output.guid}/{output.prompt}: archived score text differs")
            require(float(row["Word_Count"]) == score["word_count"], f"{model}/{output.guid}/{output.prompt}: word count differs")
            precision = float(row["Entity_Precision_Src"] or "nan")
            density = float(row["Entity_Density"] or "nan")
            score["nlphust_v3_source_precision"] = precision if math.isfinite(precision) else None
            score["nlphust_v3_entity_density"] = density if math.isfinite(density) else None
    for key, archived in mech.items():
        group = [score for score in scores if (score["model"], score["prompt"]) == key]
        require(len(group) == int(archived["n"]) == N_ARTICLES, f"{key}: incorrect mechanical denominator")
        require(int(archived["para_fail_n"]) == int(archived["format_fail_n"]) == 0, f"{key}: need per-output paragraph/format flags")
        require(sum(score["mechanical_strict"] for score in group) == int(archived["strict_pass_n"]), f"{key}: mechanical count differs")


def load_ner(java_home, segmenter_dir, threads):
    if java_home:
        os.environ["JAVA_HOME"] = str(java_home)
        os.environ["PATH"] = str(java_home / "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT / "PhoNLP"))
    import extract_entities as extraction
    import torch
    import transformers
    import phonlp
    from phonlp.annotate_model import JointModel
    from phonlp.models.ner.vocab import MultiVocab

    torch.set_num_threads(threads)
    path = ROOT / "models/phonlp/phonlp.pt"
    require(file_sha(path) == WEIGHTS_SHA256, "PhoNLP checkpoint hash mismatch")
    # This pinned official release predates weights-only checkpoints.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    args = checkpoint["config"]
    vocab = MultiVocab.load_state_dict(checkpoint["vocab"])
    config = transformers.AutoConfig.from_pretrained(
        args["pretrained_lm"], output_hidden_states=True, local_files_only=True,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args["pretrained_lm"], use_fast=False, local_files_only=True,
    )
    model = JointModel(args, vocab, config, tokenizer)
    weights = model.load_state_dict(checkpoint["model"], strict=False)
    require(not weights.missing_keys, f"Missing trained PhoNLP weights: {weights.missing_keys}")
    model.eval()
    del checkpoint
    cwd = Path.cwd()
    try:
        segmenter = extraction.py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(segmenter_dir))
    finally:
        os.chdir(cwd)
    probe = "Tôi đang làm_việc tại VinAI ."
    with torch.inference_mode():
        require(extraction.infer(model, [probe.split()]) == model.annotate(text=probe)[2], "Batched NER differs from PhoNLP.annotate")
    versions = {"phonlp": phonlp.__version__, "torch": str(torch.__version__), "transformers": transformers.__version__}
    return extraction, model, segmenter, versions


def ner_block(texts, extraction, model, segmenter, batch_size):
    windows = []
    positions = []
    for i, text in enumerate(texts):
        sentences = segmenter.word_segment(text)
        require(any(sentence.strip() for sentence in sentences), "Segmenter returned no text")
        for sentence in sentences:
            words = sentence.split()
            lengths = [len(model.tokenizer.encode(word)) - 2 for word in words]
            start = 0
            while start < len(words):
                stop, used = start, 2
                while stop < len(words) and used + lengths[stop] <= MAX_SUBWORDS:
                    used += lengths[stop]
                    stop += 1
                require(stop > start, "Single token exceeds the PhoNLP input limit")
                windows.append(words[start:stop])
                positions.append(i)
                if stop == len(words):
                    break
                start = max(start + 1, stop - WINDOW_OVERLAP)
    predictions = extraction.infer(model, windows, batch_size=batch_size)
    found = [defaultdict(set) for _ in texts]
    for (words, labels, i) in zip(windows, predictions, positions, strict=True):
        require(len(words) == len(labels), "PhoNLP tags do not align with input tokens")
        for start, stop, label in extraction.spans(words, labels):
            name = " ".join(words[start:stop]).replace("_", " ").strip()
            if name:
                found[i][normalize("NFC", name).casefold()].add(label)
    return [{name: sorted(tags) for name, tags in names.items()} for names in found]


def source_score(names, article, rules, density_token_count):
    exact = rules._normalize_vietnamese_text(article.text).lower()
    canonical = rules._canonicalize_vietnamese_entity(article.text)
    source_ner_canon = {rules._canonicalize_vietnamese_entity(name) for name in article.source_ner_names}
    entities = []
    for name, tags in sorted(names.items()):
        normalized_name = rules._normalize_vietnamese_text(name).lower()
        name_canon = rules._canonicalize_vietnamese_entity(name)
        matched = rules._word_boundary_search(normalized_name, exact)
        supported = matched or rules._word_boundary_search(name_canon, canonical)
        v3_candidate = len(normalized_name) > 1 and bool(rules._NON_PUNCT_TOKEN_RE.search(normalized_name))
        v3_supported = v3_candidate and rules._is_entity_grounded_in_source(normalized_name, article.source_ner_names, exact, canonical, source_ner_canon)
        entities.append({
            "name": name, "tags": tags, "exact_source": matched,
            "contiguous_source": supported, "v3_name_filter": v3_candidate, "v3_source": v3_supported,
        })
    total = len(entities)
    supported = sum(entity["contiguous_source"] for entity in entities)
    supported_v3 = sum(entity["v3_source"] for entity in entities)
    total_v3 = sum(entity["v3_name_filter"] for entity in entities)
    return {
        "phonlp_names_n": total, "phonlp_source_support_n": supported,
        "phonlp_v3_matcher_names_n": total_v3, "v3_density_word_count": density_token_count,
        "phonlp_v3_entity_density": total_v3 / density_token_count if density_token_count else None,
        "phonlp_v3_matcher_support_n": supported_v3,
        "phonlp_source_precision": supported / total if total else None,
        "phonlp_v3_matcher_precision": supported_v3 / total_v3 if total_v3 else None,
        "phonlp_names_json": json.dumps(entities, ensure_ascii=False, separators=(",", ":")),
    }


def summarize(scores, archived):
    from statistics import mean

    result = []
    for model in MODELS:
        for prompt in PROMPTS:
            group = [row for row in scores if (row["model"], row["prompt"]) == (model, prompt)]
            old = archived[(model, prompt)]
            row = {"model": model, "prompt": prompt, "n": len(group)}
            for suffix in ("exact", "norm"):
                row[f"retention_{suffix}_pct"] = round(100 * mean(item[f"retention_{suffix}"] for item in group), 4)
                row[f"v3_retention_{suffix}_pct"] = float(old[f"ref_retained_{suffix}_mean_pct"])
                row[f"threshold_{suffix}_n"] = sum(item[f"threshold_{suffix}"] for item in group)
                row[f"v3_threshold_{suffix}_n"] = int(old[f"threshold_pass_{suffix}_n"])
                row[f"joint_{suffix}_n"] = sum(item[f"joint_{suffix}"] for item in group)
                row[f"v3_joint_{suffix}_n"] = int(old[f"joint_strict_{suffix}_n"])
            for suffix in ("threshold", "joint"):
                row[f"{suffix}_norm_pct"] = round(100 * row[f"{suffix}_norm_n"] / len(group), 4)
            row["mechanical_strict_n"] = sum(item["mechanical_strict"] for item in group)
            row["retention_nonoverlap_pct"] = round(100 * mean(item["retention_nonoverlap"] for item in group), 4)
            row["threshold_nonoverlap_n"] = sum(item["threshold_nonoverlap"] for item in group)
            row["nlphust_v3_source_precision_pct"] = round(100 * float(old["posthoc_ner_entity_prec_src_mean"]), 4)
            if "phonlp_names_n" in group[0]:
                detected = [item for item in group if item["phonlp_names_n"] > 0]
                row["phonlp_summaries_with_names_n"] = len(detected)
                row["phonlp_summaries_without_names_n"] = len(group) - len(detected)
                for field in ("phonlp_names_n", "phonlp_source_support_n", "phonlp_v3_matcher_support_n"):
                    row[field] = sum(item[field] for item in group)
                for field in ("phonlp_source_precision", "phonlp_v3_matcher_precision"):
                    valid = [item[field] for item in group if item[field] is not None]
                    row[f"{field}_pct"] = round(100 * mean(valid), 4) if valid else None
                row["phonlp_names_per_100_whitespace_units"] = round(100 * mean(
                    item["phonlp_names_n"] / item["word_count"] for item in group
                ), 4)
                row["phonlp_v3_names_per_100_segmented_tokens"] = round(100 * mean(
                    item["phonlp_v3_entity_density"] for item in group if item["phonlp_v3_entity_density"] is not None
                ), 4)
                row["nlphust_v3_names_per_100_segmented_tokens"] = round(
                    100 * float(old["posthoc_ner_entity_density_mean"]), 4,
                )
            result.append(row)
    return result


def paired_bootstrap(scores):
    import numpy as np

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = []
    for model in MODELS:
        keyed = {prompt: {row["guid"]: row for row in scores if row["model"] == model and row["prompt"] == prompt} for prompt in PROMPTS}
        d50, d100 = keyed["D50"], keyed["D100"]
        require(d50.keys() == d100.keys(), f"{model}: incomplete pairing")
        for field in ("retention_norm", "threshold_norm", "joint_norm", "phonlp_source_precision", "phonlp_v3_matcher_precision"):
            deltas = np.asarray([
                d100[guid][field] - d50[guid][field]
                for guid in sorted(d50, key=int)
                if d100[guid].get(field) is not None and d50[guid].get(field) is not None
            ], dtype=float)
            if not len(deltas):
                continue
            sample = rng.integers(0, len(deltas), (BOOTSTRAP_N, len(deltas)))
            lower, upper = np.quantile(deltas[sample].mean(axis=1), [0.025, 0.975])
            results.append({
                "model": model, "metric": field, "paired_n": len(deltas),
                "D100_minus_D50_pp": round(100 * float(deltas.mean()), 4),
                "ci95_low_pp": round(100 * float(lower), 4), "ci95_high_pp": round(100 * float(upper), 4),
            })
    return results


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-dir", type=Path, default=ROOT.parent / "12 prompt fix evaluate temp")
    parser.add_argument("--out", type=Path, help="New result directory (required for scoring)")
    parser.add_argument("--java-home", type=Path)
    parser.add_argument("--vncorenlp-dir", type=Path, help="Path to the existing VnCoreNLP model without spaces")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=100, help="Outputs per inference call")
    parser.add_argument("--verify-only", action="store_true", help="Validate all inputs and print primary metrics without PhoNLP")
    parser.add_argument("--pilot-per-group", type=int, help="Score a small prefix of each group in a separate directory")
    args = parser.parse_args()
    require(args.verify_only or args.out is not None, "Specify a new --out directory")
    require(args.threads > 0 and args.batch_size > 0 and args.block_size > 0, "Batch sizes and threads must be positive")
    require(args.pilot_per_group is None or 0 < args.pilot_per_group < N_ARTICLES, "Pilot group size must be 1 through 499")
    v3_dir = args.v3_dir.resolve()
    out = args.out.resolve() if args.out else None
    java_home = args.java_home.resolve() if args.java_home else None
    rules = import_v3(v3_dir / "evaluate_v3.py")
    articles, outputs, archived, mech, paths = read_inputs(v3_dir, rules)
    scores = [prompt_score(output, articles[output.guid], rules) for output in outputs]
    verify_mechanics(outputs, scores, mech, v3_dir, paths)
    print(f"Verified {len(outputs)} archived summaries over {len(articles)} GUIDs.", flush=True)
    if args.verify_only:
        print(json.dumps(summarize(scores, archived), ensure_ascii=False, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), f"Output directory is not empty: {out}")
    bundled_segmenter = ROOT / "models/vncorenlp"
    shared_segmenter = ROOT.parent.parent / "phonlp_models/vncorenlp"
    segmenter_dir = (args.vncorenlp_dir or (shared_segmenter if shared_segmenter.is_dir() else bundled_segmenter)).resolve()
    require(" " not in str(segmenter_dir), "VnCoreNLP 1.2 requires --vncorenlp-dir with no spaces in its path")
    segmenter_files = [Path("VnCoreNLP-1.2.jar"), Path("models/wordsegmenter/vi-vocab"), Path("models/wordsegmenter/wordsegmenter.rdr")]
    for relative in segmenter_files:
        require(file_sha(segmenter_dir / relative) == file_sha(bundled_segmenter / relative), f"VnCoreNLP model differs: {relative}")
    if args.pilot_per_group:
        allowed = set(sorted(articles, key=int)[:args.pilot_per_group])
        selected = [(output, score) for output, score in zip(outputs, scores, strict=True) if output.guid in allowed]
        outputs, scores = map(list, zip(*selected))
    started = time.monotonic()
    extraction, model, segmenter, versions = load_ner(java_home, segmenter_dir, args.threads)
    rules._VNCORENLP_SEGMENTER = segmenter
    rules._VNCORENLP_LOADED_DIR = segmenter_dir
    print(f"PhoNLP ready; scoring {len(outputs)} saved summaries.", flush=True)
    cached = {}
    for start in range(0, len(outputs), args.block_size):
        block = outputs[start:start + args.block_size]
        pending = list(dict.fromkeys(output.text for output in block if output.text not in cached))
        if pending:
            predictions = ner_block(pending, extraction, model, segmenter, args.batch_size)
            cached.update(zip(pending, predictions, strict=True))
        for offset, output in enumerate(block):
            density_token_count = len(rules.segment_vietnamese_words(output.text))
            scores[start + offset].update(source_score(cached[output.text], articles[output.guid], rules, density_token_count))
        print(f"{start + len(block)}/{len(outputs)} elapsed={time.monotonic() - started:.0f}s", flush=True)
    write_csv(out / "summary.csv", summarize(scores, archived))
    write_csv(out / "per_summary.csv", scores)
    write_csv(out / "paired.csv", paired_bootstrap(scores))
    paths.extend([Path(__file__).resolve(), ROOT / "extract_entities.py"])
    paths.extend(segmenter_dir / path for path in segmenter_files)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": round(time.monotonic() - started, 2),
        "n_articles": len({output.guid for output in outputs}), "n_summaries": len(scores),
        "distinct_summary_texts": len(cached), "mode": "pilot" if args.pilot_per_group else "full",
        "device": "CPU", "python": platform.python_version(), "versions": versions,
        "threads": args.threads, "batch_size": args.batch_size, "block_size": args.block_size,
        "weights_sha256": WEIGHTS_SHA256,
        "bootstrap_n": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED,
        "input_sha256": {str(path): file_sha(path) for path in paths},
        "mechanical_flags": "Per-summary whitespace counts matched archive. Archived paragraph and format failures were zero in all six groups.",
        "source_precision": "Per-summary macro mean on nonempty PhoNLP outputs. Each NFC/case-folded surface once across labels. Boundary search of an exact or canonically normalized contiguous string in the matching article.",
        "v3_matcher_precision": "Secondary comparison using the archived V3 matcher and archived PhoNLP article NER lists, including the V3 name filter and organization/location fallback. V3 density also reuses the V3 word segmentation and punctuation filter.",
        "nested_sensitivity": "Greedy longest-first nonoverlapping normalized matches; ties use lower text offset, then earlier prompt position. A prompt entry counts at most once.",
        "empty_output_policy": "Zero detected PhoNLP names yields NA; omitted pairwise if either prompt has NA.",
    }
    with (out / "run_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    print(f"Results written to {out}", flush=True)


if __name__ == "__main__":
    main()

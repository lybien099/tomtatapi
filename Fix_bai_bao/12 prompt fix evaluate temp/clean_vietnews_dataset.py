"""Minimal, reproducible cleaning for VietNews-Abs-Sum.

Preserves article meaning, spelling, casing, content order, and original columns.
Removes word-segmentation underscores and normalizes Unicode/whitespace/punctuation spacing.
"""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

SOURCE = Path(__file__).with_name('VietNews-Abs-Sum_first1000_document.csv')
DESTINATION = Path(__file__).with_name('VietNews-Abs-Sum_first1000_clean.csv')
REPORT = Path(__file__).with_name('VietNews-Abs-Sum_first1000_cleaning_report.json')
TEXT_COLUMNS = ('title', 'abstract', 'document')
COLUMNS = ('guid', *TEXT_COLUMNS)


def clean_text(original: str) -> str:
    """Conservatively transform presegmented Vietnamese into normal-readable text."""
    text = unicodedata.normalize('NFC', original)
    # These chars are formatting artifacts; avoid transforming substantive text.
    text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)
    text = re.sub(r'[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]', '', text)
    text = re.sub(r'[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]', ' ', text)
    # The input uses underscores as Vietnamese word-segmentation markers.
    text = text.replace('_', ' ')
    # One-space separation: original corpus has no paragraph/newline boundaries.
    text = re.sub(r'\s+', ' ', text).strip()
    # Detokenize punctuation without changing decimals, date/time, or abbreviations.
    text = re.sub(r'\s+([,.;:!?%])', r'\1', text)
    text = re.sub(r'([\(\[\{])\s+', r'\1', text)
    text = re.sub(r'\s+([\)\]\}])', r'\1', text)
    # Only remove padding *inside* paired straight double quotation marks.
    text = re.sub(r'"([^"\n]+)"', lambda m: '"' + m.group(1).strip() + '"', text)
    # Compaction in quotes can leave a rare doubled space outside quotation marks.
    text = re.sub(r' {2,}', ' ', text).strip()
    return unicodedata.normalize('NFC', text)


def main():
    with SOURCE.open('r', encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f'Unexpected schema: {reader.fieldnames}')
        raw_rows = list(reader)

    metrics = {
        'input_rows': len(raw_rows),
        'schema': list(COLUMNS),
        'original_guid_preserved': True,
        'text_columns': list(TEXT_COLUMNS),
        'original_null_or_blank': {c: sum(not row[c].strip() for row in raw_rows) for c in COLUMNS},
        'underscore_markers_replaced': sum(row[c].count('_') for row in raw_rows for c in TEXT_COLUMNS),
        'nfc_non_normalized_cells': sum(unicodedata.normalize('NFC', row[c]) != row[c] for row in raw_rows for c in TEXT_COLUMNS),
        'cells_with_spurious_space_before_punctuation': sum(bool(re.search(r'\s+[,.;:!?]', row[c])) for row in raw_rows for c in TEXT_COLUMNS),
        'change_count_by_column': {},
        'rows_dropped': 0,
        'duplicates_dropped': 0,
        'cleaning_policy': [
            'Unicode NFC normalization',
            'remove invisible formatting/control characters if present',
            'replace segmentation underscores with spaces',
            'collapse repeated whitespace',
            'remove spaces preceding punctuation and within parentheses',
            'remove spaces just inside matched double quotes',
            'preserve capitalization, numbers, source wording, and row order',
            'do not remove stopwords, filter outliers, summarize, or truncate',
        ],
    }

    clean_rows = []
    for raw in raw_rows:
        row = {'guid': raw['guid']}
        for col in TEXT_COLUMNS:
            row[col] = clean_text(raw[col])
        clean_rows.append(row)

    guid_values = [r['guid'] for r in clean_rows]
    if len(set(guid_values)) != len(guid_values):
        raise AssertionError('Duplicate GUID')
    assert all(all(row[c] for c in COLUMNS) for row in clean_rows)
    assert len(clean_rows) == len(raw_rows)
    assert all(a['guid'] == b['guid'] for a, b in zip(raw_rows, clean_rows))
    assert all(unicodedata.is_normalized('NFC', r[c]) for r in clean_rows for c in TEXT_COLUMNS)
    assert all(not re.search(r'\s+[,.;:!?]', r[c]) for r in clean_rows for c in TEXT_COLUMNS)
    assert all(not re.search(r'\s{2,}', r[c]) for r in clean_rows for c in TEXT_COLUMNS)
    assert all('_' not in r[c] for r in clean_rows for c in TEXT_COLUMNS)
    for c in TEXT_COLUMNS:
        metrics['change_count_by_column'][c] = sum(a[c] != b[c] for a, b in zip(raw_rows, clean_rows))
        metrics.setdefault('original_unique', {})[c] = len(set(r[c] for r in raw_rows))
        metrics.setdefault('clean_unique', {})[c] = len(set(r[c] for r in clean_rows))
    metrics['output_rows'] = len(clean_rows)
    metrics['clean_blank_cells'] = {c: sum(not r[c] for r in clean_rows) for c in COLUMNS}
    metrics['sample_before_after'] = {
        col: {'before': raw_rows[0][col][:240], 'after': clean_rows[0][col][:240]}
        for col in TEXT_COLUMNS
    }
    with DESTINATION.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator='\n', quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(clean_rows)
    with REPORT.open('w', encoding='utf-8') as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
        file.write('\n')
    # Verify we can read the CSV back without changing any data.
    with DESTINATION.open('r', encoding='utf-8', newline='') as file:
        roundtripped = list(csv.DictReader(file))
    if roundtripped != clean_rows:
        raise AssertionError('CSV roundtrip mismatch')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print('OUTPUT_CSV=', DESTINATION, DESTINATION.stat().st_size)
    print('OUTPUT_REPORT=', REPORT, REPORT.stat().st_size)


if __name__ == '__main__':
    main()

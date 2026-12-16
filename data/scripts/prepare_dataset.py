"""Build cleaned, balanced ChatML dataset splits."""

import argparse
import csv
import json
import random
import re
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "processed"
SEED_PATH = ROOT / "data" / "raw" / "modern_slang_seed.jsonl"
CORPUS_URL = "https://raw.githubusercontent.com/ir-nlp-csui/parallel-corpus-for-lexical-normalization/main/parralel-corpus.txt"
CORPUS_CACHE = ROOT / "data" / "raw" / "parralel-corpus.txt"

SPAM_RE = re.compile(
    r"(payudara|peninggi|pelangsing|pemutih|penggemuk|herbal|bpom|pin\.|pin\s*bb|bbm|"
    r"line\s*:|bb\s*:|invite|order|cek ig|follow|testimoni|ongkir|murah|skincare|"
    r"wa:|wa\s|08\d{7,}|promo|diskon|olshop|reseller|dropship|jual\s|ready\s*stock|"
    r"katalog|muljem|pelakor|ngebuli|jijik|anjing|bangsat|goblok|tolol)",
    re.IGNORECASE,
)
SOCIAL_RE = re.compile(r"(@\w+|\[mention\]|\[hashtag\]|\[url\]|https?://|#\w+)", re.IGNORECASE)
BROKEN_Q_RE = re.compile(r"(\?\?|[a-zA-Z]\?[a-zA-Z]|\?[a-zA-Z]|\s\?(?:\s|$)|\.\.+\?)")
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]")
MAX_CSUI_CHARS = 180


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def valid_pair(source, target):
    return bool(source and target and len(source.split()) >= 2 and len(target.split()) >= 2)


def is_clean_csui_pair(source, target):
    """Filter out noisy Instagram spam, social tokens, and corrupted encoding."""
    if not valid_pair(source, target):
        return False
    if len(source.split()) < 3 or len(target.split()) < 3:
        return False
    if len(source) > MAX_CSUI_CHARS or len(target) > MAX_CSUI_CHARS:
        return False
    if source.casefold() == target.casefold():
        return False
    if SPAM_RE.search(source) or SPAM_RE.search(target):
        return False
    if SOCIAL_RE.search(source) or SOCIAL_RE.search(target):
        return False
    if BROKEN_Q_RE.search(source) or BROKEN_Q_RE.search(target):
        return False
    if EMOJI_RE.search(source) or EMOJI_RE.search(target):
        return False
    return True


def load_seed(path=SEED_PATH):
    with Path(path).open(encoding="utf-8") as stream:
        return [
            (clean_text(row["informal"]), clean_text(row["formal"]))
            for row in (json.loads(line) for line in stream if line.strip())
        ]


def load_augmentation(path):
    pairs = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = set(reader.fieldnames or [])
        if not {"source", "target"}.issubset(fieldnames):
            raise ValueError(
                f"Skema CSV tidak dikenali pada {path}. Kolom tersedia: {sorted(fieldnames)}; "
                "diperlukan kolom 'source' dan 'target'."
            )
        for row in reader:
            pairs.append((clean_text(row["source"]), clean_text(row["target"])))
    return pairs


def load_csui(cache_path=CORPUS_CACHE, url=CORPUS_URL, refresh=False):
    cache_path = Path(cache_path)
    content = None
    if refresh or not cache_path.exists():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "indo-slang-normalizer-llm/1.0"})
            with urllib.request.urlopen(req, timeout=30) as response:
                content = response.read().decode("utf-8")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(content, encoding="utf-8")
        except (OSError, UnicodeError):
            if not cache_path.exists():
                raise RuntimeError(f"Unduhan korpus gagal dan cache tidak tersedia: {cache_path}")
    if content is None:
        content = cache_path.read_text(encoding="utf-8")

    pairs = []
    for block in re.split(r"~{3,}", content):
        if not block.strip():
            continue
        parts = re.split(r"(?m)^\s*-{3,}\s*$", block)
        if len(parts) == 2:
            source, target = clean_text(parts[0]), clean_text(parts[1])
            if valid_pair(source, target):
                pairs.append((source, target))
    return pairs


def load_system_prompt():
    config = yaml.safe_load((ROOT / "configs" / "model_config.yaml").read_text(encoding="utf-8"))
    return config["prompt"]["system"]


def make_record(source, target, system_prompt):
    return {"messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": source},
        {"role": "assistant", "content": target},
    ]}


def deduplicate(pairs, blocked_keys=None):
    seen = set(blocked_keys or ())
    result = []
    for source, target in pairs:
        key = source.casefold()
        if valid_pair(source, target) and key not in seen:
            seen.add(key)
            result.append((source, target))
    return result


def split_80_10_10(items):
    count = len(items)
    train_end, val_end = int(count * 0.8), int(count * 0.9)
    return items[:train_end], items[train_end:val_end], items[val_end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--modern-weight",
        type=int,
        default=1,
        help="Rasio maksimum sampel CSUI per 1 sampel slang modern (default: 1 untuk rasio seimbang 1:1)",
    )
    parser.add_argument(
        "--augmentation",
        type=Path,
        default=None,
        help="Opsional: path ke CSV augmentasi dengan kolom source,target",
    )
    parser.add_argument(
        "--refresh-csui",
        action="store_true",
        help="Unduh ulang korpus ir-nlp-csui meskipun cache lokal sudah ada",
    )
    parser.add_argument(
        "--no-csui-filter",
        action="store_true",
        help="Nonaktifkan filter pembersihan spam/artefak media sosial pada korpus CSUI",
    )
    args = parser.parse_args()
    if args.modern_weight < 1:
        parser.error("--modern-weight harus minimal 1")

    modern_raw = load_seed()
    aug_count = 0
    if args.augmentation is not None:
        aug_pairs = load_augmentation(args.augmentation)
        aug_count = len(aug_pairs)
        modern_raw.extend(aug_pairs)
    modern = deduplicate(modern_raw)
    modern_keys = {src.casefold() for src, _ in modern}

    csui_raw = load_csui(refresh=args.refresh_csui)
    csui_filtered = csui_raw if args.no_csui_filter else [p for p in csui_raw if is_clean_csui_pair(*p)]
    csui_dedup = deduplicate(csui_filtered, blocked_keys=modern_keys)

    rng = random.Random(args.seed)
    rng.shuffle(modern)
    rng.shuffle(csui_dedup)
    csui_selected = csui_dedup[: len(modern) * args.modern_weight]

    c_train, c_val, c_test = split_80_10_10(csui_selected)
    m_train, m_val, m_test = split_80_10_10(modern)

    splits = {
        "train": c_train + m_train,
        "val": c_val + m_val,
        "test": c_test + m_test,
    }
    split_breakdown = {
        "train": (len(c_train), len(m_train)),
        "val": (len(c_val), len(m_val)),
        "test": (len(c_test), len(m_test)),
    }
    for rows in splits.values():
        rng.shuffle(rows)

    # Anti data-leakage verification across train/val/test
    split_keys = {name: {src.casefold() for src, _ in rows} for name, rows in splits.items()}
    assert not (split_keys["train"] & split_keys["val"]), "Data leakage antara train dan val!"
    assert not (split_keys["train"] & split_keys["test"]), "Data leakage antara train dan test!"
    assert not (split_keys["val"] & split_keys["test"]), "Data leakage antara val dan test!"

    prompt = load_system_prompt()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, pairs in splits.items():
        with (OUTPUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for source, target in pairs:
                stream.write(json.dumps(make_record(source, target, prompt), ensure_ascii=False) + "\n")

    combined = csui_selected + modern
    count = len(combined)
    avg_src = sum(len(a) for a, _ in combined) / count if count else 0
    avg_tgt = sum(len(b) for _, b in combined) / count if count else 0
    avg_chars = (avg_src + avg_tgt) / 2
    print(
        f"CSUI mentah: {len(csui_raw):,} | CSUI bersih: {len(csui_dedup):,} | "
        f"CSUI terpilih: {len(csui_selected):,}"
    )
    print(
        f"Slang modern: {len(modern):,}"
        + (f" (termasuk augmentasi CSV: {aug_count:,})" if aug_count else "")
        + f" | Total setelah deduplikasi: {count:,}"
    )
    print(
        " | ".join(
            f"{name}: {len(rows):,} (CSUI={split_breakdown[name][0]}, modern={split_breakdown[name][1]})"
            for name, rows in splits.items()
        )
    )
    print(
        f"Rata-rata panjang karakter: {avg_chars:.1f} "
        f"(informal: {avg_src:.1f}, formal: {avg_tgt:.1f})"
    )
    print("Cek anti data-leakage (overlap train/val/test): 0")


if __name__ == "__main__":
    main()

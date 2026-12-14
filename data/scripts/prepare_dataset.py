"""Build cleaned, weighted ChatML dataset splits."""

import argparse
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


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def valid_pair(source, target):
    return source and target and len(source.split()) >= 2 and len(target.split()) >= 2


def load_seed(path=SEED_PATH):
    with path.open(encoding="utf-8") as stream:
        return [(clean_text(row["informal"]), clean_text(row["formal"])) for row in map(json.loads, stream)]


def load_csui(cache_path=CORPUS_CACHE, url=CORPUS_URL):
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read().decode("utf-8")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(content, encoding="utf-8")
    except (OSError, UnicodeError):
        if not cache_path.exists():
            raise RuntimeError(f"Unduhan korpus gagal dan cache tidak tersedia: {cache_path}")
        content = cache_path.read_text(encoding="utf-8")
    pairs = []
    for block in re.split(r"~{3,}", content):
        lines = [line.strip() for line in block.splitlines() if line.strip() and not re.fullmatch(r"-{3,}", line.strip())]
        if len(lines) >= 2:
            pairs.append((clean_text(lines[0]), clean_text(lines[1])))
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


def deduplicate(pairs):
    seen, result = set(), []
    for source, target in pairs:
        key = source.casefold()
        if valid_pair(source, target) and key not in seen:
            seen.add(key)
            result.append((source, target))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modern-weight", type=int, default=10, help="Salinan total seed slang sebelum deduplikasi")
    args = parser.parse_args()
    if args.modern_weight < 1:
        parser.error("--modern-weight harus minimal 1")

    csui = deduplicate([(clean_text(a), clean_text(b)) for a, b in load_csui()])
    modern = deduplicate(load_seed())
    # Preserve unique inputs while capping legacy examples to the requested modern-data ratio.
    rng = random.Random(args.seed)
    rng.shuffle(csui)
    csui = csui[: len(modern) * args.modern_weight]
    combined = deduplicate(csui + modern)
    # At least two items per split are needed for small test fixtures.
    rng.shuffle(combined)
    count = len(combined)
    train_end, val_end = int(count * 0.8), int(count * 0.9)
    splits = {"train": combined[:train_end], "val": combined[train_end:val_end], "test": combined[val_end:]}
    prompt = load_system_prompt()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, pairs in splits.items():
        with (OUTPUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for source, target in pairs:
                stream.write(json.dumps(make_record(source, target, prompt), ensure_ascii=False) + "\n")
    avg_chars = sum(len(a) + len(b) for a, b in combined) / (2 * count) if count else 0
    print(f"CSUI: {len(csui):,} | slang modern: {len(modern):,} | setelah deduplikasi: {count:,}")
    print(" | ".join(f"{name}: {len(rows):,}" for name, rows in splits.items()))
    print(f"Rata-rata panjang karakter per kalimat: {avg_chars:.1f}")


if __name__ == "__main__":
    main()

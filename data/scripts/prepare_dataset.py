"""Download, clean, and split the lexical-normalization corpus as JSONL."""

import argparse
import random
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "processed"
SYSTEM_PROMPT = (
    "Kamu adalah asisten normalisasi bahasa Indonesia. Ubah kalimat bahasa gaul, "
    "singkatan, atau bahasa tidak baku menjadi kalimat bahasa Indonesia yang baku "
    "dan sesuai EYD tanpa mengubah makna aslinya. Berikan hanya hasil kalimat bakunya."
)


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def record(source, target):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": source},
            {"role": "assistant", "content": target},
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--augmentation", type=Path, help="Optional CSV with source,target columns")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    corpus = load_dataset("ir-nlp-csui/parallel-corpus-for-lexical-normalization")
    frame = pd.concat([split.to_pandas() for split in corpus.values()], ignore_index=True)
    # Corpus schema may evolve; identify source/normalized columns by common names.
    columns = {column.lower(): column for column in frame.columns}
    source_col = next((columns[key] for key in ("source", "input", "slang", "noisy") if key in columns), None)
    target_col = next((columns[key] for key in ("target", "normalized", "normal", "clean") if key in columns), None)
    if source_col is None or target_col is None:
        raise ValueError(f"Cannot identify source/target columns in: {list(frame.columns)}")

    pairs = [(clean_text(src), clean_text(dst)) for src, dst in zip(frame[source_col], frame[target_col])]
    pairs = [(src, dst) for src, dst in pairs if src and dst]
    if args.augmentation:
        extra = pd.read_csv(args.augmentation)
        pairs.extend(
            (clean_text(row.source), clean_text(row.target))
            for row in extra.itertuples(index=False)
            if clean_text(row.source) and clean_text(row.target)
        )

    random.Random(args.seed).shuffle(pairs)
    count = len(pairs)
    train_end, val_end = int(count * 0.8), int(count * 0.9)
    splits = {"train": pairs[:train_end], "val": pairs[train_end:val_end], "test": pairs[val_end:]}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        pd.DataFrame([record(src, dst) for src, dst in rows]).to_json(
            OUTPUT_DIR / f"{name}.jsonl", orient="records", lines=True, force_ascii=False
        )
        print(f"{name}: {len(rows):,} data")
    print(f"total: {count:,} data")


if __name__ == "__main__":
    main()

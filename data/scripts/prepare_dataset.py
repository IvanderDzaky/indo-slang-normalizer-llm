"""Build cleaned, EYD-aligned ChatML dataset splits."""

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

NOISE_RE = re.compile(
    r"(payudara|peninggi|pelangsing|pemutih|penggemuk|herbal|bpom|pin\.|pin\s*bb|bbm|"
    r"line\s*:|bb\s*:|invite|order|cek ig|\big\b|follow|testimoni|ongkir|murah|skincare|"
    r"branded|mampir|kunjungi|pusat tas|wa:|wa\s|08\d{7,}|promo|diskon|olshop|reseller|"
    r"dropship|jual\s|ready\s*stock|produk|spam|katalog|acc\s*premium|credit\s*card|sedot\s*lemak|"
    r"muljem|pelakor|ngebuli|jijik|anjing|bangsat|goblok|tolol|ngocok|mengocok|tetek|ranjang|goyang|"
    r"dosa|karma|woy|elah|wkwk|haha|hehe|hihi|huuu|huhu|xixi|cie\b|njir|anjir|bego|kampret|"
    r"[@#]|\[mention\]|\[hashtag\]|\[url\]|https?://|"
    r"\?\?|[a-zA-Z]\?[a-zA-Z]|\?[a-zA-Z]|\s\?(?:\s|$)|\.\.+|,,+|!!+|\^\^|:\)|:\(|:'\)|:3|-_-|;|\"|'|\*|:|"
    r"[\U00010000-\U0010ffff])",
    re.IGNORECASE,
)

# Reject CSUI targets that still contain non-EYD colloquialisms, dialects, English noise, or celebrity gossip
NON_EYD_TGT_RE = re.compile(
    r"\b(enggak|nggak|gak|ga|kagak|banget|kayak|pengin|pengen|aja|doang|cuma|cuman|"
    r"dong|deh|loh|lho|sih|kok|nih|tuh|mah|toh|ya|yah|yuk|ayo|wah|aih|eh|oh|ah|lah|kan|atuh|wih|"
    r"aku|kamu|ku|mu|lo|lu|gw|gue|low|ae|iki|wong|tak|ndak|ora|opo|piye|sopo|wes|wis|beki|gelis|ari|we|"
    r"bikin|gimana|kenapa|kalo|pake|tau|ngerti|denger|liat|cepet|bener|benaran|kangen|naksir|menaksir|"
    r"unyu|kece|kocak|gokil|syirik|lebay|alay|geje|baper|galau|nyebelin|mengesalkan|keren|mantap|"
    r"parah|gila|seru|asik|asyik|kepo|ngaca|soalnya|soale|karna|pantes|mending|cuekin|rame|entar|"
    r"nyanyi|jamannya|mengomong|ngumung|ngefaen|klepek|emak|emaknya|papahnya|cewek|cowok|cewe|cowo|"
    r"encek|lit|shot|diposting|sinetron|iya|subhanallah|amien|amin|syurga|till|jannah|drg|ofc|style|"
    r"kak|kakak|bang|mas|mbak|teh|om|tante|bro|sis|bun|bunda|kang|min|admin|hbd|oppa|baby|babby|happy|birthday|"
    r"hater|haters|and|the|you|your|my|so|pure|beau|fresh|love|miss|good|best|wish|power|ranger|frozen|no|"
    r"dimana|disini|disana|disitu|dibawah|kesana|kesini|sekedar|kedepannya|buat|biar|ama|"
    r"nya|dulu|tapi|sama|ketemu|bilang|kasih|malah|udah|blm|yg|dgn|sm|dr|tp|bgt|krn|utk|bwt|klo|klw|mam|nikah|"
    r"kellen|mischa|marcel|marcell|luna|ariel|maia|mulan|olga|raffi|rafi|fatin|tulus|vidi|rio|icha|mika|aufar|"
    r"ale|gd|seungri|nagita|rafaharrrr|ranafita|fita|kimmy|matthew|gempi|aurel|arsy|masha|raisa|prilly|rina|"
    r"sule|steven|chloe|ashanty|asanty|dani|maya|nike|ardila|syhahrini|jkt48|bule|habis|artis|pacaran|badanya)\b",
    re.IGNORECASE,
)

REPEAT_CHAR_RE = re.compile(r"(.)\1\1", re.IGNORECASE)
MAX_CSUI_CHARS = 130


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def valid_pair(source, target):
    return bool(source and target and len(source.split()) >= 2 and len(target.split()) >= 2)


def format_csui_target_eyd(target):
    """Apply safe punctuation and capitalization cleanup to already-clean CSUI targets."""
    t = re.sub(r"\s+([,?!.])", r"\1", target)
    t = re.sub(r"([,?!.])(?=[A-Za-z])", r"\1 ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = t.rstrip(",")
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    if t and t[-1] not in ".?!":
        t += "."
    return t


def filter_clean_csui_pair(source, target):
    """Return EYD-formatted (source, target) if CSUI pair is cleanly grammatical, else None."""
    if not valid_pair(source, target):
        return None
    if len(source.split()) < 4 or len(target.split()) < 4:
        return None
    if len(source) > MAX_CSUI_CHARS or len(target) > MAX_CSUI_CHARS:
        return None
    if NOISE_RE.search(source) or NOISE_RE.search(target):
        return None
    if NON_EYD_TGT_RE.search(target) or REPEAT_CHAR_RE.search(target):
        return None
    formatted = format_csui_target_eyd(target)
    if source.casefold().rstrip(".?!") == formatted.casefold().rstrip(".?!"):
        return None
    return source, formatted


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
        type=float,
        default=0.1,
        help="Rasio maksimum sampel CSUI per 1 sampel slang modern EYD (default: 0.1 agar gaya EYD dominan)",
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
        help="Nonaktifkan filter ketat EYD pada korpus CSUI",
    )
    args = parser.parse_args()
    if args.modern_weight <= 0:
        parser.error("--modern-weight harus lebih besar dari 0")

    modern_raw = load_seed()
    aug_count = 0
    if args.augmentation is not None:
        aug_pairs = load_augmentation(args.augmentation)
        aug_count = len(aug_pairs)
        modern_raw.extend(aug_pairs)
    modern = deduplicate(modern_raw)
    modern_keys = {src.casefold() for src, _ in modern}

    csui_raw = load_csui(refresh=args.refresh_csui)
    if args.no_csui_filter:
        csui_filtered = csui_raw
    else:
        csui_filtered = [res for p in csui_raw if (res := filter_clean_csui_pair(*p)) is not None]
    csui_dedup = deduplicate(csui_filtered, blocked_keys=modern_keys)

    rng = random.Random(args.seed)
    rng.shuffle(modern)
    rng.shuffle(csui_dedup)
    max_csui = max(1, int(len(modern) * args.modern_weight))
    csui_selected = csui_dedup[:max_csui]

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
        f"CSUI mentah: {len(csui_raw):,} | CSUI lolos filter EYD: {len(csui_dedup):,} | "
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

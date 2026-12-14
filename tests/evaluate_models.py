"""Evaluate base and fine-tuned Ollama models on the held-out test split."""

import argparse
import json
from pathlib import Path

import jiwer
import requests
import sacrebleu
import yaml

ROOT = Path(__file__).resolve().parents[1]
API_URL = "http://localhost:11434/api/chat"
MODELS = ("qwen2.5:1.5b", "qwen2.5-gaul-ft")


def load_test_data(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [
        (row["messages"][1]["content"], row["messages"][2]["content"])
        for row in rows
    ]


def infer(model, prompt, system_prompt):
    try:
        response = requests.post(API_URL, json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }, timeout=120)
    except requests.ConnectionError as error:
        raise RuntimeError("Ollama belum berjalan. Jalankan Ollama, lalu coba lagi.") from error
    if response.status_code == 404:
        raise RuntimeError(f"Model '{model}' belum tersedia. Tarik model dengan `ollama pull {model}` atau buat model fine-tuned.")
    if not response.ok:
        raise RuntimeError(f"Ollama API gagal ({response.status_code}): {response.text[:300]}")
    try:
        return response.json()["message"]["content"].strip()
    except (ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Respons Ollama tidak memiliki message.content yang valid.") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Evaluasi tiga sampel pertama")
    args = parser.parse_args()
    try:
        samples = load_test_data(ROOT / "data" / "processed" / "test.jsonl")
        if args.dry_run:
            samples = samples[:3]
        if not samples:
            raise RuntimeError("test.jsonl tidak memiliki sampel untuk dievaluasi.")
        config = yaml.safe_load((ROOT / "configs" / "model_config.yaml").read_text(encoding="utf-8"))
        references = [target for _, target in samples]
        print("| Model | ChrF++ | WER | CER |")
        print("|---|---:|---:|---:|")
        for model in MODELS:
            predictions = [infer(model, source, config["prompt"]["system"]) for source, _ in samples]
            chrf = sacrebleu.corpus_chrf(predictions, [references], word_order=2).score
            wer = jiwer.wer(references, predictions)
            cer = jiwer.cer(references, predictions)
            print(f"| {model} | {chrf:.2f} | {wer:.4f} | {cer:.4f} |")
    except (OSError, json.JSONDecodeError, KeyError, IndexError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

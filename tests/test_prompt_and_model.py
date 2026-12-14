import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "model_config.yaml"
SEED_PATH = ROOT / "data" / "raw" / "modern_slang_seed.jsonl"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def validate_dataset_record(record):
    """Validate one JSONL record with system/user/assistant messages."""
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        return False
    messages = record["messages"]
    return (
        [message.get("role") for message in messages if isinstance(message, dict)]
        == ["system", "user", "assistant"]
        and all(
            isinstance(message, dict)
            and isinstance(message.get("content"), str)
            and bool(message["content"].strip())
            for message in messages
        )
    )


def format_chat_prompt(user_text):
    """Return Qwen ChatML messages using the configured system prompt."""
    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError("user_text must be a non-empty string")
    system_prompt = load_config()["prompt"]["system"]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text.strip()},
    ]


def test_model_config_contents():
    config = load_config()
    assert config["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config["prompt"]["system"].strip()
    assert config["lora"] == {
        "r": 16,
        "lora_alpha": 16,
        "lora_dropout": 0,
        "target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ],
    }


def test_dataset_record_example():
    example = {
        "messages": [
            {"role": "system", "content": load_config()["prompt"]["system"]},
            {"role": "user", "content": "gw gbs ikut kls bsk"},
            {"role": "assistant", "content": "Saya tidak bisa mengikuti kelas besok."},
        ]
    }
    assert validate_dataset_record(example)
    assert json.loads(json.dumps(example, ensure_ascii=False))["messages"][2]["content"] == (
        "Saya tidak bisa mengikuti kelas besok."
    )


def test_chat_prompt_uses_configured_system():
    messages = format_chat_prompt("  gw gbs ikut kls bsk  ")
    assert messages[0]["content"] == load_config()["prompt"]["system"]
    assert messages[1] == {"role": "user", "content": "gw gbs ikut kls bsk"}


def test_modern_slang_seed_pairs_are_valid():
    rows = [json.loads(line) for line in SEED_PATH.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 40
    assert all(
        isinstance(row, dict)
        and set(row) == {"informal", "formal"}
        and all(isinstance(row[key], str) and len(row[key].split()) >= 2 for key in row)
        for row in rows
    )
    assert {"informal": "gw gbs ikut kls bsk", "formal": "Saya tidak bisa mengikuti kelas besok."} in rows


def test_generated_splits_follow_chatml_schema():
    for split in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{split}.jsonl"
        assert path.is_file(), f"Jalankan python data/scripts/prepare_dataset.py terlebih dahulu"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert rows
        assert all(validate_dataset_record(row) for row in rows)
        assert all(row["messages"][0]["content"] == load_config()["prompt"]["system"] for row in rows)

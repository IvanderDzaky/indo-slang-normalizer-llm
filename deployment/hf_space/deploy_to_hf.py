"""One-command publisher to deploy qwen2.5-gaul-ft GGUF + Hybrid Gradio Space to Hugging Face.

Prerequisites:
    1. Run `hf auth login` (with a write-scoped Hugging Face token).
    2. Ensure `qwen2.5-gaul-ft.Q4_K_M.gguf` exists locally in repo root or `deployment/`.
    3. Run `python deployment/hf_space/deploy_to_hf.py`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
HF_SPACE_DIR = Path(__file__).resolve().parent
GGUF_NAME = "qwen2.5-gaul-ft.Q4_K_M.gguf"


def find_gguf() -> Path:
    candidates = [ROOT / "deployment" / GGUF_NAME, ROOT / GGUF_NAME]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Berkas {GGUF_NAME} tidak ditemukan di deployment/ maupun root repositori."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-repo-name", default="qwen2.5-gaul-ft-gguf")
    parser.add_argument("--space-repo-name", default="indo-slang-normalizer-llm")
    parser.add_argument("--skip-gguf-upload", action="store_true", help="Lewati unggah GGUF jika sudah ada di HF Hub")
    args = parser.parse_args()

    api = HfApi()
    try:
        user_info = api.whoami()
    except Exception as err:
        print(
            "Belum login ke Hugging Face Hub. Jalankan `hf auth login` terlebih dahulu.\n"
            f"Detail: {err}",
            file=sys.stderr,
        )
        return 1

    username = user_info["name"]
    model_repo_id = f"{username}/{args.model_repo_name}"
    space_repo_id = f"{username}/{args.space_repo_name}"

    print(f"Authenticated as: {username}")
    print(f"Model repo      : https://huggingface.co/{model_repo_id}")
    print(f"Space repo      : https://huggingface.co/spaces/{space_repo_id}")

    # 1. Upload quantized GGUF model to a public Hugging Face model repo
    api.create_repo(repo_id=model_repo_id, repo_type="model", private=False, exist_ok=True)
    if not args.skip_gguf_upload:
        gguf_path = find_gguf()
        print(f"Uploading {gguf_path.name} ({gguf_path.stat().st_size / (1024**2):.1f} MB)...")
        api.upload_file(
            path_or_fileobj=str(gguf_path),
            path_in_repo=GGUF_NAME,
            repo_id=model_repo_id,
            repo_type="model",
            commit_message="Upload qwen2.5-gaul-ft Q4_K_M GGUF (imatrix)",
        )

    # 2. Create/update public Docker Space
    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )
    api.add_space_variable(repo_id=space_repo_id, key="HF_MODEL_REPO", value=model_repo_id)
    api.add_space_variable(repo_id=space_repo_id, key="HF_MODEL_FILENAME", value=GGUF_NAME)

    # Upload minimal runtime bundle
    file_mappings = [
        (HF_SPACE_DIR / "Dockerfile", "Dockerfile"),
        (HF_SPACE_DIR / "README.md", "README.md"),
        (HF_SPACE_DIR / "requirements.txt", "deployment/hf_space/requirements.txt"),
        (ROOT / "deployment" / "app.py", "deployment/app.py"),
    ]
    for src, dst in file_mappings:
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=space_repo_id,
            repo_type="space",
            commit_message=f"Sync {dst}",
        )

    folder_mappings = [
        (ROOT / "configs", "configs"),
        (ROOT / "data" / "glossary", "data/glossary"),
        (ROOT / "docs" / "benchmarks", "docs/benchmarks"),
        (ROOT / "src", "src"),
    ]
    for src_dir, dst_dir in folder_mappings:
        if src_dir.is_dir():
            api.upload_folder(
                folder_path=str(src_dir),
                path_in_repo=dst_dir,
                repo_id=space_repo_id,
                repo_type="space",
                ignore_patterns=["__pycache__", "*.pyc"],
                commit_message=f"Sync {dst_dir}/",
            )

    print("\nSelesai! Space publik sedang dibangun oleh Hugging Face:")
    print(f"URL Publik Space: https://huggingface.co/spaces/{space_repo_id}")
    print(f"Direct App URL  : https://{username.lower().replace('_', '-')}-{args.space_repo_name.lower().replace('_', '-')}.hf.space")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""One-command publisher to deploy qwen2.5-gaul-ft GGUF + Public Space to Hugging Face.

Modes:
    - `--sdk static` (default, FREE forever without HF PRO): deploys WebAssembly llama.cpp
      (`@wllama/wllama`) + Live Dynamic RAG + Guardrail + 92-sample Benchmark Explorer.
    - `--sdk docker` (requires HF PRO for cpu-basic Docker Spaces): deploys Python Gradio 6.x
      server using `llama-cpp-python`.

Prerequisites:
    1. Run `hf auth login`.
    2. Ensure `qwen2.5-gaul-ft.Q4_K_M.gguf` exists locally unless `--skip-gguf-upload` is set.
    3. Run `python deployment/hf_space/deploy_to_hf.py`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
HF_SPACE_DIR = Path(__file__).resolve().parent
STATIC_DIR = HF_SPACE_DIR / "static_app"
GGUF_NAME = "qwen2.5-gaul-ft.Q4_K_M.gguf"


def find_gguf() -> Path:
    for path in (ROOT / "deployment" / GGUF_NAME, ROOT / GGUF_NAME):
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Berkas {GGUF_NAME} tidak ditemukan di deployment/ maupun root repositori."
    )


def upload_static_space(api: HfApi, space_repo_id: str) -> None:
    file_mappings = [
        (STATIC_DIR / "README.md", "README.md"),
        (STATIC_DIR / "index.html", "index.html"),
        (ROOT / "data" / "glossary" / "eyd_slang_glossary.json", "data/eyd_slang_glossary.json"),
        (ROOT / "docs" / "benchmarks" / "hybrid_ablation_results.json", "data/hybrid_ablation_results.json"),
        (ROOT / "docs" / "assets" / "hybrid_ablation_ood.png", "assets/hybrid_ablation_ood.png"),
        (ROOT / "docs" / "assets" / "ood_category_breakdown.png", "assets/ood_category_breakdown.png"),
        (ROOT / "docs" / "assets" / "loss_curve.png", "assets/loss_curve.png"),
    ]
    for src, dst in file_mappings:
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=space_repo_id,
            repo_type="space",
            commit_message=f"Sync static Space asset: {dst}",
        )


def upload_docker_space(api: HfApi, space_repo_id: str, model_repo_id: str) -> None:
    api.add_space_variable(repo_id=space_repo_id, key="HF_MODEL_REPO", value=model_repo_id)
    api.add_space_variable(repo_id=space_repo_id, key="HF_MODEL_FILENAME", value=GGUF_NAME)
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
    for src_dir, dst_dir in (
        (ROOT / "configs", "configs"),
        (ROOT / "data" / "glossary", "data/glossary"),
        (ROOT / "docs" / "benchmarks", "docs/benchmarks"),
        (ROOT / "src", "src"),
    ):
        if src_dir.is_dir():
            api.upload_folder(
                folder_path=str(src_dir),
                path_in_repo=dst_dir,
                repo_id=space_repo_id,
                repo_type="space",
                ignore_patterns=["__pycache__", "*.pyc"],
                commit_message=f"Sync {dst_dir}/",
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", default="static", choices=["static", "docker"])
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
    print(f"SDK mode        : {args.sdk}")
    print(f"Model repo      : https://huggingface.co/{model_repo_id}")
    print(f"Space repo      : https://huggingface.co/spaces/{space_repo_id}")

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

    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk=args.sdk,
        private=False,
        exist_ok=True,
    )
    if args.sdk == "static":
        upload_static_space(api, space_repo_id)
        direct_url = f"https://{username.lower().replace('_', '-')}-{args.space_repo_name.lower().replace('_', '-')}.static.hf.space"
    else:
        upload_docker_space(api, space_repo_id, model_repo_id)
        direct_url = f"https://{username.lower().replace('_', '-')}-{args.space_repo_name.lower().replace('_', '-')}.hf.space"

    print("\nSelesai! Space publik telah diterbitkan:")
    print(f"URL Publik Space: https://huggingface.co/spaces/{space_repo_id}")
    print(f"Direct App URL  : {direct_url}")
    print(f"Model Hub GGUF  : https://huggingface.co/{model_repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

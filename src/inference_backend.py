"""Unified inference backend abstraction for local Ollama and public llama.cpp (HF Spaces)."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence


class InferenceBackend(ABC):
    """Minimal chat-completion interface returning (output_text, latency_sec)."""

    name: str = "abstract"

    @abstractmethod
    def chat(
        self,
        model: str,
        messages: Sequence[dict[str, str]],
        options: dict | None = None,
    ) -> tuple[str, float]:
        raise NotImplementedError

    def supports_base_comparison(self) -> bool:
        return True


class OllamaBackend(InferenceBackend):
    """Local Ollama HTTP daemon backend."""

    name = "ollama"

    def __init__(self, host: str | None = None) -> None:
        import ollama

        self._ollama = ollama
        self._host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self._client = ollama.Client(host=self._host)

    def chat(
        self,
        model: str,
        messages: Sequence[dict[str, str]],
        options: dict | None = None,
    ) -> tuple[str, float]:
        t0 = time.perf_counter()
        try:
            response = self._client.chat(
                model=model,
                messages=list(messages),
                options=options or {"temperature": 0.1, "top_p": 0.9, "num_predict": 128},
            )
            elapsed = time.perf_counter() - t0
            return response["message"]["content"].strip(), elapsed
        except self._ollama.ResponseError as err:
            raise RuntimeError(
                f"Error Ollama ({model}): {err.error}. Pastikan model sudah tersedia (`ollama list`)."
            ) from err
        except Exception as err:
            raise RuntimeError(
                f"Gagal terhubung ke layanan Ollama lokal di {self._host} ({err}). "
                "Pastikan daemon Ollama berjalan."
            ) from err


class LlamaCppBackend(InferenceBackend):
    """Direct GGUF CPU/GPU inference backend via llama-cpp-python (ideal for HF Spaces Docker)."""

    name = "llama_cpp"

    def __init__(
        self,
        ft_gguf_path: str | Path | None = None,
        base_gguf_path: str | Path | None = None,
        hf_model_repo: str | None = None,
        hf_model_filename: str = "qwen2.5-gaul-ft.Q4_K_M.gguf",
        base_hf_repo: str | None = None,
        base_hf_filename: str | None = None,
        n_ctx: int = 1024,
        n_threads: int | None = None,
    ) -> None:
        self.ft_gguf_path = Path(ft_gguf_path) if ft_gguf_path else self._env_path("FT_GGUF_PATH")
        self.base_gguf_path = Path(base_gguf_path) if base_gguf_path else self._env_path("BASE_GGUF_PATH")
        self.hf_model_repo = hf_model_repo or os.environ.get("HF_MODEL_REPO", "")
        self.hf_model_filename = os.environ.get("HF_MODEL_FILENAME", hf_model_filename)
        self.model_gguf_url = os.environ.get("MODEL_GGUF_URL", "")
        self.base_hf_repo = base_hf_repo or os.environ.get("BASE_HF_REPO", "")
        self.base_hf_filename = base_hf_filename or os.environ.get("BASE_HF_FILENAME", "")
        self.n_ctx = int(os.environ.get("LLAMA_N_CTX", n_ctx))
        self.n_threads = n_threads or max(1, (os.cpu_count() or 2))
        self._cache: dict[str, object] = {}

    @staticmethod
    def _env_path(key: str) -> Path | None:
        val = os.environ.get(key, "").strip()
        return Path(val) if val else None

    def supports_base_comparison(self) -> bool:
        return bool(
            (self.base_gguf_path and self.base_gguf_path.is_file())
            or (self.base_hf_repo and self.base_hf_filename)
        )

    def _download_ft_if_needed(self) -> Path:
        if self.ft_gguf_path and self.ft_gguf_path.is_file():
            return self.ft_gguf_path

        default_local = Path(__file__).resolve().parents[1] / "deployment" / self.hf_model_filename
        if default_local.is_file():
            return default_local

        cache_dir = Path(os.environ.get("MODEL_CACHE_DIR", "/tmp/models"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_cached = cache_dir / self.hf_model_filename
        if local_cached.is_file() and local_cached.stat().st_size > 100_000_000:
            return local_cached

        if self.hf_model_repo:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=self.hf_model_repo,
                filename=self.hf_model_filename,
                local_dir=str(cache_dir),
            )
            return Path(downloaded)

        if self.model_gguf_url:
            import gdown

            gdown.download(self.model_gguf_url, str(local_cached), quiet=False, fuzzy=True)
            if local_cached.is_file():
                return local_cached

        raise RuntimeError(
            "Model GGUF tidak ditemukan. Set HF_MODEL_REPO, MODEL_GGUF_URL, atau FT_GGUF_PATH."
        )

    def _download_base_if_needed(self) -> Path:
        if self.base_gguf_path and self.base_gguf_path.is_file():
            return self.base_gguf_path
        if self.base_hf_repo and self.base_hf_filename:
            from huggingface_hub import hf_hub_download

            cache_dir = Path(os.environ.get("MODEL_CACHE_DIR", "/tmp/models"))
            cache_dir.mkdir(parents=True, exist_ok=True)
            downloaded = hf_hub_download(
                repo_id=self.base_hf_repo,
                filename=self.base_hf_filename,
                local_dir=str(cache_dir),
            )
            return Path(downloaded)
        raise RuntimeError("Model pembanding base GGUF belum dikonfigurasi pada mode llama_cpp.")

    def _get_llm(self, model_role: str):
        if model_role in self._cache:
            return self._cache[model_role]
        from llama_cpp import Llama

        is_base = model_role.startswith("qwen2.5:1.5b") or "base" in model_role
        model_path = self._download_base_if_needed() if is_base else self._download_ft_if_needed()
        llm = Llama(
            model_path=str(model_path),
            chat_format="chatml",
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            verbose=False,
        )
        self._cache[model_role] = llm
        return llm

    def chat(
        self,
        model: str,
        messages: Sequence[dict[str, str]],
        options: dict | None = None,
    ) -> tuple[str, float]:
        opts = options or {}
        t0 = time.perf_counter()
        llm = self._get_llm(model)
        result = llm.create_chat_completion(
            messages=list(messages),
            temperature=float(opts.get("temperature", 0.1)),
            top_p=float(opts.get("top_p", 0.9)),
            max_tokens=int(opts.get("num_predict", 128)),
            stop=["<|im_start|>", "<|im_end|>"],
        )
        elapsed = time.perf_counter() - t0
        content = result["choices"][0]["message"]["content"].strip()
        return content, elapsed


def create_backend(backend_name: str | None = None) -> InferenceBackend:
    selected = (backend_name or os.environ.get("INFERENCE_BACKEND", "ollama")).strip().lower()
    if selected == "ollama":
        return OllamaBackend()
    if selected == "llama_cpp":
        return LlamaCppBackend()
    raise ValueError(f"INFERENCE_BACKEND tidak dikenali: {selected!r} (pilih 'ollama' atau 'llama_cpp').")

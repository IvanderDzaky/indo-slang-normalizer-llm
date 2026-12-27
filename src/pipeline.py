"""End-to-end Hybrid Indonesian Slang Normalization Pipeline (QLoRA + RAG + Guardrail)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import yaml

from src.diff_analyzer import DiffAnalysis, analyze_normalization_diff
from src.guardrail import GuardrailReport, NormalizationGuardrail
from src.inference_backend import InferenceBackend
from src.slang_rag import GlossaryEntry, SlangGlossaryRAG

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "model_config.yaml"

REGISTER_LABELS: dict[str, str] = {
    "eyd_standar": "EYD V Baku (Dokumen & Laporan)",
    "santun_akademik": "Santun Akademik (Chat Dosen / Email Kampus)",
    "profesional_ringkas": "Profesional Bisnis (Layanan Publik / Kantor)",
}


def format_register(eyd_text: str, register: str = "eyd_standar") -> str:
    """Adapt verified EYD V core text into the chosen communication register without inventing facts."""
    core = (eyd_text or "").strip()
    if not core or register == "eyd_standar":
        return core

    if register == "santun_akademik":
        # Light polite academic framing keeping core semantics intact
        body = core
        # Soften blunt imperatives into polite academic phrasing
        body = re.sub(r"^Tolong\s+", "Mohon perkenan Bapak/Ibu untuk ", body)
        body = re.sub(r"^Boleh(?:kah)?\s+saya\s+", "Apakah diperkenankan saya ", body)
        if not body.startswith(("Selamat", "Mohon izin", "Yth.")):
            # Lowercase leading non-proper-noun clause word after comma greeting
            first_word = body.split()[0] if body.split() else ""
            if first_word not in {"Saya", "Anda", "Bapak", "Ibu", "Apakah", "Mohon", "Pak", "Bu"} and len(body) > 1:
                body_clause = body[0].lower() + body[1:]
            else:
                body_clause = body
            return f"Selamat pagi/siang Bapak/Ibu. Mohon izin menyampaikan, {body_clause} Terima kasih atas perhatiannya."
        return f"{body} Terima kasih atas perhatian Bapak/Ibu."

    if register == "profesional_ringkas":
        body = core
        body = re.sub(r"^Tolong\s+", "Mohon bantuannya untuk ", body)
        body = re.sub(r"\bkamu\b", "Anda", body, flags=re.IGNORECASE)
        body = re.sub(r"\bngomong-ngomong,\s*", "", body, flags=re.IGNORECASE)
        if body and body[0].islower():
            body = body[0].upper() + body[1:]
        if not body.endswith(("Terima kasih.", "terima kasih.")):
            return f"{body} Terima kasih."
        return body

    raise ValueError(f"Register tidak dikenali: {register!r}")


@dataclass
class NormalizationResult:
    source_text: str
    raw_output: str
    final_output: str
    eyd_core_output: str
    register: str
    latency_sec: float
    rag_hits: list[GlossaryEntry] = field(default_factory=list)
    all_glossary_hits: list[GlossaryEntry] = field(default_factory=list)
    guardrail: GuardrailReport | None = None
    diff: DiffAnalysis | None = None


class HybridNormalizerPipeline:
    """Orchestrates QLoRA model inference with Dynamic Slang-EYD RAG, Guardrail & Diff."""

    def __init__(
        self,
        backend: InferenceBackend,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        rag: SlangGlossaryRAG | None = None,
        guardrail: NormalizationGuardrail | None = None,
    ) -> None:
        self.backend = backend
        self.config_path = Path(config_path)
        cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.base_model: str = "qwen2.5:1.5b"
        self.ft_model: str = cfg.get("ollama_model_name", "qwen2.5-gaul-ft")
        self.system_prompt: str = cfg["prompt"]["system"]
        gen = cfg.get("generation", {})
        self.gen_options = {
            "temperature": gen.get("temperature", 0.1),
            "top_p": gen.get("top_p", 0.9),
            "num_predict": gen.get("max_new_tokens", 128),
        }
        hyb = cfg.get("hybrid", {})
        glossary_path = ROOT / hyb.get("glossary_path", "data/glossary/eyd_slang_glossary.json")
        self.rag = rag or SlangGlossaryRAG(
            glossary_path=glossary_path,
            fuzzy_threshold=float(hyb.get("rag_fuzzy_threshold", 0.78)),
        )
        self.guardrail = guardrail or NormalizationGuardrail()
        self.rag_mode_ft: str = hyb.get("rag_mode_ft", "oov_only")
        self.rag_mode_base: str = hyb.get("rag_mode_base", "all")
        self.rag_strategy_ft: str = hyb.get("rag_strategy_ft", "pre_ground")
        self.rag_strategy_base: str = hyb.get("rag_strategy_base", "system_prompt")
        self.rag_top_k: int = int(hyb.get("rag_top_k", 6))
        self.max_retries: int = int(hyb.get("guardrail_max_retries", 1))
        self.retry_temperature: float = float(hyb.get("guardrail_retry_temperature", 0.05))

    def _build_messages(
        self,
        source_text: str,
        rag_hits: list[GlossaryEntry],
        rag_strategy: str = "system_prompt",
        extra_instruction: str = "",
    ) -> list[dict[str, str]]:
        if rag_strategy == "pre_ground":
            sys_prompt = self.system_prompt
            user_text = self.rag.pre_ground_text(source_text.strip(), rag_hits)
        else:
            sys_prompt = self.rag.build_rag_system_prompt(self.system_prompt, rag_hits)
            user_text = source_text.strip()
        if extra_instruction:
            sys_prompt = f"{sys_prompt}\n{extra_instruction}"
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ]

    def normalize(
        self,
        text: str,
        model: str | None = None,
        use_rag: bool = True,
        rag_mode: str | None = None,
        rag_strategy: str | None = None,
        use_guardrail: bool = True,
        register: str = "eyd_standar",
        allow_retry: bool = True,
    ) -> NormalizationResult:
        source = (text or "").strip()
        target_model = model or self.ft_model
        if not source:
            empty_report = GuardrailReport(cleaned_text="", passed=True)
            return NormalizationResult(
                source_text="",
                raw_output="",
                final_output="",
                eyd_core_output="",
                register=register,
                latency_sec=0.0,
                guardrail=empty_report,
            )

        is_base = target_model.startswith("qwen2.5:1.5b") or "base" in target_model
        selected_mode = rag_mode or (self.rag_mode_base if is_base else self.rag_mode_ft)
        selected_strategy = rag_strategy or (self.rag_strategy_base if is_base else self.rag_strategy_ft)

        all_hits = self.rag.retrieve(source, mode="all", top_k=10)
        rag_hits = self.rag.retrieve(source, mode=selected_mode, top_k=self.rag_top_k) if use_rag else []

        messages = self._build_messages(source, rag_hits, rag_strategy=selected_strategy)
        raw_out, latency = self.backend.chat(target_model, messages, self.gen_options)

        if use_guardrail:
            report = self.guardrail.audit(source, raw_out, rag_entries=rag_hits, apply_polish=True)
            if allow_retry and not report.passed and self.max_retries > 0:
                retry_instruction = self.guardrail.build_retry_instruction(
                    report.high_severity_issues,
                    rag_entries=rag_hits,
                )
                retry_messages = self._build_messages(
                    source,
                    rag_hits,
                    rag_strategy=selected_strategy,
                    extra_instruction=retry_instruction,
                )
                retry_opts = dict(self.gen_options, temperature=self.retry_temperature)
                retry_raw, retry_sec = self.backend.chat(target_model, retry_messages, retry_opts)
                latency += retry_sec
                retry_report = self.guardrail.audit(
                    source, retry_raw, rag_entries=rag_hits, apply_polish=True
                )
                report.retried = True
                orig_err = len(report.high_severity_issues)
                new_err = len(retry_report.high_severity_issues)
                if new_err < orig_err:
                    retry_report.retried = True
                    retry_report.retry_accepted = True
                    report = retry_report
            eyd_core = report.cleaned_text
        else:
            eyd_core = raw_out.strip()
            report = self.guardrail.audit(source, raw_out, rag_entries=rag_hits, apply_polish=False)

        final_out = format_register(eyd_core, register=register)
        diff = analyze_normalization_diff(
            source,
            eyd_core,
            all_glossary_hits=all_hits,
            guardrail_report=report,
        )

        return NormalizationResult(
            source_text=source,
            raw_output=raw_out,
            final_output=final_out,
            eyd_core_output=eyd_core,
            register=register,
            latency_sec=latency,
            rag_hits=rag_hits,
            all_glossary_hits=all_hits,
            guardrail=report,
            diff=diff,
        )

    def normalize_batch(
        self,
        texts: Iterable[str],
        use_rag: bool = True,
        use_guardrail: bool = True,
        register: str = "eyd_standar",
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[NormalizationResult]:
        items = [t.strip() for t in texts if t and t.strip()]
        total = len(items)
        results: list[NormalizationResult] = []
        for idx, item in enumerate(items, start=1):
            results.append(
                self.normalize(
                    item,
                    model=self.ft_model,
                    use_rag=use_rag,
                    use_guardrail=use_guardrail,
                    register=register,
                )
            )
            if on_progress:
                on_progress(idx, total)
        return results

"""Run 4-way empirical ablation across In-Domain (test.jsonl) and OOD (ood_eval.jsonl).

Configurations evaluated via live Ollama (using configs/model_config.yaml options):
  1. qwen2.5:1.5b (Base Zero-Shot)
  2. qwen2.5:1.5b + RAG (Base + Dynamic Slang-EYD RAG, mode='all')
  3. qwen2.5-gaul-ft (Fine-Tuned QLoRA 4-Bit, Q4_K_M + imatrix)
  4. qwen2.5-gaul-ft + RAG + Guardrail (Full Hybrid Architecture)

Metrics:
  - ChrF++ (word_order=2)
  - WER / CER (jiwer)
  - Semantic Similarity (sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
  - Guardrail Pass Rate (%), Auto-Fixes, Retries, Accepted Retries, Mean Latency
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jiwer
import sacrebleu
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference_backend import OllamaBackend
from src.pipeline import HybridNormalizerPipeline
from src.semantic_eval import DEFAULT_SEMANTIC_MODEL, SemanticFidelityScorer

IN_DOMAIN_PATH = ROOT / "data" / "processed" / "test.jsonl"
OOD_PATH = ROOT / "data" / "benchmarks" / "ood_eval.jsonl"
RESULTS_PATH = ROOT / "docs" / "benchmarks" / "hybrid_ablation_results.json"


def load_in_domain(path: Path = IN_DOMAIN_PATH) -> list[dict]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [
        {
            "id": f"id-{i:02d}",
            "category": "in_domain",
            "informal": r["messages"][1]["content"],
            "formal": r["messages"][2]["content"],
        }
        for i, r in enumerate(rows, start=1)
    ]


def load_ood(path: Path = OOD_PATH) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def compute_metrics(
    samples: list[dict],
    predictions: list[str],
    sem_scores: list[float],
    pass_flags: list[bool],
    latencies: list[float],
    fixes_count: int,
    retries_count: int,
    retries_accepted: int,
) -> dict:
    refs = [s["formal"] for s in samples]
    return {
        "n_samples": len(samples),
        "chrf": round(float(sacrebleu.corpus_chrf(predictions, [refs], word_order=2).score), 2),
        "wer": round(float(jiwer.wer(refs, predictions)), 4),
        "cer": round(float(jiwer.cer(refs, predictions)), 4),
        "semantic_similarity": round(float(sum(sem_scores) / len(sem_scores)), 4) if sem_scores else 0.0,
        "guardrail_pass_rate": round(float(sum(pass_flags) / len(pass_flags) * 100.0), 1) if pass_flags else 0.0,
        "mean_latency_sec": round(float(sum(latencies) / len(latencies)), 3) if latencies else 0.0,
        "auto_fixes_total": fixes_count,
        "retries_total": retries_count,
        "retries_accepted": retries_accepted,
    }


def evaluate_config(
    pipe: HybridNormalizerPipeline,
    scorer: SemanticFidelityScorer,
    samples: list[dict],
    config_id: str,
    label: str,
    model: str,
    use_rag: bool,
    rag_mode: str | None,
    use_guardrail: bool,
) -> dict:
    preds: list[str] = []
    pass_flags: list[bool] = []
    latencies: list[float] = []
    details: list[dict] = []
    fixes_total = 0
    retries_total = 0
    retries_accepted = 0

    for s in samples:
        res = pipe.normalize(
            s["informal"],
            model=model,
            use_rag=use_rag,
            rag_mode=rag_mode,
            use_guardrail=use_guardrail,
            register="eyd_standar",
            allow_retry=use_guardrail,
        )
        preds.append(res.final_output)
        passed = bool(res.guardrail.passed) if res.guardrail else True
        pass_flags.append(passed)
        latencies.append(res.latency_sec)
        fixes = list(res.guardrail.fixes_applied) if res.guardrail else []
        issues = [{"code": i.code, "severity": i.severity, "message": i.message} for i in (res.guardrail.issues if res.guardrail else [])]
        if res.guardrail:
            fixes_total += len(fixes)
            retries_total += int(res.guardrail.retried)
            retries_accepted += int(res.guardrail.retry_accepted)
        details.append(
            {
                "id": s["id"],
                "category": s["category"],
                "informal": s["informal"],
                "reference": s["formal"],
                "raw_output": res.raw_output,
                "prediction": res.final_output,
                "rag_terms": [h.matched_form or h.term for h in res.rag_hits],
                "guardrail_passed": passed,
                "fixes_applied": fixes,
                "issues": issues,
                "retried": bool(res.guardrail.retried) if res.guardrail else False,
                "retry_accepted": bool(res.guardrail.retry_accepted) if res.guardrail else False,
                "latency_sec": round(res.latency_sec, 3),
            }
        )

    refs = [s["formal"] for s in samples]
    sem_scores = scorer.score_pairs(refs, preds)
    for d, sc in zip(details, sem_scores):
        d["semantic_similarity"] = round(sc, 4)

    overall = compute_metrics(
        samples, preds, sem_scores, pass_flags, latencies,
        fixes_total, retries_total, retries_accepted,
    )

    by_category: dict[str, dict] = {}
    cats = sorted({s["category"] for s in samples})
    if len(cats) > 1:
        for cat in cats:
            idx = [i for i, s in enumerate(samples) if s["category"] == cat]
            c_samples = [samples[i] for i in idx]
            c_preds = [preds[i] for i in idx]
            c_sems = [sem_scores[i] for i in idx]
            c_pass = [pass_flags[i] for i in idx]
            c_lat = [latencies[i] for i in idx]
            c_fix = sum(len(details[i]["fixes_applied"]) for i in idx)
            c_ret = sum(int(details[i]["retried"]) for i in idx)
            c_acc = sum(int(details[i]["retry_accepted"]) for i in idx)
            by_category[cat] = compute_metrics(
                c_samples, c_preds, c_sems, c_pass, c_lat, c_fix, c_ret, c_acc
            )

    return {
        "config_id": config_id,
        "label": label,
        "model": model,
        "use_rag": use_rag,
        "rag_mode": rag_mode,
        "use_guardrail": use_guardrail,
        "metrics": overall,
        "by_category": by_category,
        "samples": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Evaluasi 3 sampel per benchmark")
    parser.add_argument("--semantic-backend", default="sentence_transformers", choices=["sentence_transformers", "lexical_tfidf"])
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "model_config.yaml").read_text(encoding="utf-8"))
    sem_model = cfg.get("hybrid", {}).get("semantic_model", DEFAULT_SEMANTIC_MODEL)

    in_domain = load_in_domain()
    ood = load_ood()
    if args.dry_run:
        in_domain = in_domain[:3]
        ood = ood[:3]

    print(f"Initializing Ollama backend & semantic scorer ({args.semantic_backend}: {sem_model})...")
    backend = OllamaBackend()
    pipe = HybridNormalizerPipeline(backend)
    scorer = SemanticFidelityScorer(backend=args.semantic_backend, model_name=sem_model)

    configs = [
        ("base", "Base (qwen2.5:1.5b)", pipe.base_model, False, None, False),
        ("base_rag", "Base + Dynamic RAG", pipe.base_model, True, "all", False),
        ("qlora", "QLoRA (qwen2.5-gaul-ft)", pipe.ft_model, False, None, False),
        ("hybrid", "Hybrid (QLoRA + RAG + Guardrail)", pipe.ft_model, True, "oov_only", True),
    ]

    t_start = time.perf_counter()
    results = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "inference_backend": backend.name,
            "generation_options": pipe.gen_options,
            "semantic_backend": args.semantic_backend,
            "semantic_model": sem_model if args.semantic_backend == "sentence_transformers" else "char_wb_tfidf_3_5",
            "glossary_entries": len(pipe.rag.entries),
            "in_domain_n": len(in_domain),
            "ood_n": len(ood),
            "dry_run": args.dry_run,
        },
        "benchmarks": {"in_domain": {}, "ood": {}},
    }

    # Order by model to minimize Ollama VRAM swaps across both benchmarks
    run_order = [
        ("in_domain", in_domain, "base", "Base (qwen2.5:1.5b)", pipe.base_model, False, None, False),
        ("in_domain", in_domain, "base_rag", "Base + Dynamic RAG", pipe.base_model, True, "all", False),
        ("ood", ood, "base", "Base (qwen2.5:1.5b)", pipe.base_model, False, None, False),
        ("ood", ood, "base_rag", "Base + Dynamic RAG", pipe.base_model, True, "all", False),
        ("in_domain", in_domain, "qlora", "QLoRA (qwen2.5-gaul-ft)", pipe.ft_model, False, None, False),
        ("in_domain", in_domain, "hybrid", "Hybrid (QLoRA + RAG + Guardrail)", pipe.ft_model, True, "oov_only", True),
        ("ood", ood, "qlora", "QLoRA (qwen2.5-gaul-ft)", pipe.ft_model, False, None, False),
        ("ood", ood, "hybrid", "Hybrid (QLoRA + RAG + Guardrail)", pipe.ft_model, True, "oov_only", True),
    ]

    for bench_name, dataset, cid, label, model, use_rag, rag_mode, use_guardrail in run_order:
        entry = evaluate_config(
            pipe, scorer, dataset, cid, label, model, use_rag, rag_mode, use_guardrail
        )
        results["benchmarks"][bench_name][cid] = entry
        m = entry["metrics"]
        print(
            f"[{bench_name}] {label:34s} | ChrF++={m['chrf']:5.2f} | WER={m['wer']:.4f} | "
            f"CER={m['cer']:.4f} | Sem={m['semantic_similarity']:.4f} | "
            f"Pass={m['guardrail_pass_rate']:5.1f}% | Lat={m['mean_latency_sec']:.2f}s",
            flush=True,
        )

    # Identify concrete before/after examples where hybrid improved over plain QLoRA
    highlights = []
    qlora_ood = {r["id"]: r for r in results["benchmarks"]["ood"]["qlora"]["samples"]}
    hybrid_ood = {r["id"]: r for r in results["benchmarks"]["ood"]["hybrid"]["samples"]}
    for sid, h in hybrid_ood.items():
        q = qlora_ood[sid]
        delta_sem = round(h["semantic_similarity"] - q["semantic_similarity"], 4)
        if delta_sem > 0.02 or (not q["guardrail_passed"] and h["guardrail_passed"]) or h["fixes_applied"]:
            highlights.append(
                {
                    "id": sid,
                    "category": h["category"],
                    "informal": h["informal"],
                    "reference": h["reference"],
                    "qlora_output": q["prediction"],
                    "hybrid_output": h["prediction"],
                    "qlora_sem": q["semantic_similarity"],
                    "hybrid_sem": h["semantic_similarity"],
                    "delta_sem": delta_sem,
                    "rag_terms": h["rag_terms"],
                    "fixes_applied": h["fixes_applied"],
                    "retry_accepted": h["retry_accepted"],
                }
            )
    highlights.sort(key=lambda x: x["delta_sem"], reverse=True)
    results["highlights"] = highlights[:12]
    results["metadata"]["elapsed_sec"] = round(time.perf_counter() - t_start, 2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full results to: {args.output} ({results['metadata']['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline unit tests for the Hybrid QLoRA + Dynamic RAG + Guardrail pipeline."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diff_analyzer import analyze_normalization_diff
from src.guardrail import NormalizationGuardrail
from src.inference_backend import InferenceBackend
from src.pipeline import HybridNormalizerPipeline, format_register
from src.semantic_eval import SemanticFidelityScorer
from src.slang_rag import SlangGlossaryRAG

GLOSSARY_PATH = ROOT / "data" / "glossary" / "eyd_slang_glossary.json"
OOD_PATH = ROOT / "data" / "benchmarks" / "ood_eval.jsonl"
PROCESSED_DIR = ROOT / "data" / "processed"


class MockBackend(InferenceBackend):
    name = "mock"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, model, messages, options=None):
        self.calls.append({"model": model, "messages": list(messages), "options": options})
        text = self._responses.pop(0) if self._responses else "Saya sudah mengerti."
        return text, 0.01


def test_glossary_schema_and_size():
    entries = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
    assert len(entries) >= 100
    seen = set()
    for e in entries:
        assert {"term", "formal", "category", "priority"}.issubset(e)
        assert e["term"].strip() and e["formal"].strip()
        assert e["priority"] in {"oov", "core", "eyd_rule"}
        key = e["term"].casefold()
        assert key not in seen, f"Duplicate term: {e['term']}"
        seen.add(key)


def test_rag_oov_only_vs_all_and_fuzzy_elongation():
    rag = SlangGlossaryRAG(GLOSSARY_PATH)
    hits_oov = rag.retrieve("gpp gw salfok sm kalcerrr dosbing", mode="oov_only")
    oov_terms = {h.term for h in hits_oov}
    assert "salfok" in oov_terms
    assert "kalcer" in oov_terms
    assert "dosbing" in oov_terms
    assert "gpp" not in oov_terms  # core term suppressed in oov_only mode

    hits_all = rag.retrieve("gpp gw salfok", mode="all")
    all_terms = {h.term for h in hits_all}
    assert "gpp" in all_terms
    assert "salfok" in all_terms


def test_rag_dynamic_custom_term_runtime():
    rag = SlangGlossaryRAG(GLOSSARY_PATH)
    rag.add_custom_term("ngampusin", "pergi ke kampus untuk", category="custom_oov")
    hits = rag.retrieve("besok saya mau ngampusin tugas akhir", mode="oov_only")
    assert hits and hits[0].term == "ngampusin"
    assert hits[0].source == "custom"
    prompt = rag.build_rag_system_prompt("BASE", hits)
    assert "ngampusin = pergi ke kampus untuk" in prompt
    grounded = rag.pre_ground_text("besok saya mau ngampusin tugas akhir", hits)
    assert grounded == "besok saya mau pergi ke kampus untuk tugas akhir"
    assert rag.remove_custom_terms() == 1


def test_guardrail_eyd_polish_and_question_punctuation():
    g = NormalizationGuardrail()
    polished, fixes = g.apply_eyd_polish(
        "meeting di-reschedule jd jam 11 siang",
        'Hasil: "rapat dijadwalkan ulang menjadi pukul satu belas siang"',
    )
    assert polished == "Rapat dijadwalkan ulang menjadi pukul sebelas siang."
    assert any("sebelas" in f for f in fixes)

    q_pol, _ = g.apply_eyd_polish("blh pinjem buku km sebentar ga", "Bolehkah saya meminjam buku Anda sebentar")
    assert q_pol.endswith("?")

    eyd_pol, _ = g.apply_eyd_polish(
        "beritahu analisa resiko praktek",
        "tolong beritahu analisa resiko praktek dengan handphone",
    )
    assert eyd_pol == "Tolong beri tahu analisis risiko praktik dengan telepon genggam."


def test_guardrail_catches_pronoun_direction_and_hallucination():
    g = NormalizationGuardrail()
    r_dir = g.audit("blh pinjem charger hp sebentar ga?", "Apakah Anda ingin meminjamkan pengisi daya?")
    assert not r_dir.passed
    assert any(i.code == "direction_flip" for i in r_dir.issues)

    r_pron = g.audit("sy udh ngisi kuesioner penelitian km", "Saya sudah mengisi kuesioner penelitian saya.")
    assert not r_pron.passed
    assert any(i.code == "pronoun_shift" for i in r_pron.issues)

    r_hal = g.audit("dia nge-ghosting gw kemarin", "Dia berhenti menelepon saya kemarin.")
    assert not r_hal.passed
    assert any(i.code == "hallucination_detail" for i in r_hal.issues)

    r_clean = g.audit(
        "dia nge-ghosting gw kemarin",
        "Dia tiba-tiba berhenti menghubungi saya kemarin.",
    )
    assert r_clean.passed


def test_guardrail_number_preservation():
    g = NormalizationGuardrail()
    r_bad = g.audit("rapat pindah jam 11 siang", "Rapat pindah siang ini.")
    assert any(i.code == "number_missing" for i in r_bad.issues)
    r_ok = g.audit("rapat pindah jam 11 siang", "Rapat pindah pukul satu belas siang.")
    assert r_ok.passed
    assert "sebelas" in r_ok.cleaned_text.casefold()


def test_pipeline_retry_accepts_cleaner_output():
    mock = MockBackend([
        "Apakah Anda ingin meminjamkan buku Anda sebentar?",
        "Bolehkah saya meminjam buku Anda sebentar?",
    ])
    pipe = HybridNormalizerPipeline(mock)
    res = pipe.normalize("blh pinjem buku km sebentar ga?", use_rag=True, use_guardrail=True)
    assert res.guardrail.retried is True
    assert res.guardrail.retry_accepted is True
    assert res.guardrail.passed is True
    assert "meminjam" in res.final_output and "meminjamkan" not in res.final_output


def test_pipeline_retry_rejects_regression():
    mock = MockBackend([
        "Apakah Anda ingin meminjamkan buku Anda?",
        "blh pinjem buku km ya?",  # worse: residual slang + uncapitalized
    ])
    pipe = HybridNormalizerPipeline(mock)
    res = pipe.normalize("blh pinjem buku km sebentar ga?", use_rag=True, use_guardrail=True)
    assert res.guardrail.retried is True
    assert res.guardrail.retry_accepted is False


def test_multi_register_formatting():
    core = "Tolong kirim berkas laporan besok."
    assert format_register(core, "eyd_standar") == core
    akad = format_register(core, "santun_akademik")
    assert "Bapak/Ibu" in akad and "Terima kasih" in akad
    pro = format_register(core, "profesional_ringkas")
    assert pro.startswith("Mohon bantuannya") and pro.endswith("Terima kasih.")


def test_diff_analyzer_and_batch():
    rag = SlangGlossaryRAG(GLOSSARY_PATH)
    hits = rag.retrieve("gw salfok sm dosbing", mode="all")
    diff = analyze_normalization_diff("gw salfok sm dosbing", "Saya salah fokus dengan dosen pembimbing.", hits)
    assert "diff-del" in diff.diff_html and "diff-add" in diff.diff_html
    assert diff.informal_ratio > 0
    assert diff.eyd_compliance_score == 100
    assert any(row[1] == "Kampus / Akademik" for row in diff.change_rows)

    mock = MockBackend(["Saya tidak bisa mengikuti kelas.", "Tolong kirim tugasnya."])
    pipe = HybridNormalizerPipeline(mock)
    batch = pipe.normalize_batch(["gw gbs ikut kls", "tlg kirim tgsnya"])
    assert len(batch) == 2


def test_semantic_tfidf_fallback():
    scorer = SemanticFidelityScorer(backend="lexical_tfidf")
    high = scorer.score_pair("Saya tidak bisa datang besok.", "Saya tidak dapat datang besok.")
    low = scorer.score_pair("Saya tidak bisa datang besok.", "Cuaca sore ini sangat cerah.")
    assert high > low


def test_ood_benchmark_integrity_and_zero_leakage():
    rows = [json.loads(ln) for ln in OOD_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 40
    cats = {}
    split_texts = {}
    for split in ("train", "val", "test"):
        split_rows = [json.loads(ln) for ln in (PROCESSED_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        split_texts[split] = {r["messages"][1]["content"].strip().casefold() for r in split_rows}
    train_blob = "\n".join(split_texts["train"])

    seen_ids = set()
    seen_src = set()
    for r in rows:
        assert {"id", "category", "informal", "formal", "oov_terms"}.issubset(r)
        assert r["id"] not in seen_ids
        seen_ids.add(r["id"])
        k = r["informal"].strip().casefold()
        assert k not in seen_src
        seen_src.add(k)
        for split, texts in split_texts.items():
            assert k not in texts, f"OOD leakage into {split}: {r['id']} -> {r['informal']}"
        assert r["formal"][0].isupper() and r["formal"][-1] in ".?!"
        cats[r["category"]] = cats.get(r["category"], 0) + 1
        if r["category"] == "slang_oov_2025":
            for term in r["oov_terms"]:
                assert not re.search(rf"\b{re.escape(term.lower())}\b", train_blob), (
                    f"Term {term!r} in {r['id']} was found in train.jsonl!"
                )
    assert cats == {
        "slang_oov_2025": 10,
        "kampus_akademik": 10,
        "jebakan_guardrail": 10,
        "chat_real_codemix": 10,
    }

"""Gradio 6.x UI for Hybrid Indonesian Slang Normalization (QLoRA + Dynamic RAG + Guardrail).

Supports two runtime backends:
  - `ollama` (default locally): side-by-side comparison `qwen2.5:1.5b` vs `qwen2.5-gaul-ft`
  - `llama_cpp` (Hugging Face Spaces Docker): runs `qwen2.5-gaul-ft.Q4_K_M.gguf` directly on CPU/GPU
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference_backend import create_backend
from src.pipeline import REGISTER_LABELS, HybridNormalizerPipeline

RESULTS_PATH = ROOT / "docs" / "benchmarks" / "hybrid_ablation_results.json"

EXAMPLES = [
    ["outfit dia kalcer bgt buat nongkrong sore"],
    ["tlg japri dosbing bwt tanya jadwal sempro bsk"],
    ["meeting proyek di-reschedule jd jam 11 siang, jgn telat"],
    ["blh pinjem buku catatan kuliah km sebentar ga?"],
    ["sy udh ngisi kuesioner penelitian km td pagi"],
    ["tlg beritahu sy analisa resiko sistem ini sblm rapat"],
    ["workload mgg ini gila bgt jd deliverable terpaksa postpone"],
    ["gw gbs ikut kls bsk"],
]

REGISTER_CHOICES = [(label, key) for key, label in REGISTER_LABELS.items()]

CUSTOM_CSS = """
.gradio-container {
    font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif;
    background-color: #F7F5F0 !important;
    color: #141923 !important;
    max-width: 1280px !important;
    margin: 0 auto !important;
}
.app-header {
    border-bottom: 2px solid #B51A2B;
    padding: 10px 0 12px 0;
    margin-bottom: 14px;
}
.app-header h1 {
    font-family: 'Bricolage Grotesque', 'Segoe UI', system-ui, sans-serif;
    color: #141923 !important;
    font-size: 1.75rem !important;
    margin-bottom: 4px !important;
}
.diff-box {
    background: #FFFFFF;
    border: 1px solid #DCD5C8;
    border-radius: 10px;
    padding: 14px 16px;
    line-height: 1.9;
    font-size: 0.98rem;
    color: #141923;
}
.diff-eq {
    color: #141923;
    padding: 0 2px;
}
.diff-del {
    background: #FDECEE;
    color: #8C1220;
    text-decoration: line-through;
    padding: 2px 6px;
    border-radius: 5px;
    font-family: 'IBM Plex Mono', Consolas, monospace;
    font-size: 0.88em;
}
.diff-add {
    background: #E8F5EE;
    color: #14532D;
    font-weight: 600;
    padding: 2px 6px;
    border-radius: 5px;
}
.diff-arrow {
    color: #5F6878;
    margin: 0 3px;
    font-weight: 600;
}
.diff-legend {
    margin-top: 8px;
    font-size: 0.8rem;
    color: #5F6878;
    display: flex;
    gap: 10px;
    align-items: center;
}
.audit-bar {
    background: #EFECE5;
    border: 1px solid #DCD5C8;
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.88rem;
    color: #141923;
    margin-top: 6px;
}
.audit-badge-ok {
    background: #14532D;
    color: #FFFFFF;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.78rem;
}
.audit-badge-warn {
    background: #B51A2B;
    color: #FFFFFF;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.78rem;
}
.status-note {
    font-size: 0.88rem;
    color: #434B59;
}
"""


def _load_benchmark_markdown() -> str:
    if not RESULTS_PATH.is_file():
        return "Data hasil benchmark hibrida belum ditemukan (`docs/benchmarks/hybrid_ablation_results.json`)."
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    meta = data.get("metadata", {})
    lines = [
        "### Hasil Ablasi 4-Konfigurasi Terverifikasi (Ollama Lokal)",
        f"- **Model Semantik:** `{meta.get('semantic_model', '-')}`",
        f"- **Ukuran Glosarium:** **{meta.get('glossary_entries', '-')} entri** | "
        f"**In-Domain:** {meta.get('in_domain_n', 0)} sampel (`test.jsonl`) | "
        f"**OOD Zero-Leakage:** {meta.get('ood_n', 0)} sampel (`ood_eval.jsonl`)",
        "",
    ]
    for bkey, btitle in (
        ("in_domain", "Benchmark 1 — In-Domain (`data/processed/test.jsonl`)"),
        ("ood", "Benchmark 2 — Out-of-Distribution (`data/benchmarks/ood_eval.jsonl`)"),
    ):
        lines.append(f"#### {btitle}")
        lines.append("| Konfigurasi | ChrF++ (↑) | WER (↓) | CER (↓) | Semantic Sim (↑) | Guardrail Pass | Latensi (dtk) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for cid in ("base", "base_rag", "qlora", "hybrid"):
            entry = data["benchmarks"].get(bkey, {}).get(cid)
            if not entry:
                continue
            m = entry["metrics"]
            label = f"**{entry['label']}**" if cid == "hybrid" else entry["label"]
            lines.append(
                f"| {label} | {m['chrf']:.2f} | {m['wer']:.4f} | {m['cer']:.4f} | "
                f"{m['semantic_similarity']:.4f} | {m['guardrail_pass_rate']:.1f}% | {m['mean_latency_sec']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def _format_audit_html(result) -> str:
    rep = result.guardrail
    if rep is None:
        return '<div class="audit-bar">Guardrail nonaktif.</div>'
    badge_cls = "audit-badge-ok" if rep.passed else "audit-badge-warn"
    score = result.diff.eyd_compliance_score if result.diff else 0
    inf_ratio = result.diff.informal_ratio if result.diff else 0.0
    rag_txt = ", ".join(f"<code>{h.matched_form or h.term}</code>" for h in result.rag_hits) or "tidak ada"
    retry_txt = (
        f"Ya ({'diterima' if rep.retry_accepted else 'ditolak'})"
        if rep.retried
        else "Tidak"
    )
    parts = [
        f'<div class="audit-bar">',
        f'<span class="{badge_cls}">{rep.status_label()}</span> &nbsp;|&nbsp; ',
        f'<strong>Skor EYD V:</strong> {score}/100 &nbsp;|&nbsp; ',
        f'<strong>Rasio Tidak Baku:</strong> {inf_ratio:.1f}% &nbsp;|&nbsp; ',
        f'<strong>Latensi:</strong> {result.latency_sec:.2f} dtk &nbsp;|&nbsp; ',
        f'<strong>Auto-Retry:</strong> {retry_txt}<br/>',
        f'<strong>Konteks Dynamic RAG:</strong> {rag_txt}',
    ]
    if rep.fixes_applied:
        parts.append(f'<br/><strong>Perbaikan Guardrail:</strong> {"; ".join(rep.fixes_applied)}')
    if rep.issues:
        parts.append(
            f'<br/><strong>Catatan Audit:</strong> {"; ".join(i.message for i in rep.issues)}'
        )
    parts.append("</div>")
    return "".join(parts)


def build_app(pipeline: HybridNormalizerPipeline) -> gr.Blocks:
    supports_base = pipeline.backend.supports_base_comparison()

    def run_compare(text: str, register: str, use_rag: bool, use_guardrail: bool):
        if not text or not text.strip():
            return "", "", "", "", [], "Masukkan kalimat bahasa gaul terlebih dahulu."

        try:
            hybrid_res = pipeline.normalize(
                text,
                model=pipeline.ft_model,
                use_rag=use_rag,
                use_guardrail=use_guardrail,
                register=register,
            )
        except Exception as err:
            err_msg = f"Gagal menjalankan inferensi model fine-tuned: {err}"
            return "", err_msg, "", f'<div class="audit-bar">{err_msg}</div>', [], ""

        if supports_base:
            try:
                base_res = pipeline.normalize(
                    text,
                    model=pipeline.base_model,
                    use_rag=False,
                    use_guardrail=False,
                    register="eyd_standar",
                )
                base_out = base_res.final_output
                base_lat = f"`{pipeline.base_model}`: **{base_res.latency_sec:.2f} dtk**"
            except Exception as err:
                base_out = f"(Model pembanding base tidak tersedia: {err})"
                base_lat = f"`{pipeline.base_model}`: tidak aktif"
        else:
            base_out = (
                "Mode deployment publik (CPU) menjalankan model utama `qwen2.5-gaul-ft` "
                "secara langsung agar hemat memori dan responsif."
            )
            base_lat = "Backend: `llama_cpp` (publik)"

        diff_html = hybrid_res.diff.diff_html if hybrid_res.diff else ""
        audit_html = _format_audit_html(hybrid_res)
        rows = hybrid_res.diff.change_rows if hybrid_res.diff else []
        meta = (
            f"{base_lat} &nbsp;|&nbsp; `{pipeline.ft_model}` (Hibrida): **{hybrid_res.latency_sec:.2f} dtk** "
            f"&nbsp;|&nbsp; Register: **{REGISTER_LABELS.get(register, register)}**"
        )
        return base_out, hybrid_res.final_output, diff_html, audit_html, rows, meta

    def clear_all():
        return "", "", "", "", "", [], ""

    def filter_glossary(search_query: str, category: str):
        return pipeline.rag.as_table_rows(search_query, category)

    def add_term(term: str, formal: str, category: str, note: str, search_query: str, filter_cat: str):
        try:
            entry = pipeline.rag.add_custom_term(
                term=term,
                formal=formal,
                category=category,
                note=note or "Istilah kustom ditambahkan langsung dari UI (zero-retrain).",
            )
            status = (
                f"Berhasil menambahkan **`{entry.term}` → `{entry.formal}`** ke glosarium aktif "
                f"(total: **{len(pipeline.rag.entries)} entri**). Silakan uji langsung di Tab 1 tanpa *re-training*."
            )
            return status, pipeline.rag.as_table_rows(search_query, filter_cat), "", "", ""
        except ValueError as err:
            return f"Gagal: {err}", pipeline.rag.as_table_rows(search_query, filter_cat), term, formal, note

    def reset_custom_terms(search_query: str, filter_cat: str):
        removed = pipeline.rag.remove_custom_terms()
        msg = f"{removed} istilah kustom dihapus. Total glosarium kembali ke **{len(pipeline.rag.entries)} entri**."
        return msg, pipeline.rag.as_table_rows(search_query, filter_cat)

    def run_batch(file_obj, col_name: str, use_rag: bool, use_guardrail: bool, register: str):
        if file_obj is None:
            return [], None, "Unggah berkas `.txt` (satu kalimat per baris) atau `.csv` terlebih dahulu."
        path = Path(file_obj.name)
        texts: list[str] = []
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            target_col = col_name.strip() if col_name and col_name.strip() in df.columns else df.columns[0]
            texts = [str(v).strip() for v in df[target_col].fillna("").tolist() if str(v).strip()]
        else:
            raw = path.read_text(encoding="utf-8", errors="replace")
            texts = [ln.strip() for ln in raw.splitlines() if ln.strip()]

        if not texts:
            return [], None, "Tidak ada baris teks yang dapat diproses."

        capped = texts[:100]
        results = pipeline.normalize_batch(
            capped,
            use_rag=use_rag,
            use_guardrail=use_guardrail,
            register=register,
        )
        out_rows = []
        for r in results:
            out_rows.append(
                {
                    "input_informal": r.source_text,
                    "output_baku": r.final_output,
                    "status_guardrail": r.guardrail.status_label() if r.guardrail else "-",
                    "skor_eyd": r.diff.eyd_compliance_score if r.diff else 0,
                    "rag_terms": ", ".join(h.matched_form or h.term for h in r.rag_hits),
                    "latensi_dtk": round(r.latency_sec, 2),
                }
            )
        out_df = pd.DataFrame(out_rows)
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix="_normalized.csv", delete=False, encoding="utf-8", newline="")
        out_df.to_csv(tmp.name, index=False)
        tmp.close()

        pass_pct = sum(1 for r in results if r.guardrail and r.guardrail.passed) / len(results) * 100.0
        avg_lat = sum(r.latency_sec for r in results) / len(results)
        summary = (
            f"Selesai memproses **{len(results)} kalimat** "
            f"| Guardrail PASS: **{pass_pct:.1f}%** "
            f"| Rata-rata latensi: **{avg_lat:.2f} dtk/kalimat**."
        )
        return out_df, tmp.name, summary

    def load_sample_batch():
        sample_lines = "\n".join(
            [
                "outfit dia kalcer bgt buat nongkrong sore",
                "tlg japri dosbing bwt tanya jadwal sempro bsk",
                "meeting proyek di-reschedule jd jam 11 siang, jgn telat",
                "blh pinjem buku catatan kuliah km sebentar ga?",
            ]
        )
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix="_sample.txt", delete=False, encoding="utf-8")
        tmp.write(sample_lines)
        tmp.close()
        return tmp.name

    with gr.Blocks(title="Normalisasi Bahasa Gaul Hibrida (QLoRA + RAG + Guardrail)") as demo:
        gr.Markdown(
            "# Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku (EYD V)\n"
            "Arsitektur Hibrida 3-Lapis: **`qwen2.5-gaul-ft`** (QLoRA 4-bit `Q4_K_M` + `imatrix`) "
            "+ **Dynamic Slang-EYD RAG** (zero-retrain) + **Guardrail Anti-Halusinasi** "
            f"| Backend aktif: `{pipeline.backend.name}`",
            elem_classes=["app-header"],
        )

        with gr.Tabs():
            with gr.Tab("1. Normalisasi Hibrida & Diff"):
                source = gr.Textbox(
                    label="Kalimat Bahasa Gaul / Singkatan / Campur Kode",
                    placeholder="Contoh: meeting sm dosbing di-reschedule jd jam 11 siang, salfok sm revisi kalcer ini",
                    lines=2,
                )
                with gr.Row():
                    register = gr.Dropdown(
                        label="Register / Gaya Bahasa Keluaran",
                        choices=REGISTER_CHOICES,
                        value="eyd_standar",
                    )
                    use_rag = gr.Checkbox(label="Aktifkan Dynamic RAG Glosarium (OOV & EYD)", value=True)
                    use_guardrail = gr.Checkbox(label="Aktifkan Guardrail & Auto-Retry", value=True)

                with gr.Row():
                    run_btn = gr.Button("Normalisasi Hibrida", variant="primary")
                    clear_btn = gr.Button("Bersihkan", variant="secondary")

                with gr.Row():
                    before_box = gr.Textbox(
                        label="Model Dasar (qwen2.5:1.5b — Zero-Shot)",
                        lines=3,
                        interactive=False,
                    )
                    after_box = gr.Textbox(
                        label="Arsitektur Hibrida (qwen2.5-gaul-ft + RAG + Guardrail)",
                        lines=3,
                        interactive=False,
                    )

                audit_view = gr.HTML(label="Audit Guardrail & EYD V")
                diff_view = gr.HTML(label="Visual Diff Per Kata")
                changes_df = gr.Dataframe(
                    headers=["Token / Frasa", "Kategori", "Padanan / Perbaikan", "Sumber"],
                    datatype=["str", "str", "str", "str"],
                    label="Rincian Deteksi Slang & Perbaikan Otomatis",
                    interactive=False,
                )
                status_md = gr.Markdown("", elem_classes=["status-note"])

                gr.Examples(
                    label="Contoh Uji (Slang OOV 2025-2026, Kampus, Jebakan Guardrail & Code-Switching)",
                    examples=EXAMPLES,
                    inputs=source,
                )

                run_btn.click(
                    run_compare,
                    inputs=[source, register, use_rag, use_guardrail],
                    outputs=[before_box, after_box, diff_view, audit_view, changes_df, status_md],
                )
                source.submit(
                    run_compare,
                    inputs=[source, register, use_rag, use_guardrail],
                    outputs=[before_box, after_box, diff_view, audit_view, changes_df, status_md],
                )
                clear_btn.click(
                    clear_all,
                    inputs=[],
                    outputs=[source, before_box, after_box, diff_view, audit_view, changes_df, status_md],
                )

            with gr.Tab("2. Dynamic RAG Glosarium (Live Zero-Retrain)"):
                gr.Markdown(
                    "Tambahkan slang baru atau istilah kampus **langsung saat runtime** tanpa melakukan *fine-tuning* ulang. "
                    "Istilah yang ditambahkan segera terindeks dan disuntikkan otomatis saat diuji di Tab 1."
                )
                with gr.Row():
                    new_term = gr.Textbox(label="Istilah Slang / Akronim Baru", placeholder="mis. ngampusin")
                    new_formal = gr.Textbox(label="Padanan Baku EYD V", placeholder="mis. pergi ke kampus untuk")
                    new_cat = gr.Dropdown(
                        label="Kategori",
                        choices=["custom_oov", "slang_oov_2025", "kampus_akademik", "code_switching", "aturan_eyd_v"],
                        value="custom_oov",
                    )
                    new_note = gr.Textbox(label="Catatan (opsional)", placeholder="Konteks penggunaan")
                with gr.Row():
                    add_btn = gr.Button("Tambah ke Glosarium Aktif", variant="primary")
                    reset_btn = gr.Button("Hapus Istilah Kustom", variant="secondary")
                glossary_status = gr.Markdown(
                    f"Total glosarium aktif: **{len(pipeline.rag.entries)} entri**."
                )
                with gr.Row():
                    search_box = gr.Textbox(label="Cari Istilah / Padanan", placeholder="Ketik kata kunci...")
                    cat_filter = gr.Dropdown(label="Filter Kategori", choices=pipeline.rag.categories(), value="Semua")
                glossary_table = gr.Dataframe(
                    headers=["Istilah", "Padanan Baku", "Kategori", "Prioritas", "Sumber", "Catatan"],
                    value=pipeline.rag.as_table_rows("", "Semua"),
                    interactive=False,
                    wrap=True,
                )

                search_box.change(filter_glossary, inputs=[search_box, cat_filter], outputs=glossary_table)
                cat_filter.change(filter_glossary, inputs=[search_box, cat_filter], outputs=glossary_table)
                add_btn.click(
                    add_term,
                    inputs=[new_term, new_formal, new_cat, new_note, search_box, cat_filter],
                    outputs=[glossary_status, glossary_table, new_term, new_formal, new_note],
                )
                reset_btn.click(
                    reset_custom_terms,
                    inputs=[search_box, cat_filter],
                    outputs=[glossary_status, glossary_table],
                )

            with gr.Tab("3. Batch Preprocessor (CSV / TXT)"):
                gr.Markdown(
                    "Normalisasi massal hingga **100 baris** dari berkas `.txt` (satu kalimat per baris) "
                    "atau `.csv` untuk kebutuhan prapemrosesan pipeline NLP bahasa Indonesia."
                )
                with gr.Row():
                    batch_file = gr.File(label="Unggah File (.txt / .csv)", file_types=[".txt", ".csv"])
                    batch_col = gr.Textbox(label="Nama Kolom CSV (opsional)", placeholder="Kosongkan untuk kolom pertama")
                with gr.Row():
                    sample_btn = gr.Button("Muat Contoh Batch (4 Kalimat)")
                    batch_run_btn = gr.Button("Proses Batch", variant="primary")
                batch_summary = gr.Markdown("")
                batch_preview = gr.Dataframe(interactive=False, wrap=True)
                batch_download = gr.File(label="Unduh Hasil Normalisasi (.csv)")

                sample_btn.click(load_sample_batch, inputs=[], outputs=batch_file)
                batch_run_btn.click(
                    run_batch,
                    inputs=[batch_file, batch_col, use_rag, use_guardrail, register],
                    outputs=[batch_preview, batch_download, batch_summary],
                )

            with gr.Tab("4. Benchmark & Arsitektur Hibrida"):
                gr.Markdown(_load_benchmark_markdown())

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-name", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--server-port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument("--share", action="store_true", help="Aktifkan tautan publik Gradio sementara (--share)")
    parser.add_argument("--backend", default=os.environ.get("INFERENCE_BACKEND", "ollama"), choices=["ollama", "llama_cpp"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    backend = create_backend(args.backend)
    pipeline = HybridNormalizerPipeline(backend=backend)
    app = build_app(pipeline)
    app.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        theme=gr.themes.Soft(primary_hue="red", neutral_hue="slate"),
        css=CUSTOM_CSS,
    )

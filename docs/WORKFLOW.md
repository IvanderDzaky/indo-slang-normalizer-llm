# Panduan Alur Kerja Tim

Panduan kerja internal proyek **indo-slang-normalizer-llm**. Setiap anggota mengerjakan branch sesuai peran, membuka Pull Request (PR), lalu meminta tinjauan sebelum perubahan digabung ke `main`.

## Aturan Kolaborasi Git

- Jangan push langsung ke branch `main`.
- Gunakan branch sesuai peran:
  - Ivander: `feat/model-architecture`
  - Ragil: `feat/dataset-training`
  - Silmi: `docs/evaluation-report`
  - Ahmad Rifqy Khalid: `feat/deployment-ui`
- Sebelum membuat PR, sinkronkan branch dengan `main`:

  ```bash
  git pull origin main
  ```

- Buat PR dengan ringkasan perubahan, bukti pengujian atau hasil kerja yang relevan, dan catatan jika ada pekerjaan lanjutan.

## Panduan & Checklist per Anggota

### Ivander Dzaky Khairullah (103012300174) — Prompt Engineer & Model Architect

**File fokus:** `configs/model_config.yaml`, `tests/test_prompt_and_model.py`, dan konfigurasi LoRA di `notebooks/finetune_qwen25_qlora.ipynb`.

- [x] Jaga konsistensi system prompt dan template ChatML Qwen 2.5.
- [x] Tentukan hyperparameter LoRA dan pastikan selaras dengan konfigurasi proyek.
- [x] Jalankan `python -m pytest`; pastikan seluruh unit test lolos.

### Muhammad Ragil (103012300015) — Data Pipeline & Training Engineer

**File fokus:** `data/scripts/prepare_dataset.py`, `data/processed/` (`train.jsonl`, `val.jsonl`, `test.jsonl`), dan eksekusi `notebooks/finetune_qwen25_qlora.ipynb`.

- [x] Unduh korpus `ir-nlp-csui`.
- [x] Perbanyak data slang modern di `data/raw/modern_slang_seed.jsonl` hingga target 300–500 pasang kalimat.
- [x] Bersihkan dan format data JSONL sesuai skema di `tests/test_prompt_and_model.py`.
- [x] Latih model QLoRA (notebook Colab siap pakai & terverifikasi lokal di RTX 2050 4-bit NF4).
- [x] Simpan grafik training loss dan validation loss sebagai `docs/assets/loss_curve.png`.
- [x] Ekspor model dengan quantization `Q4_K_M` sebagai `qwen2.5-gaul-ft.Q4_K_M.gguf`, lalu unggah ke Google Drive tim.

### Silmi Sila Nia Uma (103012430070) — Documentation & Evaluation Engineer

**File fokus:** `docs/evaluation_report.md`, `docs/assets/`, dan `README.md`.

- [x] Hitung metrik ChrF++ dan WER/CER pada `test.jsonl`, sebelum dan sesudah fine-tuning.
- [x] Buat tabel perbandingan kualitatif yang mencakup singkatan klasik dan slang modern.
- [x] Kumpulkan screenshot Colab/Training, Ollama, dan Gradio ke `docs/assets/`.
- [x] Susun laporan tutorial step-by-step di `README.md`.

### Ahmad Rifqy Khalid (103012400374) — Deployment & UI Engineer

**File fokus:** `deployment/Modelfile` dan `deployment/app.py`.

- [x] Impor file `.gguf` ke Ollama lokal:

  ```bash
  ollama pull qwen2.5:1.5b
  ollama create qwen2.5-gaul-ft -f deployment/Modelfile
  ```

- [x] Pastikan file model fine-tuned tersedia di `deployment/qwen2.5-gaul-ft.Q4_K_M.gguf` sebelum membuat model Ollama.
- [x] Pastikan perbandingan side-by-side di Gradio berjalan lancar untuk `qwen2.5:1.5b` dan `qwen2.5-gaul-ft`.
- [x] Dokumentasikan troubleshooting instalasi lokal (`deployment/TROUBLESHOOTING.md`).

## Alur Serah Terima (Hand-off) Antar-Tahap

1. **Tahap 1 — Ivander:** konfigurasi model dan unit test siap.
2. **Tahap 2 — Ragil:** dataset JSONL tervalidasi dan model GGUF selesai dilatih.
3. **Tahap 3 — Ahmad Rifqy Khalid:** model Ollama dan UI Gradio berjalan lokal.
4. **Tahap 4 — Silmi:** metrik evaluasi dan screenshot terkumpul; tutorial `README.md` difinalisasi.
5. **Tahap 5 — Diferensiasi Hibrida & Paket Deployment Publik:** `src/` (`SlangGlossaryRAG` berstrategi *pre-grounding*, `NormalizationGuardrail`, `SemanticFidelityScorer`, `diff_analyzer`, `HybridNormalizerPipeline`, dual backend `ollama`/`llama_cpp`), glosarium `data/glossary/eyd_slang_glossary.json`, benchmark OOD `data/benchmarks/ood_eval.jsonl`, ablasi 4-konfigurasi `tests/evaluate_hybrid.py`, UI Gradio 6.x 4-tab, serta paket Docker Hugging Face Spaces `deployment/hf_space/`.

Serahkan keluaran tahap berikutnya melalui PR atau tautan artefak yang dapat diakses tim. Sertakan instruksi menjalankan dan catatan kendala agar tahap penerima dapat memverifikasi hasil.

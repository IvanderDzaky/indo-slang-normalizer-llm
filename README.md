# Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku (`indo-slang-normalizer-llm`)

![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--1.5B--Instruct-blue)
![Fine--Tuning](https://img.shields.io/badge/Fine--Tuning-4--bit%20QLoRA-green)
![Export](https://img.shields.io/badge/Format-GGUF%20Q4__K__M%20%2B%20imatrix-orange)
![Serving](https://img.shields.io/badge/Local%20Serving-Ollama%20%2B%20Gradio-blueviolet)
![Tests](https://img.shields.io/badge/Tests-pytest%205%2F5%20passing-brightgreen)

Proyek NLP lokal untuk menormalisasi kalimat bahasa gaul, singkatan chat, slang Gen-Z/media sosial (2024–2026), dan *code-switching* Indonesia–Inggris menjadi **bahasa Indonesia baku sesuai EYD V** tanpa mengubah makna aslinya. Model berbasis `Qwen/Qwen2.5-1.5B-Instruct` yang di-*fine-tune* dengan QLoRA 4-bit, diekspor ke GGUF `Q4_K_M`, dijalankan lokal melalui **Ollama**, dan dibandingkan *side-by-side* lewat antarmuka **Gradio**.

> [!NOTE]
> Panduan kolaborasi branch, checklist tiap peran, dan alur serah terima tim terdokumentasi di [docs/WORKFLOW.md](docs/WORKFLOW.md).

## Daftar Isi

- [Pembagian Tugas Tim](#pembagian-tugas-tim)
- [Arsitektur Sistem](#arsitektur-sistem)
- [Struktur Direktori](#struktur-direktori)
- [Dataset & Hasil Evaluasi](#dataset--hasil-evaluasi)
- [Panduan Replikasi Step-by-Step](#panduan-replikasi-step-by-step)
- [Troubleshooting](#troubleshooting)

## Pembagian Tugas Tim

| No. | Nama | NIM | Peran | Branch Kerja | Fokus Utama |
|---:|---|---|---|---|---|
| 1 | Ivander Dzaky Khairullah | `103012300174` | Prompt Engineer & Model Architect | `feat/model-architecture` | `configs/model_config.yaml`, `tests/test_prompt_and_model.py`, arsitektur LoRA |
| 2 | Muhammad Ragil | `103012300015` | Data Pipeline & Training Engineer | `feat/dataset-training` | `data/raw/modern_slang_seed.jsonl`, `data/scripts/prepare_dataset.py`, training QLoRA, `loss_curve.png`, ekspor GGUF |
| 3 | Silmi Sila Nia Uma | `103012430070` | Documentation & Evaluation Engineer | `docs/evaluation-report` | Evaluasi ChrF++/WER/CER, analisis kualitatif, aset dokumentasi & laporan akhir |
| 4 | Ahmad Rifqy Khalid | `103012400374` | Deployment & UI Engineer | `feat/deployment-ui` | `deployment/Modelfile`, `deployment/app.py`, integrasi Ollama lokal & UI Gradio |

## Arsitektur Sistem

```mermaid
flowchart LR
    A["Korpus Sumber\n(500 Seed EYD + ir-nlp-csui)"] --> B["Data Pipeline\nprepare_dataset.py\n(Filter EYD + Stratified 80/10/10)"]
    B --> C["ChatML JSONL\ntrain / val / test\n(0 Data Leakage)"]
    C --> D["QLoRA 4-bit Fine-Tuning\nQwen2.5-1.5B-Instruct\n(r=16, alpha=16)"]
    D --> E["Merge & Quantize\nGGUF Q4_K_M + imatrix\n(~940 MB)"]
    E --> F["Ollama Local Runtime\nqwen2.5:1.5b vs qwen2.5-gaul-ft"]
    F --> G["Gradio UI & Evaluator\napp.py + evaluate_models.py"]
```

1. **Data Pipeline:** Menggabungkan 500 pasang kalimat slang modern EYD dengan pasangan bersih dari korpus `ir-nlp-csui`, menyaring spam/noise, lalu memformat ke skema ChatML Qwen 2.5 secara *stratified* 80/10/10.
2. **Fine-Tuning QLoRA:** Melatih adapter LoRA 4-bit (`r=16`, `lora_alpha=16`, 7 modul proyeksi linear) dengan *assistant-only loss masking* sehingga model fokus pada akurasi kalimat baku EYD.
3. **Ekspor & Deployment Lokal:** Menggabungkan adapter ke bobot dasar, mengonversi ke GGUF `Q4_K_M` (dengan kalibrasi `llama-imatrix`), lalu menyajikannya secara lokal melalui Ollama dan antarmuka perbandingan Gradio.

## Struktur Direktori

```text
configs/
  model_config.yaml               Konfigurasi tunggal model, system prompt, LoRA, dan generasi
data/
  raw/modern_slang_seed.jsonl     500 pasang dataset slang modern & singkatan baku EYD
  processed/                      Split ChatML terstratifikasi: train.jsonl, val.jsonl, test.jsonl
  scripts/prepare_dataset.py      Pipeline pembersihan, filter EYD, augmentasi CSV, dan split 80/10/10
deployment/
  Modelfile                       Definisi model Ollama (FROM ./qwen2.5-gaul-ft.Q4_K_M.gguf)
  app.py                          Antarmuka Gradio perbandingan sebelum vs sesudah fine-tuning
docs/
  WORKFLOW.md                     Panduan kolaborasi Git, checklist peran, dan serah terima tim
  assets/loss_curve.png           Grafik training loss vs validation loss hasil QLoRA v2
notebooks/
  finetune_qwen25_qlora.ipynb     Notebook training QLoRA Unsloth & ekspor GGUF untuk Google Colab T4
tests/
  test_prompt_and_model.py        Unit test validasi config, seed, dan skema ChatML
  evaluate_models.py              Skrip evaluasi otomatis ChrF++, WER, dan CER via API Ollama
requirements.txt                  Daftar dependensi Python proyek
```

## Dataset & Hasil Evaluasi

### Komposisi Dataset Final

Pipeline `data/scripts/prepare_dataset.py` menggabungkan korpus klasik `ir-nlp-csui` (dengan parser blok multi-baris `---` yang telah diperbaiki dan filter EYD ketat untuk membuang spam, `@mention`, artefak `?`, serta target non-EYD) bersama **500 pasang slang modern EYD** (`data/raw/modern_slang_seed.jsonl`) yang mencakup singkatan chat klasik, slang Gen-Z 2024–2026, *code-switching* ID–EN, dan variasi typo.

| Split | CSUI Bersih | Slang Modern EYD | Total | Proporsi |
|---|---:|---:|---:|---:|
| `data/processed/train.jsonl` | 16 | 400 | **416** | 80,0% |
| `data/processed/val.jsonl` | 2 | 50 | **52** | 10,0% |
| `data/processed/test.jsonl` | 2 | 50 | **52** | 10,0% |
| **Total (bebas duplikat & *data leakage*)** | **20** | **500** | **520** | **100,0%** |

- Rata-rata panjang kalimat: **58,4 karakter** (informal: 50,8; formal: 66,0).
- Overlap `source` antar `train`, `val`, dan `test`: **`0`**.

### Kurva Training & Validation Loss

Fine-tuning QLoRA 4-bit dijalankan pada `Qwen/Qwen2.5-1.5B-Instruct` (`r=16`, `lora_alpha=16`, `lora_dropout=0`, 7 `target_modules`, `lr=1.2e-4` cosine, 4 epoch / 208 step, *assistant-only loss masking*, puncak VRAM 1,61 GB pada RTX 2050 `bf16`):

![Kurva Training vs Validation Loss Qwen 2.5 1.5B QLoRA](docs/assets/loss_curve.png)

### Evaluasi Kuantitatif pada Held-Out `test.jsonl` (52 Sampel)

Evaluasi dilakukan menggunakan `sacrebleu` (**ChrF++**) dan `jiwer` (**WER** / **CER**) dengan `temperature=0.1` dan `top_p=0.9` sesuai `configs/model_config.yaml`:

| Model | ChrF++ (lebih tinggi lebih baik) | WER (lebih rendah lebih baik) | CER (lebih rendah lebih baik) | Peningkatan vs Base |
|---|---:|---:|---:|---|
| `Qwen/Qwen2.5-1.5B-Instruct` (Base) | `36.12` | `0.9867` | `0.6779` | Baseline |
| `qwen2.5-gaul-ft` (`Q4_K_M` + `imatrix`) | **`59.05`** | **`0.5144`** | **`0.3811`** | **+22,93 ChrF++ \| -47,9% WER \| -43,8% CER** |

### Contoh Normalisasi Kualitatif (`qwen2.5-gaul-ft.Q4_K_M.gguf`)

| Kategori | Input Informal | Output Model Fine-Tuned |
|---|---|---|
| Singkatan klasik | `gpp, nnti aja kita bahas dgn tim` | `Tidak apa-apa, nanti saja kita berbincang dengan tim.` |
| Slang Gen-Z | `dia yapping mulu dari tadi` | `Dia terus berbicara tanpa henti sejak tadi.` |
| Slang & *code-switching* | `info loker remote yg legit dong buat fresh graduate` | `Tolong beri tahu saya informasi lowongan kerja jarak jauh yang sah untuk lulusan baru.` |
| Kalimat *unseen* | `klo lu udh mkn siang, tlg kabarin gw skrg ya` | `Jika Anda sudah makan siang, tolong beri tahu saya sekarang.` |
| Kalimat *unseen* | `dia nge-ghosting gw padahal kemaren udah janji mau meet up` | `Dia berhenti menghubungi saya tanpa menyampaikan alasan padahal kemarin sudah berjanji akan bertemu.` |

> [!TIP]
> **Unduh Model Fine-Tuned (`qwen2.5-gaul-ft.Q4_K_M.gguf`, 940,4 MB):**  
> File `.gguf` tidak disimpan di GitHub (diabaikan `.gitignore`) dan tersedia di Google Drive tim:  
> [Unduh `qwen2.5-gaul-ft.Q4_K_M.gguf` via Google Drive](https://drive.google.com/file/d/1Acty4zS3OucnTrdn48l80anDe-5_5anI/view?usp=drivesdk)

## Panduan Replikasi Step-by-Step

### 1. Persiapan Dataset

Gunakan Python 3.10+ dan pasang dependensi:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt datasets
python data/scripts/prepare_dataset.py
```

Opsional, berikan CSV augmentasi dengan kolom `source,target`:

```bash
python data/scripts/prepare_dataset.py --augmentation data/raw/slang_augmentation.csv
```

Hasil berupa pembagian 80/10/10 di `data/processed/`. Periksa distribusi dan kualitas pasangan sebelum training.

### 2. Fine-Tuning

1. Buka notebook training di Colab dengan GPU yang mendukung QLoRA.
2. Muat `Qwen/Qwen2.5-1.5B-Instruct` dan data JSONL hasil persiapan.
3. Terapkan konfigurasi LoRA dari `configs/model_config.yaml`, evaluasi pada validation split, lalu simpan adapter.
4. Gabungkan/ekspor model ke GGUF Q4_K_M dan unduh sebagai `qwen2.5-gaul-ft.Q4_K_M.gguf`.
5. Tempatkan GGUF di `deployment/`.

### 3. Deployment Ollama & Gradio

Pasang Ollama, lalu dari direktori `deployment/` jalankan:

```bash
ollama pull qwen2.5:1.5b
ollama create qwen2.5-gaul-ft -f Modelfile
python ../deployment/app.py
```

Buka URL lokal yang ditampilkan Gradio. Pastikan Ollama aktif dan kedua model tersedia.

### 4. Evaluasi

Jalankan pemeriksaan proyek:

```bash
pytest
```

Evaluasi prediksi pada `test.jsonl` menggunakan ChrF++ melalui `sacrebleu`, serta WER dan CER melalui `jiwer`. Tinjau sampel secara manual untuk akurasi makna, ejaan, dan kelancaran. Catat hasil model dasar dan model fine-tuned secara terpisah.

## Troubleshooting

- **Model Ollama tidak ditemukan:** periksa `ollama list`, nama model, dan ulangi `ollama create`.
- **GGUF tidak ditemukan:** pastikan file berada di `deployment/` dan nama sama persis dengan baris `FROM` pada `Modelfile`.
- **Kehabisan memori:** gunakan quantization lebih kecil, batch size lebih rendah, atau GPU dengan VRAM lebih besar.
- **Dataset gagal dimuat:** periksa akses Hugging Face, nama kolom source/target; skrip menampilkan kolom yang tersedia bila skema tidak dikenali.
- **Gradio gagal terhubung:** pastikan layanan Ollama berjalan dan model dasar serta fine-tuned sudah terpasang.

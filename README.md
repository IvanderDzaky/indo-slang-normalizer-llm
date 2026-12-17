# Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku (`indo-slang-normalizer-llm`)

![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--1.5B--Instruct-blue)
![Fine--Tuning](https://img.shields.io/badge/Fine--Tuning-4--bit%20QLoRA-green)
![Export](https://img.shields.io/badge/Format-GGUF%20Q4__K__M%20%2B%20imatrix-orange)
![Serving](https://img.shields.io/badge/Local%20Serving-Ollama%20%2B%20Gradio-blueviolet)
![Tests](https://img.shields.io/badge/Tests-pytest%205%2F5%20passing-brightgreen)

Proyek NLP lokal untuk menormalisasi kalimat bahasa gaul, singkatan chat, slang Gen-Z/media sosial (2024–2026), dan *code-switching* Indonesia–Inggris menjadi **bahasa Indonesia baku sesuai EYD V** tanpa mengubah makna aslinya. Model berbasis `Qwen/Qwen2.5-1.5B-Instruct` yang di-*fine-tune* dengan QLoRA 4-bit, diekspor ke GGUF `Q4_K_M`, dijalankan lokal melalui **Ollama**, dan dibandingkan *side-by-side* lewat antarmuka **Gradio**.

> [!NOTE]
> - Panduan kolaborasi branch, checklist tiap peran, dan alur serah terima tim: [docs/WORKFLOW.md](docs/WORKFLOW.md)
> - Laporan evaluasi kuantitatif & kualitatif lengkap: [docs/evaluation_report.md](docs/evaluation_report.md)
> - Laporan akhir resmi PDF (LaTeX/MiKTeX): [laporan/Laporan PDF](laporan/Laporan-tugas-generative-ai-fine-tuning-qwen-2-5-1-5b-dengan-qlora-4-bit-untuk-normalisasi-bahasa-gaul-ke-bahasa-indonesia-baku-sesuai-eyd.pdf) (sumber: [`laporan/main.tex`](laporan/main.tex))
> - Deck presentasi akademik 16:9 (12 menit, HTML + PDF): [presentasi/Presentasi PDF](presentasi/Presentasi-Normalisasi-Bahasa-Gaul-Qwen25-QLoRA.pdf) (interaktif: [`presentasi/index.html`](presentasi/index.html) · naskah merata 4 pembicara: [`presentasi/script-presentasi.html`](presentasi/script-presentasi.html))
> - Panduan instalasi lokal & troubleshooting Ollama/Gradio: [deployment/TROUBLESHOOTING.md](deployment/TROUBLESHOOTING.md)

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
  Modelfile                       Definisi model Ollama (ChatML Qwen 2.5 + GGUF Q4_K_M)
  app.py                          Antarmuka Gradio 6.x perbandingan sebelum vs sesudah fine-tuning
  TROUBLESHOOTING.md              Panduan instalasi lokal dan pemecahan kendala Ollama/Gradio
docs/
  WORKFLOW.md                     Panduan kolaborasi Git, checklist peran, dan serah terima tim
  evaluation_report.md            Laporan evaluasi resmi ChrF++/WER/CER, kualitatif, dan analisis kesalahan
  assets/                         Aset visual: loss_curve.png, benchmark_comparison.png, gradio_demo.png, ollama_eval_terminal.png
laporan/
  main.tex                        Sumber LaTeX (template Universitas Telkom) & bab laporan (Cover, Abstrak, BAB I-V, Lampiran)
  Laporan-tugas-...-eyd.pdf       Laporan akhir PDF hasil kompilasi MiKTeX (pdflatex + bibtex)
notebooks/
  finetune_qwen25_qlora.ipynb     Notebook training QLoRA Unsloth & ekspor GGUF untuk Google Colab T4
presentasi/
  upgrade-plan.md                 Rencana praproduksi editorial, design tokens, dan storyboard 12 menit
  index.html                      Deck presentasi akademik 16:9 interaktif (keyboard + catatan pembicara)
  script-presentasi.html          Naskah bicara presentasi 12 menit terbagi merata (4 pembicara × 3 slide) + timer
  script-ragil-mobile.html        Script ringkas mobile-first bagian Muhammad Ragil (Slide 04–06, teleprompter HP)
  Presentasi-...-QLoRA.pdf        Deck presentasi PDF 16:9 (12 slide, terverifikasi Visual QA 100%)
  assets/                         Logo resmi Tel-U, grafik 300 DPI, diagram SVG, ikon Lucide, dan screenshot
tests/
  test_prompt_and_model.py        Unit test validasi config, seed, dan skema ChatML
  evaluate_models.py              Skrip evaluasi otomatis ChrF++, WER, dan CER via API Ollama
tools/
  build_report.py                 Skrip kompilasi otomatis laporan LaTeX ke PDF melalui MiKTeX
  generate_slide_assets.py        Generator aset visual 300 DPI & diagram SVG untuk deck presentasi
  export_slides_pdf.py            Skrip ekspor deck HTML 16:9 ke PDF melalui Playwright Chromium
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

### Evaluasi Kuantitatif Resmi pada Held-Out `test.jsonl` (52 Sampel via Ollama)

Evaluasi resmi dijalankan dengan `python tests/evaluate_models.py` menggunakan `sacrebleu` (**ChrF++**) dan `jiwer` (**WER** / **CER**) terhadap kedua model di layanan Ollama lokal (`qwen2.5:1.5b` vs `qwen2.5-gaul-ft`). Rincian lengkap dan *error analysis* tersedia di [docs/evaluation_report.md](docs/evaluation_report.md).

| Model (Ollama) | ChrF++ (lebih tinggi lebih baik) | WER (lebih rendah lebih baik) | CER (lebih rendah lebih baik) | Peningkatan vs Base |
|---|---:|---:|---:|---|
| `qwen2.5:1.5b` (Base) | `37.03` | `1.0443` | `0.7737` | Baseline |
| **`qwen2.5-gaul-ft` (`Q4_K_M` + `imatrix`)** | **`60.05`** | **`0.5011`** | **`0.3743`** | **+23,02 ChrF++ \| -52,0% WER \| -51,6% CER** |

![Perbandingan Metrik Evaluasi Ollama Base vs Fine-Tuned](docs/assets/benchmark_comparison.png)

### Pratinjau Antarmuka Gradio (Side-by-Side)

![Tangkapan Layar UI Perbandingan Gradio](docs/assets/gradio_demo.png)

### Contoh Normalisasi Kualitatif (`qwen2.5:1.5b` vs `qwen2.5-gaul-ft`)

| Kategori | Input Informal | `qwen2.5:1.5b` (Base) | `qwen2.5-gaul-ft` (Fine-Tuned) |
|---|---|---|---|
| Singkatan klasik | `gpp, nnti aja kita bahas dgn tim` | `gpp, nnti kita bahas dgn tim` | `Tidak apa-apa, nanti saja kita berbincang dengan tim.` |
| Singkatan klasik | `klo lu udh mkn siang, tlg kabarin gw skrg ya` | `Jika kamu sudah siang, silakan beritahu saya sekarang ya.` | `Jika Anda sudah makan siang, tolong beri tahu saya sekarang.` |
| Slang Gen-Z | `dia yapping mulu dari tadi` | `dia yapping luaran dari tadi` | `Dia terus-terusan berbicara sejak tadi.` |
| Slang Gen-Z | `dia nge-ghosting gw padahal kemaren udah janji mau meet up` | `dia nggak mau bertemu dengan gw meskipun janji udah kita buat.` | `Dia berhenti menelepon saya tanpa menyebut alasan padahal kemarin sudah berjanji akan bertemu.` |
| *Code-switching* | `info loker remote yg legit dong buat fresh graduate` | `info lowongan kerja yang legal untuk fresh graduate` | `Tolong beri tahu saya informasi lowongan kerja jarak jauh yang sah untuk lulusan baru.` |

> [!TIP]
> **Unduh Model Fine-Tuned (`qwen2.5-gaul-ft.Q4_K_M.gguf`, 940,4 MB):**  
> File `.gguf` tidak disimpan di GitHub (diabaikan `.gitignore`) dan tersedia di Google Drive tim:  
> [Unduh `qwen2.5-gaul-ft.Q4_K_M.gguf` via Google Drive](https://drive.google.com/file/d/1Acty4zS3OucnTrdn48l80anDe-5_5anI/view?usp=drivesdk)

## Panduan Replikasi Step-by-Step

### Prasyarat

- **Python 3.10+** (pengujian lokal terverifikasi pada Python 3.14)
- **Ollama** untuk menjalankan model GGUF secara lokal ([ollama.com/download](https://ollama.com/download))
- **GPU untuk fine-tuning** (Google Colab T4 15 GB **atau** GPU NVIDIA lokal minimal 4 GB VRAM dengan dukungan CUDA)

### 1. Setup Environment & Persiapan Dataset

```bash
git clone https://github.com/IvanderDzaky/indo-slang-normalizer-llm.git
cd indo-slang-normalizer-llm

python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python data/scripts/prepare_dataset.py
```

Opsi tambahan untuk kustomisasi pipeline dataset:

```bash
# Menambahkan CSV augmentasi eksternal berkolom `source,target`
python data/scripts/prepare_dataset.py --augmentation data/raw/slang_augmentation.csv

# Mengatur rasio sampel CSUI per 1 sampel slang modern atau mengunduh ulang cache korpus
python data/scripts/prepare_dataset.py --modern-weight 0.1 --seed 42 --refresh-csui
```

Skrip menghasilkan split terstratifikasi 80/10/10 di `data/processed/{train,val,test}.jsonl` lengkap dengan validasi `0` *data leakage*.

### 2. Fine-Tuning QLoRA & Ekspor GGUF

#### Opsi A — Google Colab (T4 GPU + Unsloth)

1. Buka [notebooks/finetune_qwen25_qlora.ipynb](notebooks/finetune_qwen25_qlora.ipynb) di Google Colab dan pilih **Runtime -> Change runtime type -> T4 GPU**.
2. Unggah `data/processed/train.jsonl` dan `data/processed/val.jsonl` ke `/content/` (atau jalankan `!git clone` langsung di Colab).
3. Jalankan **Runtime -> Run all** untuk melatih QLoRA (`SFTConfig` + `train_on_responses_only`), menyimpan `loss_curve.png`, melakukan sanity check 8 kalimat, dan mengekspor `qwen2.5-gaul-ft.Q4_K_M.gguf`.

#### Opsi B — GPU Lokal (4 GB+ VRAM, Tanpa Colab)

Training QLoRA 4-bit NF4 (`transformers` + `peft` + `bitsandbytes`, `batch_size=1`, `grad_accum=8`, `gradient_checkpointing=True`, `bf16`) hanya membutuhkan **~1,6 GB VRAM** pada RTX 2050/3050+, diikuti merge adapter di RAM CPU dan konversi ke `Q4_K_M` GGUF berkalibrasi `llama-imatrix` melalui `llama.cpp`.

> [!IMPORTANT]
> Pastikan berkas hasil ekspor `qwen2.5-gaul-ft.Q4_K_M.gguf` diletakkan di direktori `deployment/` sebelum menjalankan perintah Ollama di bawah ini.

### 3. Deployment Lokal (Ollama & Gradio)

```bash
# Salin file GGUF ke folder deployment/ terlebih dahulu
cd deployment

# Tarik base model pembanding dan bangun model fine-tuned dari Modelfile
ollama pull qwen2.5:1.5b
ollama create qwen2.5-gaul-ft -f Modelfile
ollama list

# Jalankan antarmuka perbandingan side-by-side Gradio
python app.py
```

Buka URL lokal yang ditampilkan Gradio (default `http://127.0.0.1:7860`) untuk membandingkan output `qwen2.5:1.5b` (sebelum fine-tuning) dan `qwen2.5-gaul-ft` (sesudah fine-tuning).

### 4. Unit Test & Evaluasi Otomatis

```bash
# Validasi konfigurasi model, seed dataset, dan skema ChatML pada train/val/test
python -m pytest -v

# Evaluasi ChrF++, WER, dan CER pada test.jsonl (memerlukan layanan Ollama aktif)
python tests/evaluate_models.py --dry-run   # uji cepat 3 sampel pertama
python tests/evaluate_models.py             # evaluasi penuh 52 sampel test
```

## Troubleshooting

| Gejala | Penyebab Umum | Solusi |
|---|---|---|
| `Model 'qwen2.5-gaul-ft' belum tersedia` | Model belum dibuat di Ollama atau nama tidak cocok | Cek `ollama list`, pastikan berada di folder `deployment/`, lalu ulangi `ollama create qwen2.5-gaul-ft -f Modelfile`. |
| `GGUF tidak ditemukan` saat `ollama create` | File `.gguf` belum diletakkan di `deployment/` atau salah nama | Unduh dari tautan Google Drive di atas dan simpan persis sebagai `deployment/qwen2.5-gaul-ft.Q4_K_M.gguf`. |
| `CUDA Out of Memory (OOM)` saat training | Batch size terlalu besar atau VRAM GPU terbatas | Gunakan `per_device_train_batch_size=1` dengan `gradient_accumulation_steps=8`, aktifkan `gradient_checkpointing`, dan gunakan `paged_adamw_8bit`. |
| Dataset gagal diunduh / skema CSV ditolak | Koneksi terputus atau header CSV augmentasi salah | Pastikan cache `data/raw/parralel-corpus.txt` tersedia atau jaringan aktif; CSV augmentasi wajib memiliki kolom `source,target`. |
| Gradio gagal terhubung ke Ollama | Layanan Ollama lokal belum menyala | Jalankan aplikasi/daemon Ollama (`ollama serve`), pastikan `http://localhost:11434` merespons, lalu jalankan ulang `python deployment/app.py`. |

# Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku

[Panduan Alur Kerja Tim (WORKFLOW.md)](docs/WORKFLOW.md)

Proyek ini membangun model lokal untuk mengubah bahasa gaul, singkatan, dan kalimat tidak baku menjadi bahasa Indonesia baku sesuai EYD tanpa mengubah makna. Model menggunakan Qwen 2.5 1.5B Instruct, fine-tuning QLoRA, konversi GGUF, Ollama, dan antarmuka Gradio.

## Pembagian Tugas Tim

| No. | Nama | NIM | Tugas |
|---:|---|---|---|
| 1 | Ivander Dzaky Khairullah | 103012300174 | Prompt Engineer & Model Architect |
| 2 | Muhammad Ragil | 103012300015 | Data Pipeline & Training Engineer |
| 3 | Silmi Sila Nia Uma | 103012430070 | Documentation & Evaluation Engineer |
| 4 | Ahmad Rifqy Khalid | 103012400374 | Deployment & UI Engineer |

## Arsitektur Sistem

`Colab Unsloth QLoRA -> GGUF -> Ollama -> Gradio`

Dataset pasangan kalimat gaul dan baku diproses menjadi JSONL, digunakan untuk fine-tuning QLoRA di Google Colab dengan Unsloth, lalu adapter/model diekspor ke GGUF. Ollama menjalankan model lokal; Gradio membandingkan model dasar dan hasil fine-tuning.

## Struktur Direktori

```text
configs/model_config.yaml       Konfigurasi model, prompt, LoRA, generasi
data/raw/                       Korpus sumber
data/processed/                 train.jsonl, val.jsonl, test.jsonl
data/scripts/prepare_dataset.py Persiapan dan pembagian dataset
deployment/Modelfile            Konfigurasi model Ollama
deployment/app.py               UI perbandingan Gradio
docs/assets/                    Aset dokumentasi
notebooks/                      Notebook eksperimen/fine-tuning
tests/test_prompt_and_model.py  Validasi konfigurasi dan prompt
```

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

### 5. Troubleshooting

- **Model Ollama tidak ditemukan:** periksa `ollama list`, nama model, dan ulangi `ollama create`.
- **GGUF tidak ditemukan:** pastikan file berada di `deployment/` dan nama sama persis dengan baris `FROM` pada `Modelfile`.
- **Kehabisan memori:** gunakan quantization lebih kecil, batch size lebih rendah, atau GPU dengan VRAM lebih besar.
- **Dataset gagal dimuat:** periksa akses Hugging Face, nama kolom source/target; skrip menampilkan kolom yang tersedia bila skema tidak dikenali.
- **Gradio gagal terhubung:** pastikan layanan Ollama berjalan dan model dasar serta fine-tuned sudah terpasang.

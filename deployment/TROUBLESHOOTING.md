# Panduan Instalasi & Troubleshooting Deployment Lokal

Dokumen ini merangkum langkah instalasi lokal **Ollama + Gradio** dan solusi kendala umum untuk tahap **Deployment & UI Engineer** (`Ahmad Rifqy Khalid — 103012400374`).

## 1. Langkah Instalasi Cepat

1. **Pasang Ollama**
   - **Windows:** unduh dari [ollama.com/download/windows](https://ollama.com/download/windows) atau jalankan:
     ```powershell
     winget install -e --id Ollama.Ollama
     ```
   - **macOS / Linux:** ikuti panduan di [ollama.com/download](https://ollama.com/download).

2. **Siapkan File Model Fine-Tuned**
   - Unduh `qwen2.5-gaul-ft.Q4_K_M.gguf` (~940 MB) dari Google Drive tim dan letakkan tepat di `deployment/qwen2.5-gaul-ft.Q4_K_M.gguf`.

3. **Daftarkan Kedua Model ke Ollama**
   ```bash
   cd deployment
   ollama pull qwen2.5:1.5b
   ollama create qwen2.5-gaul-ft -f Modelfile
   ollama list
   ```
   Pastikan `qwen2.5:1.5b` dan `qwen2.5-gaul-ft` keduanya muncul pada output `ollama list`.

4. **Jalankan UI Perbandingan Gradio**
   ```bash
   pip install -r ../requirements.txt
   python app.py
   ```
   Buka `http://127.0.0.1:7860` di browser.

## 2. Daftar Troubleshooting Umum

### A. `ollama` tidak dikenali di terminal (Windows)
- **Penyebab:** Installer baru saja selesai sehingga `PATH` terminal lama belum diperbarui.
- **Solusi:** Tutup lalu buka ulang PowerShell, atau panggil langsung `"$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"`.

### B. `Error: file does not exist` saat `ollama create`
- **Penyebab:** Perintah dijalankan dari root repo sehingga path relatif `FROM ./qwen2.5-gaul-ft.Q4_K_M.gguf` tidak menemukan file, atau file belum disalin ke `deployment/`.
- **Solusi:** Jalankan `cd deployment` terlebih dahulu dan pastikan file bernama persis `qwen2.5-gaul-ft.Q4_K_M.gguf`.

### C. Gradio gagal terhubung (`Connection refused` pada port `11434`)
- **Penyebab:** Layanan/daemon Ollama belum berjalan di latar belakang.
- **Solusi:** Jalankan aplikasi desktop Ollama atau ketik `ollama serve` di terminal terpisah, lalu cek `curl http://localhost:11434/api/tags`.

### D. Output model fine-tuned terlalu panjang atau tidak berhenti
- **Penyebab:** Token stop `<|im_end|>` tidak terpasang pada `Modelfile`.
- **Solusi:** Pastikan `deployment/Modelfile` menyertakan `PARAMETER stop "<|im_end|>"` dan `PARAMETER num_predict 128`, lalu buat ulang model dengan `ollama create qwen2.5-gaul-ft -f Modelfile`.

### E. Port `7860` sudah digunakan oleh proses lain
- **Penyebab:** Instance Gradio sebelumnya masih berjalan.
- **Solusi:** Jalankan pada port lain: `python app.py --server-port 7861`.

### F. Respon lambat saat pertama kali klik *Normalisasi*
- **Penyebab:** Ollama perlu memuat bobot `qwen2.5:1.5b` dan `qwen2.5-gaul-ft` ke VRAM/RAM pada panggilan pertama (*cold load*).
- **Solusi:** Panggilan kedua dan seterusnya biasanya selesai dalam 1–3 detik. Pada GPU 4 GB VRAM, Ollama akan otomatis mengelola *offloading* dengan aman.

## 3. Opsi CLI & Verifikasi Runtime Lokal

### Opsi CLI `deployment/app.py`

Aplikasi Gradio mendukung argumen berikut saat dijalankan dari direktori `deployment/`:

| Argumen | Default | Kegunaan |
|---|---|---|
| `--server-name` | `127.0.0.1` | Alamat host binding server Gradio (gunakan `0.0.0.0` untuk akses dari perangkat lain di jaringan lokal). |
| `--server-port` | `7860` | Port HTTP server Gradio (ubah misalnya ke `7861` jika port default sudah terpakai). |

Contoh menjalankan pada port alternatif dan akses LAN:

```bash
python app.py --server-name 0.0.0.0 --server-port 7861
```

### Parameter Inferensi yang Disinkronkan

Saat dijalankan, `deployment/app.py` membaca konfigurasi dari `configs/model_config.yaml` sehingga konsisten dengan `deployment/Modelfile`:

- **Base model pembanding:** `qwen2.5:1.5b`
- **Model fine-tuned:** `qwen2.5-gaul-ft`
- **Sampling & batas output:** `temperature = 0.1`, `top_p = 0.9`, `max_new_tokens` / `num_predict = 128`
- **Stop tokens (`Modelfile`):** `"<|im_start|>"` dan `"<|im_end|>"`

### Verifikasi Endpoint Ollama (PowerShell / Bash)

Sebelum membuka UI Gradio, pastikan layanan Ollama di `http://localhost:11434` merespons dan kedua model terdaftar:

```powershell
(Invoke-RestMethod http://localhost:11434/api/tags).models.name
```

Atau dengan `curl`:

```bash
curl http://localhost:11434/api/tags
```

## 4. Deployment Publik (Hugging Face Spaces Docker & Gradio Share)

Selain mode lokal Ollama, proyek ini menyediakan paket deployment publik berbasis **Docker + `llama-cpp-python` + Gradio 6.x** di `deployment/hf_space/` sehingga dosen dan penguji dapat mengakses demo langsung melalui peramban publik tanpa memasang Ollama secara lokal.

### Opsi A — Publikasi ke Hugging Face Spaces (Permanen, Gratis)

1. Login sekali ke akun Hugging Face Hub (token berizin *write*):
   ```bash
   hf auth login
   ```
2. Pastikan berkas `qwen2.5-gaul-ft.Q4_K_M.gguf` berada di `deployment/` atau root repositori, lalu jalankan skrip publikasi otomatis:
   ```bash
   python deployment/hf_space/deploy_to_hf.py
   ```
   Skrip otomatis mengunggah model ke repositori publik `<username>/qwen2.5-gaul-ft-gguf`, membuat Space Docker `<username>/indo-slang-normalizer-llm`, menyetel variabel lingkungan `HF_MODEL_REPO`, dan mengunggah berkas runtime minimal (`Dockerfile`, `src/`, `configs/`, `data/glossary/`, `docs/benchmarks/`, `deployment/app.py`).
3. Tunggu proses *build* Docker selesai di Hugging Face Spaces; URL publik Space (`https://huggingface.co/spaces/<username>/indo-slang-normalizer-llm`) dapat langsung dibuka melalui peramban.

### Opsi B — Tautan Publik Cepat via Gradio `--share`

Saat demonstrasi langsung dari laptop dengan Ollama lokal aktif, jalankan:

```bash
python deployment/app.py --share
```

Gradio akan mencetak tautan `https://*.gradio.live` yang aktif selama proses berjalan.

### Opsi C — Menjalankan Backend `llama_cpp` Secara Lokal

```bash
python deployment/app.py --backend llama_cpp --server-name 0.0.0.0 --server-port 7860
```

Pastikan variabel lingkungan `FT_GGUF_PATH` (atau berkas default `deployment/qwen2.5-gaul-ft.Q4_K_M.gguf`), `HF_MODEL_REPO`, atau `MODEL_GGUF_URL` tersedia.

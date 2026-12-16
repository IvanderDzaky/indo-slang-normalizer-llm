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

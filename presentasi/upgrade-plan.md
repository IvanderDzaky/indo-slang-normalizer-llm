# Pre-Production Plan (`upgrade-plan.md`) — Editorial Academic Slide Deck

## 1. Brief, Audience & Density Mode

- **Judul Proyek:** Fine-Tuning Qwen 2.5 1.5B dengan QLoRA 4-Bit untuk Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku Sesuai EYD
- **Mata Kuliah & Institusi:** Generative AI — Program Studi Sarjana Informatika, Fakultas Informatika, Universitas Telkom
- **Dosen Pengampu:** Dr. Aditya Firman Ihsan, S.Si., M.Si.
- **Tim Penyusun (4 Anggota):**
  1. Ivander Dzaky Khairullah (`103012300174`) — Prompt Engineer & Model Architect (`PR #1`)
  2. Muhammad Ragil (`103012300015`) — Data Pipeline & Training Engineer (`PR #2`)
  3. Ahmad Rifqy Khalid (`103012400374`) — Deployment & UI Engineer (`PR #3`)
  4. Silmi Sila Nia Uma (`103012430070`) — Documentation & Evaluation Engineer (`PR #4`)
- **Single Source of Truth:** `docs/evaluation_report.md`, `laporan/Hasil-Pembahasan.tex`, `laporan/Metodologi.tex`, `outputs/qwen25-qlora/checkpoint-208/trainer_state.json`, `configs/model_config.yaml`.
- **Audience & Delivery:** Presentasi akademik di hadapan dosen pengampu dan rekan kelas Generative AI; durasi **12 menit** (12 slide, rata-rata 1 menit/slide); format layar lebar **16:9 (`1920 × 1080`)** HTML interaktif sekaligus **PDF standalone** untuk evaluasi dosen.
- **Density Mode (Locked):** **Mode B — Academic Defense / Technical Review** (`70–130` kata terstruktur per slide, batas keras `≤ 130` kata pada audit `render_slides.py --mode academic`, whitespace `≥ 30%`, legenda metrik & konfigurasi diletakkan sekelompok dengan visualnya).
- **Key Takeaway:** Fine-tuning QLoRA 4-bit pada `Qwen2.5-1.5B-Instruct` menggunakan 520 pasang data EYD bersih serta kuantisasi GGUF `Q4_K_M` berkalibrasi *llama-imatrix* meningkatkan skor ChrF++ sebesar `+23,02` poin (`+62,2%`) dan memangkas WER/CER lebih dari separuhnya secara 100% lokal di GPU 4 GB VRAM.

---

## 2. Locked Design Tokens

Seluruh halaman HTML, grafik Matplotlib (300 DPI), dan diagram SVG dikunci pada palet *Warm Academic Paper + Telkom Crimson* (bebas gradien ungu-neon, bebas emoji Unicode, bebas garis aksen dekoratif di bawah judul atau sisi kiri kartu):

| Token | Nilai | Peran & Rasio Kontras |
|---|---|---|
| `--bg-canvas` | `#F7F5F0` | Kanvas utama (≥ 65% area slide) — kertas editorial hangat |
| `--bg-surface` | `#EFECE5` | Permukaan kartu/header tabel (±3–5% kecerahan dari kanvas) |
| `--bg-surface-white` | `#FFFFFF` | Bingkai tangkapan layar & pil logo putih pada penutup gelap |
| `--border-subtle` | `#DCD5C8` | Garis pemisah struktural 1px |
| `--ink-primary` | `#141923` | Tinta utama judul & isi (kontras > 14:1 terhadap `#F7F5F0`) |
| `--ink-secondary` | `#434B59` | Subjudul & penjelasan teknis (kontras > 7,5:1) |
| `--ink-muted` | `#5F6878` | Keterangan sumbu, nomor slide, catatan sumber (kontras > 5,1:1) |
| `--accent-primary` | `#B51A2B` | Telkom Crimson (≤ 10–15% area) — khusus angka pemenang, batang model FT, sorotan tahap aktif |
| `--accent-soft` | `#F8E8EA` | Latar baris pemenang tabel (berpasangan dengan tinta gelap `#8C1220` / `#141923`) |
| `--series-baseline` | `#8C95A6` | Abu-abu netral dingin khusus baseline `qwen2.5:1.5b` |
| `--bg-closing` | `#141923` | Kanvas penutup editorial (Slide 12) dengan teks `#F7F5F0` dan logo Tel-U di dalam pil putih |

- **Tipografi (2 Keluarga + Monospace):**
  - Display / Judul: `Bricolage Grotesque` (fallback `Segoe UI`, tracking ketat `-0.025em`)
  - Body / Data: `IBM Plex Sans` (fallback `Segoe UI`, `tabular-nums`)
  - Kode / Metrik: `IBM Plex Mono` (fallback `Consolas`, `white-space: nowrap` pada token pendek)
- **Ikonografi:** Set ikon SVG monoline bergaya Lucide (`stroke-width="1.75"`, `stroke-linecap="round"`, `stroke-linejoin="round"`) disimpan lokal di `./assets/icons/` — **0 emoji Unicode**.

---

## 3. Slide-by-Slide Storyboard (12 Slide = 12 Menit)

Aturan urutan tata letak: `layout[i] ≠ layout[i-1]`. Slide 01 bebas angka evaluasi/hasil; seluruh sintesis empiris terpusat pada Slide 12.

| No | Time | Action Title (Claim/Takeaway) | Layout | Assets in `./assets/` | Target Words | Speaker Core |
|---:|---|---|---|---|---:|---|
| 01 | 0:00–0:45 | Fine-Tuning Qwen 2.5 1.5B dengan QLoRA 4-Bit untuk Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku | `A` Asymmetric Cover | `logos/tel-u-logo.png`, `diagrams/cover_motifs.svg` | ~65 | Perkenalan tim 4 anggota, mata kuliah Generative AI Tel-U, dan fokus proyek lokal tanpa membocorkan hasil evaluasi. |
| 02 | 0:45–1:45 | Kamus Statis dan Zero-Shot LLM Ringan Gagal Menangkap Slang 2024–2026 Sesuai EYD V | `B` Asymmetric Split (55/45) | `icons/alert-triangle.svg`, `icons/shield-check.svg` | ~95 | Ragam bahasa informal digital Indonesia, batasan korpus klasik & LLM zero-shot, serta rumusan masalah dan tujuan sistem lokal. |
| 03 | 1:45–2:45 | Enam Tahap Terintegrasi Menghubungkan Korpus EYD hingga Layanan Ollama Lokal | `F` Horizontal Flow / Architecture | `diagrams/architecture_pipeline.svg` | ~85 | Alur end-to-end 6 tahap, single config `configs/model_config.yaml`, dan pembagian 4 branch/PR kolaboratif tim. |
| 04 | 2:45–3:45 | Ekspansi 500 Seed EYD dan Filter Ketat CSUI Menghapus Noise Tanpa Data Leakage | `H` Focused Compact Matrix | `icons/database.svg`, `icons/filter.svg` | ~100 | Perbaikan parser multi-baris `---` (4.761 pasang), filter EYD ketat (20 CSUI bersih), 4 kategori 500 seed, split 416/52/52 (overlap 0). |
| 05 | 3:45–4:45 | Iterasi v2 Memperbaiki Degradasi Gaya EYD dan Menjaga Bobot LoRA Lewat Imatrix | `D` Two-Column Comparison (v1 vs v2) | `icons/git-compare.svg` | ~100 | Pelajaran empiris dari v1 (rasio 1:1 menimbulkan kata `enggak`) dan 5 peningkatan kunci pada v2 (96,2% modern EYD, step 208, imatrix). |
| 06 | 4:45–5:55 | Pelatihan QLoRA 4-Bit NF4 Berjalan 100% Lokal di RTX 2050 dengan Puncak VRAM 1,61 GB | `E` Wide Line Chart + Callouts | `charts/loss_curve_editorial.png` | ~95 | Konfigurasi `r=16`, `α=16`, 7 modul, assistant-only masking (`-100`), 24,7 menit; kurva loss aktual dan mengapa step 208 melampaui step 104. |
| 07 | 5:55–7:00 | Model Fine-Tuned Melonjakkan ChrF++ 62,2% dan Memangkas Error Lebih dari Separuh | `C` Big Stat / KPI Hero | `icons/trending-up.svg`, `icons/check-circle.svg` | ~95 | Tiga KPI resmi `evaluate_models.py` (52 sampel `test.jsonl` di Ollama): ChrF++ 60,05, WER 0,5011, CER 0,3743 + legenda metrik co-located. |
| 08 | 7:00–8:05 | Kalibrasi Imatrix Menjaga Presisi GGUF 940 MB Tetap Melampaui Bobot PyTorch NF4 | `E` Dual Data Charts + Annotations | `charts/ablation_progression_editorial.png`, `charts/benchmark_ollama_editorial.png` | ~90 | Progresi 7 konfigurasi benchmark: Base PyTorch (36,12) → Base Ollama (37,03) → Step 104 (56,40) → Step 208 NF4 (58,80) → Final Ollama (60,05 / 60,62). |
| 09 | 8:05–9:10 | Uji Kualitatif Membuktikan Konsistensi EYD pada Singkatan, Slang Gen-Z, dan Code-Switching | `H` Focused Compact Matrix | `icons/message-square.svg` | ~105 | 5 pasang contoh input nyata vs `qwen2.5:1.5b` vs `qwen2.5-gaul-ft` mencakup singkatan klasik, slang Gen-Z (`yapping`, `loker remote legit`), dan `diam2`. |
| 10 | 9:10–10:15 | Templat ChatML Qwen 2.5 pada Ollama dan Gradio 6.x Menghadirkan Inferensi Sub-Detik | `G` Framed UI Screenshots + Proofs | `images/gradio_demo.png`, `images/ollama_eval_terminal.png` | ~95 | Perbaikan kritis `TEMPLATE` ChatML di `Modelfile`, tampilan Gradio 6.x (`127.0.0.1:7860`), bukti terminal Ollama & `pytest` 5/5, latensi 0,29–0,49 dtk. |
| 11 | 10:15–11:10 | Analisis Kesalahan Mengungkap Tiga Batasan Model 1,5B dan Peta Jalan Iterasi Berikutnya | `B` Asymmetric Split (52/48) | `icons/search.svg`, `icons/arrow-up-right.svg` | ~100 | Tiga pola error nyata (pergeseran pronomina `km→saya`, multi-slang asing, bilangan `satu belas`) dan 3 rekomendasi pengembangan selanjutnya. |
| 12 | 11:10–12:00 | Sistem Normalisasi Lokal Tervalidasi Penuh dan Siap Direplikasi Melalui Repositori Tim | `I` Editorial Closing + Institutional Logo | `logos/tel-u-logo.png` (pil putih) | ~90 | Sintesis temuan empiris terverifikasi, rekap 5 PR tim, tautan GitHub & GGUF Drive, penutup sesi tanya jawab. |

---

## 4. Visual Asset & QA Contract

- **Assets Directory:** `presentasi/assets/{logos,icons,charts,diagrams,images}/`
- **Charts:** Semua grafik dihasilkan ulang pada **300 DPI** dengan Matplotlib sesuai token warna kanvas (`#F7F5F0`), tanpa *top/right spines*, grid halus, label nilai langsung di ujung batang/titik, dan aksen Crimson `#B51A2B` hanya pada model/konfigurasi pemenang.
- **Export & QA Loop:**
  1. Ekspor `presentasi/index.html` → `presentasi/Presentasi-Normalisasi-Bahasa-Gaul-Qwen25-QLoRA.pdf` via Playwright Chromium (`1920 × 1080`, `print_background=True`, CSS `@media screen` anti-ghosting).
  2. Render seluruh 12 slide PDF ke PNG + JPEG 1280px melalui `editorial-slides/scripts/render_slides.py --dpi 150 --mode academic --qa-jpg` dan pastikan 12/12 slide `PASS` pada audit jumlah kata (`≤ 130`) dan 0 emoji.
  3. Inspeksi visual seluruh 12 slide dalam batch 4 gambar via subagent QA (`research`) untuk 6 gerbang QA hingga **100% PASS**.

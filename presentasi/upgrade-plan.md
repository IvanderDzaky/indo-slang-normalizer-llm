# Pre-Production Plan (`upgrade-plan.md`) — Editorial Academic Slide Deck (Hybrid Edition)

## 1. Brief, Audience & Density Mode

- **Judul Proyek:** Arsitektur Hibrida Qwen 2.5 1.5B (QLoRA 4-Bit + Dynamic RAG + Guardrail EYD V) untuk Normalisasi Bahasa Gaul
- **Mata Kuliah & Institusi:** Generative AI — Program Studi Sarjana Informatika, Fakultas Informatika, Universitas Telkom
- **Dosen Pengampu:** Dr. Aditya Firman Ihsan, S.Si., M.Si.
- **Tim Penyusun (4 Anggota):**
  1. Ivander Dzaky Khairullah (`103012300174`) — Prompt Engineer & Model Architect (`PR #1`)
  2. Muhammad Ragil (`103012300015`) — Data Pipeline & Training Engineer (`PR #2`)
  3. Ahmad Rifqy Khalid (`103012400374`) — Deployment & UI Engineer (`PR #3`)
  4. Silmi Sila Nia Uma (`103012430070`) — Documentation & Evaluation Engineer (`PR #4`)
- **Single Source of Truth:** `docs/benchmarks/hybrid_ablation_results.json`, `docs/evaluation_report.md`, `docs/evaluation_notes.md`, `outputs/qwen25-qlora/checkpoint-208/trainer_state.json`, `configs/model_config.yaml`.
- **Audience & Delivery:** Presentasi akademik di hadapan dosen pengampu dan rekan kelas Generative AI; durasi **12 menit** (12 slide, rata-rata 1 menit/slide); format layar lebar **16:9 (`1920 × 1080`)** HTML interaktif sekaligus **PDF standalone** untuk evaluasi dosen.
- **Density Mode (Locked):** **Mode B — Academic Defense / Technical Review** (`70–130` kata terstruktur per slide, batas keras `≤ 130` kata pada audit `render_slides.py --mode academic`, whitespace `≥ 30%`, legenda metrik & konfigurasi diletakkan sekelompok dengan visualnya).
- **Key Takeaway:** Dengan memadukan QLoRA 4-bit (`qwen2.5-gaul-ft`), **Dynamic Slang-EYD RAG** berstrategi *lexical pre-grounding*, dan **Guardrail pasca-generasi**, sistem keluar dari jebakan normalisator generik dan unggul signifikan pada data *in-domain* maupun **OOD slang baru** dengan paket deployment ganda (Ollama lokal + Docker Hugging Face Spaces publik).

---

## 2. Locked Design Tokens

Seluruh halaman HTML, grafik Matplotlib (300 DPI), dan diagram SVG dikunci pada palet *Warm Academic Paper + Telkom Crimson* (bebas gradien ungu-neon, bebas emoji Unicode, bebas garis aksen dekoratif di bawah judul atau sisi kiri kartu):

| Token | Nilai | Peran |
|---|---|---|
| `--bg-canvas` | `#F7F5F0` | Kanvas utama (≥ 65% area slide) |
| `--bg-surface` | `#EFECE5` | Permukaan kartu/header tabel |
| `--bg-surface-white` | `#FFFFFF` | Bingkai tangkapan layar & pil logo putih penutup |
| `--border-subtle` | `#DCD5C8` | Garis pemisah struktural 1px |
| `--ink-primary` | `#141923` | Tinta utama judul & isi (kontras > 14:1) |
| `--ink-secondary` | `#434B59` | Subjudul & penjelasan teknis |
| `--ink-muted` | `#5F6878` | Keterangan sumbu, nomor slide, catatan sumber |
| `--accent-primary` | `#B51A2B` | Telkom Crimson (≤ 10–15% area) — khusus model Hibrida pemenang |
| `--accent-soft` | `#F8E8EA` | Latar baris pemenang tabel |
| `--series-baseline` | `#8C95A6` | Abu-abu netral khusus baseline `qwen2.5:1.5b` |
| `--bg-closing` | `#141923` | Kanvas penutup editorial (Slide 12) |

- **Tipografi (2 Keluarga + Monospace):** `Bricolage Grotesque` (Display), `IBM Plex Sans` (Body/Data, `tabular-nums`), `IBM Plex Mono` (Kode/Metrik).
- **Ikonografi:** Set ikon SVG monoline Lucide lokal di `./assets/icons/` (`stroke-width="1.75"`) — **0 emoji Unicode**.

---

## 3. Slide-by-Slide Storyboard (12 Slide = 12 Menit)

Aturan urutan tata letak: `layout[i] ≠ layout[i-1]`. Slide 01 bebas angka evaluasi/hasil; seluruh sintesis empiris terpusat pada Slide 12.

| No | Time | Action Title (Claim/Takeaway) | Layout | Assets in `./assets/` | Target Words | Speaker Core |
|---:|---|---|---|---|---:|---|
| 01 | 0:00–0:45 | Arsitektur Hibrida Qwen 2.5 1.5B: QLoRA, Dynamic RAG, dan Guardrail EYD V | `A` Asymmetric Cover | `logos/tel-u-logo.png`, `diagrams/cover_motifs.svg` | ~65 | Perkenalan tim, konteks diferensiasi dari 4 kelompok bertopik sama, fokus sistem hibrida & deployment publik (tanpa angka hasil). |
| 02 | 0:45–1:45 | Normalisator 1,5B Murni Gagal di Slang OOV, Pronomina, dan Bilangan Belasan | `B` Asymmetric Split (55/45) | `icons/alert-triangle.svg`, `icons/shield-check.svg` | ~95 | Masalah topik generik + 3 kegagalan nyata `qwen2.5-gaul-ft` murni → pembeda arsitektur hibrida 3-lapis. |
| 03 | 1:45–2:45 | Enam Tahap Hibrida Menghubungkan Korpus EYD, RAG, Guardrail, dan Dual Serving | `F` Horizontal Flow / Architecture | `diagrams/architecture_pipeline.svg` | ~85 | Pipeline end-to-end terbaru: data + glosarium → QLoRA → GGUF imatrix → pre-grounding RAG + guardrail → Ollama & HF Spaces Docker. |
| 04 | 2:45–3:45 | 520 Data EYD, 40 Sampel OOD Zero-Leakage, dan Glosarium Dinamis Memperkuat Uji | `H` Focused Compact Matrix | `icons/database.svg`, `icons/filter.svg` | ~100 | Komposisi `train/val/test` (0 overlap), `ood_eval.jsonl` (4 kategori × 10), dan glosarium RAG terstruktur. |
| 05 | 3:45–4:45 | Strategi Lexical Pre-Grounding Menghindari Pergeseran Prompt pada Adapter 1,5B | `D` Two-Column Comparison (Biasa vs Hibrida) | `icons/git-compare.svg` | ~100 | Mengapa `system_prompt` RAG merusak kepatuhan adapter 1,5B vs *pre-grounding* OOV di giliran `user` + Guardrail anti-regresi. |
| 06 | 4:45–5:55 | Pelatihan QLoRA 4-Bit NF4 Berjalan 100% Lokal di RTX 2050 (VRAM 1,61 GB) | `E` Wide Line Chart + Callouts | `charts/loss_curve_editorial.png` | ~95 | Konfigurasi `r=16`, `α=16`, assistant-only masking, 24,7 menit, dinamika loss step 104 vs 208. |
| 07 | 5:55–7:00 | Evaluasi In-Domain Membuktikan Lonjakan ChrF++ dan Kesetiaan Semantik Tinggi | `C` Big Stat / KPI Hero | `icons/trending-up.svg`, `icons/check-circle.svg` | ~95 | KPI aktual `test.jsonl` (52 sampel) dari `hybrid_ablation_results.json`: ChrF++, WER, CER, Semantic Similarity (`MiniLM-L12-v2`). |
| 08 | 7:00–8:05 | Ablasi 4-Konfigurasi Menunjukkan Keunggulan Arsitektur Hibrida pada Slang OOV | `E` Dual Data Charts + Annotations | `charts/hybrid_ablation_ood_editorial.png`, `charts/ood_category_editorial.png` | ~90 | Grafik `Base`, `Base+RAG`, `QLoRA`, dan `Hybrid` pada In-Domain vs OOD + rincian 4 kategori OOD & Guardrail Pass Rate. |
| 09 | 8:05–9:10 | Bukti Kualitatif dan Perbaikan Guardrail Mengatasi Slang Baru serta Jebakan EYD | `H` Focused Compact Matrix | `icons/message-square.svg` | ~105 | Perbandingan nyata `QLoRA` vs `Hybrid` (`kalcer`, `dosbing`, `sempro`, `jam 11 → sebelas`, `sy...km`, `blh pinjem`). |
| 10 | 9:10–10:15 | Antarmuka Gradio 6.x 4-Tab dan Paket Docker Siap Diakses Secara Lokal & Publik | `G` Framed UI Screenshots + Proofs | `images/gradio_demo.png`, `images/ollama_eval_terminal.png` | ~95 | Visual diff, Live RAG zero-retrain, Multi-Register, Batch CSV/TXT, HF Spaces Docker bundle, & `pytest` lulus penuh. |
| 11 | 10:15–11:10 | Audit Metodologis Mengungkap Keterbatasan Tersisa dan Peta Jalan Iterasi v3 | `B` Asymmetric Split (52/48) | `icons/search.svg`, `icons/arrow-up-right.svg` | ~100 | Kejujuran akademik dari `evaluation_notes.md` (seleksi checkpoint epoch 4 vs step 104, ukuran korpus, uji manusia) + rencana v3. |
| 12 | 11:10–12:00 | Sistem Hibrida Tervalidasi Penuh dengan Paket Replikasi & Deployment Publik | `I` Editorial Closing + Institutional Logo | `logos/tel-u-logo.png` (pil putih) | ~90 | Sintesis temuan empiris terverifikasi, rekap PR `#1–#11`, tautan GitHub, HF Spaces bundle, & GGUF Drive. |

---

## 4. Visual Asset & QA Contract

- **Charts:** Semua grafik dihasilkan ulang pada **300 DPI** oleh `tools/generate_slide_assets.py` langsung dari `docs/benchmarks/hybrid_ablation_results.json`.
- **Export & QA Loop:**
  1. Ekspor `presentasi/index.html` → `presentasi/Presentasi-Normalisasi-Bahasa-Gaul-Qwen25-QLoRA.pdf` via Playwright Chromium (`1920 × 1080`).
  2. Render seluruh 12 slide PDF ke PNG + JPEG 1280px melalui `render_slides.py --dpi 150 --mode academic --qa-jpg`.
  3. Inspeksi visual seluruh 12 slide via subagent QA (`research`) dalam batch 4 gambar hingga **12/12 PASS**.

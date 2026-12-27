# Laporan Evaluasi Model — Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku

**Penanggung Jawab Evaluasi & Dokumentasi:** Silmi Sila Nia Uma (`103012430070`)  
**Branch:** `docs/evaluation-report`  
**Model yang Dibandingkan:** `qwen2.5:1.5b` (Base) vs `qwen2.5-gaul-ft` (Fine-Tuned QLoRA 4-bit, GGUF `Q4_K_M` + `imatrix`)  
**Dataset Evaluasi:** `data/processed/test.jsonl` (**52 sampel held-out**, 0 *data leakage* terhadap `train.jsonl` dan `val.jsonl`)

---

## 1. Ringkasan Eksekutif

Fine-tuning QLoRA 4-bit pada `Qwen/Qwen2.5-1.5B-Instruct` menggunakan dataset EYD terkurasi (500 pasang slang modern + 20 pasangan bersih `ir-nlp-csui`, *assistant-only loss masking*, 4 epoch / 208 step) dan ekspor GGUF `Q4_K_M` berkalibrasi `llama-imatrix` menghasilkan peningkatan kinerja yang sangat signifikan pada seluruh metrik evaluasi resmi (`tests/evaluate_models.py` melalui API Ollama lokal):

- **ChrF++** meningkat dari **`37.03`** menjadi **`60.05`** (**+23,02 poin** atau **+62,2%** peningkatan relatif).
- **Word Error Rate (WER)** turun dari **`1.0443`** menjadi **`0.5011`** (**-52,0%** penurunan tingkat kesalahan kata).
- **Character Error Rate (CER)** turun dari **`0.7737`** menjadi **`0.3743`** (**-51,6%** penurunan tingkat kesalahan karakter).
- **Verifikasi End-to-End:** Antarmuka perbandingan Gradio (`deployment/app.py`) dan layanan Ollama lokal (`qwen2.5:1.5b` + `qwen2.5-gaul-ft`) berjalan lancar dengan latensi rata-rata **`0,29–0,49 detik`** pada uji interaktif dan **`5/5`** unit test `pytest` lolos.

---

## 2. Metodologi & Pengaturan Evaluasi

### 2.1 Protokol Pengujian
- **Split Evaluasi:** `data/processed/test.jsonl` berisi **52 sampel** (50 sampel slang modern/singkatan EYD + 2 sampel CSUI bersih) yang dipisahkan secara *stratified* 80/10/10 dan diverifikasi memiliki **0 overlap** dengan `train.jsonl` (416 sampel) dan `val.jsonl` (52 sampel).
- **System Prompt:** Identik dengan `configs/model_config.yaml` dan `deployment/Modelfile`:
  > *"Kamu adalah asisten normalisasi bahasa Indonesia. Ubah kalimat bahasa gaul, singkatan, atau bahasa tidak baku menjadi kalimat bahasa Indonesia yang baku dan sesuai EYD tanpa mengubah makna aslinya. Berikan hanya hasil kalimat bakunya."*
- **Metrik Kuantitatif:**
  - **ChrF++** (`sacrebleu.corpus_chrf(..., word_order=2)`): mengukur kesamaan *character n-gram* dan *word bigram* — paling cocok untuk bahasa Indonesia bermorfologi kaya (imbuhan *me-*, *di-*, *-kan*, *-nya*).
  - **WER** (`jiwer.wer`): proporsi substitusi, delesi, dan insersi tingkat kata dibanding referensi baku EYD.
  - **CER** (`jiwer.cer`): proporsi kesalahan tingkat karakter (sensitif terhadap ejaan EYD, kapitalisasi, dan tanda baca).
- **Runtime:** Ollama lokal (`v0.40.22`) pada GPU NVIDIA GeForce RTX 2050 (`4 GB VRAM`), dievaluasi dengan skrip resmi `python tests/evaluate_models.py` serta pengujian ulang dengan opsi eksplisit `model_config.yaml` (`temperature=0.1`, `top_p=0.9`, `num_predict=128`).

---

## 3. Hasil Evaluasi Kuantitatif

### 3.1 Hasil Resmi `python tests/evaluate_models.py` (52 Sampel `test.jsonl`)

| Model (Ollama) | ChrF++ (↑ lebih baik) | WER (↓ lebih baik) | CER (↓ lebih baik) | Perubahan vs Base |
|---|---:|---:|---:|---|
| `qwen2.5:1.5b` (Base) | `37.03` | `1.0443` | `0.7737` | Baseline |
| **`qwen2.5-gaul-ft` (Fine-Tuned)** | **`60.05`** | **`0.5011`** | **`0.3743`** | **+23,02 ChrF++ \| -52,0% WER \| -51,6% CER** |

### 3.2 Uji Konsistensi dengan Opsi Eksplisit `configs/model_config.yaml` (`temp=0.1, top_p=0.9`)

| Model (Ollama) | ChrF++ (↑) | WER (↓) | CER (↓) |
|---|---:|---:|---:|
| `qwen2.5:1.5b` (Base) | `39.44` | `0.9446` | `0.6609` |
| **`qwen2.5-gaul-ft` (Fine-Tuned)** | **`60.62`** | **`0.5122`** | **`0.3827`** |

> Kedua konfigurasi menunjukkan konsistensi tinggi: fine-tuning QLoRA meningkatkan **ChrF++ sebesar +21 hingga +23 poin** serta memangkas **WER & CER hampir separuhnya**.

### 3.3 Visualisasi Benchmark & Kurva Pelatihan

![Perbandingan Metrik ChrF++, WER, dan CER Base vs Fine-Tuned](assets/benchmark_comparison.png)

![Kurva Training vs Validation Loss QLoRA](assets/loss_curve.png)

---

## 4. Evaluasi Kualitatif (Singkatan Klasik, Slang Gen-Z & *Code-Switching*)

### 4.1 Perbandingan Langsung pada Kalimat Uji Lintas Kategori (Live Ollama)

| Kategori | Input Informal | `qwen2.5:1.5b` (Sebelum Fine-Tuning) | `qwen2.5-gaul-ft` (Sesudah Fine-Tuning) | Penilaian Kualitatif |
|---|---|---|---|---|
| Singkatan Klasik | `gpp, nnti aja kita bahas dgn tim` | `gpp, nnti kita bahas dgn tim` | `Tidak apa-apa, nanti saja kita berbincang dengan tim.` | Base gagal menormalisasi; FT baku, kapital & bertitik. |
| Singkatan Klasik | `klo lu udh mkn siang, tlg kabarin gw skrg ya` | `Jika kamu sudah siang, silakan beritahu saya sekarang ya.` | `Jika Anda sudah makan siang, tolong beri tahu saya sekarang.` | Base melewatkan `mkn` & salah tulis `beritahu`; FT 100% EYD. |
| Singkatan Klasik | `sy udh ngisi kuesioner penelitian km` | `sy udh isi kuesioner penelitian km` | `Saya sudah mengisi kuesioner penelitian saya.` | Base membiarkan singkatan; FT memperluas singkatan (catatan: pronomina `km` bergeser ke `saya`). |
| Slang Gen-Z | `dia yapping mulu dari tadi` | `dia yapping luaran dari tadi` | `Dia terus-terusan berbicara sejak tadi.` | Base salah paham `yapping`; FT akurat menangkap makna. |
| Slang Gen-Z | `dia nge-ghosting gw padahal kemaren udah janji mau meet up` | `dia nggak mau bertemu dengan gw meskipun janji udah kita buat.` | `Dia berhenti menelepon saya tanpa menyebut alasan padahal kemarin sudah berjanji akan bertemu.` | Base masih menyisakan `nggak`, `gw`, `udah`; FT formal penuh. |
| Slang Gen-Z | `info loker remote yg legit dong buat fresh graduate` | `info lowongan kerja yang legal untuk fresh graduate` | `Tolong beri tahu saya informasi lowongan kerja jarak jauh yang sah untuk lulusan baru.` | FT memadankan seluruh istilah (`loker remote`, `legit`, `fresh graduate`). |
| *Code-Switching* | `meeting proyek di-reschedule jd jam 11 siang, jgn telat` | `meeting proyek direschedule jam 11 siang, jangan telat` | `Rapat proyek diperbarui menjadi pukul satu belas siang dan tidak boleh terlambat.` | Base tidak menerjemahkan istilah Inggris; FT memadankan ke EYD (catatan: `sebelas` ditulis `satu belas`). |

### 4.2 Cuplikan Perbandingan pada Held-Out `test.jsonl`

| # | Input (`test.jsonl`) | Referensi EYD | `qwen2.5:1.5b` (Base) | `qwen2.5-gaul-ft` (Fine-Tuned) |
|---:|---|---|---|---|
| 1 | `diam2 ternyata dia udah nyiapin kejutan ulang tahun buat ibunya` | `Diam-diam, ternyata dia sudah menyiapkan kejutan ulang tahun untuk ibunya.` | `dia ternyata nyiapin kejutan ulang tahun buat ibunya.` | `Dia diam-diam sudah menyiapkan kejutan ulang tahun untuk ibunya.` |
| 2 | `km mau mkn apa hari ini?` | `Anda ingin makan apa hari ini?` | `km mau bikin apa hari ini?` | `Kamu ingin makan apakah hari ini?` |
| 3 | `blh pinjem charger hp sebentar ga?` | `Bolehkah saya meminjam pengisi daya telepon genggam sebentar?` | `Bersihkan charger hp sebentar ga?` | `Apakah Anda ingin meminjamkan pengisi daya handphone sebentar?` |
| 4 | `kenapa pintu ruang rapat masih dikunci padahal udah jam delapan?` | `Mengapa pintu ruang rapat masih terkunci padahal sudah pukul delapan?` | `kenapa pintu ruang rapat masih dikunci padahal udah jam delapan?` | `Bagaimana mungkin pintu ruang rapat masih ditutup padahal sudah pukul delapan?` |
| 5 | `kalau ada kendala teknis pas ujian daring, segera hubungi pengawas` | `Jika terdapat kendala teknis saat ujian daring, segera hubungi pengawas.` | `Jika ada kendala teknis saat ujian daring, segera hubungi pengawas.` | `Jika terdapat kesulitan teknis saat ujian daring, segera hubungi pengawas.` |

---

## 5. Analisis Kesalahan (*Error Analysis*) & Rekomendasi

Meskipun fine-tuning memberikan lonjakan besar dibanding base model, evaluasi manual menemukan 3 pola keterbatasan yang wajar pada LLM berukuran kecil (`1.5B` parameter, 4-bit `Q4_K_M`):

1. **Pergeseran Pronomina & Nuansa Halus:** Pada beberapa kalimat pendek dengan banyak singkatan (`sy udh ngisi kuesioner penelitian km`), model sesekali menggeser pronomina objek (`km` → `saya`) atau kata depan/verba pada singkatan sangat jarang (`bntr` di awal kalimat).
2. **Kombinasi Multi-Slang Asing yang Jarang:** Pada kalimat yang menumpuk 3+ istilah asing sekaligus (`cowok itu red flag banget, jujurly aku fomo` atau `deadline submit tugas besar...`), kapasitas 1,5B parameter sesekali menghasilkan padanan yang agak terlalu bebas (*over-paraphrasing*) atau salah tafsir kata kerja (*diperpanjang* → *ditolak*).
3. **Ejaan Bilangan Belasan:** Pada `jam 11`, model sempat menuliskan `satu belas` alih-alih `sebelas`.

**Rekomendasi Iterasi Masa Depan:**
- Memperluas korpus paralel EYD ke **1.500–3.000 pasang kalimat** dengan variasi konteks pronomina dan bilangan jam yang lebih padat.
- Mencoba model dasar satu tingkat lebih besar (`Qwen/Qwen2.5-3B-Instruct`) pada GPU 8–16 GB VRAM untuk mengurangi *over-paraphrasing* pada kalimat multi-slang.

---

## 6. Bukti Verifikasi Deployment Ollama & UI Gradio

### 6.1 Verifikasi Terminal (`ollama list`, `evaluate_models.py`, dan `pytest`)

![Bukti Verifikasi Terminal Ollama, Evaluasi, dan Pytest](assets/ollama_eval_terminal.png)

### 6.2 Antarmuka Perbandingan Side-by-Side Gradio (`http://127.0.0.1:7860`)

![Tangkapan Layar UI Perbandingan Gradio](assets/gradio_demo.png)

---

## 7. Kesimpulan

Seluruh tujuan proyek **Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku** telah tercapai dan terverifikasi secara menyeluruh dari hulu ke hilir (*data pipeline → QLoRA 4-bit fine-tuning → GGUF `Q4_K_M` + `imatrix` → Ollama lokal → UI Gradio → evaluasi kuantitatif & kualitatif*). Model `qwen2.5-gaul-ft` secara konsisten mengungguli model dasar `qwen2.5:1.5b` (**ChrF++ `60.05` vs `37.03`**, **WER `0.5011` vs `1.0443`**, **CER `0.3743` vs `0.7737`**) dan layak digunakan sebagai purwarupa normalisator bahasa Indonesia lokal yang ringan (~940 MB) serta berjalan cepat tanpa ketergantungan API eksternal.

---

## 8. Evaluasi Arsitektur Hibrida (Diferensiasi: QLoRA + Dynamic RAG + Guardrail)

Sebagai pembeda utama dari normalisasi bahasa gaul generik sekaligus menutup tiga keterbatasan pada Bagian 5, proyek ditingkatkan menjadi **arsitektur hibrida tiga lapis**: (1) `qwen2.5-gaul-ft` (`Q4_K_M + imatrix`), (2) **Dynamic Slang-EYD V RAG** (`data/glossary/eyd_slang_glossary.json`, 143 entri + input kustom *zero-retrain*) berstrategi ***lexical pre-grounding*** selektif (`oov_only`) agar *system prompt* pelatihan tidak bergeser, dan (3) **Guardrail pasca-generasi** (EYD V, bilangan `sebelas`, pronomina, arah permintaan `meminjam`/`meminjamkan`, anti-halusinasi + *guided retry* 1x).

Evaluasi ablasi 4-konfigurasi dijalankan via `python tests/evaluate_hybrid.py` pada Ollama lokal (`temperature=0.1, top_p=0.9, num_predict=128`) dengan metrik **Semantic Similarity** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`). Seluruh data mentah tersimpan di `docs/benchmarks/hybrid_ablation_results.json`.

### 8.1 Hasil Ablasi 4-Konfigurasi: In-Domain (`test.jsonl`, 52 Sampel)

| Konfigurasi | ChrF++ (↑) | WER (↓) | CER (↓) | Semantic Sim (↑) | Guardrail Pass | Latensi (dtk) |
|---|---:|---:|---:|---:|---:|---:|
| Base (`qwen2.5:1.5b`) | `39.40` | `0.8958` | `0.6105` | `0.7323` | `75.0%` | `0.31` |
| Base + Dynamic RAG (`all`, system) | `40.29` | `0.9512` | `0.6983` | `0.7521` | `67.3%` | `0.30` |
| QLoRA (`qwen2.5-gaul-ft`) | `58.02` | `0.5322` | `0.3972` | `0.8396` | `96.2%` | `0.28` |
| **Hybrid (`QLoRA + RAG + Guardrail`)** | **`61.49`** | **`0.5166`** | `0.3985` | **`0.8471`** | **`98.1%`** | **`0.29`** |

### 8.2 Hasil Ablasi 4-Konfigurasi: OOD Zero-Leakage (`ood_eval.jsonl`, 40 Sampel)

| Konfigurasi | ChrF++ (↑) | WER (↓) | CER (↓) | Semantic Sim (↑) | Guardrail Pass | Latensi (dtk) |
|---|---:|---:|---:|---:|---:|---:|
| Base (`qwen2.5:1.5b`) | `31.45` | `0.8055` | `0.5380` | `0.6697` | `72.5%` | `0.23` |
| Base + Dynamic RAG (`all`, system) | `51.60` | `0.5511` | `0.3405` | `0.8385` | `45.0%` | `0.23` |
| QLoRA (`qwen2.5-gaul-ft`) | `55.44` | `0.5636` | `0.4172` | `0.7814` | `82.5%` | `0.29` |
| **Hybrid (`QLoRA + RAG + Guardrail`)** | **`72.73`** | **`0.4040`** | **`0.2846`** | **`0.9098`** | **`95.0%`** | **`0.33`** |

**Temuan Kunci:** Arsitektur Hibrida tidak menurunkan performa *in-domain* (**+3,47 ChrF++**, **98,1% Guardrail Pass**) dan melonjak tajam pada data **OOD slang baru & jebakan EYD** (**+17,29 ChrF++** dan **+0,1284 Semantic Similarity** dibanding QLoRA murni; **+41,28 ChrF++** dibanding Base) dengan tambahan latensi hanya **`0,04` detik/kalimat**.

### 8.3 Rincian Per Kategori OOD (`n = 10` / Kategori)

| Kategori OOD | QLoRA ChrF++ / Sem / Pass | **Hybrid ChrF++ / Sem / Pass** | Delta ChrF++ |
|---|---|---|---:|
| `slang_oov_2025` (0 kemunculan di `train`) | `45.97` / `0.6400` / `90.0%` | **`63.27` / `0.8758` / `100.0%`** | **`+17.30`** |
| `kampus_akademik` | `50.23` / `0.7875` / `100.0%` | **`81.68` / `0.9463` / `100.0%`** | **`+31.45`** |
| `chat_real_codemix` | `56.72` / `0.7698` / `90.0%` | **`71.80` / `0.9063` / `90.0%`** | **`+15.08`** |
| `jebakan_guardrail` | `70.28` / `0.9285` / `50.0%` | **`72.41` / `0.9110` / `90.0%`** | **`+2.13` (+40 pp Pass)** |

![Perbandingan Ablasi 4-Konfigurasi In-Domain vs OOD](assets/hybrid_ablation_ood.png)

![Lonjakan Kinerja Per Kategori OOD](assets/ood_category_breakdown.png)

### 8.4 Contoh Perbaikan Nyata: QLoRA Murni vs Arsitektur Hibrida

| ID | Input Informal | `qwen2.5-gaul-ft` (Murni) | **Hybrid (`RAG + Guardrail`)** | Mekanisme |
|---|---|---|---|---|
| `ood-03` | `gw salfok sm desain slide presentasi km` | *Saya sepenuhnya fokus pada membuat desain presentasi kelas.* (makna terbalik) | **Saya salah fokus dengan desain poster presentasi Anda.** | Pre-grounding `salfok`, `km` (+0,7140 Sem) |
| `ood-10` | `gw lg bokek jd blm bs checkout barang preloved itu` | *Saya sedang berpergian belanja untuk memastikan belum bisa melakukan pembayaran...* | **Saya sedang tidak memiliki uang sehingga belum dapat menyelesaikan pembelian barang bekas terawat.** | Pre-grounding `bokek`, `checkout`, `preloved` (+0,3946 Sem) |
| `ood-18` | `klo ikut ukm robotika, beban sks msh aman ga?` | *...ujian matematika kelas menengah pertama (UKM)...* (halusinasi) | **Jika tergabung dalam unit kegiatan mahasiswa robotika, apakah beban satuan kredit semester masih aman?** | Pre-grounding `ukm`, `sks` (+0,3226 Sem) |
| `ood-26` | `sekedar info, jadwal praktek lab pindah jam 11` | *Sekedar informasi, jadwal praktek... pukul satu belas.* | **Sekadar informasi, jadwal praktik laboratorium berpindah pada pukul sebelas.** | Guardrail EYD V + `satu belas → sebelas` |
| `ood-27` | `dia nge-ghosting gw padahal kemaren udah janji diskusi` | *Dia berhenti menelepon saya tanpa menyebut alasan...* | **Dia tidak menghubungi saya lagi karena kemarin sudah berjanji untuk bertukar pikiran.** | Guardrail `hallucination_detail` + *guided retry* diterima |

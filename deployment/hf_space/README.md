---
title: Indo Slang Normalizer Hybrid (QLoRA + RAG + Guardrail)
emoji: 🇮🇩
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Normalisasi bahasa gaul ke EYD V dengan Qwen 2.5 QLoRA, RAG, dan Guardrail
---

# Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku (Arsitektur Hibrida)

Demo publik untuk proyek Generative AI **Universitas Telkom (`indo-slang-normalizer-llm`)** yang menggabungkan:

1. **`qwen2.5-gaul-ft` (`Q4_K_M` GGUF + `imatrix`)** — Qwen 2.5 1.5B-Instruct hasil *fine-tuning* QLoRA 4-bit.
2. **Dynamic Slang-EYD V RAG** — glosarium istilah OOV 2025–2026 & kampus yang dapat ditambah langsung saat runtime tanpa *re-training*.
3. **Post-Generation Guardrail** — audit otomatis pronomina, arah permintaan (`meminjam` vs `meminjamkan`), bilangan (`sebelas`), dan kepatuhan EYD V.
4. **Explainable Diff, Multi-Register & Batch CSV/TXT** — tiga pilihan gaya (`EYD V Baku`, `Santun Akademik`, `Profesional Bisnis`).

## Variabel Lingkungan Space

- `HF_MODEL_REPO`: repositori model publik Hugging Face yang menyimpan `qwen2.5-gaul-ft.Q4_K_M.gguf`.
- `HF_MODEL_FILENAME`: default `qwen2.5-gaul-ft.Q4_K_M.gguf`.
- `MODEL_GGUF_URL` *(opsional)*: fallback tautan unduhan langsung GGUF (mis. Google Drive) jika `HF_MODEL_REPO` tidak diset.
- `BASE_HF_REPO` & `BASE_HF_FILENAME` *(opsional)*: aktifkan perbandingan *side-by-side* model base di Space jika memori mencukupi.

Repositori kode & laporan lengkap: https://github.com/IvanderDzaky/indo-slang-normalizer-llm

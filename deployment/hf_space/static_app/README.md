---
title: Indo Slang Normalizer Hybrid (QLoRA + RAG + Guardrail)
emoji: 📝
colorFrom: red
colorTo: gray
sdk: static
pinned: false
license: mit
short_description: Normalisasi bahasa gaul ke EYD V (Qwen 2.5 QLoRA + RAG)
---

# Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku (Arsitektur Hibrida)

Aplikasi web publik **gratis & permanen** untuk proyek Generative AI **Universitas Telkom (`indo-slang-normalizer-llm`)**.

- **Model QLoRA Publik (GGUF `Q4_K_M` + `imatrix`, 940,4 MB):** https://huggingface.co/mhmmdragilpy/qwen2.5-gaul-ft-gguf
- **Inferensi di Browser (WASM `llama.cpp`):** Menggunakan [`@wllama/wllama@4.1.0`](https://www.npmjs.com/package/@wllama/wllama) langsung di peramban pengunjung (tersimpan di OPFS, tanpa server backend berbayar).
- **Mode Instan (0 Detik):** Sandbox *Dynamic Slang-EYD V RAG*, *Guardrail EYD V*, *Visual Token Diff*, *3 Register Keluaran*, serta *Benchmark Explorer* 92 sampel nyata (`In-Domain` 52 + `OOD Zero-Leak` 40).
- **Repositori GitHub & Laporan PDF:** https://github.com/IvanderDzaky/indo-slang-normalizer-llm

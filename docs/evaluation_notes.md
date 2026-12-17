# Catatan Evaluasi: qwen2.5-gaul-ft

Sumber: tinjauan atas laporan tugas (Tabel 4.2 sampai 4.4). Evaluasi belum dijalankan ulang.

## Ringkasan hasil (52 sampel test, Ollama)

| Metrik | Base | Fine-tuned |
|---|---|---|
| ChrF++ (makin tinggi makin baik) | 37,03 | 60,05 |
| WER (makin rendah makin baik) | 1,0443 | 0,5011 |
| CER (makin rendah makin baik) | 0,7737 | 0,3743 |

Model fine-tuned jauh lebih baik, tetapi WER sekitar 0,50 menunjukkan keluarannya masih cukup berbeda dari referensi.

## Kesalahan yang terlihat pada contoh

| Input | Keluaran model | Masalah |
|---|---|---|
| ... jd jam 11 siang | pukul satu belas siang | Bilangan salah, seharusnya "sebelas" |
| blh pinjem charger hp sebentar ga? | Apakah Anda ingin meminjamkan ... | Arah permintaan terbalik |
| dia nge-ghosting gw ... | Dia berhenti menelepon saya tanpa menyebut alasan ... | Menambah detail "menelepon" |

## Keterbatasan evaluasi

1. Checkpoint epoch 4 dipilih karena unggul pada test set, padahal validation loss terendah ada di step 104. Skor test bisa terlalu optimistis. Pemilihan checkpoint sebaiknya memakai data validasi.
2. Sebanyak 50 dari 52 sampel test berasal dari korpus slang buatan sendiri, sehingga kemampuan pada teks dari luar belum teruji.
3. Metrik leksikal tidak menangkap perubahan makna, sehingga perlu penilaian manusia.

## Saran

- Pilih checkpoint memakai validation set, lalu uji sekali pada test set baru.
- Tambahkan data uji dari chat nyata yang sudah dianonimkan.
- Tambahkan penilaian manusia untuk ketepatan makna.

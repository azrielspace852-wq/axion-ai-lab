# ROADMAP — AXION AI Lab CLI

## Versi Saat Ini (1.0.0-alpha) — Sudah Diimplementasi

Ringkasan fitur yang telah selesai diimplementasi dan terverifikasi terhadap kode aktual:

### 1. Perbaikan Bug Training Loop Overshoot
- Loop training berhenti tepat pada step/epoch terakhir tanpa overshoot.
- Kondisi `step >= maxSteps` dicek di awal iterasi batch, bukan setelah `step++`.
- Validasi: `steps` tidak boleh melebihi `stepsPerEpoch * epochs`.

### 2. Format JSONL & Pemrosesan Dataset
- `example.jsonl` dibersihkan: hanya penanda role murni (`$.s`, `$.u`, `$.a`).
- Format tag `<|role|>`: setiap baris dikonversi ke `<|system|> konten <|/system|>`, `<|user|> konten <|/user|>`, `<|assistant|> konten <|/assistant|>`.
- Tag pembuka/penutup tidak ikut dievaluasi dalam loss (mask = 0).
- Mode loss `"assistant"`: hanya konten di dalam `<|assistant|>...</|assistant|>` yang dihitung loss.
- Mode loss `"all"`: loss dihitung dari semua konten semua role.

### 3. Sistem Chunking Dataset
- Ambang streaming: >50 MB (dulu >100 MB).
- Ukuran chunk: minimal 1 MB, maksimal 10 MB.
- Algoritma tidak memotong di tengah kata (teks) atau mid-line (JSONL).
- Alur berurutan: Load Chunk 1 → Training → Load Chunk 2 → Training → dst.
- Fungsi baru diekspor: `chunkFile()` dan `parseDatasetChunked()`.

### 4. Flag `--for-model` pada Config CLI
```
ai-lab config fine-tune --for-model models/test-tiny.bin --out config/fine-tune.json
```
- Membaca base model ZIP dan secara otomatis generate konfigurasi dengan parameter yang disamakan.
- Parameter: vocabSize, contextWindow, dModel, feedForward, nLayers, nHeads, architectureType, positionEmbedding, normalization, activation, weightTying, learningRate.

### 5. Opsi Toggle Context Window (`scaleParams`)
- Saat menaik `contextWindow`, pengguna bisa memilih apakah parameter lain (dModel, nHeads) ikut naik atau tidak.
- Field konfigurasi: `scaleParams` di config JSON:
  - `true` (default): saat context window naik, dModel dan nHeads naik otomatis untuk mempertahankan kapasitas model.
  - `false`: hanya menaik context window, parameter lain tetap.
- CLI: `ai-lab config fine-tune --context-window 8192 --no-scale-params`

### 6. Flag CLI Lainnya
- `--no-interactive` / `-y` / `-f`: melewati konfirmasi interaktif (untuk Notebook/Colab).
- `--quiet` / `-q` / `--silent`: kurangi output log (hanya error dan ringkasan akhir).
- `--force` / `-f`: alias untuk `--no-interactive`.

### 7. Format Token & Newline
- Newline (`\n`) secara default tidak dihitung sebagai token (diabaikan sebagai whitespace) — kompatibel dengan model lama.
- Opsi `treatNewlineAsToken: true`: newline menghasilkan token tersendiri (ID lanjutan), ikut dalam vocab, dan `detokenize` mengembalikannya apa adanya. Tersimpan di `tokenizer.json` paket model.

---

## Versi Mendatang (Backlog) — Belum Diimplementasi

Fitur yang dijadwalkan untuk rilis mendatang. Item yang sudah selesai dipindahkan ke section "Versi Saat Ini" di atas.

1. **Multimodal Support**
   - Dukungan untuk dataset yang mencakup gambar, audio, teks.
   - Flag `multimodal: true/false` di konfigurasi.
   - Jika `multimodal: false` dan dataset berisi file biner/media, training ditolak dengan pesan error.

2. **Mixed Precision (FP16)**
   - Training dengan precision setengah (FP16) untuk kecepatan 2x dan penggunaan memori 50%.
   - Opsi: `--fp16` atau `precision: "fp16"` di config.

3. **ONNX / GGUF Export**
   - Mengekspor model ke format ONNX atau GGUF untuk inferensi yang lebih cepat di luar Node.js.
   - Berguna untuk deployment ke edge devices.

4. **GPU Training Support (`--gpu`)**
   - Flag `--gpu` untuk memilih device GPU yang aktif.
   - Dirancang untuk konsumen/GPU umum, maupun kelas atas — tidak terpusat pada 1 tipe GPU.
   - Dukungan rencana: CUDA, ROCm, Metal Performance Shaders (MPS).
   - Auto-detect GPU tersedia, fallback ke CPU bila tidak ada.

5. **Multi-GPU / Distribusi**
   - Training terdistribusi across multiple GPU.
   - Library: Node.js Worker threads atau external framework.

9. **Kemampuan Model (Capabilities): Multimodal & Generatif Multimodal**
   - Pengguna bisa menentukan sendiri kemampuan modelnya di file konfigurasi — bisa beberapa, bahkan semua.
   - **Multimodal (pemahaman/input)**: `text`, `audio`, `gambar (image)`, `video`.
   - **Generatif Multimodal (generasi/output)**: `text`, `audio`, `gambar (image)`, `video`.
   - Format usulan di config:
     ```json
     "capabilities": {
       "multimodal": ["text", "image", "audio"],
       "generative": ["text"]
     }
     ```
   - Kombinasi bebas per kelompok: minimal satu modalitas, maksimal semua (4 input + 4 generatif).
   - Melengkapi item backlog #4 (Multimodal Support): #4 mendefinisikan flag dasar `multimodal: true/false`, item ini mendefinisikan matriks kemampuan per modalitas yang dipilih pengguna.
   - Validasi: modalitas generatif non-teks memerlukan decoder khusus per modalitas; dataset berisi modalitas yang tidak dideklarasikan ditolak dengan pesan error.

10. **`--options` pada `ai-lab train`**
    - `ai-lab config --options [pre-train|fine-tune]` diperluas: selain menampilkan tabel opsi di layar, ia bisa **membuat file JSON** yang berisi semua opsi yang tersedia untuk training/model — misalnya jenis arsitektur (`context-mlp`, `transformer`), tipe aktivasi, lrScheduler, dan lain-lain, mencakup semua fitur yang ada pada training/model.
    - Berbeda dari `ai-lab config --options` (menampilkan tabel opsi di layar): Seluruh opsi ditulis sebagai template yang siap ditentukan/diedit pengguna, langsung di JSON konfigurasi.
    - Isi JSON per opsi: nama, tipe, default, nilai valid (enum), scope (pre-train/fine-tune/keduanya), keterangan.

11. **`--help` pada `ai-lab train <mode>`**
    - `ai-lab train pre-train --help` dan `ai-lab train fine-tune --help` menampilkan **seluruh opsi langsung di layar** (nama, tipe, default, nilai valid, keterangan).
    - Berbeda dengan `ai-lab config --options`: `--options` menambahkan seluruh opsi (template untuk menentukan) ke file JSON konfigurasi; `--help` hanya menampilkan di layar tanpa menulis file apa pun.

---

## Catatan Penting

- **Stack**: Node.js ≥18, murni built-in (`fs`, `path`, `zlib`, `crypto`, `readline`). Tanpa dependensi eksternal.
- **Lisensi**: GPLv3 (`GPL-3.0-or-later`).
- **Bahasa Output**: Semua output CLI dalam Bahasa Indonesia.
- **Dukungan Notebook**: `--no-color` untuk terminal non-ANSI, `--quiet`/`--silent` untuk output yang bersih.
- **Lokasi Proyek**: Semua kode di `ai-lab/nodejs/`. Root workspace hanya berisi `AGENTS.md` + `package.json`.
- **Branch Kerja**: `development` (fitur baru); `master` = stabil. Keduanya di-push ke GitHub.

---

## Versi

- **Saat ini**: 1.0.0-alpha — Special tokens, newline token, gradient accumulation, LR scheduler, `config --options`, scaleParams, audit & perbaikan bug.
- **Rencana**: 1.0.0-beta — Multimodal support penuh, FP16, ONNX/GGUF export, GPU training (`--gpu`), multi-GPU.

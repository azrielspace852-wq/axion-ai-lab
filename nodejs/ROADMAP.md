# ROADMAP — AXION AI Lab CLI

## Versi Saat ini (Implementasi Lengkap)

Proyek ini telah menerapkan berbagai fitur utama untuk CLI pelatihan AI sederhana namun kuat. Berikut adalah ringkasan fitur yang sudah ada:

### 1. Perbaikan Bug Training Loop Overshoot
- Loop training sekarang berhenti tepat pada step/epoch terakhir tanpa overshoot (melewati batas).
- Kondisi `step >= maxSteps` dicek di **awal** iterasi batch, bukan setelah `step++`.
- Validasi tambahan: `steps` tidak boleh melebihi `stepsPerEpoch * epochs`.

### 2. Format JSONL & Pemrosesan Dataset
- `example.jsonl` dibersihkan: hanya penanda role murni (`$.s`, `$.u`, `$.a`).
- Format tag `<|role|>`: Setiap baris dikonversi ke `<|system|> konten <|/system|>`, `<|user|> konten <|/user|>`, `<|assistant|> konten <|/assistant|>`.
- **Tag pembuka/penutup tidak ikut dievaluasi dalam loss** (mask = 0).
- **Mode loss "assistant"**: Hanya konten di dalam `<|assistant|>...</|assistant|>` yang dihitung loss.
- **Mode loss "all"**: Loss dihitung dari semua konten semua role.

### 3. Sistem Chunking Dataset
- Ambang streaming: >50 MB (dulu >100 MB).
- Ukuran chunk: **minimal 1 MB, maksimal 10 MB**.
- Algoritma tidak memotong di tengah kata (teks) atau mid-line (JSONL).
- **Alur berurutan**: Load Chunk 1 → Training → Load Chunk 2 → Training → dst.
- Fungsi baru diekspor: `chunkFile()` dan `parseDatasetChunked()`.

### 4. Flag `--for-model` pada Config CLI
```
ai-lab config fine-tune --for-model models/test-tiny.bin --out config/fine-tune.json
```
- Membaca base model ZIP dan secara otomatis generate konfigurasi dengan parameter yang disamakan.
- Parameter: vocabSize, contextWindow, dModel, feedForward, nLayers, nHeads, architectureType, positionEmbedding, normalization, activation, weightTying, learningRate.

### 5. Opsi Toggle Context Window (Opsi 3 - DENGAN KONFIRMASI USER)
- **Fitur**: Saat menaik `contextWindow`, pengguna bisa memilih apakah parameter lain (dModel, nHeads) ikut naik atau tidak.
- **Field konfigurasi**: `scaleParams` di config JSON:
  - `true` (default): Saat context window naik, dModel dan nHeads juga naik otomatis untuk mempertahankan kapasitas model.
  - `false`: Hanya menaik context window, parameter lain tetap. Cocok untuk model sudah "kuat" namun butuh konteks lebih panjang.
- **CLI**: `ai-lab config fine-tune --context-window 8192 --no-scale-params`
- **Deskripsi**: Memberikan fleksibilitas kepada pengguna: bisa menambah konteks tanpa memperbesar model, atau sebaliknya.

### 6. Flag CLI Lainnya
- `--no-interactive` / `-y` / `-f`: Melewati konfirmasi interaktif (untuk Notebook/Colab).
- `--quiet` / `-q` / `--silent`: Kurangi output log (hanya error dan ringkasan akhir).
- `--force` / `-f`: Alias untuk `--no-interactive`.

### 7. Format Token & Newline — ✅ SELESAI
- Newline (`\n`) secara default **tidak** dihitung sebagai token (diabaikan sebagai whitespace) — kompatibel dengan model lama.
- Opsi `treatNewlineAsToken: true` di konfigurasi kini **tersedia**: newline menghasilkan token tersendiri (ID lanjutan), ikut dalam vocab, dan `detokenize` mengembalikannya apa adanya. Tersimpan di `tokenizer.json` paket model.

---

## Versi Mendatang (Backlog)

### Fitur yang Akan Ditambahkan di Iterasi Selanjutnya

1. **Special Tokens Registrable**
   - Pengguna dapat mendaftarkan special tokens kustom di file konfigurasi.
   - Token dapat ditetapkan sebagai target loss (`lossOnSpecialTokens`).
   - Format: `"specialTokens": ["<custom1>", "<custom2>"]` di config.

2. **Gradient Accumulation**
   - Akumulasi gradient selama beberapa batch sebelum update bobot.
   - Field konfigurasi: `gradientAccumulationSteps`.
   - Fungsi: Memungkinkan simulate batch size besar tanpa memori terbatas, dan training lebih cepat pada hardware dengan memori terbatas.

3. **Audit Sumber Code**
   - Audit seluruh source code untuk mencari bug, error, dan risiko keamanan.
   - Setiap bug ditemukan dicatat di `AUDIT.md` dan diregistrasi sebagai issue.
   - Prioritas: Bug yang memengaruhi akurasi training, kerusakan data, atau crash CLI.

4. **Multimodal Support**
   - Dukungan untuk dataset yang mencakup gambar, audio, teks.
   - Flag `multimodal: true/false` di konfigurasi.
   - Jika `multimodal: false` dan dataset berisi file biner/media, training ditolak dengan pesan error.

5. **Mixed Precision (FP16)**
   - Training dengan precision setengah (FP16) untuk kecepatan 2x dan penggunaan memori 50%.
   - Opsi: `--fp16` atau `precision: "fp16"` di config.

6. **Learning Rate Scheduler**
   - Penyesuaian learning rate selama training: cosine annealing, step decay, warmup.
   - Field konfigurasi: `lrScheduler: "cosine"` | `"step"` | `"constant"`.

7. **ONNX / GGUF Export**
   - Mengekspor model ke format ONNX atau GGUF untuk inferensi yang lebih cepat di luar Node.js.
   - Berguna untuk deployment ke edge devices.

8. **Multi-GPU / Distribusi**
    - Training terdistribusi across multiple GPU.
    - Library: Node.js Worker threads atau external framework.

9. **GPU Training Support**
    - Flag `--gpu` untuk memilih device GPU yang aktif.
    - Di desain untuk konsumen/GPU umum, maupun kelas atas, tidak terpusat pada 1 tipe GPU.
    - Dukungan CUDA, ROCm, Metal Performance Shaders (MPS) dijadwalkan.
    - Auto-detect GPU tersedia, fallback ke CPU bila tidak ada.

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

---

## Prioritas Implementasi (Berdasarkan Validasi Kode)

Dari validasi semua 7 item utama di ROADMAP.md terhadap kode aktual di `ai-lab/nodejs/src/`:

### 🥇 Prioritas 1 — Tutup Kesenjangan: Item 5 (Toggle Context Window / `scaleParams`)
**Status**: ✅ SELESAI diimplementasi.
**Hasil**: Field `scaleParams` (default `true`) divalidasi di `validateConfig`, ada di kedua template `config.js`, dan dipakai di fine-tune `train.js`: saat contextWindow naik, dModel & nHeads naik otomatis (faktor √rasio, dModel selalu habis dibagi nHeads). `scaleParams: false` / flag `--no-scale-params` mengubah contextWindow saja. CLI: `ai-lab config fine-tune --context-window 8192 --no-scale-params`.
**File**: `src/commands/config.js`, `src/engine/train.js`, `src/i18n.js`, `src/commands/help.js`

### 🥈 Prioritas 2 — Isi `AUDIT.md` (Item 3 Backlog)
**Status**: ✅ SELESAI — audit pertama dilakukan.
**Hasil**: 7 temuan (2 kritis, 4 sedang, 1 ringan), semuanya sudah diperbaiki. Detail lengkap di `AUDIT.md`: NaN pembagian nol pada loss, reinit bobot tidak lengkap saat fine-tune, config tersimpan `undefined`, dataset kosong tidak ditolak, interval log tidak stabil, dan kesenjangan `scaleParams`.
**File**: `AUDIT.md`

### 🥉 Prioritas 3 — Fitur Backlog (Bertahap)
**Status**: ✅ SELESAI untuk 5 fitur pertama (branch `development`).
**Hasil**:
1. **Special Tokens Registrable** — field `specialTokens: []` (array string unik, ID lanjutan setelah token bawaan 0–13), `lossOnSpecialTokens: true` membuat token kustom ikut jadi target loss. Tersimpan di `tokenizer.json` sehingga inferensi konsisten. Validasi: array string, non-kosong, tanpa duplikat.
2. **Newline sebagai token** — `treatNewlineAsToken: true` (lihat Item 7).
3. **Gradient Accumulation** — `gradientAccumulationSteps: N` (default 1): N batch diakumulasi sebelum satu update Adam (batch efektif ≈ N × batchSize); `zeroGrads` hanya di awal grup; grup parsial di-flush di akhir epoch.
4. **LR Scheduler** — `lrScheduler: "constant" | "cosine" | "step"` + `warmupSteps` (LR naik linear) + `lrDecaySteps`/`lrDecayRate` (mode step). LR efektif dihitung per optimizer-step.
5. **Fitur `--options`** — `ai-lab config --options [pre-train|fine-tune]` menampilkan tabel 44 opsi konfigurasi (nama, tipe, default, berlaku, keterangan).
**Belum** (tetap di backlog): Multimodal penuh → FP16 → ONNX/GGUF → Multi-GPU.
**File**: `src/engine/tokenizer.js`, `src/engine/dataset.js`, `src/engine/train.js`, `src/commands/config.js`, `src/commands/help.js`, `src/i18n.js`

---

## Versi

- **Saat ini**: 1.0.0-alpha — Special tokens, newline token, gradient accumulation, LR scheduler, `config --options`, scaleParams, audit & perbaikan bug.
- **Rencana**: 1.0.0-beta — Multimodal support penuh, FP16, ONNX/GGUF export, multi-GPU.
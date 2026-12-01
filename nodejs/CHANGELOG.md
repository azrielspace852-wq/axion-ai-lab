# Changelog AI Lab CLI

Semua perubahan yang relevan pada proyek AI Lab CLI dicatat dalam file ini.

Format ini mengikuti [Keep a Changelog](https://keepachangelog.com/id/1.1.0/),
dan proyek ini mengikuti [Semantic Versioning](https://semver.org/lang/id/).

## [Unreleased]

### Ditambahkan

- **Dataset folder**: `train` sekarang menerima path folder (`data/`) selain path file tunggal. Semua file di dalam folder dipindai dan dipakai untuk training.
- **Deteksi file biner/media**: File dengan ekstensi `.jpg`, `.png`, `.mp3`, `.mp4`, `.pdf`, `.zip`, `.bin`, dan lainnya terdeteksi otomatis. Jika ditemukan dan `multimodal: false`, training ditolak dengan pesan error yang jelas.
- **Konfirmasi sebelum training**: Saat menjalankan `train`, CLI menampilkan daftar file dataset dan meminta konfirmasi pengguna (`[y/N]`). Gunakan flag `--force` untuk melewati konfirmasi.
- **Streaming untuk file besar**: `parseDatasetStreaming()` membaca file di atas 100 MB secara bertahap (line-by-line) agar tidak memenuhi memori Node.js.
- **Marker kustom di dalam string JSONL**: Tanda pengenal `$.s` (system), `$.u` (user), `$.a` (assistant) ditempatkan **di dalam string content** (bukan nama field). Struktur JSONL bebas — pengguna bebas menamai field apa pun. Sistem mendeteksi marker di mana saja dalam nilai string.
- **Deteksi percakapan multi-turn**: Menghitung jumlah tanda pengenal pada setiap baris JSONL untuk mendeteksi percakapan multi-turn.
- **Flag baru `predict`**: `--loop` untuk chat interaktif, `--system` untuk system prompt, `--top-k`, `--top-p`, `--stop` untuk sampling.
- **Flag baru `train`**: `--resume` untuk melanjutkan dari checkpoint, `--eval-only` untuk evaluasi saja.
- **Flag baru `train`**: `--no-interactive` (alias `-y`/`--force`) untuk melewati konfirmasi interaktive di Notebook/Colab.
- **Flag baru `train`**: `--quiet` / `-q` / `--silent` untuk mengurangi output log (hanya error dan ringkasan akhir).
- **Flag baru `config`**: `--web` untuk output format yang kompatibel dengan versi web.
- **Cache tokenizer**: `prepareTokenizer()` sekarang menyimpan tokenizer ke memori (cache) berdasarkan path dataset + vocabCap + schema, sehingga tidak perlu rebuild tokenizer pada setiap pelatihan ulang dengan dataset yang sama.
- **Format tag `<|role|>`**: Dataset sekarang diproses dengan format tag `<|system|>`, `<|user|>`, `<|assistant|>` dan penutup `<|/system|>`, `<|/user|>`, `<|/assistant|>`. Tag pembuka/penutup tidak ikut dievaluasi dalam loss.
- **Mode loss**: Dua mode perhitungan loss — `assistant` (hanya konten assistant) dan `all` (semua konten semua role).
- **Sistem chunking dataset**: Ambang streaming diubah dari >100 MB menjadi >50 MB. Ukuran chunk minimal 1 MB dan maksimal 10 MB. Algoritma tidak memotong mid-word (teks) atau mid-line (JSONL). Antrian berurutan: Load Chunk 1 → Training → Load Chunk 2 → Training.
- **Flag `--for-model`** pada `config fine-tune`: Membaca base model ZIP dan secara otomatis generate konfigurasi dengan parameter yang disamakan (vocabSize, contextWindow, dModel, feedForward, nLayers, nHeads, architectureType, positionEmbedding, normalization, activation, weightTying, learningRate).
- **Dokumentasi baru**: `COMMANDS.md`, `CONFIG.md`, `DATASET.md`, `QUICKSTART.md`.

### Diperbaiki

- **Bug fine-tune intermiten**: `loss: N/A` dan log step/epoch yang tidak muncul pada beberapa eksekusi telah diperbaiki secara permanen. Masalah disebabkan oleh pengelolaan `epochCount` dan `used` yang salah pada loop training saat semua `lossMask` bernilai 0.
- **Load model package**: `loadModelPackage()` sekarang mengembalikan objek model yang benar (`model.model` bukan objek wrapper).
- **Tokenizer export**: `tokenizer.json` sekarang berisi `toJSON()` lengkap (id_to_token, token_to_id, nextId, frozen, vocabCap) saat model diexport.
- **Warna CLI**: Ditambahkan warna `gray` di `utils.js`.
- **CLI async**: `cli.js` sekarang mendukung perintah async (`train` dengan konfirmasi interaktif).

### Diubah

- **Lisensi**: Berubah dari MIT ke GPLv3 (`GPL-3.0-or-later`).
- **README.md**: Diperbarui dengan dokumentasi lengkap, contoh penggunaan, dan daftar perintah.

### Dihapus

- Tidak ada.

## [1.0.0] - 2026-11-28

### Ditambahkan

- Rilis awal AI Lab CLI.
- CLI untuk pelatihan dan inferensi model bahasa dioptimalkan untuk CPU.
- Dukungan arsitektur Context-MLP dan Transformer decoder-only.
- Tokenisasi Unicode dengan token spesial (BOS, EOS, SYS, USER, ASST, END, PAD, UNK).
- Simpan dan muat model dalam paket ZIP (`.bin`, `tokenizer.json`, `config.json`, `manifest.json`, SHA-256).
- Perintah `train`, `predict`, `config`, `dataset`, `model`, `help`.
- Dokumentasi dalam Bahasa Indonesia.

# Changelog AI Lab CLI

Semua perubahan yang relevan pada proyek AI Lab CLI dicatat dalam file ini.

Format ini mengikuti [Keep a Changelog](https://keepachangelog.com/id/1.1.0/),
dan proyek ini mengikuti [Semantic Versioning](https://semver.org/lang/id/).

## [1.0.0-alpha]

### Ditambahkan

- **Special tokens registrable**: Field config `specialTokens: []` — daftar token spesial kustom (mis. `["<|nama|>", "<|tool|>"]`) yang mendapat ID lanjutan setelah token bawaan (0–13). Dikenali saat tokenisasi dataset & prompt, tersimpan di `tokenizer.json` paket model, dan divalidasi (array string non-kosong, tanpa duplikat).
- **Loss pada special tokens**: Field `lossOnSpecialTokens: true` membuat token spesial kustom ikut dihitung sebagai target loss (default `false` — token spesial tetap di luar loss).
- **Newline sebagai token**: Field `treatNewlineAsToken: true` — newline (`\n`) menghasilkan token tersendiri (bukan dibuang sebagai whitespace). Default `false` agar kompatibel dengan model lama; `detokenize` mengembalikan newline apa adanya.
- **Gradient accumulation**: Field `gradientAccumulationSteps: N` (default `1`) — gradient dari N batch diakumulasi sebelum satu update Adam, sehingga batch efektif ≈ N × batchSize dengan memori yang sama. Grup parsial otomatis di-flush di akhir epoch.
- **Learning rate scheduler**: Field `lrScheduler: "constant" | "cosine" | "step"` (default `"constant"`) dengan `warmupSteps` (LR naik linear dari 0), `lrDecaySteps` (periode penurunan mode step) dan `lrDecayRate` (faktor penurunan, rentang (0, 1], default 0.5).
- **Fitur `config --options`**: `ai-lab config --options` (opsional diikuti `pre-train`/`fine-tune`) menampilkan tabel semua 44 opsi konfigurasi: nama, tipe, default, mode yang berlaku, dan keterangan.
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
- **Toggle context window (`scaleParams`)**: Field config `scaleParams` (default `true`) — saat `contextWindow` dinaikkan pada fine-tune, `dModel` dan `nHeads` naik otomatis (faktor √rasio, `dModel` selalu habis dibagi `nHeads`) agar kapasitas model terjaga. Set `scaleParams: false` untuk mengubah contextWindow saja tanpa memperbesar model. Flag CLI: `ai-lab config fine-tune --context-window 8192 --no-scale-params` (atau `--scale-params`).
- **Cache tokenizer**: `prepareTokenizer()` sekarang menyimpan tokenizer ke memori (cache) berdasarkan path dataset + vocabCap + schema, sehingga tidak perlu rebuild tokenizer pada setiap pelatihan ulang dengan dataset yang sama.
- **Format tag `<|role|>`**: Dataset sekarang diproses dengan format tag `<|system|>`, `<|user|>`, `<|assistant|>` dan penutup `<|/system|>`, `<|/user|>`, `<|/assistant|>`. Tag pembuka/penutup tidak ikut dievaluasi dalam loss.
- **Mode loss**: Dua mode perhitungan loss — `assistant` (hanya konten assistant) dan `all` (semua konten semua role).
- **Sistem chunking dataset**: Ambang streaming diubah dari >100 MB menjadi >50 MB. Ukuran chunk minimal 1 MB dan maksimal 10 MB. Algoritma tidak memotong mid-word (teks) atau mid-line (JSONL). Antrian berurutan: Load Chunk 1 → Training → Load Chunk 2 → Training.
- **Flag `--for-model`** pada `config fine-tune`: Membaca base model ZIP dan secara otomatis generate konfigurasi dengan parameter yang disamakan (vocabSize, contextWindow, dModel, feedForward, nLayers, nHeads, architectureType, positionEmbedding, normalization, activation, weightTying, learningRate).
- **Dokumentasi baru**: `COMMANDS.md`, `CONFIG.md`, `DATASET.md`, `QUICKSTART.md`.

### Diperbaiki

- **Freeze menghancurkan bobot (audit #20, kritis)**: `freeze.embedding`/`freeze.lmHead` menerapkan update Adam lalu mengalikan bobot dengan 0 — seluruh embedding/lmHead menjadi nol dan model rusak total. Kini parameter yang di-freeze tidak diupdate sama sekali (berlaku untuk ContextMLP dan Transformer).
- **Bobot ContextMLP tidak direstore saat load (audit #21, kritis)**: `setTensor()` tidak menangani tensor `W1`/`b1`/`W2` top-level — model yang dimuat dari paket memakai bobot acak untuk hidden layer, sehingga prediksi sampah tanpa error. Kini semua tensor direstore; prediksi dari paket identik dengan model in-memory.
- **Load model Transformer selalu crash (audit #22, kritis)**: `setTensor()` mengambil indeks layer dari bagian nama yang salah (`L0.Wq` → `Number('q')` = NaN → `model.layers[NaN]` undefined → TypeError). Kini indeks diambil dari prefix `L<n>` dan load transformer berjalan normal.
- **Ukuran tensor tidak divalidasi saat load (audit #23)**: tensor dengan ukuran berbeda dari alokasi model (config diubah manual) menimpa buffer diam-diam → korupsi. Kini `deserializeWeights` melempar error jelas berisi nama tensor, ukuran model vs file.
- **Dataset folder crash di vocab pass (audit #7)**: `prepareTokenizer()` memakai `readFileSync` pada path dataset — folder (`EISDIR`) crash saat pre-train, padahal `parseDataset` sudah mendukung folder. Kini vocab pass menelusuri folder via `listFiles` (resp. `recursive`, `extensions`).
- **specialTokens diabaikan di fine-tune (audit #8)**: `cfg.specialTokens` tidak pernah diteruskan ke tokenizer paket model. Kini token yang sudah ada di vocab base didaftarkan ulang; token baru diberi peringatan (embedding matriks base model tidak diperbesar); flag `lossOnSpecialTokens`/`treatNewlineAsToken` diterapkan.
- **Horizon cosine salah unit saat gradient accumulation (audit #9)**: decay cosine dihitung dari jumlah batch, bukan jumlah update. Kini horizon = `ceil(totalSteps / gaSteps) - warmupSteps`.
- **Metrik loss teracuni batch tanpa target (audit #11)**: batch dengan `used === 0` (mis. seluruh segmen user) menyumbang loss 0 ke EMA/total. Kini metrik hanya dari batch yang punya target loss.
- **Update ekstra melewati batas `steps` (audit #12)**: flush grup gradient accumulation parsial tetap jalan setelah berhenti karena `maxSteps`. Kini dijaga `!stopped`.
- **vocabCap terlalu kecil → special token kustom diam-diam UNK (audit #13)**: `validateConfig` kini menolak bila `vocabCap < 14 + jumlah specialTokens`.
- **Fallback `model.V || data.V` (audit #15)**: `data.V` tidak pernah ada; kini fallback `tokenizer.vocabSize` agar `config.vocabSize` di paket model selalu terisi.
- **Konsisten komentar `lrScheduler` (audit #14)**: template & `--options` kini seragam `constant | cosine | step` (bukan `linear`).
- **Loss NaN (pembagian nol)**: `lossSum / used` menghasilkan NaN saat seluruh token dalam batch memiliki lossWeight 0 (mis. dataset role-aware tanpa konten assistant dengan `lossOn: "assistant"`). NaN meracuni lossEma dan metadata loss yang tersimpan. Kini loss = 0 saat tidak ada token yang dievaluasi.
- **Reinit bobot fine-tune tidak lengkap**: Perubahan `dModel`/`feedForward` (context-mlp) atau perubahan dimensi apa pun (transformer) membuat bobot & state Adam tidak cocok dengan dimensi baru → forward pass menghasilkan sampah/crash. Kini model dibangun ulang utuh via `createModel()` saat dimensi apa pun berubah (contextWindow, dModel, feedForward, nLayers, nHeads).
- **Config tersimpan `undefined`**: Checkpoint dan paket final menyimpan `cfg.dModel`/`cfg.feedForward` mentah (bisa `undefined` saat fine-tune tanpa field tersebut). Kini menyimpan dimensi aktual model (`model.D`, `model.H`, `model.V`).
- **Dataset kosong/pendek tidak ditolak**: Training "selesai" dengan 0 step dan menyimpan model bobot acak dengan loss null. Kini ditolak dengan pesan jelas (`err_dataset_empty`, `err_dataset_too_short` — minimal `contextWindow + 1` token).
- **Interval log tidak stabil**: Kondisi log `step % Math.floor(epochCount/10)` berubah setiap step sehingga log tampil tidak beraturan. Kini memakai `logEvery` tetap dari `stepsPerEpoch`.
- **Bug fine-tune intermiten**: `loss: N/A` dan log step/epoch yang tidak muncul pada beberapa eksekusi telah diperbaiki secara permanen. Masalah disebabkan oleh pengelolaan `epochCount` dan `used` yang salah pada loop training saat semua `lossMask` bernilai 0.
- **Load model package**: `loadModelPackage()` sekarang mengembalikan objek model yang benar (`model.model` bukan objek wrapper).
- **Tokenizer export**: `tokenizer.json` sekarang berisi `toJSON()` lengkap (id_to_token, token_to_id, nextId, frozen, vocabCap) saat model diexport.
- **Warna CLI**: Ditambahkan warna `gray` di `utils.js`.
- **CLI async**: `cli.js` sekarang mendukung perintah async (`train` dengan konfirmasi interaktif).

**Dokumentasi audit lengkap**: lihat `AUDIT.md` — seksi *Audit v1.0.0-alpha* (entri #7–#23), termasuk catatan batas desain yang sengaja tidak diubah (#17 satuan `warmupSteps` vs GA, #18 semantik `lossOnSpecialTokens` di dataset teks bebas, #24 backprop Transformer yang disederhanakan).

### Diubah

- **Lisensi**: Berubah dari MIT ke GPLv3 (`GPL-3.0-or-later`).
- **README.md**: Diperbarui dengan dokumentasi lengkap, contoh penggunaan, dan daftar perintah.

### Dihapus

- Tidak ada.

## [1.0.0-beta] - 2026-11-28

### Ditambahkan

- Rilis awal AI Lab CLI.
- CLI untuk pelatihan dan inferensi model bahasa dioptimalkan untuk CPU.
- Dukungan arsitektur Context-MLP dan Transformer decoder-only.
- Tokenisasi Unicode dengan token spesial (BOS, EOS, SYS, USER, ASST, END, PAD, UNK).
- Simpan dan muat model dalam paket ZIP (`.bin`, `tokenizer.json`, `config.json`, `manifest.json`, SHA-256).
- Perintah `train`, `predict`, `config`, `dataset`, `model`, `help`.
- Dokumentasi dalam Bahasa Indonesia.

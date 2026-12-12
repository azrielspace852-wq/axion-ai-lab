# ROADMAP — AXION AI Lab CLI

Roadmap berikut merencanakan pengembangan fitur dan perbaikan untuk versi mendatang. Setiap item mencakup tujuan, cakupan, dan status.

---

## Versi Selanjutnya (Coming Next)

### 1. Special Tokens (Khusus Token)
**Tujuan:** Memungkinkan pengguna mendaftarkan token khusus (special tokens) melalui file konfigurasi dan menetapkannya sebagai target perhitungan loss.

**Cakupan:**
- Tambah field `specialTokens` di file konfigurasi JSON (daftar string token, misal: `["<|mask|>", "<|sep|>", "<|cls|>"]`).
- Tokenizer mendaftarkan token khusus ke vocabulary secara otomatis saat inisialisasi.
- Opsi `lossOnSpecialTokens` di konfigurasi: `true` / `false` — jika `true`, token khusus ikut dievaluasi dalam perhitungan loss.
- Validasi: token khusus tidak boleh bentrok dengan token bawaan (`<pad>`, `<bos>`, `<eos>`, `<sys>`, `<user>`, `<asst>`, `<end>`).
- CLI: `ai-lab config fine-tune --special-tokens "<|mask|>,<|sep|>" --out config.json`.

**Status:** Belum diimplementasi

---

### 1b. NewLine sebagai Token (Tokenizer)
**Tujuan:** Memungkinkan karakter newline (`\n`) dihitung sebagai token dalam tokenisasi, bukan diabaikan sebagai whitespace.

**Cakupan:**
- Tambah token spesial `<newline>` (atau `\n`) ke daftar `SPECIAL_TOKEN_IDS` di `tokenizer.js`.
- Ubah regex `TOKEN_RE` agar mencocokkan newline sebagai token terpisah, atau tangani newline secara manual dalam fungsi `tokenize()`.
- Opsi konfigurasi `treatNewlineAsToken` (default: `false`) untuk mengaktifkan/menonaktifkan perilaku ini.
- Saat diaktifkan, setiap newline dalam dataset akan menghasilkan satu token terpisah dalam output tokenisasi.
- Validasi: pastikan detokenisasi dapat merekonstruksi newline dengan benar dari token `<newline>`.

**Status:** Belum diimplementasi

---

### 2. Gradient Accumulation
**Tujuan:** Meningkatkan kecepatan training dan efisiensi memory dengan mengakumulasi gradient selama beberapa batch sebelum melakukan update bobot.

**Cakupan:**
- Tambah field `gradientAccumulationSteps` di konfigurasi (default: 1).
- Loop training: forward + backward pada setiap batch, tetapi optimizer.step() hanya dipanggil setiap `gradientAccumulationSteps` batch.
- Loss dikumulasikan (rata-rata) selama periode accumulasi sebelum diterapkan ke bobot.
- Checkpoint dan logging disesuaikan agar menampilkan loss per periode accumulasi, bukan per batch.
- Dokumentasi: cara memilih nilai `gradientAccumulationSteps` berdasarkan memori yang tersedia.

**Status:** Belum diimplementasi

---

### 3. Audit Kode Sumber (Source Code Audit)
**Tujuan:** Memeriksa seluruh source code untuk mencari bug, error, dan risiko potensial.

**Cakupan:**
- Audit semua file di `src/engine/` (train.js, dataset.js, tokenizer.js, model.js, storage.js, infer.js).
- Audit semua file di `src/commands/` (train.js, config.js, predict.js, dataset.js, model.js, help.js).
- Audit `src/cli.js`, `src/utils.js`, `src/i18n.js`.
- Setiap bug atau error yang ditemukan harus:
  1. Dicatat di `AUDIT.md` (lokasi, deskripsi, tingkat keparentaan).
  2. Didaftarkan sebagai issue (jika memerlukan perbaikan).
- Prioritaskan perbaikan bug yang memengaruhi akurasi training, kerusakan data, atau crash CLI.

**Status:** Belum dimulai

---

### 4. Fitur `--options` pada CLI Config
**Tujuan:** Menampilkan semua opsi konfigurasi yang tersedia saat menjalankan `ai-lab config fine-tune`, termasuk opsi tambahan seperti multimodal, dll.

**Cakupan:**
- Tambah flag `--options` (alias `-o`) pada perintah `ai-lab config fine-tune`.
- Saat diaktifkan, CLI menampilkan daftar lengkap opsi konfigurasi yang didukung beserta deskripsi singkat dan nilai default.
- Daftar mencakup: `dModel`, `nLayers`, `nHeads`, `feedForward`, `contextWindow`, `learningRate`, `architectureType`, `positionEmbedding`, `normalization`, `activation`, `weightTying`, `lossFunction`, `specialTokens`, `gradientAccumulationSteps`, `treatNewlineAsToken`, `multimodal`, dll.
- Output format: tabel terstruktur dengan kolom `Opsi`, `Deskripsi`, `Nilai Default`, `Tipe Data`.
- CLI: `ai-lab config fine-tune --options` atau `ai-lab config fine-tune -o`.

**Status:** Belum diimplementasi

---

### 5. Meningkatkan Context Window Tanpa Menaik Parameter
**Tujuan:** Memungkinkan pengguna menaikkan `contextWindow` di konfigurasi fine-tune tanpa harus menaikkan jumlah parameter model (dModel, nLayers, dll.), sehingga bisa memproses input lebih panjang tanpa model yang lebih besar.

**Cakupan:**
- Tambah field `contextWindow` di file konfigurasi fine-tune (opsional, default dari base model).
- Jika `contextWindow` ditetapkan lebih besar dari base model, arsitektur model tetap sama (dModel, nLayers, nHeads tetap), hanya perubahan parameter posisi embedding dan mask attention agar bisa menangkap urutan token lebih panjang.
- Validasi: `contextWindow` harus habis dibagi `nHeads` dan tidak boleh kurang dari `dModel`.
- CLI: `ai-lab config fine-tune --context-window 8192 --out config.json`.
- Dokumentasi: perbedaan antara menaik `dModel` (model lebih besar, mahal) vs menaik `contextWindow` (model sama, hanya menangkap lebih panjang).

**Status:** Belum diimplementasi

---

## Versi Mendatang (Backlog)

- **Mixed Precision (FP16):** Kurangi penggunaan memori hingga 2× dan percepat training pada hardware modern.
- **Learning Rate Scheduler:** Cosine annealing, step decay, dan warmup untuk konvergen yang lebih cepat.
- **Export Model:** Format ONNX, GGUF, atau TorchScript untuk inferensi di luar Node.js.
- **Multi-GPU / Multi-Node:** Distribusi training pada beberapa perangkat.

---

## Catatan

- Semua perubahan harus diikuti dengan update dokumentasi (`CHANGELOG.md`, `README.md`, `docs/*.md`).
- Setiap fitur baru harus melewati `npm test` (7 tes inti harus lulus) sebelum di-merge.
- Perbaikan bug dari audit harus dicatat di `AUDIT.md` dan direferensikan dalam commit.
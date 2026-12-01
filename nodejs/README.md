# AI Lab — CLI Tool (`@axion-neuralis/ai-lab`)

AI Lab adalah antarmuka baris perintah (CLI) untuk pelatihan dan inferensi model bahasa, **dioptimalkan untuk CPU** dan ditulis dalam murni Node.js (tanpa dependensi eksternal, tanpa GPU). Dokumentasi ini dalam Bahasa Indonesia.

Paket siap di-install melalui npm sebagai `@axion-neuralis/ai-lab` (perintah `ai-lab`). **Belum dipublish** — hanya siap dipublish.

---

## Lisensi

**GNU General Public License v3.0 (GPLv3)** atau versi yang lebih baru.

Lihat file <a href="https://github.com/azrielspace852-wq/axion-ai-lab/blob/master/nodejs/LICENSE">LICENSE</a> untuk teks lengkap lisensi.

---

## 1. Instalasi

Dari folder proyek:

```bash
npm install
```

Untuk menggunakan sebagai CLI global (tanpa publish):

```bash
npm link
# lalu jalankan:
ai-lab help
```

Atau jalankan langsung tanpa instalasi:

```bash
node src/cli.js help
```

## 2. Panduan cepat

```bash
# Lihat panduan lengkap
ai-lab help

# Lihat daftar semua perintah
ai-lab commands

# Hasilkan template konfigurasi fine-tune
ai-lab config fine-tune --out config/fine-tune.json

# Inspeksi dataset (lihat daftar file, format, jumlah record)
ai-lab dataset inspect examples/example.jsonl

# Validasi dataset
ai-lab dataset validate examples/example.jsonl

# Latih model (fine-tune) — akan meminta konfirmasi sebelum mulai
ai-lab train fine-tune --config config/fine-tune.json

# Hasilkan teks / chat
ai-lab predict --model models/test-tiny.bin --prompt "halo"

# Chat interaktif (tanpa menjalankan predict berulang)
ai-lab predict --model models/test-tiny.bin --loop --system "Anda adalah asisten."
```

Gunakan opsi `--no-color` untuk menonaktifkan warna ANSI (disarankan di Notebook atau terminal tanpa dukungan ANSI):

```bash
ai-lab --no-color help
```

### Opsi pelatihan untuk Notebook / Colab

Di Notebook seperti Google Colab tidak ada kolom input interaktif, sehingga konfirmasi `Lanjutkan pelatihan? [y/N]` akan gagal. Gunakan salah satu flag berikut:

| Flag | Alias | Keterangan |
|------|-------|------------|
| `--no-interactive` | `-y`, `-f`, `--force` | Lewati semua konfirmasi interaktive |
| `--quiet` | `-q` | Kurangi output log (hanya error + ringkasan akhir) |
| `--silent` | *(tidak ada)* | Sama seperti `--quiet` (alias) |

Contoh di Notebook/Colab:

```bash
# Melewati konfirmasi dan mengurangi log
ai-lab train fine-tune --config config/fine-tune.json --no-interactive --quiet

# Singkat
ai-lab train fine-tune --config config/fine-tune.json -y -q
```

### Cache tokenizer

Tokenizer dibangun sekali per kombinasi `dataset path + vocabCap + schema` dan disimpan di memori (cache). Pada pelatihan ulang dengan dataset yang sama, tokenizer tidak perlu dibangun ulang, sehingga pelatihan dimulai lebih cepat.

### Format tag `<|role|>` dan mode loss

Dataset sekarang diproses dengan format tag role:

```
<|system|> instruksi <|/system|>
<|user|> pertanyaan <|/user|>
<|assistant|> jawaban <|/assistant|>
```

Tag pembuka dan penutup **tidak ikut dievaluasi dalam loss** (mask = 0). Hanya konten/teks di antara tag yang dinilai.

#### Mode loss

Dua mode perhitungan loss tersedia via field `lossOn` di konfigurasi:

| Mode | Keterangan |
|------|------------|
| `assistant` | Loss hanya dihitung dari konten di dalam tag `<|assistant|>...</|assistant|>`. |
| `all` | Loss dihitung dari semua konten di semua role (kecuali tag pembuka/penutup). |

Contoh konfigurasi:

```json
"lossOn": "assistant"
```

atau

```json
"lossOn": "all"
```

### Sistem chunking dataset (file besar)

Untuk file di atas 50 MB, dataset dipotong menjadi chunk secara berurutan:

| Parameter | Nilai |
|-----------|-------|
| Ambang chunking | File > 50 MB |
| Ukuran chunk minimal | 1 MB |
| Ukuran chunk maksimal | 10 MB |
| Pemotongan | Tidak memotong mid-word (teks) atau mid-line (JSONL) |
| Alur | Load Chunk 1 → Training → Load Chunk 2 → Training → dst. |

### Flag `--for-model` pada config fine-tune

Generate konfigurasi fine-tune secara otomatis berdasarkan base model yang ada. Parameter model (vocabSize, contextWindow, dModel, feedForward, nLayers, nHeads, architectureType, positionEmbedding, normalization, activation, weightTying, learningRate) disamakan dengan base model untuk mencegah kesalahan konfigurasi.

```bash
ai-lab config fine-tune --for-model models/test-tiny.bin --out config/fine-tune.json
```

## 3. Daftar semua perintah

| Perintah | Keterangan |
|----------|------------|
| `ai-lab` / `ai-lab help` | Panduan lengkap penggunaan. |
| `ai-lab commands` / `ai-lab list-commands` | Daftar semua perintah. |
| `ai-lab config <pre-train\|fine-tune> --out <file>` | Hasilkan template konfigurasi JSON lengkap. |
| `ai-lab dataset inspect <path>` | Tinjau dataset (daftar file, format, record, token). |
| `ai-lab dataset validate <path>` | Validasi dataset dan cek file biner/media. |
| `ai-lab dataset convert <src> <dest>` | Konversi format dataset. |
| `ai-lab train pre-train --config <file>` | Pra-latihan model dari awal. |
| `ai-lab train fine-tune --config <file>` | Fine-tune model dasar. |
| `ai-lab predict --model <path> --prompt <teks>` | Hasilkan teks / chat. |
| `ai-lab predict --model <path> --loop --system <teks>` | Chat interaktif dengan system prompt. |
| `ai-lab model export <src> <dest>` | Repackage paket model. |
| `ai-lab model import <zip> <dir>` | Ekstrak paket model ZIP. |
| `ai-lab model list [dir]` | Daftar model yang tersedia. |
| `ai-lab model activate <name>` | Setel model aktif. |

## 4. Dataset

### Path dataset

Konfigurasi training (`pre-train` dan `fine-tune`) menerima path **file** atau **folder**:

```json
"dataset": "data/dataset.txt"
```

atau

```json
"dataset": "data/"
```

Jika path adalah folder, seluruh file di dalamnya (rekursif) akan digunakan untuk training, termasuk file biner/media.

### Konfirmasi sebelum training

Sebelum training dimulai, CLI akan menampilkan daftar file dan meminta konfirmasi pengguna:

```
Dataset: data/
Total file: 3
  - data/file1.jsonl
  - data/file2.txt
  - data/image.jpg

PERINGATAN: Ditemukan 1 file biner/media:
  - data/image.jpg

Lanjutkan pelatihan? [y/N]
```

Jika terdapat file biner/media, pengguna **wajib** mengaktifkan pelatihan multimodal di konfigurasi:

```json
"multimodal": true
```

### Pemuatan dataset ke memori (streaming)

Untuk file di atas 50 MB, dataset dipotong menjadi chunk (1–10 MB per chunk) dan diproses secara berurutan (Load Chunk 1 → Training → Load Chunk 2 → Training → dst.) untuk menjaga stabilitas memori.

### Penanda role pada JSONL (`example.jsonl`)

Struktur JSONL **bebas** — tidak ada format field yang wajib. Tanda pengenal role `$.s`, `$.u`, `$.a` ditempatkan **di dalam string content** pada baris JSONL, bukan sebagai nama field. Sistem mendeteksi marker di mana saja dalam nilai string dan menetapkan role berdasarkan penempatannya.

Setiap baris diproses menjadi format tag `<|role|> konten <|/role|>` sebelum dilatih:

```
<|system|> instruksi <|/system|>
<|user|> pertanyaan <|/user|>
<|assistant|> jawaban <|/assistant|>
```

Tag pembuka dan penutup **tidak ikut dievaluasi dalam loss**.

| Marker | Role | Keterangan |
|--------|------|------------|
| `$.s` | System prompt | Instruksi awal untuk model |
| `$.u` | User | Pesan dari pengguna |
| `$.a` | Assistant | Balasan dari AI |

Pengguna bebas menamai field apa pun (`content`, `text`, `message`, dll.) dan menyusun struktur JSONL. Deteksi percakapan multi-turn dilakukan dengan menghitung jumlah tanda pengenal pada setiap baris JSONL.

Contoh format yang benar:

```jsonl
{"content":"$.s"}
{"content":"$.u"}
{"content":"$.a"}
{"content":"$.u"}
{"content":"$.a"}
{"content":"$.u"}
{"content":"$.a"}
```

Marker dapat muncul di field apa pun dan berulang dalam satu string untuk percakapan multi-turn. Jika tidak ada marker, JSONL akan diproses sebagai teks bebas (semua token dihitung dalam loss).

### Format dataset yang didukung

- **JSONL** (role-aware): `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`.
- **JSONL dengan marker kustom**: `$.s`, `$.u`, `$.a` di dalam string content.
- Pasangan sederhana: `prompt`/`response`, `question`/`answer`, `instruction`/`input`/`output`.
- **CSV**, **XML**, dan **teks bebas** juga didukung.

## 5. Konfigurasi JSON

Gunakan `ai-lab config` untuk menghasilkan template lengkap:

```bash
ai-lab config pre-train --out config/pre-train.json
ai-lab config fine-tune --out config/fine-tune.json
```

Template tersedia juga di `config/pre-train.json` dan `config/fine-tune.json`.

### Field utama

| Field | Keterangan |
|-------|------------|
| `mode` | `pre-train` atau `fine-tune`. |
| `modelName` | Nama model hasil pelatihan. |
| `outputDir` | Direktori penyimpanan model. |
| `dataset` | Path ke file atau folder dataset. |
| `format` | `text`, `jsonl`, `csv`, atau `xml`. |
| `architectureType` | `context-mlp` atau `transformer`. |
| `vocabCap` | Batas vocabulary (minimal 4). |
| `contextWindow` | Jumlah token konteks yang dilihat model. |
| `dModel` | Dimensi embedding/model. |
| `feedForward` | Dimensi lapisan tengah (MLP/FFN). |
| `nLayers` | Jumlah lapisan (hanya transformer). |
| `nHeads` | Jumlah perhatian (hanya transformer; dModel habis dibagi nHeads). |
| `positionEmbedding` | `learned`, `sinusoidal`, atau `none`. |
| `normalization` | `layernorm`, `rmsnorm`, atau `none`. |
| `activation` | `gelu`, `relu`, `silu`, atau `tanh`. |
| `weightTying` | Bagikan bobot embedding dan LM head. |
| `learningRate` | Laju belajar Adam. |
| `batchSize` | Ukuran batch per langkah. |
| `epochs` | Jumlah epoch. `steps = 0` mengikuti epoch. |
| `steps` | Batas langkah maksimal (0 = tidak terbatas). |
| `checkpointEvery` | Simpan checkpoint setiap N langkah (0 = akhir epoch). |
| `freeze` | `{ embedding, lmHead }` — bekukan bobot. |
| `multimodal` | `true` untuk melatih dengan file biner/media. |

### Fine-tune: `jsonl_example`

Field `jsonl_example` adalah **referensi struktur** — berisi path ke file `example.jsonl` yang menunjukkan pola marker `$.s`, `$.u`, `$.a` yang digunakan dalam dataset pengguna. Sistem membaca contoh ini untuk memahami pola penanda role, bukan untuk melatih langsung pada contoh tersebut.

```json
"jsonl_example": "examples/example.jsonl"
```

Field ini boleh dikosongkan (`""` atau `null`) jika hanya menggunakan data teks biasa atau tidak menggunakan marker kustom.

## 6. Contoh pelatihan & inferensi

Data contoh sudah tersedia di `examples/example.jsonl` (percakapan Bahasa Indonesia).

```bash
# Latih fine-tune pada contoh data
ai-lab train fine-tune --config config/fine-tune.json

# Chat dengan model
ai-lab predict --model models/model-finetune.bin --prompt "halo, apa kabar?" --temperature 0.7 --max-tokens 48

# Chat interaktif
ai-lab predict --model models/model-finetune.bin --loop --system "Anda adalah asisten."
```

Pelatihan berjalan di CPU, per-chunk (streaming), dengan tampilan loss, EMA, perplexity, estimasi waktu, dan checkpoint.

## 7. Paket model

Ekspor model menghasilkan paket ZIP berisi:

```
<nama-model>.bin     # bobot model (biner)
tokenizer.json        # aturan tokenizer dan id_to_token
config.json           # konfigurasi arsitektur dan statistik
manifest.json         # metadata, referensi file, checksum SHA-256
README.txt            # ringkasan isi paket
```

Checksum SHA-256 diverifikasi saat impor. Paket ZIP lama (hanya `.bin` dan `manifest.json`) dan file `.bin` mentah tetap dapat diimpor.

## 8. Kompatibilitas

- Terminal biasa (Linux/macOS/Windows) dan Notebook.
- Output berupa teks/tabel, ramah di layar sempit dan Notebook.
- CPU-only: Float32Array/Int32Array, tidak memerlukan GPU atau server model.
- Semua berjalan lokal; tidak perlu koneksi internet saat pelatihan/inferensi.

## 9. Lisensi

GPLv3. Dikembangkan oleh `axion-neuralis`.

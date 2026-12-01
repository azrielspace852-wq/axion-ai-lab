# QUICKSTART AI Lab CLI

## 1. Instalasi
```bash
cd ai-lab
npm install
```

## 2. Buat Konfigurasi
```bash
node src/cli.js config --template pre-train --output config/pre-train.json
```

### Generate konfigurasi dari base model (`--for-model`)
Jika sudah memiliki base model, generate konfigurasi fine-tune dengan parameter yang disamakan:

```bash
node src/cli.js config fine-tune --for-model models/test-tiny.bin --out config/fine-tune.json
```

Parameter model (vocabSize, contextWindow, dModel, feedForward, nLayers, nHeads, architectureType, positionEmbedding, normalization, activation, weightTying, learningRate) akan diambil dari base model untuk mencegah kesalahan konfigurasi.

## 3. Siapkan Dataset
Teks biasa (`data/train.txt`) atau folder (`data/`). Pastikan file biner/media ada di folder yang sesuai jika `multimodal: true`.

Format JSONL dengan marker role:

```jsonl
{"content":"$.s"}
{"content":"$.u"}
{"content":"$.a"}
```

Setiap baris diproses menjadi format tag `<|role|> konten <|/role|>` sebelum dilatih.

## 4. Mulai Pelatihan
```bash
node src/cli.js train pre-train --config config/pre-train.json
```

### Opsi untuk Notebook / Colab
Di Notebook seperti Google Colab tidak ada kolom input interaktif. Gunakan flag berikut:

```bash
# Melewati konfirmasi dan mengurangi log
node src/cli.js train fine-tune --config config/fine-tune.json --no-interactive --quiet

# Singkat
node src/cli.js train fine-tune --config config/fine-tune.json -y -q
```

## 5. Prediksi / Chat
```bash
node src/cli.js predict --model models/test-tiny.bin --prompt "halo"
# Chat interaktif:
node src/cli.js predict --model models/test-tiny.bin --loop --system "Anda adalah asisten."
```

## 6. Export Model
Model otomatis diexport sebagai paket ZIP berisi:
- `test-tiny.bin` (bobot model)
- `tokenizer.json` (aturan tokenizer)
- `config.json` (konfigurasi arsitektur)
- `manifest.json` (metadata & checksum SHA-256)

## 7. Sistem Chunking (File Besar)
Untuk file di atas 50 MB, dataset otomatis dipotong menjadi chunk (1–10 MB per chunk) dan diproses secara berurutan tanpa memotong mid-word atau mid-line.
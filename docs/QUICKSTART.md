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

## 3. Siapkan Dataset
Teks biasa (`data/train.txt`) atau folder (`data/`). Pastikan file biner/media ada di folder yang sesuai jika `multimodal: true`.

## 4. Mulai Pelatihan
```bash
node src/cli.js train pre-train --config config/pre-train.json
```

## 5. Prediksi / Chat
```bash
node src/cli.js predict --model models/test-tiny.bin --prompt "halo"
# Chat interaktif:
node src/cli.js predict --model models/test-tiny.bin --loop --system "Anda adalah asisten."
```

Pelatihan berjalan di CPU, per-chunk (streaming), dengan tampilan loss, EMA, perplexity, estimasi waktu, dan checkpoint.

## 6. Export Model
Model otomatis diexport sebagai paket ZIP berisi:
- `test-tiny.bin` (bobot model)
- `tokenizer.json` (aturan tokenizer)
- `config.json` (konfigurasi arsitektur)
- `manifest.json` (metadata & checksum SHA-256)

# Dokumentasi Konfigurasi AI Lab CLI

## Struktur Konfigurasi

File konfigurasi berformat JSON dengan semua field yang diperlukan untuk pelatihan model.

## Field Wajib

| Field | Tipe | Deskripsi |
|-------|------|-----------|
| `mode` | string | `pre-train` atau `fine-tune` |
| `dataset` | string | Path ke file/direktori dataset |
| `format` | string | `jsonl`, `csv`, `xml`, atau `text` |
| `vocabCap` | integer | Kapasitas vocabulary maksimal |
| `contextWindow` | integer | Ukuran context window |
| `dModel` | integer | Dimensi model |
| `feedForward` | integer | Dimensi feed-forward layer |
| `learningRate` | float | Learning rate |
| `batchSize` | integer | Ukuran batch |
| `epochs` | integer | Jumlah epoch |
| `outputDir` | string | Direktori output model |

## Field Opsional

### Arsitektur

| Field | Tipe | Deskripsi |
|-------|------|-----------|
| `architectureType` | string | `context-mlp` atau `transformer` |
| `nLayers` | integer | Jumlah layer |
| `nHeads` | integer | Jumlah attention heads |
| `positionEmbedding` | string | `learned`, `sinusoidal`, atau `none` |
| `normalization` | string | `layernorm`, `rmsnorm`, atau `none` |
| `activation` | string | `gelu`, `relu`, `silu`, atau `tanh` |
| `weightTying` | boolean | Gunakan weight tying |

### Training Advanced

| Field | Tipe | Deskripsi |
|-------|------|-----------|
| `seed` | integer | Random seed |
| `gradientClip` | float | Gradient clipping threshold |
| `warmupSteps` | integer | Jumlah warmup steps |
| `lrScheduler` | string | `constant`, `cosine`, atau `linear` |
| `evalEvery` | integer | Evaluasi setiap N steps |
| `evalDataset` | string | Path ke dataset evaluasi |
| `checkpointEvery` | integer | Simpan checkpoint setiap N steps |

### Data Loading

| Field | Tipe | Deskripsi |
|-------|------|-----------|
| `recursive` | boolean | Baca subdirektori |
| `extensions` | array | Ekstensi file yang diterima |
| `multimodal` | boolean | Aktifkan data multimodal |

### Fine-Tuning

| Field | Tipe | Deskripsi |
|-------|------|-----------|
| `baseModel` | string | Path ke model dasar |
| `lossOn` | string | `assistant` atau `all` |
| `schema` | object | Mapping schema JSONL |

## Template

Jalankan `ai-lab config fine-tune --out config/fine-tune.json` untuk membuat template lengkap.

## Contoh

```json
{
  "mode": "pre-train",
  "modelName": "model-pretrain",
  "outputDir": "./models",
  "dataset": "data/train.txt",
  "format": "text",
  "architectureType": "context-mlp",
  "vocabCap": 8000,
  "contextWindow": 64,
  "dModel": 128,
  "feedForward": 512,
  "nLayers": 2,
  "nHeads": 4,
  "positionEmbedding": "learned",
  "normalization": "layernorm",
  "activation": "gelu",
  "weightTying": true,
  "learningRate": 0.001,
  "batchSize": 8,
  "epochs": 3,
  "steps": 0,
  "checkpointEvery": 0,
  "freeze": { "embedding": false, "lmHead": false },
  "seed": 42,
  "gradientClip": 1.0,
  "recursive": true,
  "extensions": [".txt", ".jsonl", ".csv", ".xml", ".md"]
}
```
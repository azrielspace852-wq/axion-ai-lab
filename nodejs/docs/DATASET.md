# DATASET HANDLING

## Format yang Didukung
AI Lab mendukung format: `.txt` (teks biasa), `.jsonl` (JSON Lines), `.csv`, `.xml`.

## Multi-file Support
- **Folder Path**: Berikan path ke folder (`path/to/data/`) untuk memproses **semua** file di dalamnya secara rekursif.
- **Single File**: Berikan path file spesifik (`path/to/file.ext`).
- **File Extensions**: Gunakan opsi `extensions` di konfigurasi untuk memfilter jenis file.

## Multimodal Training
- **Deteksi Biner**: Sistem mendeteksi file media/biner (`.jpg`, `.png`, `.mp3`, `.pdf`, dll.).
- **Peringatan**: Jika `multimodal: false` di konfigurasi, training akan gagal saat mendeteksi file non-teks.
- **Aktivasi**: Setel `multimodal: true` di konfigurasi untuk melatih dengan data multimodal.

## Schema
- Gunakan `schema` di konfigurasi untuk memvalidasi struktur JSONL.

## Format Tag Role (`<|role|>`)

Setiap baris JSONL diproses menjadi format tag role sebelum dilatih:

```
<|system|> instruksi <|/system|>
<|user|> pertanyaan <|/user|>
<|assistant|> jawaban <|/assistant|>
```

Tag pembuka dan penutup **tidak ikut dievaluasi dalam loss** (mask = 0). Hanya konten/teks di antara tag yang dinilai.

### Marker Kustom di JSONL (`$.s`, `$.u`, `$.a`)

Tanda pengenal role tidak bergantung pada nama field JSON. Marker `$.s`, `$.u`, `$.a` ditempatkan **di dalam string content** pada baris JSONL apa pun. Sistem akan mendeteksi marker tersebut dan menetapkan role berdasarkan penempatan marker dalam string.

Setiap baris dengan marker dikonversi ke format tag:

| Marker | Role | Tag Pembuka | Tag Penutup |
|--------|------|-------------|-------------|
| `$.s` | system | `<|system|>` | `<|/system|>` |
| `$.u` | user | `<|user|>` | `<|/user|>` |
| `$.a` | assistant | `<|assistant|>` | `<|/assistant|>` |

### Contoh format yang benar (`example.jsonl`)

```jsonl
{"content":"$.s"}
{"content":"$.u"}
{"content":"$.a"}
{"content":"$.u"}
{"content":"$.a"}
{"content":"$.u"}
{"content":"$.a"}
```

### Catatan penting
- Marker tidak harus di field tertentu — bisa ada di field `content`, `text`, `message`, atau nama field apa pun.
- Marker dapat muncul berulang dalam satu string untuk percakapan multi-turn.
- Semua teks di antara marker akan dianggap sebagai content dari role yang ditandai.
- Jika tidak ada marker, JSONL akan diproses sebagai teks bebas (semua token dihitung dalam loss).

## Mode Loss (`lossOn`)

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

## Sistem Chunking (File Besar)

Untuk file di atas 50 MB, dataset dipotong menjadi chunk dan diproses secara berurutan:

| Parameter | Nilai |
|-----------|-------|
| Ambang chunking | File > 50 MB |
| Ukuran chunk minimal | 1 MB |
| Ukuran chunk maksimal | 10 MB |
| Pemotongan | Tidak memotong mid-word (teks) atau mid-line (JSONL) |
| Alur | Load Chunk 1 → Training → Load Chunk 2 → Training → dst. |

## Format dataset yang didukung

- **JSONL** (role-aware): `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`.
- **JSONL dengan marker kustom**: `$.s`, `$.u`, `$.a` di dalam string content.
- Pasangan sederhana: `prompt`/`response`, `question`/`answer`, `instruction`/`input`/`output`.
- **CSV**, **XML**, dan **teks bebas** juga didukung.
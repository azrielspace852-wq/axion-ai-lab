# AUDIT — Hasil Audit Kode Sumber AXION AI Lab CLI

File ini mencatat semua bug, error, dan risiko yang ditemukan selama audit source code. Setiap entri mencakup lokasi, deskripsi, tingkat keparentaan, dan status perbaikan.

## Format Entri

| # | File | Baris | Deskripsi | Tingkat | Status |
|---|------|-------|-----------|---------|--------|

## Entri Audit

| 1 | `ai-lab/nodejs/src/engine/train.js` | Baris 278-285 | Validasi `maxSteps` di awal iterasi batch mencegah overshoot. Status: ✅ SELESAI (diperbaiki). |
|---|-----------------------------------|-------------|------------------------------------------------------------------------------------------|
| 2 | `ai-lab/nodejs/src/engine/dataset.js` | Baris 194-260 | `encodeConversation` menggunakan format tag `<|role|>` dan mode loss "assistant"/"all". Status: ✅ SELESAI. |
| 3 | `ai-lab/nodejs/src/engine/dataset.js` | Baris 728-978 | Fungsi `chunkFile()` dan `parseDatasetChunked()` implementasi chunking >50MB, 1-10MB/chunk. Status: ✅ SELESAI. |
| 4 | `ai-lab/nodejs/src/commands/config.js` | Baris 79-135 | Flag `--for-model` membaca base model ZIP dan generate config dengan parameter yang disamakan. Status: ✅ SELESAI. |
| 5 | `ai-lab/nodejs/src/commands/train.js` | Baris 36-45 | Flag `--no-interactive`, `--quiet`, `--silent`, `--force` — melewati konfirmasi interaktif. Status: ✅ SELESAI. |
| 6 | `ai-lab/nodejs/src/engine/tokenizer.js` | Baris 45 | Regex `TOKEN_RE` mengabaikan whitespace (newline tidak menjadi token). Status: ✅ SELESAI. |
| 7 | `ai-lab/nodejs/src/commands/help.js` | Seluruh file | Dokumentasi flag baru (`--no-interactive`, `--quiet`, `--silent`, `--for-model`). Status: ✅ SELESAI. |
| 8 | `ai-lab/nodejs/src/engine/train.js` | Baris 55-62 (sebelum perbaikan) | **Bug lama**: Konfigurasi baru (contextWindow, dModel, dll.) tidak diterapkan saat fine-tune dengan baseModel. Status: ✅ SUDAH DI-PERBAIKI. |
| 9 | `ai-lab/nodejs/src/engine/model.js` | Baris 556 | Error `randn is not a function` — `randn` dan `zeros` tidak diekspor. Status: ✅ SUDAH DI-PERBAIKI (dieksport ke module.exports). |
| 10 | `ai-lab/nodejs/examples/example.jsonl` | Seluruh file | Dibersihkan: hanya `{"content":"$.s"}`, `{"content":"$.u"}`, `{"content":"$.a"}` tanpa teks tambahan. Status: ✅ SELESAI. |
| 11 | `ai-lab/nodejs/src/engine/train.js` | Baris 196 | **CRITICAL**: Item 5 ROADMAP.md — Toggle `scaleParams` saat menaik context window. **BELUM DIIMPLEMENTASI** — field `scaleParams` tidak ada di kode, hanya di dokumentasi ROADMAP.md. Tingkat: HIGH. Status: ❌ BELUM DIMPLEMENTASI. |
| 12 | `ai-lab/nodejs/src/engine/train.js` | Baris 280-285 | Validasi `steps` tidak boleh melebihi `stepsPerEpoch * epochs`. Status: ✅ SUDAH DITAMBAH. |
| 13 | `ai-lab/nodejs/src/engine/dataset.js` | Baris 240-260 | Mode loss "assistant": hanya konten di dalam `<|assistant|>...</|assistant|`. Mode "all": semua konten. Status: ✅ SELESAI. |
| 14 | `ai-lab/nodejs/src/engine/dataset.js` | Baris 60-65 | Ambang streaming diubah dari >100MB menjadi >50MB. Status: ✅ SELESAI. |
| 15 | `ai-lab/nodejs/src/engine/dataset.js` | Baris 690-728 | Fungsi `chunkFile()` dan `parseDatasetChunked()` diekspor. Status: ✅ SELESAI. |

## Ringkasan Audit

- **Total Entri**: 15
- **✅ Selesai/Diverifikasi**: 14 entri
- **❌ Belum Diiimplementasi**: 1 entri (Item 10 — Toggle `scaleParams`)
- **Catatan Penting**: Item 10 (Toggle Context Window `scaleParams`) adalah kesenjangan antara ROADMAP.md dan implementasi kode yang harus segera ditangani.

## Prioritas Perbaikan

1. **Tinggi**: Implementasi Toggle `scaleParams` di `config.js` dan `train.js` (melihat ROADMAP.md Item 5)
2. **Menengah**: Isi backlog fitur (Special Tokens, Gradient Accumulation, dll.) sesuai ROADMAP.md Tahap 3
3. **Rendah**: Dokumentasi detail untuk fitur backlog

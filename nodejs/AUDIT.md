# AUDIT — Hasil Audit Kode Sumber AXION AI Lab CLI

File ini mencatat semua bug, error, dan risiko yang ditemukan selama audit source code. Setiap entri mencakup lokasi, deskripsi, tingkat keparahan, dan status perbaikan.

## Ringkasan

| Tingkat | Ditemukan | Diperbaiki |
|---------|-----------|------------|
| Kritis  | 2         | 2          |
| Sedang  | 4         | 4          |
| Ringan  | 1         | 1          |

## Entri Audit

| # | File | Lokasi | Deskripsi | Tingkat | Status |
|---|------|--------|-----------|---------|--------|
| 1 | src/engine/train.js | loop training (loss) | Pembagian dengan nol: `lossSum / used` menghasilkan NaN saat seluruh token dalam batch memiliki lossWeight 0 (mis. dataset role-aware tanpa konten assistant dengan `lossOn: "assistant"`). NaN meracuni lossEma, totalLoss, dan metadata loss yang tersimpan di paket model. | Kritis | ✅ Diperbaiki — `used > 0 ? lossSum / used : 0` |
| 2 | src/engine/train.js | fine-tune (reinit bobot) | Reinitialisasi bobot hanya menangani context-mlp + perubahan contextWindow. Perubahan dModel/feedForward (context-mlp) atau perubahan dimensi apa pun (transformer) membuat bobot & state Adam tidak cocok dengan dimensi baru → forward pass menghasilkan sampah atau crash. | Kritis | ✅ Diperbaiki — model dibangun ulang via `createModel()` saat dimensi apa pun berubah (cw, dModel, feedForward, nLayers, nHeads), sehingga bobot DAN state Adam selalu konsisten |
| 3 | src/engine/train.js | checkpoint & paket final | Config yang tersimpan memakai `cfg.dModel`/`cfg.feedForward` (nilai mentah config, bisa `undefined` saat fine-tune tanpa field tersebut) alih-alih dimensi aktual model. | Sedang | ✅ Diperbaiki — menyimpan `model.D`, `model.H`, dan `model.V` |
| 4 | src/engine/train.js | sebelum loop training | Dataset kosong/terlalu pendek tidak ditolak: training "selesai" dengan 0 step dan menyimpan model bobot acak dengan loss null. | Sedang | ✅ Diperbaiki — guard `err_dataset_empty` dan `err_dataset_too_short` (minimal `contextWindow + 1` token) |
| 5 | src/engine/train.js | log progress | Interval log `step % Math.floor(epochCount/10)` berubah setiap step (epochCount terus bertambah) → log tampil tidak beraturan. | Ringan | ✅ Diperbaiki — `logEvery` tetap, dihitung dari `stepsPerEpoch` |
| 6 | src/engine/train.js | fine-tune (scaleParams) | Fitur toggle context window (ROADMAP Item 5) belum diimplementasi: `scaleParams` tidak dikenali di validateConfig/config.js/train.js. | Sedang (kesenjangan) | ✅ Diimplementasi — default `true`: dModel & nHeads naik otomatis saat contextWindow naik (faktor √rasio); `false` / `--no-scale-params`: hanya contextWindow yang berubah |

## Catatan

- Audit dilakukan terhadap seluruh `src/engine/*.js`, `src/commands/*.js`, `src/cli.js`, `src/utils.js`, `src/i18n.js`.
- Temuan #1, #2, #3, #5 berasal dari review independen (agent reviewer) dan diverifikasi ulang di kode sebelum diperbaiki.
- Semua perbaikan wajib lulus `npm test` sebelum commit.

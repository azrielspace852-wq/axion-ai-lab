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

---

# Audit v1.0.0-alpha — Fitur Prioritas 3 (branch `development`)

Audit menyeluruh terhadap 5 fitur baru (special tokens, newline token, gradient accumulation, LR scheduler, `config --options`) plus regresi di seluruh jalur training. Semua temuan diverifikasi dengan reproduksi nyata sebelum diperbaiki; test suite 7/7 lulus di akhir.

## Ringkasan v1.0.0-alpha

| Tingkat | Ditemukan | Diperbaiki | Terdokumentasi (batas desain) |
|---------|-----------|------------|-------------------------------|
| Kritis  | 1         | 1          | —                             |
| Sedang  | 5         | 5          | —                             |
| Ringan  | 4         | 3          | 1                             |

## Entri Audit (lanjutan #)

| # | File | Lokasi | Deskripsi | Tingkat | Status |
|---|------|--------|-----------|---------|--------|
| 7 | src/engine/train.js | `prepareTokenizer` (vocab pass) | **Dataset folder crash**: `fs.readFileSync(datasetPath)` di jalur vocab tidak mendukung folder (fitur dataset folder sudah ada di `parseDataset` tetapi bukan di vocab pass) → `EISDIR` saat pre-train dengan `dataset` berupa folder. Training folder tidak pernah berjalan end-to-end. | Kritis | ✅ Diperbaiki — vocab pass kini menelusuri folder via `listFiles(dir, recursive)` dengan filter `extensions` (filter hanya aktif untuk folder; file tunggal selalu dibaca). Diverifikasi: folder training + filter ekstensi benar (file `.md` terfilter, vocab hanya dari `.txt`). |
| 8 | src/engine/train.js | fine-tune (`cfg.specialTokens`) | **specialTokens diam-diam diabaikan di mode fine-tune**: tokenizer dimuat dari paket model; `cfg.specialTokens`/`lossOnSpecialTokens`/`treatNewlineAsToken` tidak pernah diteruskan → fitur tidak bekerja di fine-tune. | Sedang | ✅ Diperbaiki — token yang sudah ada di vocab base didaftarkan ulang; token baru diberi peringatan (embedding matriks berukuran `model.V` tidak bisa diperbesar tanpa reinit total — bukan fine-tune); flag `lossOnSpecialTokens`/`treatNewlineAsToken` diterapkan ke tokenizer paket. |
| 9 | src/engine/train.js | LR scheduler (cosine) + gradient accumulation | **Horizon cosine salah unit**: dihitung dari jumlah *batch* (`totalStepsExpected`), padahal scheduler berjalan per-*update*; saat `gradientAccumulationSteps > 1` jumlah update = batch/GA → decay cosine lebih lambat dari yang dijanjikan. | Sedang | ✅ Diperbaiki — horizon = `ceil(totalStepsExpected / gaSteps) - warmupSteps` (unit update). |
| 10 | src/engine/train.js | log progress | **ReferenceError `loss is not defined`** saat restruktur metrik zero-loss (variabel `loss` jadi scoped di blok `used > 0`, tetapi block log progress masih memanggilnya) — crash di semua training non-quiet. | Sedang | ✅ Diperbaiki — variabel `lossForLog` + guard `lossEma === null` untuk progress bar. |
| 11 | src/engine/train.js | metrik loss | **Batch tanpa target loss meracuni metrik**: `used === 0` menghasilkan `loss = 0` yang tetap masuk `lossEma`, `totalLoss`, `totalCount` → EMA/perplexity dan `loss` final yang disimpan di paket model terlihat lebih baik dari kondisi sebenarnya. | Sedang | ✅ Diperbaiki — metrik hanya dari batch `used > 0`; batch zero-loss tetap dihitung `step` untuk progress tapi tidak mengubah EMA/total. |
| 12 | src/engine/train.js | flush gradient accumulation | **Update ekstra melewati batas `steps`**: saat training berhenti karena `maxSteps`, grup akumulasi parsial (`gaCounter > 0`) tetap di-flush di akhir epoch → 1 update Adam melampaui batas step yang diminta pengguna. | Sedang | ✅ Diperbaiki — flush dijaga `!stopped`. |
| 13 | src/engine/train.js | `validateConfig` (specialTokens) | **vocabCap terlalu kecil → token kustom diam-diam UNK**: `registerSpecialTokens` memanggil `getId` yang jatuh ke UNK jika `nextId >= vocabCap` (mis. vocabCap=16 dengan 5 token kustom, padahal reserved 0–13) → token tak pernah terdaftar, `lossOnSpecialTokens` tak pernah aktif, tanpa peringatan. | Sedang | ✅ Diperbaiki — validasi menolak bila `vocabCap < 14 + specialTokens.length` dengan pesan jelas. |
| 14 | src/commands/config.js | template & dokumentasi | Komentar template lama menyebut `lrScheduler: constant \| cosine \| linear` padahal scheduler yang diimplementasi `constant \| cosine \| step`. | Ringan | ✅ Diperbaiki — komentar & tabel `--options` konsisten `constant \| cosine \| step`. |
| 15 | src/engine/train.js | config tersimpan | Fallback `model.V \|\| data.V` merujuk `data.V` yang tidak pernah ada di hasil `parseDataset` → `config.vocabSize` berpotensi `undefined` di paket model jika `model.V` kosong. | Ringan | ✅ Diperbaiki — fallback `tokenizer.vocabSize` (3 lokasi: log, checkpoint, paket final). |
| 16 | src/engine/train.js | log fine-tune | Log `log_special_tokens`/`log_loss_on_special` terbit dua kali di mode fine-tune (blok khusus fine-tune + blok umum). | Ringan | ✅ Diperbaiki — blok khusus dihapus; log tunggal di blok umum. |
| 17 | src/engine/train.js | warmup + GA | **Satuan `warmupSteps` ambigu**: warmup dihitung dalam *update* optimizer, sedangkan `steps`/progress bar dalam *batch*; dengan GA>1, warmup N update menutup N×GA batch — perilaku benar tetapi tidak terdokumentasi. | Ringan | 📝 Terdokumentasi — batas desain; `warmupSteps` tetap unit update (konsisten dengan `model.t`). |
| 18 | src/engine/dataset.js | mask `lossOnSpecialTokens` | Flag hanya berpengaruh di jalur percakapan (`encodeConversation`); di dataset teks biasa seluruh mask sudah 1 sehingga token spesial otomatis ikut loss — perilaku benar, tetapi pengguna bisa mengira flag tidak bekerja. | — | 📝 Terdokumentasi — semantik: `lossOnSpecialTokens` relevan untuk dataset role-aware (`lossOn: "assistant"`); di dataset teks bebas tidak ada efek. |
| 19 | src/engine/tokenizer.js | `fromJSON` | Edge case: `id_to_token` hilang tetapi `nextId` ada → vocab & `nextId` tidak konsisten. Tidak terjadi di paket model yang dibuat tool sendiri (selalu kedua-duanya ada). | — | 📝 Terdokumentasi — risiko rendah; file eksternal memang bisa rusak. |
| 20 | src/engine/model.js | `ContextMLP.adam` + `Transformer.adam` | **Freeze menghancurkan bobot (kritis)**: update Adam diterapkan dulu, lalu bobot dikalikan `fE`/`fH` yang bernilai 0 saat freeze → seluruh embedding/lmHead menjadi nol. Kini parameter yang di-freeze tidak diupdate sama sekali. | Kritis | ✅ Diperbaiki |
| 21 | src/engine/storage.js | `setTensor` (tensor top-level) | **Bobot ContextMLP tidak direstore (kritis)**: tidak ada cabang `W1`/`b1`/`W2` — tensor dibuang diam-diam saat load, model memakai bobot acak untuk hidden layer → prediksi sampah tanpa error. Kini semua tensor top-level direstore. | Kritis | ✅ Diperbaiki |
| 22 | src/engine/storage.js | `setTensor` (parsing nama layer) | **Load Transformer selalu crash (kritis)**: indeks layer diambil dari `parts[1]` (`L0.Wq` → `Number('q')` = NaN → `model.layers[NaN]` undefined → TypeError). Kini indeks dari prefix `L<n>`. | Kritis | ✅ Diperbaiki |
| 23 | src/engine/storage.js | `deserializeWeights` | **Ukuran tensor tidak divalidasi**: tensor file dengan ukuran beda dari alokasi model menimpa buffer diam-diam (config diubah manual → korupsi). Kini dilempar error jelas (nama tensor, ukuran model vs file). | Sedang | ✅ Diperbaiki |
| 24 | src/engine/model.js | `Transformer.backward`/`adam` | **Backprop Transformer disederhanakan**: hanya E/posEmbed/b2 yang dilatih; bobot attention/FFN per layer tidak pernah diupdate (diakui di komentar kode sebagai penyederhanaan CPU demo). Perbaikan = implementasi backprop transformer penuh — dicatat sebagai item backlog ROADMAP, bukan patch kecil. | Sedang | 📝 Terdokumentasi — item backlog baru. |

## Catatan v1.0.0-alpha

- Cakupan: tokenizer (special/newline), dataset (mask), train (validasi, vocab pass, GA, scheduler, metrik, fine-tune), storage (persistensi tokenizer kustom), infer (konsisten via `fromJSON`), config/help/i18n (`--options`, pesan).
- **Ronde 2 (entri #20–#24)**: cakupan model.js (freeze Adam, backprop Transformer) dan storage.js (setTensor/deserializeWeights). Ditemukan via review paralel 2 agent + verifikasi manual.
- Verifikasi: test suite 7/7 lulus; e2e folder-training, P3 pre-train (5 fitur sekaligus), fine-tune dengan special token baru/dikenal, dan predict dari model P3 — semua lulus. Ronde 2: freeze tidak mengubah bobot; save→load ContextMLP identik (E/W1/b1/W2/b2); save→load Transformer tanpa crash; validasi ukuran tensor melempar error jelas; e2e train→load→predict menghasilkan teks korpus yang benar ("ikan di tepi sungai yang").
- Persistensi: `customSpecial`, `newlineAsToken`, `lossOnSpecialTokens` tersimpan di `tokenizer.json` dan dipulihkan oleh `Tokenizer.fromJSON` → inferensi konsisten dengan training.
- Semua entri kritis/sedang telah diperbaiki dan diregenerasi ulang (commit branch `development`).

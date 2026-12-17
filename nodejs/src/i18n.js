'use strict';

// Semua string antarmuka dalam Bahasa Indonesia agar CLI mudah dipelajari.
// Gunakan t() untuk mengambil string berdasarkan kunci, dengan pengganti variabel sederhana {{nama}}.

const STRINGS = {
  // Judul & sambutan
  title: 'AI Lab — CLI (@axion-neuralis/ai-lab)',
  subtitle: 'Pelatihan dan inferensi model bahasa, dioptimalkan untuk CPU.',
  version: 'Versi 1.0.0-alpha',

  // Panduan umum
  intro_usage: 'Penggunaan: ai-lab <perintah> [argumen] [opsi]',
  intro_note: 'Jalankan `ai-lab help` untuk panduan lengkap, atau `ai-lab commands` untuk daftar semua perintah.',
  no_color_hint: 'Gunakan opsi --no-color untuk menonaktifkan warna (disarankan di Notebook/terminal tanpa dukungan ANSI).',

  // Daftar perintah
  commands_header: 'DAFTAR PERINTAH',
  commands_desc: 'Perintah yang tersedia:',
  cmd_help: 'help — Tampilkan panduan lengkap penggunaan.',
  cmd_commands: 'commands / list-commands — Daftarkan semua perintah beserta penjelasan singkat.',
  cmd_config: 'config <pre-train|fine-tune> --out <file> — Hasilkan template konfigurasi JSON lengkap.',
  cmd_dataset: 'dataset <inspect|validate|convert> <file> — Tinjau, validasi, atau konversi dataset pelatihan.',
  cmd_train: 'train pre-train|fine-tune --config <file> — Jalankan pelatihan model (pra-latihan atau fine-tune).',
  cmd_predict: 'predict --model <path> --prompt <teks> [--temperature <n>] [--max-tokens <n>] — Hasilkan teks / chat dengan model.',
  cmd_model: 'model <export|import|list|activate> [...] — Kelola paket model (ekspor, impor, daftar, aktifkan).',

  // Panduan lengkap (help)
  help_header: 'PANDUAN LENGKAP AI LAB',
  help_section_config: '1. KONFIGURASI',
  help_cfg_text: 'Gunakan `ai-lab config pre-train` atau `ai-lab config fine-tune --out <file>` untuk menghasilkan template konfigurasi JSON lengkap. Template ini berisi semua field yang wajib diisi, termasuk `jsonl_example` (path ke file `example.jsonl` untuk pelatihan percakapan; boleh dikosongkan jika hanya menggunakan data teks biasa). Jalankan `ai-lab config --options` untuk melihat semua opsi konfigurasi yang tersedia.',
  help_section_dataset: '2. DATASET',
  help_ds_text: 'Format yang didukung: JSONL, CSV, XML, dan teks bebas. Untuk percakapan role-aware, gunakan field `messages` dengan `role` (system/user/assistant) dan `content`, atau pasangan `prompt`/`response`, `question`/`answer`, `instruction`/`input`/`output`. Jalankan `ai-lab dataset validate <file>` sebelum pelatihan.',
  help_section_train: '3. PELATIHAN',
  help_tr_text: 'Jalankan `ai-lab train pre-train --config <file>` untuk pra-latihan dari awal, atau `ai-lab train fine-tune --config <file>` untuk fine-tune model dasar. Pelatihan berjalan di CPU, per-chunk (streaming), dengan checkpoint, loss, EMA, perplexity, dan estimasi waktu.',
  help_section_predict: '4. INFERENSI / CHAT',
  help_pred_text: 'Gunakan `ai-lab predict --model <path> --prompt <teks>` untuk menghasilkan teks. Atur --temperature (default 0.8) dan --max-tokens (default 64).',
  help_section_model: '5. PAKET MODEL',
  help_model_text: 'Paket model ZIP berisi `<nama>.bin`, `tokenizer.json`, `config.json`, `manifest.json`, dan `README.txt` dengan checksum SHA-256. Gunakan `ai-lab model export` / `import` / `list` / `activate`.',
  help_footer: 'Seluruh proses pelatihan dioptimalkan untuk CPU (Float32Array, tanpa GPU). Tidak perlu server model; semuanya berjalan lokal.',

  // Pesan error & validasi
  err_unknown_command: 'Perintah tidak dikenal: "{{cmd}}".',
  err_see_help: 'Jalankan `ai-lab help` untuk melihat daftar perintah.',
  err_missing_arg: 'Argumen wajib hilang: {{arg}}.',
  err_missing_option: 'Opsi wajib hilang: --{{opt}}.',
  err_invalid_value: 'Nilai tidak valid untuk {{opt}}: "{{val}}".',
  err_file_not_found: 'File tidak ditemukan: "{{path}}".',
  err_invalid_json: 'File JSON tidak valid: "{{path}}" — {{detail}}.',
  err_missing_field: 'Field wajib hilang dalam konfigurasi: "{{field}}".',
  err_unsupported_arch: 'Arsitektur model tidak dikenal: "{{arch}}". Gunakan context-mlp atau transformer.',
  err_training_stopped: 'Pelatihan dihentikan.',
  err_training_error: 'Pelatihan dihentikan karena kesalahan: {{detail}}',
  err_dataset_empty: 'Dataset kosong atau tidak berisi token yang valid: {{path}}',
  err_dataset_too_short: 'Dataset terlalu pendek ({{tokens}} token) untuk contextWindow {{cw}}. Minimal {{need}} token.',

  // Log pelatihan
  log_train_start: 'Memulai pelatihan {{mode}}...',
  log_architecture: 'Arsitektur: {{arch}} | Vocab: {{vocab}} | Context: {{cw}} | d_model: {{d}} | Layers: {{layers}} | Heads: {{heads}}',
  log_params: 'Perkiraan parameter: {{params}} (~{{mem}} MiB termasuk status Adam)',
  log_scale: 'Skala: {{epochs}} epoch | {{stepsPerEpoch}} step/epoch | Total ~{{totalSteps}} step',
  log_step: 'Epoch {{epoch}}/{{epochs}} | Step {{epochStep}}/{{stepsPerEpoch}} (Global {{step}}) — loss {{loss}} | EMA {{ema}} | perp {{perp}} | {{persec}} detik/step',
  log_epoch: 'Epoch {{epoch}}/{{epochs}} selesai. Avg loss: {{avgLoss}}',
  log_checkpoint: 'Checkpoint disimpan: {{path}}',
  log_train_done: 'Pelatihan selesai. Model disimpan di: {{path}}',
  log_warn_scale: 'PERINGATAN: {{msg}}. Tidak ada nilai yang dibatasi; perangkat mungkin kehabisan memori atau tidak responsif.',
  log_warn_vocab_mismatch: 'PERINGATAN: Vocab package ({{pkg}}) != tokenizer ({{tok}}). Fine-tune mungkin tidak stabil.',
  log_warn_cw_changed: 'PERINGATAN: contextWindow berubah dari {{old}} ke {{new}}. Bobot model akan diinisialisasi ulang.',
  log_warn_dmodel_changed: 'PERINGATAN: dModel berubah dari {{old}} ke {{new}}.',
  log_warn_feedforward_changed: 'PERINGATAN: feedForward berubah dari {{old}} ke {{new}}.',
  log_warn_cw_reinit: 'PERINGATAN: Bobot Context-MLP diinisialisasi ulang karena contextWindow berubah dari {{old}} ke {{new}}.',
  log_scale_params_applied: 'scaleParams AKTIF: contextWindow {{oldCw}}→{{newCw}}, dModel {{oldD}}→{{newD}}, nHeads {{oldHeads}}→{{newHeads}} (faktor √{{ratio}}).',
  log_scale_params_off: 'scaleParams nonaktif: hanya contextWindow yang berubah ({{oldCw}}→{{newCw}}), dimensi model tetap.',
  log_reinit_weights: 'Bobot model diinisialisasi ulang karena dimensi berubah ({{detail}}).',
  log_special_tokens: 'Special tokens terdaftar ({{count}}): {{list}}',
  log_loss_on_special: 'lossOnSpecialTokens aktif: token spesial kustom dihitung dalam loss.',
  log_newline_token: 'treatNewlineAsToken aktif: newline dihitung sebagai token tersendiri.',
  log_grad_accum: 'Gradient accumulation AKTIF: {{steps}} batch per update (batch efektif ≈ {{eff}}).',
  log_lr_scheduler: 'LR scheduler: {{scheduler}} (lr awal {{lr}}, warmup {{warmup}} step).',
  log_warn_new_special_tokens_finetune: 'PERINGATAN: special tokens ini tidak ada di vocab base model (matriks embedding tetap): {{list}}. Mereka menjadi UNK dan tidak dihitung dalam loss; daftarkan dulu saat pre-train.',

  // Dataset
  ds_inspect_header: 'INSPEKSI DATASET',
  ds_lines: 'Baris/record: {{n}}',
  ds_tokens: 'Token (perkiraan): {{n}}',
  ds_format: 'Format terdeteksi: {{fmt}}',
  ds_role_aware: 'Role-aware: {{ya}}',
  ds_valid: 'Dataset valid.',
  ds_invalid: 'Dataset tidak valid: {{detail}}',

  // Model
  model_export_done: 'Model diekspor ke: {{path}}',
  model_import_done: 'Model diimpor dari: {{path}}',
  model_list_header: 'DAFTAR MODEL',
  model_activated: 'Model aktif: {{name}}',
  model_not_found: 'Model tidak ditemukan: {{name}}',

  // Predict
  pred_generating: 'Menghasilkan teks...',
  pred_prompt: 'Prompt: {{text}}',
  pred_output: 'Hasil: {{text}}',
  pred_loop_start: 'Mode chat interaktif. Ketik "exit" atau "quit" untuk keluar.',
  pred_loop_hint: 'Masukkan prompt Anda:',
  pred_loop_exit: 'Keluar dari mode chat.',
};

function t(key, vars) {
  let s = STRINGS[key] || key;
  if (vars && typeof vars === 'object') {
    for (const [k, v] of Object.entries(vars)) {
      s = s.replace(new RegExp('{{' + k + '}}', 'g'), String(v));
    }
  }
  return s;
}

module.exports = { t, STRINGS };

'use strict';

const fs = require('fs');
const path = require('path');
const i18n = require('../i18n');
const t = i18n.t;
const { writeJsonSafe, makeTable, C } = require('../utils');
const { loadModelPackage } = require('../engine/storage');

// Template konfigurasi lengkap (tidak ada field yang ketinggalan).
function preTrainTemplate() {
  return {
    mode: 'pre-train',
    modelName: 'model-pretrain',
    outputDir: './models',
    dataset: 'data/train.txt',
    format: 'text',
    architectureType: 'context-mlp',
    vocabCap: 8000,
    contextWindow: 64,
    dModel: 128,
    feedForward: 512,
    nLayers: 2,
    nHeads: 4,
    positionEmbedding: 'learned',
    normalization: 'layernorm',
    activation: 'gelu',
    weightTying: true,
    learningRate: 0.001,
    batchSize: 8,
    epochs: 3,
    steps: 0,
    checkpointEvery: 0,
    freeze: { embedding: false, lmHead: false },
    // Baru: training advanced
    seed: 42,
    gradientClip: 1.0,
    warmupSteps: 0,
    lrScheduler: 'constant', // constant | cosine | step
    lrDecaySteps: 1000, // untuk lrScheduler "step"
    lrDecayRate: 0.5, // faktor penurunan LR per lrDecaySteps (mode "step")
    gradientAccumulationSteps: 1, // N batch per satu update Adam
    evalEvery: 0, // 0 = tidak evaluasi
    evalDataset: '',
    // Baru: multimodal & precision
    multimodal: false,
    dtype: 'float32', // float32 | float16 (simulasi)
    mixedPrecision: false,
    // Baru: data loading
    recursive: true,
    extensions: ['.txt', '.jsonl', '.csv', '.xml', '.md'],
    // Toggle context window: saat contextWindow dinaikkan, dModel & nHeads ikut naik otomatis
    scaleParams: true,
    // Baru: special tokens & tokenizer
    specialTokens: [], // daftar token spesial kustom, mis. ["<|nama|>", "<|tool|>"]
    lossOnSpecialTokens: false, // true = token spesial kustom dihitung dalam loss
    treatNewlineAsToken: false, // true = newline (\n) dihitung sebagai token tersendiri
  };
}

function fineTuneTemplate() {
  return {
    mode: 'fine-tune',
    modelName: 'model-finetune',
    outputDir: './models',
    dataset: 'data/contoh.jsonl',
    format: 'jsonl',
    schema: null,
    jsonl_example: 'examples/example.jsonl',
    baseModel: './models/model-pretrain.bin',
    lossOn: 'assistant',
    architectureType: 'context-mlp',
    vocabCap: 8000,
    contextWindow: 64,
    dModel: 128,
    feedForward: 512,
    nLayers: 2,
    nHeads: 4,
    positionEmbedding: 'learned',
    normalization: 'layernorm',
    activation: 'gelu',
    weightTying: true,
    learningRate: 0.0005,
    batchSize: 4,
    epochs: 3,
    steps: 0,
    checkpointEvery: 0,
    freeze: { embedding: false, lmHead: false },
    // Baru: training advanced
    seed: 42,
    gradientClip: 1.0,
    warmupSteps: 0,
    lrScheduler: 'constant', // constant | cosine | step
    lrDecaySteps: 1000, // untuk lrScheduler "step"
    lrDecayRate: 0.5, // faktor penurunan LR per lrDecaySteps (mode "step")
    gradientAccumulationSteps: 1, // N batch per satu update Adam
    evalEvery: 0,
    evalDataset: '',
    // Baru: multimodal & precision
    multimodal: false,
    dtype: 'float32',
    mixedPrecision: false,
    // Baru: data loading
    recursive: true,
    extensions: ['.txt', '.jsonl', '.csv', '.xml', '.md'],
    // Toggle context window: true = dModel & nHeads ikut naik saat contextWindow naik
    scaleParams: true,
    // Baru: special tokens & tokenizer
    specialTokens: [], // daftar token spesial kustom, mis. ["<|nama|>", "<|tool|>"]
    lossOnSpecialTokens: false, // true = token spesial kustom dihitung dalam loss
    treatNewlineAsToken: false, // true = newline (\n) dihitung sebagai token tersendiri
  };
}

// Daftar SEMUA opsi konfigurasi yang dikenal (untuk fitur --options).
// scope: 'kedua' = pre-train & fine-tune, 'pre-train' / 'fine-tune' = hanya mode itu.
const CONFIG_OPTIONS = [
  { name: 'mode', type: 'string', def: '"pre-train" | "fine-tune"', scope: 'kedua', desc: 'Mode pelatihan' },
  { name: 'modelName', type: 'string', def: '"model-pretrain"', scope: 'kedua', desc: 'Nama file model keluaran' },
  { name: 'outputDir', type: 'string', def: '"./models"', scope: 'kedua', desc: 'Folder penyimpanan model' },
  { name: 'dataset', type: 'string', def: '"data/train.txt"', scope: 'kedua', desc: 'Path dataset (file atau folder)' },
  { name: 'format', type: 'string', def: '"text"', scope: 'kedua', desc: 'Format dataset: text | jsonl | csv | xml' },
  { name: 'schema', type: 'object|null', def: 'null', scope: 'kedua', desc: 'Skema mapping field JSONL/CSV kustom' },
  { name: 'jsonl_example', type: 'string', def: '"examples/example.jsonl"', scope: 'fine-tune', desc: 'Path contoh percakapan (boleh dikosongkan)' },
  { name: 'baseModel', type: 'string', def: '"./models/model-pretrain.bin"', scope: 'fine-tune', desc: 'Path model dasar untuk fine-tune' },
  { name: 'lossOn', type: 'string', def: '"assistant"', scope: 'kedua', desc: 'Target loss: assistant | all' },
  { name: 'architectureType', type: 'string', def: '"context-mlp"', scope: 'kedua', desc: 'Arsitektur: context-mlp | transformer' },
  { name: 'vocabCap', type: 'number', def: '8000', scope: 'kedua', desc: 'Batas ukuran vocabulary (min 4)' },
  { name: 'contextWindow', type: 'number', def: '64', scope: 'kedua', desc: 'Panjang konteks (min 2)' },
  { name: 'dModel', type: 'number', def: '128', scope: 'kedua', desc: 'Dimensi embedding (transformer: harus habis dibagi nHeads)' },
  { name: 'feedForward', type: 'number', def: '512', scope: 'kedua', desc: 'Dimensi lapisan feed-forward' },
  { name: 'nLayers', type: 'number', def: '2', scope: 'kedua', desc: 'Jumlah lapisan (relevan untuk transformer)' },
  { name: 'nHeads', type: 'number', def: '4', scope: 'kedua', desc: 'Jumlah attention head (transformer)' },
  { name: 'positionEmbedding', type: 'string', def: '"learned"', scope: 'kedua', desc: 'Jenis positional embedding' },
  { name: 'normalization', type: 'string', def: '"layernorm"', scope: 'kedua', desc: 'Jenis normalisasi' },
  { name: 'activation', type: 'string', def: '"gelu"', scope: 'kedua', desc: 'Fungsi aktivasi' },
  { name: 'weightTying', type: 'boolean', def: 'true', scope: 'kedua', desc: 'Bagi bobot embedding & lm-head' },
  { name: 'learningRate', type: 'number', def: '0.001', scope: 'kedua', desc: 'Learning rate awal' },
  { name: 'batchSize', type: 'number', def: '8', scope: 'kedua', desc: 'Ukuran batch per step' },
  { name: 'epochs', type: 'number', def: '3', scope: 'kedua', desc: 'Jumlah epoch (jika steps = 0)' },
  { name: 'steps', type: 'number', def: '0', scope: 'kedua', desc: 'Batas total step; 0 = ikuti epochs' },
  { name: 'checkpointEvery', type: 'number', def: '0', scope: 'kedua', desc: 'Simpan checkpoint tiap N step; 0 = akhir epoch' },
  { name: 'freeze', type: 'object', def: '{ embedding: false, lmHead: false }', scope: 'kedua', desc: 'Bekukan bagian model saat fine-tune' },
  { name: 'seed', type: 'number', def: '42', scope: 'kedua', desc: 'Seed pengacakan (shuffle dataset)' },
  { name: 'gradientClip', type: 'number', def: '1.0', scope: 'kedua', desc: 'Batas norm gradient' },
  { name: 'gradientAccumulationSteps', type: 'number', def: '1', scope: 'kedua', desc: 'N batch per satu update Adam (hemat memori, batch efektif = N x batchSize)' },
  { name: 'lrScheduler', type: 'string', def: '"constant"', scope: 'kedua', desc: 'Penjadwal LR: constant | cosine | step' },
  { name: 'warmupSteps', type: 'number', def: '0', scope: 'kedua', desc: 'LR naik linear dari 0 ke learningRate selama N step pertama' },
  { name: 'lrDecaySteps', type: 'number', def: '1000', scope: 'kedua', desc: 'Untuk lrScheduler "step": periode penurunan LR' },
  { name: 'lrDecayRate', type: 'number', def: '0.5', scope: 'kedua', desc: 'Untuk lrScheduler "step": faktor penurunan, rentang (0, 1]' },
  { name: 'evalEvery', type: 'number', def: '0', scope: 'kedua', desc: 'Evaluasi tiap N step; 0 = tidak evaluasi' },
  { name: 'evalDataset', type: 'string', def: '""', scope: 'kedua', desc: 'Path dataset evaluasi' },
  { name: 'multimodal', type: 'boolean', def: 'false', scope: 'kedua', desc: 'Izinkan file biner/media di dataset folder' },
  { name: 'dtype', type: 'string', def: '"float32"', scope: 'kedua', desc: 'Tipe data bobot: float32 | float16 (simulasi)' },
  { name: 'mixedPrecision', type: 'boolean', def: 'false', scope: 'kedua', desc: 'Simulasi mixed precision' },
  { name: 'recursive', type: 'boolean', def: 'true', scope: 'kedua', desc: 'Pindai folder dataset secara rekursif' },
  { name: 'extensions', type: 'array', def: '[".txt", ".jsonl", ...]', scope: 'kedua', desc: 'Ekstensi file yang diambil dari folder' },
  { name: 'scaleParams', type: 'boolean', def: 'true', scope: 'fine-tune', desc: 'Saat contextWindow naik: dModel & nHeads ikut naik otomatis (false = contextWindow saja)' },
  { name: 'specialTokens', type: 'array', def: '[]', scope: 'kedua', desc: 'Token spesial kustom, mis. ["<|nama|>", "<|tool|>"] (ID lanjutan setelah token bawaan)' },
  { name: 'lossOnSpecialTokens', type: 'boolean', def: 'false', scope: 'kedua', desc: 'Token spesial kustom dihitung dalam loss' },
  { name: 'treatNewlineAsToken', type: 'boolean', def: 'false', scope: 'kedua', desc: 'Newline (\\n) dihitung sebagai token tersendiri' },
];

// Tampilkan semua opsi konfigurasi (ai-lab config --options [pre-train|fine-tune]).
function printOptions(type) {
  let rows = CONFIG_OPTIONS;
  if (type === 'pre-train' || type === 'fine-tune') {
    rows = CONFIG_OPTIONS.filter(r => r.scope === 'kedua' || r.scope === type);
  }
  const headers = ['Opsi', 'Tipe', 'Default', 'Berlaku', 'Keterangan'];
  const table = makeTable(headers, rows.map(r => [r.name, r.type, r.def, r.scope, r.desc]));
  console.log(C.bold(C.cyan('OPSI KONFIGURASI AI LAB' + (type ? ' — ' + type : ''))));
  console.log(table);
  console.log(C.dim('Total: ' + rows.length + ' opsi. Hasilkan template: ai-lab config <pre-train|fine-tune> --out <file>'));
  return 0;
}

// Terapkan override CLI ke objek konfigurasi: --context-window, --no-scale-params, --scale-params.
function applyConfigOverrides(data, args) {
  if (args['context-window'] !== undefined) {
    const cwNum = parseInt(args['context-window'], 10);
    if (Number.isSafeInteger(cwNum) && cwNum >= 2) {
      data.contextWindow = cwNum;
    } else {
      console.error(C.red('Nilai --context-window tidak valid: ') + args['context-window']);
    }
  }
  if (args['no-scale-params']) data.scaleParams = false;
  else if (args['scale-params']) data.scaleParams = true;
}

function run(args) {
  const type = args._[1];
  const out = args.out || args.o;
  const webFormat = args.web === true || args.web === 'true';
  const forModel = args['for-model'] || args.forModel;
  // ai-lab config --options [pre-train|fine-tune]: tampilkan semua opsi konfigurasi.
  if (args.options || args.opts) {
    return printOptions(type);
  }
  if (!type || (type !== 'pre-train' && type !== 'fine-tune')) {
    console.error(t('err_missing_arg', { arg: '<pre-train|fine-tune>' }));
    console.error('Contoh: ai-lab config fine-tune --out config/fine-tune.json');
    return 1;
  }

  // Jika --for-model ditambahkan, generate konfigurasi berdasarkan base model.
  if (forModel) {
    if (type !== 'fine-tune') {
      console.error(C.red('--for-model hanya tersedia untuk fine-tune.'));
      return 1;
    }
    if (!fs.existsSync(forModel)) {
      console.error(C.red('Base model tidak ditemukan: ') + forModel);
      return 1;
    }
    try {
      const pkg = loadModelPackage(forModel);
      const mc = pkg.config; // model config
      const data = fineTuneTemplate();
      // Samakan parameter dengan base model untuk mencegah kesalahan konfigurasi.
      data.baseModel = forModel;
      data.architectureType = mc.architectureType || data.architectureType;
      data.vocabCap = mc.vocabSize || data.vocabCap;
      data.contextWindow = mc.contextWindow || data.contextWindow;
      data.dModel = mc.dModel || data.dModel;
      data.feedForward = mc.feedForward || data.feedForward;
      data.nLayers = mc.nLayers || data.nLayers;
      data.nHeads = mc.nHeads || data.nHeads;
      data.positionEmbedding = mc.positionEmbedding || data.positionEmbedding;
      data.normalization = mc.normalization || data.normalization;
      data.activation = mc.activation || data.activation;
      data.weightTying = mc.weightTying !== undefined ? mc.weightTying : data.weightTying;
      data.learningRate = mc.learningRate || data.learningRate;
      applyConfigOverrides(data, args);
      const json = JSON.stringify(data, null, 2) + '\n';
      if (out) {
        writeJsonSafe(out, data);
        console.log(C.green('Konfigurasi fine-tune dari base model ') + C.bold(forModel) + C.green(' disimpan ke: ') + out);
      } else {
        console.log(json);
      }
      return 0;
    } catch (err) {
      console.error(C.red('Gagal membaca base model: ') + err.message);
      return 1;
    }
  }

  const data = type === 'fine-tune' ? fineTuneTemplate() : preTrainTemplate();
  applyConfigOverrides(data, args);

  if (webFormat) {
    // Format kompatibel dengan versi web (field yang sama, urutan standar)
    const webData = { ...data };
    delete webData.mode; // web pakai endpoint terpisah
    const json = JSON.stringify(webData, null, 2) + '\n';
    if (out) {
      writeJsonSafe(out, webData);
      console.log(C.green('Konfigurasi format web ') + C.bold(type) + C.green(' disimpan ke: ') + out);
    } else {
      console.log(json);
    }
    return 0;
  }
  
  const json = JSON.stringify(data, null, 2) + '\n';
  if (out) {
    writeJsonSafe(out, data);
    console.log(C.green('Template konfigurasi ') + C.bold(type) + C.green(' disimpan ke: ') + out);
  } else {
    console.log(json);
  }
  console.log(C.dim('Catatan: ' + t('help_cfg_text').split('.')[0] + '.'));
  console.log(C.dim('Field jsonl_example menunjuk ke file contoh percakapan; boleh dikosongkan untuk data teks biasa.'));
  return 0;
}

module.exports = { run, preTrainTemplate, fineTuneTemplate };

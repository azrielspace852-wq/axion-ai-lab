'use strict';

const fs = require('fs');
const path = require('path');
const i18n = require('../i18n');
const t = i18n.t;
const { writeJsonSafe, C } = require('../utils');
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
    lrScheduler: 'constant', // constant | cosine | linear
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
    lrScheduler: 'constant', // constant | cosine | linear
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
  };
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

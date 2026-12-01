'use strict';

const fs = require('fs');
const path = require('path');
const { createModel } = require('./model');
const { parseDataset, batchIterator, estimateTokens } = require('./dataset');
const { readJsonSafe, writeJsonSafe, writeFileSafe, sha256File, formatNumber, formatBytes, eta, progressBar } = require('../utils');
const i18n = require('../i18n');
const t = i18n.t;

function validateConfig(cfg, label) {
  const prefix = label || 'Pelatihan';
  if (!cfg) throw new Error(prefix + ': konfigurasi tidak boleh kosong.');
  if (!Number.isFinite(cfg.learningRate) || cfg.learningRate < 0) {
    throw new Error(prefix + ': learningRate harus angka finite dan tidak negatif.');
  }
  if (!Number.isSafeInteger(cfg.contextWindow) || cfg.contextWindow < 2) {
    throw new Error(prefix + ': contextWindow harus bilangan bulat >= 2.');
  }
  if (!Number.isSafeInteger(cfg.dModel) || cfg.dModel < 1) {
    throw new Error(prefix + ': dModel harus bilangan bulat positif.');
  }
  if (!Number.isSafeInteger(cfg.feedForward) || cfg.feedForward < 1) {
    throw new Error(prefix + ': feedForward harus bilangan bulat positif.');
  }
  if (!Number.isSafeInteger(cfg.vocabCap) || cfg.vocabCap < 4) {
    throw new Error(prefix + ': vocabCap minimal 4 untuk token khusus.');
  }
  if (!Number.isSafeInteger(cfg.epochs) || cfg.epochs < 1) {
    throw new Error(prefix + ': epochs harus bilangan bulat positif.');
  }
  if (cfg.architectureType === 'transformer') {
    if (!Number.isSafeInteger(cfg.nLayers) || cfg.nLayers < 1) {
      throw new Error(prefix + ': nLayers harus bilangan bulat positif.');
    }
    if (!Number.isSafeInteger(cfg.nHeads) || cfg.nHeads < 1) {
      throw new Error(prefix + ': nHeads harus bilangan bulat positif.');
    }
    if (cfg.dModel % cfg.nHeads !== 0) {
      throw new Error(prefix + ': dModel harus habis dibagi nHeads.');
    }
    if (!['learned', 'sinusoidal', 'none'].includes(cfg.positionEmbedding)) {
      throw new Error(prefix + ': positionEmbedding tidak dikenal.');
    }
    if (!['layernorm', 'rmsnorm', 'none'].includes(cfg.normalization)) {
      throw new Error(prefix + ': normalization tidak dikenal.');
    }
    if (!['gelu', 'relu', 'silu', 'tanh'].includes(cfg.activation)) {
      throw new Error(prefix + ': activation tidak dikenal.');
    }
  }
  // Validasi field baru
  if (cfg.seed !== undefined && (!Number.isSafeInteger(cfg.seed) || cfg.seed < 0)) {
    throw new Error(prefix + ': seed harus bilangan bulat non-negatif.');
  }
  if (cfg.gradientClip !== undefined && (!Number.isFinite(cfg.gradientClip) || cfg.gradientClip < 0)) {
    throw new Error(prefix + ': gradientClip harus angka finite dan tidak negatif.');
  }
  if (cfg.warmupSteps !== undefined && (!Number.isSafeInteger(cfg.warmupSteps) || cfg.warmupSteps < 0)) {
    throw new Error(prefix + ': warmupSteps harus bilangan bulat non-negatif.');
  }
  if (cfg.lrScheduler !== undefined && !['constant', 'cosine', 'linear'].includes(cfg.lrScheduler)) {
    throw new Error(prefix + ': lrScheduler harus constant, cosine, atau linear.');
  }
  if (cfg.evalEvery !== undefined && (!Number.isSafeInteger(cfg.evalEvery) || cfg.evalEvery < 0)) {
    throw new Error(prefix + ': evalEvery harus bilangan bulat non-negatif.');
  }
  if (cfg.dtype !== undefined && !['float32', 'float16'].includes(cfg.dtype)) {
    throw new Error(prefix + ': dtype harus float32 atau float16.');
  }
  if (cfg.multimodal !== undefined && typeof cfg.multimodal !== 'boolean') {
    throw new Error(prefix + ': multimodal harus boolean.');
  }
  if (cfg.mixedPrecision !== undefined && typeof cfg.mixedPrecision !== 'boolean') {
    throw new Error(prefix + ': mixedPrecision harus boolean.');
  }
  if (cfg.recursive !== undefined && typeof cfg.recursive !== 'boolean') {
    throw new Error(prefix + ': recursive harus boolean.');
  }
  if (cfg.extensions !== undefined && !Array.isArray(cfg.extensions)) {
    throw new Error(prefix + ': extensions harus array string.');
  }
  const V = Math.max(4, cfg.vocabCap);
  const transformer = cfg.architectureType === 'transformer';
  let params = transformer
    ? V * cfg.dModel + (cfg.weightTying ? 0 : V * cfg.dModel) + V +
      cfg.nLayers * (4 * cfg.dModel * cfg.dModel + 4 * cfg.dModel + 2 * cfg.dModel * cfg.feedForward + cfg.feedForward + cfg.dModel + (cfg.normalization === 'none' ? 0 : 4 * cfg.dModel))
    : V * cfg.dModel + cfg.contextWindow * cfg.dModel * cfg.feedForward + cfg.feedForward + cfg.feedForward * V + V;
  const estimate = params * 4 * 3 / 1048576;
  const warnings = [];
  if (cfg.contextWindow > 256) warnings.push('context window di atas 256');
  if (cfg.dModel > 512 || cfg.feedForward > 2048) warnings.push('dimensi model sangat besar');
  if (cfg.steps > 0 && cfg.steps > 1000000) warnings.push('jumlah step di atas satu juta');
  if (cfg.epochs > 10000) warnings.push('jumlah epoch di atas 10.000');
  if (!Number.isFinite(estimate) || estimate > 512) warnings.push('estimasi parameter + state Adam di atas 512 MiB');
  return { params, estimate, warnings };
}

// Bangun atau muat tokenizer dari dataset.
const tokenizerCache = new Map();

// Bangun atau muat tokenizer dari dataset (dengan cache).
function prepareTokenizer(datasetPath, cfg, schema) {
  const cacheKey = datasetPath + '|' + (cfg.vocabCap || 0) + '|' + (schema || 'none');
  if (tokenizerCache.has(cacheKey)) {
    return tokenizerCache.get(cacheKey);
  }

  const { Tokenizer } = require('./tokenizer');
  const tok = new Tokenizer({ vocabCap: cfg.vocabCap || 0 });
  // Pass 1: baca semua teks untuk membangun vocabulary (tanpa tokenisasi penuh korpus).
  const text = require('fs').readFileSync(datasetPath, 'utf-8');
  const lines = text.split(/\r?\n/);
  const samples = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.length === 0) continue;
    let obj;
    try { obj = JSON.parse(trimmed); } catch (_) { samples.push(trimmed); continue; }
    samples.push(obj);
  }
  // Kumpulkan teks untuk vocab.
  const texts = [];
  for (const s of samples) {
    if (typeof s === 'string') { texts.push(s); continue; }
    if (Array.isArray(s.messages)) {
      for (const m of s.messages) if (m.content) texts.push(m.content);
    } else {
      for (const v of Object.values(s)) if (typeof v === 'string') texts.push(v);
    }
  }
  const tokenize = require('./tokenizer').tokenize;
  for (const txt of texts) {
    const toks = tokenize(txt);
    for (const tkn of toks) tok.getId(tkn, true);
  }
  tokenizerCache.set(cacheKey, tok);
  return tok;
}

function train(mode, configPath, options = {}) {
  const cfg = readJsonSafe(configPath);
  const label = mode === 'fine-tune' ? 'Fine-Tune' : 'Pre-Train';
  const info = validateConfig(cfg, label);
  const log = options.log || ((msg) => process.stderr.write(msg + '\n'));
  const quiet = options.quiet || false;

  info.warnings.forEach((msg) => log(t('log_warn_scale', { msg })));

  const datasetPath = cfg.dataset || cfg.datasetPath;
  if (!datasetPath) throw new Error(label + ': field dataset wajib diisi dalam konfigurasi.');
  if (!fs.existsSync(datasetPath)) throw new Error(t('err_file_not_found', { path: datasetPath }));

  const lossOn = cfg.lossOn || 'assistant';

  // Buat atau muat model dan tokenizer.
  let model;
  let tokenizer;
  if (mode === 'fine-tune' && cfg.baseModel && fs.existsSync(cfg.baseModel)) {
    const { loadModelPackage } = require('./storage');
    const pkg = loadModelPackage(cfg.baseModel);
    model = pkg.model;
    tokenizer = pkg.tokenizer;

    // Terapkan konfigurasi baru dari file config (bukan hanya dari model lama).
    // Ini memastikan contextWindow, dModel, feedForward, dll. selalu ikut berubah
    // sesuai konfigurasi yang baru diubah pengguna.
    const oldCw = model.cw;
    const newCw = cfg.contextWindow || model.cw;
    const oldD = model.D;
    const newD = cfg.dModel || model.D;
    const oldH = model.H;
    const newH = cfg.feedForward || model.H;

    if (newCw !== oldCw) {
      log(t('log_warn_cw_changed', { old: oldCw, new: newCw }));
    }
    if (newD !== oldD) {
      log(t('log_warn_dmodel_changed', { old: oldD, new: newD }));
    }
    if (newH !== oldH) {
      log(t('log_warn_feedforward_changed', { old: oldH, new: newH }));
    }

    // Perbarui properti model agar refleksi konfigurasi baru.
    model.cw = newCw;
    model.D = newD;
    model.H = newH;
    model.lr = cfg.learningRate || model.lr;
    model.architectureType = cfg.architectureType || model.architectureType;
    model.positionEmbedding = cfg.positionEmbedding || model.positionEmbedding;
    model.normalization = cfg.normalization || model.normalization;
    model.activation = cfg.activation || model.activation;
    model.weightTying = cfg.weightTying !== undefined ? !!cfg.weightTying : model.weightTying;
    model.nLayers = cfg.nLayers || model.nLayers;
    model.nHeads = cfg.nHeads || model.nHeads;

    // Validasi konsistensi vocab.
    if (tokenizer.vocabSize !== pkg.config.vocabSize) {
      log(t('log_warn_vocab_mismatch', { pkg: pkg.config.vocabSize, tok: tokenizer.vocabSize }));
    }

    // Jika context window berubah, ukuran bobot Context-MLP (W1) tidak cocok.
    // Bobot perlu diinisialisasi ulang untuk lapisan yang terpengaruh.
    if (newCw !== oldCw && model.architectureType === 'context-mlp') {
      log(t('log_warn_cw_reinit', { old: oldCw, new: newCw }));
      const { randn, zeros } = require('./model');
      const V = model.V;
      const D = model.D;
      const H = model.H;
      const K = newCw * D;
      model.E = randn(V * D, 1 / Math.sqrt(D));
      model.W1 = randn(K * H, 1 / Math.sqrt(K));
      model.b1 = zeros(H);
      model.W2 = randn(H * V, 1 / Math.sqrt(H));
      model.b2 = zeros(V);
      model.gE = zeros(V * D);
      model.gW1 = zeros(K * H);
      model.gb1 = zeros(H);
      model.gW2 = zeros(H * V);
      model.gb2 = zeros(V);
      model.mE = zeros(V * D); model.vE = zeros(V * D);
      model.mW1 = zeros(K * H); model.vW1 = zeros(K * H);
      model.mb1 = zeros(H); model.vb1 = zeros(H);
      model.mW2 = zeros(H * V); model.vW2 = zeros(H * V);
      model.mb2 = zeros(V); model.vb2 = zeros(V);
      model.ctx = new Int32Array(newCw);
      model.hin = new Float32Array(K);
      model.a = new Float32Array(H);
      model.h = new Float32Array(H);
      model.logits = new Float32Array(V);
      model.probs = new Float32Array(V);
      model.dlogits = new Float32Array(V);
      model.dh = new Float32Array(H);
      model.da = new Float32Array(H);
      model.dhin = new Float32Array(K);
    }
  } else {
    tokenizer = prepareTokenizer(datasetPath, cfg, cfg.schema);
    model = createModel({
      architectureType: cfg.architectureType || 'context-mlp',
      vocabSize: tokenizer.vocabSize,
      contextWindow: cfg.contextWindow,
      dModel: cfg.dModel,
      feedForward: cfg.feedForward,
      nLayers: cfg.nLayers || 2,
      nHeads: cfg.nHeads || 4,
      positionEmbedding: cfg.positionEmbedding || 'none',
      normalization: cfg.normalization || 'none',
      activation: cfg.activation || 'tanh',
      weightTying: !!cfg.weightTying,
      learningRate: cfg.learningRate,
      id2tok: tokenizer.id_to_token,
    });
  }

  const data = parseDataset(datasetPath, {
    format: cfg.format,
    schema: cfg.schema,
    lossOn: lossOn,
    vocabCap: cfg.vocabCap || 0,
    tokenizer,
    multimodal: cfg.multimodal,
    recursive: cfg.recursive,
    extensions: cfg.extensions,
  });

  const cw = model.cw;
  const batchSize = Math.max(1, cfg.batchSize || 8);
  const epochs = cfg.epochs || 1;
  const maxSteps = cfg.steps || 0; // 0 = ikuti jumlah epoch
  const lr = cfg.learningRate || 0.001;
  const freeze = cfg.freeze || {};
  const checkpointEvery = cfg.checkpointEvery || 0; // 0 = hanya akhir epoch, >0 = setiap N step
  const outDir = cfg.outputDir || './models';
  const modelName = cfg.modelName || 'ai-lab-model';
  if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

  // Hitung total step per epoch untuk progress bar.
  const totalTokens = data.stream.length;
  const stepsPerEpoch = Math.max(1, Math.floor((totalTokens - cw) / batchSize));
  const totalStepsExpected = maxSteps > 0 ? maxSteps : stepsPerEpoch * epochs;

  log(t('log_train_start', { mode: label }));
  log(t('log_architecture', {
    arch: model.architectureType,
    vocab: data.V,
    cw,
    d: cfg.dModel,
    layers: model.nLayers,
    heads: model.nHeads,
  }));
  log(t('log_params', { params: formatNumber(info.params), mem: info.estimate.toFixed(1) }));
  log(t('log_scale', { epochs, stepsPerEpoch: formatNumber(stepsPerEpoch), totalSteps: formatNumber(totalStepsExpected) }));

  let step = 0;
  let lossEma = null;
  let totalLoss = 0;
  let totalCount = 0;
  let startTime = Date.now();
  let stopped = false;

  const saveCheckpoint = (tag) => {
    const pkg = {
      name: modelName,
      architecture: model.architectureType,
      config: {
        architectureType: model.architectureType,
        vocabSize: data.V,
        contextWindow: cw,
        dModel: cfg.dModel,
        feedForward: cfg.feedForward,
        nLayers: model.nLayers,
        nHeads: model.nHeads,
        positionEmbedding: model.positionEmbedding,
        normalization: model.normalization,
        activation: model.activation,
        weightTying: model.weightTying,
        learningRate: lr,
      },
      tokenizer,
      _model: model,
      step,
      loss: lossEma,
    };
    const file = path.join(outDir, tag ? `${modelName}-${tag}.bin` : `${modelName}.bin`);
    // Simpan sebagai paket model lengkap via storage.
    const { saveModelPackage } = require('./storage');
    saveModelPackage(file, pkg);
    log(t('log_checkpoint', { path: file }));
  };

  try {
    for (let epoch = 1; epoch <= epochs && !stopped; epoch++) {
      const it = batchIterator(data.stream, data.lossMask, cw, batchSize, true, epoch);
      let epochLoss = 0;
      let epochCount = 0;
      for (const batch of it) {
        if (stopped) break;
        // Cek batas maksimal step SEBELUM memproses batch — mencegah overshoot
        if (maxSteps > 0 && step >= maxSteps) { stopped = true; break; }
        model.zeroGrads();
        let lossSum = 0;
        let used = 0;
        for (let b = 0; b < batch.count; b++) {
          const lossWeight = batch.lossMask[b];
          const off = b * cw;
          const ctx = new Int32Array(cw);
          for (let j = 0; j < cw; j++) ctx[j] = batch.inputs[off + j];
          model.ctx = ctx;
          model.forward(ctx);
          // Hitung loss hanya jika lossWeight > 0; namun forward dipastikan selalu jalan.
          if (lossWeight > 0) {
            const target = batch.targets[b];
            const p = model.probs[target];
            lossSum += -Math.log(p > 1e-9 ? p : 1e-9);
            model.backward(target, 1 / batch.count);
          }
          used++;
        }
        // Lanjutkan meski used === 0 (tidak ada token loss), agar epochCount tidak pernah 0.
        if (used === 0) {
          // Lakukan backward tanpa gradient (opsional), atau hanya lewati update.
          // Kita tetap lanjutkan ke progress bar, tapi loss akan 0.
        }
        model.t++;
        model.adam(lr, model.t, freeze);
        const loss = lossSum / used;
        lossEma = lossEma === null ? loss : lossEma * 0.95 + loss * 0.05;
        totalLoss += loss;
        totalCount++;
        step++;
        epochLoss += loss;
        epochCount++;

        if (!quiet && step % Math.max(1, Math.floor(epochCount / 10) || 1) === 0) {
          const perp = Math.exp(Math.min(loss, 50));
          const elapsed = (Date.now() - startTime) / 1000;
          const perStep = elapsed / Math.max(1, step);
          const remaining = maxSteps > 0 ? (maxSteps - step) * perStep : (totalStepsExpected - step) * perStep;
          const epochStep = epochCount;
          process.stderr.write('\r' + t('log_step', {
            epoch: epoch,
            epochs: epochs,
            step: formatNumber(step),
            epochStep: formatNumber(epochStep),
            stepsPerEpoch: formatNumber(stepsPerEpoch),
            loss: loss.toFixed(4),
            ema: lossEma.toFixed(4),
            perp: perp.toFixed(2),
            persec: perStep.toFixed(3),
          }) + ' | ETA ' + eta(remaining) + ' ' + progressBar(step, totalStepsExpected));
        }

        if (checkpointEvery > 0 && step % checkpointEvery === 0) {
          saveCheckpoint(`step-${step}`);
        }
      }
      if (!quiet) process.stderr.write('\n');
      log(t('log_epoch', { epoch, epochs, avgLoss: (epochCount > 0 ? (epochLoss / epochCount).toFixed(4) : 'N/A') }));
      if (checkpointEvery === 0) saveCheckpoint(`epoch-${epoch}`);
      if (maxSteps > 0 && step >= maxSteps) { stopped = true; break; }
    }
  } catch (err) {
    log(t('err_training_error', { detail: err.message }));
    throw err;
  }

  if (!quiet) process.stderr.write('\n');
  const finalFile = path.join(outDir, `${modelName}.bin`);
  const { saveModelPackage } = require('./storage');
  const pkg = {
    name: modelName,
    architecture: model.architectureType,
    config: {
      architectureType: model.architectureType,
      vocabSize: data.V,
      contextWindow: cw,
      dModel: cfg.dModel,
      feedForward: cfg.feedForward,
      nLayers: model.nLayers,
      nHeads: model.nHeads,
      positionEmbedding: model.positionEmbedding,
      normalization: model.normalization,
      activation: model.activation,
      weightTying: model.weightTying,
      learningRate: lr,
    },
    tokenizer,
    _model: model,
    step,
    loss: lossEma,
    epochs,
  };
  saveModelPackage(finalFile, pkg);
  log(t('log_train_done', { path: finalFile }));
  return { model, data, step, loss: lossEma, path: finalFile };
}

module.exports = { train, validateConfig };

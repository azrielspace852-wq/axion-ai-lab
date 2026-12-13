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
  // Catatan: validasi lrScheduler/warmupSteps lanjutan (lrDecaySteps, lrDecayRate, dll.)
  // ada di blok validasi khusus di bawah (setelah scaleParams).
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
  if (cfg.scaleParams !== undefined && typeof cfg.scaleParams !== 'boolean') {
    throw new Error(prefix + ': scaleParams harus boolean.');
  }
  if (cfg.specialTokens !== undefined) {
    if (!Array.isArray(cfg.specialTokens)) {
      throw new Error(prefix + ': specialTokens harus array string.');
    }
    // vocabCap harus muat token spesial bawaan (ID 0-13) + special token kustom,
    // jika tidak token kustom diam-diam jatuh ke UNK.
    const SPECIAL_RESERVED = 14;
    if (Number.isSafeInteger(cfg.vocabCap) && cfg.vocabCap < SPECIAL_RESERVED + cfg.specialTokens.length) {
      throw new Error(prefix + ': vocabCap (' + cfg.vocabCap + ') terlalu kecil untuk ' +
        cfg.specialTokens.length + ' special token kustom; minimal ' + (SPECIAL_RESERVED + cfg.specialTokens.length) + '.');
    }
    const seen = new Set();
    for (const st of cfg.specialTokens) {
      const s = String(st == null ? '' : st);
      if (s.length === 0) throw new Error(prefix + ': specialTokens tidak boleh berisi string kosong.');
      if (seen.has(s)) throw new Error(prefix + ': specialTokens duplikat: ' + s);
      seen.add(s);
    }
  }
  if (cfg.lossOnSpecialTokens !== undefined && typeof cfg.lossOnSpecialTokens !== 'boolean') {
    throw new Error(prefix + ': lossOnSpecialTokens harus boolean.');
  }
  if (cfg.treatNewlineAsToken !== undefined && typeof cfg.treatNewlineAsToken !== 'boolean') {
    throw new Error(prefix + ': treatNewlineAsToken harus boolean.');
  }
  if (cfg.gradientAccumulationSteps !== undefined) {
    if (!Number.isSafeInteger(cfg.gradientAccumulationSteps) || cfg.gradientAccumulationSteps < 1) {
      throw new Error(prefix + ': gradientAccumulationSteps harus bilangan bulat >= 1.');
    }
  }
  if (cfg.lrScheduler !== undefined && !['constant', 'cosine', 'step'].includes(cfg.lrScheduler)) {
    throw new Error(prefix + ': lrScheduler harus "constant", "cosine", atau "step".');
  }
  if (cfg.warmupSteps !== undefined && (!Number.isSafeInteger(cfg.warmupSteps) || cfg.warmupSteps < 0)) {
    throw new Error(prefix + ': warmupSteps harus bilangan bulat non-negatif.');
  }
  if (cfg.lrDecaySteps !== undefined && (!Number.isSafeInteger(cfg.lrDecaySteps) || cfg.lrDecaySteps < 1)) {
    throw new Error(prefix + ': lrDecaySteps harus bilangan bulat >= 1.');
  }
  if (cfg.lrDecayRate !== undefined && (typeof cfg.lrDecayRate !== 'number' || cfg.lrDecayRate <= 0 || cfg.lrDecayRate > 1)) {
    throw new Error(prefix + ': lrDecayRate harus angka dalam rentang (0, 1].');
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
  const cacheKey = datasetPath + '|' + (cfg.vocabCap || 0) + '|' + (schema || 'none')
    + '|' + ((cfg.specialTokens || []).join(','))
    + '|' + (cfg.treatNewlineAsToken ? 'nl1' : 'nl0')
    + '|' + (cfg.lossOnSpecialTokens ? 'ls1' : 'ls0');
  if (tokenizerCache.has(cacheKey)) {
    return tokenizerCache.get(cacheKey);
  }

  const { Tokenizer } = require('./tokenizer');
  const tok = new Tokenizer({
    vocabCap: cfg.vocabCap || 0,
    specialTokens: cfg.specialTokens,
    newlineAsToken: cfg.treatNewlineAsToken,
    lossOnSpecialTokens: cfg.lossOnSpecialTokens,
  });
  // Pass 1: kumpulkan teks dari semua sampel (file ATAU folder) untuk vocabulary.
  const { listFiles } = require('../utils');
  const path = require('path');
  const fs = require('fs');
  const isDir = fs.statSync(datasetPath).isDirectory();
  const exts = Array.isArray(cfg.extensions) && cfg.extensions.length > 0
    ? cfg.extensions.map((e) => (typeof e === 'string' && e.startsWith('.') ? e : '.' + e)).map((e) => e.toLowerCase())
    : null; // null = tanpa filter ekstensi (mode teks bebas)
  const filePaths = isDir
    ? listFiles(datasetPath, cfg.recursive !== false) // path penuh setiap file
    : [datasetPath];
  // Kumpulkan teks untuk vocab (tanpa tokenisasi penuh korpus).
  const texts = [];
  for (const filePath of filePaths) {
    // Filter ekstensi hanya diterapkan saat scan folder (file tunggal selalu dibaca).
    if (isDir && exts && !exts.includes(path.extname(filePath).toLowerCase())) continue;
    let content;
    try { content = fs.readFileSync(filePath, 'utf-8'); } catch (_) { continue; }
    for (const line of content.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (trimmed.length === 0) continue;
      let obj;
      try { obj = JSON.parse(trimmed); } catch (_) { texts.push(trimmed); continue; }
      if (Array.isArray(obj.messages)) {
        for (const m of obj.messages) if (m.content) texts.push(m.content);
      } else {
        for (const v of Object.values(obj)) if (typeof v === 'string') texts.push(v);
      }
    }
  }
  const tokenize = require('./tokenizer').tokenize;
  for (const txt of texts) {
    const toks = tokenize(txt, { extraSpecial: tok.customSpecial, newlineAsToken: tok.newlineAsToken });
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
    const oldD = model.D;
    const oldH = model.H;
    const oldHeads = model.nHeads;
    let newCw = cfg.contextWindow || model.cw;
    let newD = cfg.dModel || model.D;
    const newH = cfg.feedForward || model.H;
    let newHeads = cfg.nHeads || model.nHeads;

    // scaleParams (default true): saat contextWindow DINAIKKAN, dModel dan nHeads
    // ikut naik otomatis (faktor akar rasio) agar kapasitas model terjaga.
    // Set "scaleParams": false di config (atau --no-scale-params saat generate
    // config) untuk mengubah contextWindow saja tanpa memperbesar model.
    const scaleParams = cfg.scaleParams !== false;
    if (scaleParams && newCw > oldCw) {
      const factor = Math.sqrt(newCw / oldCw);
      newD = Math.max(newD, Math.round(oldD * factor));
      newHeads = Math.max(newHeads, Math.round(oldHeads * factor));
      if (newD % newHeads !== 0) newD = Math.ceil(newD / newHeads) * newHeads;
      log(t('log_scale_params_applied', {
        oldCw, newCw, oldD, newD, oldHeads, newHeads,
        ratio: (newCw / oldCw).toFixed(2),
      }));
    } else if (!scaleParams && newCw !== oldCw) {
      log(t('log_scale_params_off', { oldCw, newCw }));
    }

    if (newCw !== oldCw) {
      log(t('log_warn_cw_changed', { old: oldCw, new: newCw }));
    }
    if (newD !== oldD) {
      log(t('log_warn_dmodel_changed', { old: oldD, new: newD }));
    }
    if (newH !== oldH) {
      log(t('log_warn_feedforward_changed', { old: oldH, new: newH }));
    }

    // Deteksi perubahan dimensi yang memengaruhi bentuk bobot.
    const shapeChanged = newCw !== oldCw || newD !== oldD || newH !== oldH ||
      (cfg.nLayers !== undefined && cfg.nLayers !== model.nLayers) ||
      newHeads !== oldHeads;

    if (shapeChanged) {
      // Bangun ulang model dari awal dengan dimensi baru: semua bobot DAN state
      // Adam (m/v) dijamin konsisten dengan ukuran baru. Ini menggantikan reinit
      // parsial lama yang hanya menangani context-mlp + contextWindow.
      log(t('log_reinit_weights', {
        detail: 'cw ' + oldCw + '->' + newCw + ', dModel ' + oldD + '->' + newD +
          ', feedForward ' + oldH + '->' + newH + ', heads ' + oldHeads + '->' + newHeads,
      }));
      model = createModel({
        architectureType: cfg.architectureType || model.architectureType,
        vocabSize: model.V,
        contextWindow: newCw,
        dModel: newD,
        feedForward: newH,
        nLayers: cfg.nLayers || model.nLayers,
        nHeads: newHeads,
        positionEmbedding: cfg.positionEmbedding || model.positionEmbedding,
        normalization: cfg.normalization || model.normalization,
        activation: cfg.activation || model.activation,
        weightTying: cfg.weightTying !== undefined ? !!cfg.weightTying : model.weightTying,
        learningRate: cfg.learningRate || model.lr,
        id2tok: tokenizer.id_to_token,
      });
    } else {
      // Dimensi tetap: cukup perbarui properti non-bobot.
      model.lr = cfg.learningRate || model.lr;
      model.architectureType = cfg.architectureType || model.architectureType;
      model.positionEmbedding = cfg.positionEmbedding || model.positionEmbedding;
      model.normalization = cfg.normalization || model.normalization;
      model.activation = cfg.activation || model.activation;
      model.weightTying = cfg.weightTying !== undefined ? !!cfg.weightTying : model.weightTying;
    }

    // Special tokens di mode fine-tune: hanya token yang SUDAH ada di vocab
    // base model bisa dipakai (matriks embedding berukuran model.V tidak bisa
    // diperbesar tanpa menginisialisasi ulang seluruh bobot — itu bukan
    // fine-tune). Token baru hanya diperingatkan, bukan didaftarkan.
    if (Array.isArray(cfg.specialTokens) && cfg.specialTokens.length > 0) {
      const known = cfg.specialTokens.filter((s) => tokenizer.token_to_id.has(s));
      const unknown = cfg.specialTokens.filter((s) => !tokenizer.token_to_id.has(s));
      if (known.length > 0) tokenizer.registerSpecialTokens(known);
      if (unknown.length > 0) log(t('log_warn_new_special_tokens_finetune', { list: unknown.join(', ') }));
      // Tandai flag loss jika diminta di config (tidak ada di tokenizer paket lama).
      if (cfg.lossOnSpecialTokens !== undefined) tokenizer.lossOnSpecialTokens = !!cfg.lossOnSpecialTokens;
      if (cfg.treatNewlineAsToken !== undefined) tokenizer.newlineAsToken = !!cfg.treatNewlineAsToken;
    }
    // Log special tokens / flag loss ditangani blok umum di bawah (setelah parse dataset).
    // Validasi konsistensi vocab.
    if (tokenizer.vocabSize !== pkg.config.vocabSize) {
      log(t('log_warn_vocab_mismatch', { pkg: pkg.config.vocabSize, tok: tokenizer.vocabSize }));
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
    specialTokens: cfg.specialTokens,
    newlineAsToken: cfg.treatNewlineAsToken,
    lossOnSpecialTokens: cfg.lossOnSpecialTokens,
  });

  if (!data.stream || data.stream.length === 0) {
    throw new Error(t('err_dataset_empty', { path: datasetPath }));
  }
  if (data.stream.length <= model.cw) {
    throw new Error(t('err_dataset_too_short', { tokens: data.stream.length, cw: model.cw, need: model.cw + 1 }));
  }
  if (tokenizer.customSpecial && tokenizer.customSpecial.size > 0) {
    log(t('log_special_tokens', { count: tokenizer.customSpecial.size, list: Array.from(tokenizer.customSpecial).join(', ') }));
    if (tokenizer.lossOnSpecialTokens) log(t('log_loss_on_special'));
  }
  if (tokenizer.newlineAsToken) log(t('log_newline_token'));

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
  const logEvery = Math.max(1, Math.floor(stepsPerEpoch / 10));

  // LR scheduler (Tahap 4): constant | cosine | step, dengan warmup opsional.
  const lrScheduler = cfg.lrScheduler || 'constant';
  const warmupSteps = cfg.warmupSteps || 0;
  const lrDecaySteps = cfg.lrDecaySteps || 1000;
  const lrDecayRate = cfg.lrDecayRate != null ? cfg.lrDecayRate : 0.5;
  // Gradient accumulation (Tahap 3): N batch per satu update Adam.
  const gaSteps = Math.max(1, cfg.gradientAccumulationSteps || 1);
  // LR efektif untuk optimizer step ke-n (optStep = model.t).
  const effectiveLr = (optStep) => {
    let base = lr;
    const ts = Math.max(0, optStep - warmupSteps);
    if (lrScheduler === 'cosine') {
      // Horizon dalam SATUAN UPDATE (bukan batch): saat gradient accumulation
      // aktif, jumlah update = total batch / gaSteps.
      const horizon = Math.max(1, Math.ceil(totalStepsExpected / gaSteps) - warmupSteps);
      const progress = Math.min(1, ts / horizon);
      base = lr * 0.5 * (1 + Math.cos(Math.PI * progress));
    } else if (lrScheduler === 'step') {
      base = lr * Math.pow(lrDecayRate, Math.floor(ts / lrDecaySteps));
    }
    if (warmupSteps > 0 && optStep < warmupSteps) {
      base = lr * (optStep + 1) / warmupSteps;
    }
    return base;
  };

  log(t('log_train_start', { mode: label }));
  log(t('log_architecture', {
    arch: model.architectureType,
    vocab: model.V || tokenizer.vocabSize,
    cw,
    d: model.D,
    layers: model.nLayers,
    heads: model.nHeads,
  }));
  log(t('log_params', { params: formatNumber(info.params), mem: info.estimate.toFixed(1) }));
  log(t('log_scale', { epochs, stepsPerEpoch: formatNumber(stepsPerEpoch), totalSteps: formatNumber(totalStepsExpected) }));
  if (gaSteps > 1) log(t('log_grad_accum', { steps: gaSteps, eff: gaSteps * batchSize }));
  if (lrScheduler !== 'constant' || warmupSteps > 0) log(t('log_lr_scheduler', { scheduler: lrScheduler, lr, warmup: warmupSteps }));

  let step = 0;
  let lossEma = null;
  let totalLoss = 0;
  let totalCount = 0;
  let startTime = Date.now();
  let stopped = false;
  let gaCounter = 0; // penghitung batch dalam grup gradient accumulation

  const saveCheckpoint = (tag) => {
    const pkg = {
      name: modelName,
      architecture: model.architectureType,
      config: {
        architectureType: model.architectureType,
        vocabSize: model.V || tokenizer.vocabSize,
        contextWindow: cw,
        dModel: model.D,
        feedForward: model.H,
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
        if (gaCounter === 0) model.zeroGrads(); // nol-kan gradient hanya di awal grup akumulasi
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
        gaCounter++;
        if (gaCounter >= gaSteps) {
          // Akhir grup akumulasi: satu kali update Adam dengan LR efektif dari scheduler.
          gaCounter = 0;
          model.t++;
          model.adam(effectiveLr(model.t), model.t, freeze);
        }
        // Metrik loss hanya dari batch yang punya target loss — batch tanpa
        // loss (mis. seluruh segmen user) tidak boleh menurunkan EMA/perp
        // secara artifisial.
        if (used > 0) {
          const loss = lossSum / used;
          lossEma = lossEma === null ? loss : lossEma * 0.95 + loss * 0.05;
          totalLoss += loss;
          totalCount++;
          epochLoss += loss;
          epochCount++;
        }
        const lossForLog = used > 0 ? lossSum / used : 0;
        step++;

        if (!quiet && step % logEvery === 0) {
          const emaNow = lossEma === null ? 0 : lossEma;
          const perp = Math.exp(Math.min(lossForLog, 50));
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
            loss: lossForLog.toFixed(4),
            ema: emaNow.toFixed(4),
            perp: perp.toFixed(2),
            persec: perStep.toFixed(3),
          }) + ' | ETA ' + eta(remaining) + ' ' + progressBar(step, totalStepsExpected));
        }

        if (checkpointEvery > 0 && step % checkpointEvery === 0) {
          saveCheckpoint(`step-${step}`);
        }
      }
      if (!stopped && gaCounter > 0) {
        // Flush grup parsial di akhir epoch (hanya jika tidak berhenti oleh
        // batas step) agar gradient tidak terbawa ke epoch berikutnya.
        gaCounter = 0;
        model.t++;
        model.adam(effectiveLr(model.t), model.t, freeze);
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
      vocabSize: model.V || tokenizer.vocabSize,
      contextWindow: cw,
      dModel: model.D,
      feedForward: model.H,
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

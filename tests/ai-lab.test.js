'use strict';

const { test, expect } = require('node:test');
const assert = require('node:assert');
const path = require('path');
const fs = require('fs');

const { Tokenizer } = require('../src/engine/tokenizer');
const { parseDataset } = require('../src/engine/dataset');
const { createModel } = require('../src/engine/model');
const { saveModelPackage, loadModelPackage } = require('../src/engine/storage');
const { preTrainTemplate, fineTuneTemplate } = require('../src/commands/config');

test('tokenizer encode/decode round-trip', () => {
  const tok = new Tokenizer();
  tok.getId('halo');
  tok.getId('dunia');
  const ids = tok.encode('halo dunia', true);
  assert.ok(Array.isArray(ids));
  assert.ok(ids.length > 0);
  const text = tok.decode(ids, true);
  assert.ok(typeof text === 'string');
});

test('tokenizer special tokens reserved 0-7', () => {
  const tok = new Tokenizer();
  assert.strictEqual(tok.id_to_token[0], '<pad>');
  assert.strictEqual(tok.id_to_token[1], 'Unknown');
  assert.strictEqual(tok.id_to_token[2], '<bos>');
  assert.strictEqual(tok.id_to_token[3], '<eos>');
  assert.strictEqual(tok.id_to_token[4], '<sys>');
  assert.strictEqual(tok.id_to_token[5], '<user>');
  assert.strictEqual(tok.id_to_token[6], '<asst>');
  assert.strictEqual(tok.id_to_token[7], '<end>');
});

test('model context-mlp forward produces valid probs', () => {
  const m = createModel({
    architectureType: 'context-mlp',
    vocabSize: 20,
    contextWindow: 8,
    dModel: 16,
    feedForward: 32,
    nLayers: 1,
    nHeads: 4,
    learningRate: 0.001,
  });
  const ctx = Int32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
  m.forward(ctx);
  let sum = 0;
  for (let i = 0; i < m.probs.length; i++) sum += m.probs[i];
  assert.ok(Math.abs(sum - 1) < 1e-4);
  assert.ok(m.paramCount() > 0);
});

test('model transformer forward produces valid probs', () => {
  const m = createModel({
    architectureType: 'transformer',
    vocabSize: 20,
    contextWindow: 8,
    dModel: 16,
    feedForward: 32,
    nLayers: 2,
    nHeads: 4,
    learningRate: 0.001,
  });
  const ctx = Int32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
  m.forward(ctx);
  let sum = 0;
  for (let i = 0; i < m.probs.length; i++) sum += m.probs[i];
  assert.ok(Math.abs(sum - 1) < 1e-4);
});

test('dataset parse example.jsonl', () => {
  const file = path.join(__dirname, '..', 'examples', 'example.jsonl');
  const data = parseDataset(file, { format: 'jsonl', lossOn: 'assistant' });
  assert.ok(data.recordCount > 0);
  assert.ok(data.V >= 8);
  assert.ok(data.stream.length > 0);
});

test('config templates are valid JSON with required fields', () => {
  const pre = preTrainTemplate();
  const fine = fineTuneTemplate();
  assert.strictEqual(pre.mode, 'pre-train');
  assert.strictEqual(fine.mode, 'fine-tune');
  assert.ok(fine.jsonl_example);
  for (const c of [pre, fine]) {
    for (const f of ['dataset', 'architectureType', 'vocabCap', 'contextWindow', 'dModel', 'feedForward', 'learningRate', 'batchSize', 'epochs', 'freeze']) {
      assert.ok(f in c, 'field missing: ' + f);
    }
  }
  // JSON serializable
  JSON.stringify(pre);
  JSON.stringify(fine);
});

test('model package save/load round-trip', () => {
  const m = createModel({
    architectureType: 'context-mlp',
    vocabSize: 20,
    contextWindow: 8,
    dModel: 16,
    feedForward: 32,
    nLayers: 1,
    nHeads: 4,
    learningRate: 0.001,
  });
  const tok = new Tokenizer();
  tok.getId('uji');
  const file = path.join(__dirname, '..', 'tmp', 'test-roundtrip.bin');
  const dir = path.dirname(file);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  saveModelPackage(file, {
    name: 'roundtrip',
    architecture: 'context-mlp',
    config: {
      architectureType: 'context-mlp',
      vocabSize: 20,
      contextWindow: 8,
      dModel: 16,
      feedForward: 32,
      nLayers: 1,
      nHeads: 4,
      learningRate: 0.001,
    },
    tokenizer: tok,
    _model: m,
    step: 5,
    loss: 1.25,
  });
  const pkg = loadModelPackage(file);
  assert.ok(pkg.model);
  assert.ok(pkg.config);
  assert.ok(pkg.tokenizer);
  assert.strictEqual(pkg.manifest.step, 5);
  assert.strictEqual(pkg.manifest.loss, 1.25);
  // forward after load
  const ctx = Int32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
  pkg.model.forward(ctx);
  let sum = 0;
  for (let i = 0; i < pkg.model.probs.length; i++) sum += pkg.model.probs[i];
  assert.ok(Math.abs(sum - 1) < 1e-4);
  fs.unlinkSync(file);
});

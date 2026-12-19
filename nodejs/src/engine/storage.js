'use strict';

const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const crypto = require('crypto');
const { sha256Data } = require('../utils');

// ---------- CRC32 (untuk ZIP) ----------
const crc32Table = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let j = 0; j < 8; j++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
  crc32Table[i] = c >>> 0;
}
function crc32(buf) {
  let crc = 0xFFFFFFFF;
  for (let i = 0; i < buf.length; i++) crc = crc32Table[(crc ^ buf[i]) & 0xFF] ^ (crc >>> 8);
  return (crc ^ 0xFFFFFFFF) >>> 0;
}

// ---------- Minimal ZIP writer ----------
function zipEntryHeader(name, data, compressed, crc) {
  const nameBuf = Buffer.from(name, 'utf-8');
  const method = compressed ? 8 : 0; // 8 = deflate
  const flag = 0x0008; // bit 3: data descriptor follows
  const header = Buffer.alloc(30 + nameBuf.length);
  header.writeUInt32LE(0x04034b50, 0); // signature
  header.writeUInt16LE(20, 4); // version needed
  header.writeUInt16LE(flag, 6);
  header.writeUInt16LE(method, 8);
  header.writeUInt16LE(0, 10); // mod time
  header.writeUInt16LE(0, 12); // mod date
  header.writeUInt32LE(crc, 14);
  header.writeUInt32LE(compressed.length, 18); // compressed size
  header.writeUInt32LE(data.length, 22); // uncompressed size
  header.writeUInt16LE(nameBuf.length, 26);
  header.writeUInt16LE(0, 28); // extra length
  nameBuf.copy(header, 30);
  return header;
}
function zipDataDescriptor(crc, compressed) {
  const d = Buffer.alloc(16);
  d.writeUInt32LE(0x08074b50, 0);
  d.writeUInt32LE(crc, 4);
  d.writeUInt32LE(compressed.length, 8);
  d.writeUInt32LE(dataLength(compressed), 12);
  return d;
}
function dataLength(buf) { return buf.length; }

function zipCentralHeader(name, data, compressed, crc, offset) {
  const nameBuf = Buffer.from(name, 'utf-8');
  const header = Buffer.alloc(46 + nameBuf.length);
  header.writeUInt32LE(0x02014b50, 0);
  header.writeUInt16LE(20, 4);
  header.writeUInt16LE(20, 6);
  header.writeUInt16LE(0x0008, 8);
  header.writeUInt16LE(8, 10); // method deflate
  header.writeUInt16LE(0, 12);
  header.writeUInt16LE(0, 14);
  header.writeUInt32LE(crc, 16);
  header.writeUInt32LE(compressed.length, 20);
  header.writeUInt32LE(data.length, 24);
  header.writeUInt16LE(nameBuf.length, 28);
  header.writeUInt16LE(0, 30);
  header.writeUInt16LE(0, 32);
  header.writeUInt16LE(0, 34);
  header.writeUInt16LE(0, 36);
  header.writeUInt32LE(0, 38); // internal attrs
  header.writeUInt32LE(0, 40); // external attrs
  header.writeUInt32LE(offset, 42);
  nameBuf.copy(header, 46);
  return header;
}
function zipEocd(centralSize, centralOffset, count) {
  const e = Buffer.alloc(22);
  e.writeUInt32LE(0x06054b50, 0);
  e.writeUInt16LE(0, 4);
  e.writeUInt16LE(0, 6);
  e.writeUInt16LE(count, 8);
  e.writeUInt16LE(count, 10);
  e.writeUInt32LE(centralSize, 12);
  e.writeUInt32LE(centralOffset, 16);
  e.writeUInt16LE(0, 20);
  return e;
}

function writeZip(entries, outPath) {
  // entries: [{name, data: Buffer}]
  const parts = [];
  let offset = 0;
  const central = [];
  for (const entry of entries) {
    const data = Buffer.isBuffer(entry.data) ? entry.data : Buffer.from(entry.data, 'utf-8');
    const compressed = zlib.deflateRawSync(data);
    const crc = crc32(data);
    const header = zipEntryHeader(entry.name, data, compressed, crc);
    parts.push(header);
    parts.push(compressed);
    parts.push(zipDataDescriptor(crc, compressed));
    central.push({ name: entry.name, data, compressed, crc, offset });
    offset += header.length + compressed.length + 16;
  }
  let centralOffset = offset;
  const centralBufs = [];
  for (const c of central) {
    const h = zipCentralHeader(c.name, c.data, c.compressed, c.crc, c.offset);
    centralBufs.push(h);
    offset += h.length;
  }
  const centralSize = offset - centralOffset;
  const eocd = zipEocd(centralSize, centralOffset, central.length);
  parts.push(...centralBufs, eocd);
  fs.writeFileSync(outPath, Buffer.concat(parts));
}

// ---------- Minimal ZIP reader ----------
function readZip(filePath) {
  const buf = fs.readFileSync(filePath);
  const entries = {};
  // Cari EOCD dari akhir file.
  let eocdPos = -1;
  for (let i = buf.length - 22; i >= 0; i--) {
    if (buf.readUInt32LE(i) === 0x06054b50) { eocdPos = i; break; }
  }
  if (eocdPos === -1) throw new Error('File ZIP tidak valid: EOCD tidak ditemukan.');
  const count = buf.readUInt16LE(eocdPos + 8);
  const centralSize = buf.readUInt32LE(eocdPos + 12);
  const centralOffset = buf.readUInt32LE(eocdPos + 16);
  for (let i = 0; i < count; i++) {
    const pos = centralOffset + i * 46; // approximate; header varies by name length
    // Central header: fixed 46 + nameLen
    // We need to parse sequentially.
  }
  // Parse central directory sequentially.
  let cp = centralOffset;
  for (let i = 0; i < count; i++) {
    if (buf.readUInt32LE(cp) !== 0x02014b50) throw new Error('File ZIP tidak valid: central header tidak ditemukan.');
    const nameLen = buf.readUInt16LE(cp + 28);
    const extraLen = buf.readUInt16LE(cp + 30);
    const commentLen = buf.readUInt16LE(cp + 32);
    const localHeaderOffset = buf.readUInt32LE(cp + 42);
    const name = buf.slice(cp + 46, cp + 46 + nameLen).toString('utf-8');
    cp += 46 + nameLen + extraLen + commentLen;
    // Baca local header untuk data offset.
    let lp = localHeaderOffset;
    if (buf.readUInt32LE(lp) !== 0x04034b50) throw new Error('File ZIP tidak valid: local header tidak ditemukan.');
    const lnameLen = buf.readUInt16LE(lp + 26);
    const lextraLen = buf.readUInt16LE(lp + 28);
    const dataStart = lp + 30 + lnameLen + lextraLen;
    // Data descriptor? flag bit3 di local header.
    const flag = buf.readUInt16LE(lp + 6);
    const compressedSize = buf.readUInt32LE(lp + 18);
    const method = buf.readUInt16LE(lp + 8);
    let dataEnd = dataStart + compressedSize;
    let raw = buf.slice(dataStart, dataEnd);
    if (flag & 0x0008) {
      // Data descriptor follows compressed data; find next signature or known size.
      // compressedSize di local header masih valid.
    }
    if (method === 8) raw = zlib.inflateRawSync(raw);
    entries[name] = raw;
  }
  return entries;
}

// ---------- Serialisasi bobot model ke biner (.bin) ----------
const MAGIC = Buffer.from('AILM');
const VERSION = 1;

function serializeWeights(model) {
  // Kumpulkan tensor menurut arsitektur.
  const tensors = [];
  const add = (name, arr) => {
    tensors.push({ name, data: Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength), dims: [arr.length] });
  };
  if (model.constructor.name === 'ContextMLP') {
    add('E', model.E); add('W1', model.W1); add('b1', model.b1);
    add('W2', model.W2); add('b2', model.b2);
  } else if (model.constructor.name === 'Transformer') {
    add('E', model.E);
    if (model.posEmbed && model.posEmbed.length) add('posEmbed', model.posEmbed);
    add('b2', model.b2);
    for (let i = 0; i < model.layers.length; i++) {
      const L = model.layers[i];
      add(`L${i}.Wq`, L.Wq); add(`L${i}.Wk`, L.Wk); add(`L${i}.Wv`, L.Wv); add(`L${i}.Wo`, L.Wo);
      add(`L${i}.bq`, L.bq); add(`L${i}.bk`, L.bk); add(`L${i}.bv`, L.bv); add(`L${i}.bo`, L.bo);
      add(`L${i}.W1`, L.W1); add(`L${i}.b1`, L.b1); add(`L${i}.W2`, L.W2); add(`L${i}.b2`, L.b2);
      add(`L${i}.gamma1`, L.gamma1); add(`L${i}.beta1`, L.beta1);
      add(`L${i}.gamma2`, L.gamma2); add(`L${i}.beta2`, L.beta2);
    }
  }
  // Header JSON
  const header = { version: VERSION, tensors: tensors.map((t) => ({ name: t.name, dims: t.dims })) };
  const headerBuf = Buffer.from(JSON.stringify(header), 'utf-8');
  const allData = Buffer.concat([MAGIC, Buffer.from([VERSION, 0, 0, 0]), Buffer.from([headerBuf.length & 0xff, (headerBuf.length >>> 8) & 0xff, (headerBuf.length >>> 16) & 0xff, (headerBuf.length >>> 24) & 0xff]), headerBuf]);
  const dataParts = [allData];
  for (const t of tensors) dataParts.push(t.data);
  return Buffer.concat(dataParts);
}

function deserializeWeights(model, buf) {
  let off = 0;
  const magic = buf.slice(0, 4).toString('latin1');
  if (magic !== 'AILM') throw new Error('File bobot model tidak valid (magic).');
  off = 4;
  const version = buf.readUInt32LE(off); off += 4;
  const headerLen = buf.readUInt32LE(off); off += 4;
  const header = JSON.parse(buf.slice(off, off + headerLen).toString('utf-8'));
  off += headerLen;
  const tensorByName = new Map(header.tensors.map((t, i) => [t.name, i]));
  let dataOff = off;
  for (const t of header.tensors) {
    const count = t.dims[0];
    const arr = new Float32Array(count);
    for (let i = 0; i < count; i++) arr[i] = buf.readFloatLE(dataOff + i * 4);
    dataOff += count * 4;
    setTensor(model, t.name, arr);
  }
}

function setTensor(model, name, arr) {
  const parts = name.split('.');
  const base = parts[0];
  // Validasi ukuran: tensor file harus cocok dengan alokasi model, jika tidak
  // model akan korup diam-diam (config berbeda dari saat dilatih).
  const assign = (target, key) => {
    const cur = target[key];
    if (cur instanceof Float32Array && cur.length !== arr.length) {
      throw new Error('Ukuran tensor "' + name + '" tidak cocok: model ' + cur.length + ' vs file ' + arr.length + '. Config model mungkin berbeda dari saat dilatih.');
    }
    target[key] = arr;
  };
  if (base === 'E') { assign(model, 'E'); return; }
  if (base === 'posEmbed') { assign(model, 'posEmbed'); return; }
  // Tensor top-level ContextMLP (dulu W1/b1/W2 dibuang diam-diam saat load).
  if (base === 'W1') { assign(model, 'W1'); return; }
  if (base === 'b1') { assign(model, 'b1'); return; }
  if (base === 'W2') { assign(model, 'W2'); return; }
  if (base === 'b2') { assign(model, 'b2'); return; }
  if (base.startsWith('L')) {
    // Nama layer "L0.Wq": indeks di base, field di parts[1].
    const idx = Number(base.slice(1));
    const L = model.layers && model.layers[idx];
    if (!L) return;
    const field = parts[1];
    if (field === 'Wq') assign(L, 'Wq');
    else if (field === 'Wk') assign(L, 'Wk');
    else if (field === 'Wv') assign(L, 'Wv');
    else if (field === 'Wo') assign(L, 'Wo');
    else if (field === 'bq') assign(L, 'bq');
    else if (field === 'bk') assign(L, 'bk');
    else if (field === 'bv') assign(L, 'bv');
    else if (field === 'bo') assign(L, 'bo');
    else if (field === 'W1') assign(L, 'W1');
    else if (field === 'b1') assign(L, 'b1');
    else if (field === 'W2') assign(L, 'W2');
    else if (field === 'b2') assign(L, 'b2');
    else if (field === 'gamma1') assign(L, 'gamma1');
    else if (field === 'beta1') assign(L, 'beta1');
    else if (field === 'gamma2') assign(L, 'gamma2');
    else if (field === 'beta2') assign(L, 'beta2');
  }
}

// ---------- Paket model ----------
function saveModelPackage(filePath, pkg) {
  const dir = path.dirname(filePath);
  if (dir && !fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  const entries = [];
  // config.json
  entries.push({ name: 'config.json', data: JSON.stringify(pkg.config || {}, null, 2) });
  // tokenizer.json
  entries.push({ name: 'tokenizer.json', data: JSON.stringify(pkg.tokenizer || {}, null, 2) });
  // manifest.json
  const manifest = {
    name: pkg.name || 'ai-lab-model',
    architecture: pkg.architecture || 'context-mlp',
    files: ['config.json', 'tokenizer.json', `${pkg.name || 'model'}.bin`, 'README.txt'],
    created: new Date().toISOString(),
    step: pkg.step || 0,
    loss: pkg.loss || null,
  };
  entries.push({ name: 'manifest.json', data: JSON.stringify(manifest, null, 2) });
  // README.txt
  entries.push({ name: 'README.txt', data: `AI Lab Model Package\n====================\nName: ${manifest.name}\nArchitecture: ${manifest.architecture}\nStep: ${manifest.step}\nLoss: ${manifest.loss}\nGenerated by @axion-neuralis/ai-lab\n` });
  // .bin weights
  const model = pkg._model;
  const binName = `${pkg.name || 'model'}.bin`;
  if (model) {
    entries.push({ name: binName, data: serializeWeights(model) });
  } else if (pkg.weights) {
    entries.push({ name: binName, data: Buffer.from(pkg.weights) });
  }
  const checksum = sha256Data(Buffer.concat(entries.map((e) => Buffer.from(e.data, 'utf-8'))));
  manifest.checksum = checksum;
  // rewrite manifest with checksum
  entries[entries.findIndex((e) => e.name === 'manifest.json')].data = JSON.stringify(manifest, null, 2);
  writeZip(entries, filePath);
}

function loadModelPackage(filePath) {
  const entries = readZip(filePath);
  const config = JSON.parse(entries['config.json'].toString('utf-8'));
  const tokenizerObj = JSON.parse(entries['tokenizer.json'].toString('utf-8'));
  const manifest = JSON.parse(entries['manifest.json'].toString('utf-8'));
  const { Tokenizer } = require('./tokenizer');
  const tokenizer = Tokenizer.fromJSON(tokenizerObj);
  const binName = manifest.files.find((f) => f.endsWith('.bin')) || `${manifest.name}.bin`;
  const binData = entries[binName];
  const { createModel } = require('./model');
  const model = createModel({
    architectureType: config.architectureType || 'context-mlp',
    vocabSize: config.vocabSize || tokenizer.vocabSize,
    contextWindow: config.contextWindow || 16,
    dModel: config.dModel || 64,
    feedForward: config.feedForward || 256,
    nLayers: config.nLayers || 2,
    nHeads: config.nHeads || 4,
    positionEmbedding: config.positionEmbedding || 'none',
    normalization: config.normalization || 'none',
    activation: config.activation || 'tanh',
    weightTying: !!config.weightTying,
    learningRate: config.learningRate || 0.001,
    id2tok: tokenizer.id_to_token,
  });
  deserializeWeights(model, binData);
  return { model, config, tokenizer, manifest, path: filePath };
}

module.exports = { writeZip, readZip, serializeWeights, deserializeWeights, saveModelPackage, loadModelPackage };

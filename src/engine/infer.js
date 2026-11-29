'use strict';

const { Tokenizer, BOS, EOS, SYS, USER, ASST, END } = require('./tokenizer');

// Sampling dengan temperature, top-k, top-p.
function sample(probs, temperature, topK, topP) {
  let candidates = [];
  for (let i = 0; i < probs.length; i++) {
    candidates.push({ idx: i, prob: probs[i] });
  }
  candidates.sort((a, b) => b.prob - a.prob);
  
  // Top-k
  if (topK > 0 && topK < candidates.length) {
    candidates = candidates.slice(0, topK);
  }
  
  // Top-p (nucleus sampling)
  if (topP > 0 && topP < 1) {
    let cumsum = 0;
    const filtered = [];
    for (const c of candidates) {
      cumsum += c.prob;
      filtered.push(c);
      if (cumsum >= topP) break;
    }
    candidates = filtered;
  }
  
  // Renormalisasi
  let sum = 0;
  for (const c of candidates) sum += c.prob;
  if (sum === 0) return candidates[0]?.idx || 0;
  for (const c of candidates) c.prob /= sum;
  
  // Temperature sampling
  if (!temperature || temperature <= 0) {
    // argmax
    let best = candidates[0];
    for (const c of candidates) if (c.prob > best.prob) best = c;
    return best.idx;
  }
  
  // Apply temperature
  let max = -Infinity;
  for (const c of candidates) {
    const v = Math.log(Math.max(c.prob, 1e-12)) / temperature;
    c.logit = v;
    if (v > max) max = v;
  }
  sum = 0;
  for (const c of candidates) { c.scaled = Math.exp(c.logit - max); sum += c.scaled; }
  const inv = 1 / (sum || 1);
  for (const c of candidates) c.scaled *= inv;
  
  // Inverse transform sampling
  const r = Math.random();
  let acc = 0;
  for (const c of candidates) {
    acc += c.scaled;
    if (r <= acc) return c.idx;
  }
  return candidates[candidates.length - 1].idx;
}

class Inferensi {
  constructor({ model, tokenizer }) {
    this.model = model;
    this.tokenizer = tokenizer;
  }

  generate(prompt, options = {}) {
    const temperature = options.temperature || 0.8;
    const maxTokens = options.maxTokens || 64;
    const topK = options.topK || 0;
    const topP = options.topP || 0;
    const stopSeq = options.stopSeq || [];
    const tok = this.tokenizer;
    const model = this.model;
    const cw = model.cw;

    const ids = tok.encode(prompt, true); // [bos] ... [eos]
    const outIds = [];
    let ctx = ids.slice(Math.max(0, ids.length - cw)); // window terakhir
    for (let step = 0; step < maxTokens; step++) {
      const window = ctx.slice(-cw);
      while (window.length < cw) window.unshift(0);
      const ctxArr = new Int32Array(window);
      model.ctx = ctxArr;
      model.forward(ctxArr);
      const next = sample(model.probs, temperature, topK, topP);
      const nextTok = tok.id_to_token[next];
      if (nextTok === '<eos>' || nextTok === '<end>') break;
      outIds.push(next);
      ctx.push(next);
      // Check stop sequences
      const decoded = tok.decode(outIds, true);
      let shouldStop = false;
      for (const stop of stopSeq) {
        if (decoded.endsWith(stop)) { shouldStop = true; break; }
      }
      if (shouldStop) break;
      if (ctx.length > cw * 2) ctx = ctx.slice(-cw * 2);
    }
    return tok.decode(outIds, true);
  }

  chat(prompt, options = {}) {
    const tok = this.tokenizer;
    let full = '';
    full += '<bos> <user> ' + prompt + ' <end> <asst>';
    return this.generate(full, options);
  }
}

module.exports = { Inferensi, sample };

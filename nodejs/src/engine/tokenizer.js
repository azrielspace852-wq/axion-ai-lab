'use strict';

// Tokenizer yang diport dari AI Lab asli.
// Token spesial (ID 0-7 dicadangkan untuk sistem/role, kompatibel dengan model v1 dan v2).
const PAD = 0;
const UNK = 1;
const BOS = 2;
const EOS = 3;
const SYS = 4;
const USER = 5;
const ASST = 6;
const END = 7;
// Tag role untuk format dataset <|role|> konten <|/role|> (ID 8-13, tidak ikut dalam loss).
const TAG_SYSTEM_OPEN = 8;
const TAG_SYSTEM_CLOSE = 9;
const TAG_USER_OPEN = 10;
const TAG_USER_CLOSE = 11;
const TAG_ASSISTANT_OPEN = 12;
const TAG_ASSISTANT_CLOSE = 13;
const SPECIAL_COUNT = 14;

const ROLE_SPECIAL_TOKENS = ['<sys>', '<user>', '<asst>', '<end>'];
const ROLE_TAG_TOKENS = ['<|system|>', '<|/system|>', '<|user|>', '<|/user|>', '<|assistant|>', '<|/assistant|>'];
const SPECIAL_TOKEN_IDS = new Map([
  ['<pad>', PAD],
  ['Unknown', UNK],
  ['<bos>', BOS],
  ['<eos>', EOS],
  ['<sys>', SYS],
  ['<user>', USER],
  ['<asst>', ASST],
  ['<end>', END],
  ['<|system|>', TAG_SYSTEM_OPEN],
  ['<|/system|>', TAG_SYSTEM_CLOSE],
  ['<|user|>', TAG_USER_OPEN],
  ['<|/user|>', TAG_USER_CLOSE],
  ['<|assistant|>', TAG_ASSISTANT_OPEN],
  ['<|/assistant|>', TAG_ASSISTANT_CLOSE],
]);
const SPECIAL_TOKENS = Array.from(SPECIAL_TOKEN_IDS.keys());

// Regex Unicode-aware: kata/tanda gabung, run angka, dan non-whitespace punctuation/symbol.
let TOKEN_RE;
try {
  TOKEN_RE = new RegExp('\\p{L}[\\p{L}\\p{M}]*|\\p{N}+|[^\\s]', 'gu');
} catch (_) {
  // Fallback untuk environment tua: karakter non-Latin tetap dapat dihitung.
  TOKEN_RE = /[A-Za-zÀ-ÿ]+|[0-9]+|[^\sA-Za-zÀ-ÿ0-9]/g;
}

// Varian regex dengan newline sebagai token tersendiri (treatNewlineAsToken).
let TOKEN_RE_NL;
try {
  TOKEN_RE_NL = new RegExp('\\p{L}[\\p{L}\\p{M}]*|\\p{N}+|\\n|[^\\s]', 'gu');
} catch (_) {
  TOKEN_RE_NL = /[A-Za-zÀ-ÿ]+|[0-9]+|\n|[^\sA-Za-zÀ-ÿ0-9]/g;
}

// Opsi (opsional): { extraSpecial: Set<string> token spesial kustom, newlineAsToken: boolean }.
function tokenize(text, opts = {}) {
  const source = String(text == null ? '' : text);
  const extra = opts && opts.extraSpecial && typeof opts.extraSpecial[Symbol.iterator] === 'function'
    ? Array.from(opts.extraSpecial) : [];
  const re = opts && opts.newlineAsToken ? TOKEN_RE_NL : TOKEN_RE;
  const out = [];
  let cursor = 0;
  while (cursor < source.length) {
    let nextIndex = -1;
    let nextToken = '';
    for (const special of SPECIAL_TOKENS) {
      const index = source.indexOf(special, cursor);
      if (index !== -1 && (nextIndex === -1 || index < nextIndex)) {
        nextIndex = index;
        nextToken = special;
      }
    }
    for (const special of extra) {
      if (!special) continue;
      const index = source.indexOf(special, cursor);
      if (index !== -1 && (nextIndex === -1 || index < nextIndex || (index === nextIndex && special.length > nextToken.length))) {
        nextIndex = index;
        nextToken = special;
      }
    }
    if (nextIndex === -1) {
      const tail = source.slice(cursor).match(re);
      if (tail) out.push(...tail);
      break;
    }
    if (nextIndex > cursor) {
      const ordinary = source.slice(cursor, nextIndex).match(re);
      if (ordinary) out.push(...ordinary);
    }
    out.push(nextToken);
    cursor = nextIndex + nextToken.length;
  }
  return out;
}

function detokenize(tokens) {
  let out = '';
  const noSpaceBefore = /^[,.!?;:)\]%…»”’']+$/;
  const noSpaceAfter = /^[(\[«“‘']+$/;
  let prevOpen = false;
  let afterNewline = false;
  for (const t of tokens) {
    if (t === '\n') {
      // Token newline: keluarkan apa adanya, tanpa spasi di sekelilingnya.
      out += '\n';
      prevOpen = false;
      afterNewline = true;
      continue;
    }
    if (SPECIAL_TOKEN_IDS.has(t)) continue;
    if (out === '') {
      out = t;
      prevOpen = noSpaceAfter.test(t);
      continue;
    }
    if (afterNewline) {
      // Token pertama setelah newline tidak perlu spasi penghubung.
      out += t;
      afterNewline = false;
      prevOpen = noSpaceAfter.test(t);
      continue;
    }
    if (noSpaceBefore.test(t)) {
      out += t;
    } else if (prevOpen) {
      out += t;
    } else {
      out += ' ' + t;
    }
    prevOpen = noSpaceAfter.test(t);
  }
  return out;
}

class Tokenizer {
  constructor(options = {}) {
    this.options = options;
    // id_to_token: ID -> string token. Dimulai dengan token spesial 0-7.
    this.id_to_token = [
      '<pad>', 'Unknown', '<bos>', '<eos>', '<sys>', '<user>', '<asst>', '<end>'
    ];
    // token_to_id: string token -> ID.
    this.token_to_id = new Map(SPECIAL_TOKEN_IDS);
    this.nextId = SPECIAL_COUNT;
    this.vocabCap = options.vocabCap || 0; // 0 = tanpa batas
    this.frozen = false;
    // Token spesial kustom yang didaftarkan pengguna (ID lanjutan setelah 0-13).
    this.customSpecial = new Set();
    // Opsi: newline dihitung sebagai token tersendiri (default false agar kompatibel model lama).
    this.newlineAsToken = !!options.newlineAsToken;
    // Opsi: token spesial kustom dihitung dalam loss (default false).
    this.lossOnSpecialTokens = !!options.lossOnSpecialTokens;
    if (Array.isArray(options.specialTokens)) {
      this.registerSpecialTokens(options.specialTokens);
    }
  }

  // Daftarkan token spesial kustom. Kosong, duplikat, dan yang bentrok dengan token bawaan diabaikan.
  registerSpecialTokens(list) {
    for (const tok of list) {
      const s = String(tok == null ? '' : tok);
      if (s.length === 0) continue;
      if (SPECIAL_TOKEN_IDS.has(s)) continue; // sudah token bawaan
      if (this.customSpecial.has(s)) continue;
      this.customSpecial.add(s);
      this.getId(s, true);
    }
  }

  // Apakah ID merujuk token spesial kustom (bukan bawaan).
  isCustomSpecialId(id) {
    const tok = this.id_to_token[id];
    return tok != null && this.customSpecial.has(tok);
  }

  // Apakah token adalah token spesial (bawaan atau kustom).
  isSpecial(token) {
    return SPECIAL_TOKEN_IDS.has(token) || this.customSpecial.has(token);
  }

  // Dapatkan ID token, buat baru jika diperlukan dan tokenizer belum frozen.
  getId(token, create = true) {
    if (this.token_to_id.has(token)) return this.token_to_id.get(token);
    if (!create) return UNK;
    if (this.frozen) return UNK;
    if (this.vocabCap > 0 && this.nextId >= this.vocabCap) return UNK;
    const id = this.nextId++;
    this.id_to_token[id] = token;
    this.token_to_id.set(token, id);
    return id;
  }

  // Enkan teks menjadi array ID token.
  encode(text, addSpecial = true) {
    const tokens = tokenize(text, { extraSpecial: this.customSpecial, newlineAsToken: this.newlineAsToken });
    const ids = [];
    if (addSpecial) ids.push(BOS);
    for (const tok of tokens) ids.push(this.getId(tok, true));
    if (addSpecial) ids.push(EOS);
    return ids;
  }

  // Enkan array string token menjadi ID.
  encodeTokens(tokens, addSpecial = true) {
    const ids = [];
    if (addSpecial) ids.push(BOS);
    for (const tok of tokens) ids.push(this.getId(tok, true));
    if (addSpecial) ids.push(EOS);
    return ids;
  }

  // Dekode array ID token menjadi teks.
  decode(ids, skipSpecial = true) {
    const tokens = [];
    for (const id of ids) {
      const tok = this.id_to_token[id];
      if (tok == null) continue;
      if (skipSpecial && this.isSpecial(tok)) continue;
      tokens.push(tok);
    }
    return detokenize(tokens);
  }

  // Ukuran vocabulary saat ini.
  get vocabSize() {
    return this.id_to_token.length;
  }

  // Bekukan vocabulary (tidak boleh menambah token baru saat inferensi/fine-tune).
  freeze() {
    this.frozen = true;
  }

  unfreeze() {
    this.frozen = false;
  }

  // Simpan ke objek JSON (untuk tokenizer.json dalam paket model).
  toJSON() {
    return {
      vocabCap: this.vocabCap,
      frozen: this.frozen,
      id_to_token: this.id_to_token,
      // token_to_id disimpan sebagai array [token, id] untuk kompatibilitas JSON.
      token_to_id: Array.from(this.token_to_id.entries()),
      nextId: this.nextId,
      customSpecial: Array.from(this.customSpecial),
      newlineAsToken: this.newlineAsToken,
      lossOnSpecialTokens: this.lossOnSpecialTokens,
    };
  }

  // Muat dari objek JSON.
  static fromJSON(obj) {
    const tok = new Tokenizer({ vocabCap: obj.vocabCap || 0 });
    tok.id_to_token = Array.isArray(obj.id_to_token) ? obj.id_to_token : [
      '<pad>', 'Unknown', '<bos>', '<eos>', '<sys>', '<user>', '<asst>', '<end>'
    ];
    tok.token_to_id = new Map();
    if (Array.isArray(obj.token_to_id)) {
      for (const [token, id] of obj.token_to_id) {
        tok.token_to_id.set(token, id);
      }
    } else if (obj.token_to_id && typeof obj.token_to_id === 'object') {
      for (const [token, id] of Object.entries(obj.token_to_id)) {
        tok.token_to_id.set(token, Number(id));
      }
    }
    tok.nextId = obj.nextId != null ? obj.nextId : tok.id_to_token.length;
    tok.frozen = !!obj.frozen;
    tok.customSpecial = new Set(Array.isArray(obj.customSpecial) ? obj.customSpecial : []);
    tok.newlineAsToken = !!obj.newlineAsToken;
    tok.lossOnSpecialTokens = !!obj.lossOnSpecialTokens;
    return tok;
  }

  // Muat dari file tokenizer.json.
  static load(filePath) {
    const fs = require('fs');
    const obj = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    return Tokenizer.fromJSON(obj);
  }

  // Simpan ke file.
  save(filePath) {
    const fs = require('fs');
    fs.writeFileSync(filePath, JSON.stringify(this.toJSON(), null, 2) + '\n', 'utf-8');
  }
}

module.exports = { Tokenizer, PAD, UNK, BOS, EOS, SYS, USER, ASST, END, TAG_SYSTEM_OPEN, TAG_SYSTEM_CLOSE, TAG_USER_OPEN, TAG_USER_CLOSE, TAG_ASSISTANT_OPEN, TAG_ASSISTANT_CLOSE, SPECIAL_COUNT, tokenize, detokenize };

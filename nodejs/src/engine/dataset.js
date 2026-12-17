'use strict';

const fs = require('fs');
const path = require('path');
const { Tokenizer, BOS, EOS, SYS, USER, ASST, END, TAG_SYSTEM_OPEN, TAG_SYSTEM_CLOSE, TAG_USER_OPEN, TAG_USER_CLOSE, TAG_ASSISTANT_OPEN, TAG_ASSISTANT_CLOSE } = require('./tokenizer');

const ROLE_MAP = {
  system: SYS,
  user: USER,
  assistant: ASST,
};

// Pemetaan role ke tag pembuka/penutup untuk format <|role|> konten <|/role|>.
// Tag tidak ikut dievaluasi dalam loss (mask = 0).
const ROLE_TAGS = {
  system: { open: TAG_SYSTEM_OPEN, close: TAG_SYSTEM_CLOSE },
  user: { open: TAG_USER_OPEN, close: TAG_USER_CLOSE },
  assistant: { open: TAG_ASSISTANT_OPEN, close: TAG_ASSISTANT_CLOSE },
};

// Marker kustom di dalam string content: $.s=system, $.u=user, $.a=assistant.
// Marker ini tidak bergantung pada nama field — bisa ada di mana saja dalam nilai string.
const MARKER_PATTERN = /\$\.[sua]/g;

// Deteksi apakah objek JSONL mengandung marker kustom di dalam string ($.s, $.u, $.a).
function hasCustomMarkers(obj) {
  if (obj == null || typeof obj !== 'object') return false;
  for (const v of Object.values(obj)) {
    if (typeof v === 'string' && MARKER_PATTERN.test(v)) return true;
    if (Array.isArray(v)) {
      MARKER_PATTERN.lastIndex = 0;
      for (const item of v) {
        if (typeof item === 'string' && MARKER_PATTERN.test(item)) return true;
      }
    }
  }
  return false;
}

// Ekstrak marker dari string content.
// Mengembalikan array {role, content} berdasarkan urutan marker dalam string.
// Contoh: "$.u halo $.a balas" → [{role:'user', content:'halo'}, {role:'assistant', content:'balas'}]
function extractMarkersFromString(str) {
  const markers = [];
  const parts = str.split(/(\$\.[sua]\s*)/);
  
  let currentRole = null;
  let currentContent = '';
  
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    const markerMatch = part.match(/^\$\.([sua])\s*$/);
    
    if (markerMatch) {
      // Simpan content sebelumnya jika ada role aktif
      if (currentRole && currentContent.trim().length > 0) {
        markers.push({ role: currentRole, content: currentContent.trim() });
      }
      currentRole = markerMatch[1] === 's' ? 'system' : markerMatch[1] === 'u' ? 'user' : 'assistant';
      currentContent = '';
    } else {
      if (currentContent.length > 0 || part.trim().length > 0) {
        currentContent += part;
      }
    }
  }
  
  // Simpan content terakhir
  if (currentRole && currentContent.trim().length > 0) {
    markers.push({ role: currentRole, content: currentContent.trim() });
  }
  
  return markers;
}

// Bangun messages dari marker kustom di dalam string content.
// Tidak bergantung pada nama field — marker di dalam string menentukan role.
function buildMessagesFromMarkers(obj) {
  const messages = [];
  
  for (const v of Object.values(obj)) {
    if (typeof v === 'string') {
      const found = extractMarkersFromString(v);
      for (const m of found) {
        messages.push({ role: m.role, content: m.content });
      }
    } else if (Array.isArray(v)) {
      for (const item of v) {
        if (typeof item === 'string') {
          const found = extractMarkersFromString(item);
          for (const m of found) {
            messages.push({ role: m.role, content: m.content });
          }
        }
      }
    }
  }
  
  return messages;
}

// Deteksi format file dari ekstensi dan konten.
function detectFormat(filePath, firstLine) {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.jsonl') return 'jsonl';
  if (ext === '.csv') return 'csv';
  if (ext === '.xml') return 'xml';
  if (ext === '.txt' || ext === '.md') return 'text';
  const fl = (firstLine || '').trim();
  if (fl.startsWith('{') || fl.startsWith('[')) return 'jsonl';
  if (fl.startsWith('<')) return 'xml';
  if (fl.includes(',')) return 'csv';
  return 'text';
}

// Parsing CSV sederhana (mengakui kutipan double quote).
function parseCsvLine(line) {
  const fields = [];
  let i = 0;
  const len = line.length;
  while (i <= len) {
    if (i === len) {
      fields.push('');
      break;
    }
    if (line[i] === '"') {
      i++;
      let field = '';
      while (i < len) {
        if (line[i] === '"') {
          if (i + 1 < len && line[i + 1] === '"') {
            field += '"';
            i += 2;
          } else {
            i++;
            break;
          }
        } else {
          field += line[i];
          i++;
        }
      }
      // skip koma pemisah
      if (i < len && line[i] === ',') i++;
      fields.push(field);
    } else {
      const end = line.indexOf(',', i);
      if (end === -1) {
        fields.push(line.slice(i));
        break;
      }
      fields.push(line.slice(i, end));
      i = end + 1;
    }
  }
  return fields;
}

function parseCsv(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length === 0) return { headers: [], rows: [] };
  const headers = parseCsvLine(lines[0]).map((h) => h.trim());
  const rows = [];
  for (let r = 1; r < lines.length; r++) {
    const values = parseCsvLine(lines[r]);
    const obj = {};
    for (let h = 0; h < headers.length; h++) {
      obj[headers[h]] = values[h] == null ? '' : values[h];
    }
    rows.push(obj);
  }
  return { headers, rows };
}

// Parsing XML sederhana untuk daftar record <record>...</record> atau baris baris.
function parseXml(text) {
  const records = [];
  const recordRegex = /<record\b[^>]*>([\s\S]*?)<\/record>/gi;
  let m;
  while ((m = recordRegex.exec(text)) !== null) {
    const inner = m[1];
    const obj = {};
    const fieldRegex = /<([a-zA-Z_][a-zA-Z0-9_-]*)\b[^>]*>([\s\S]*?)<\/\1>/g;
    let fm;
    while ((fm = fieldRegex.exec(inner)) !== null) {
      obj[fm[1]] = fm[2];
    }
    if (Object.keys(obj).length > 0) records.push(obj);
  }
  return records;
}

// Enkan satu percakapan role-aware ke stream token + loss mask.
function encodeConversation(messages, tokenizer, lossOn) {
  const stream = [];
  const mask = [];
  const push = (tokens, isLoss) => {
    for (const t of tokens) {
      stream.push(t);
      mask.push(isLoss ? 1 : 0);
    }
  };
  push([BOS], 0);
  for (const turn of messages) {
    const role = String(turn.role || 'user').toLowerCase();
    const content = String(turn.content || turn.text || '');
    const tags = ROLE_TAGS[role];
    if (tags) {
      // Tag pembuka (tidak ikut loss)
      push([tags.open], 0);
      // Konten — loss tergantung mode
      const contentTokens = tokenizer.encode(content, false);
      const isAssistant = role === 'assistant';
      let loss = 0;
      if (lossOn === 'all') {
        loss = 1; // semua konten dihitung dalam loss
      } else if (lossOn === 'assistant') {
        loss = isAssistant ? 1 : 0; // hanya assistant
      }
      push(contentTokens, loss);
      // Tag penutup (tidak ikut loss)
      push([tags.close], 0);
    } else {
      // role tidak dikenal → treat sebagai user
      push([TAG_USER_OPEN], 0);
      const contentTokens = tokenizer.encode(content, false);
      const loss = lossOn === 'all' ? 1 : 0;
      push(contentTokens, loss);
      push([TAG_USER_CLOSE], 0);
    }
  }
  push([EOS], 0);
  // Opsi lossOnSpecialTokens: token spesial kustom ikut dihitung dalam loss.
  if (tokenizer.lossOnSpecialTokens) {
    for (let i = 0; i < stream.length; i++) {
      if (tokenizer.isCustomSpecialId(stream[i])) mask[i] = 1;
    }
  }
  return { stream, mask };
}

// Enkan teks biasa (semua token dihitung dalam loss).
function encodePlainText(text, tokenizer) {
  const stream = [BOS];
  const mask = [0];
  const tokens = tokenizer.encode(text, false);
  for (const t of tokens) {
    stream.push(t);
    mask.push(1);
  }
  stream.push(EOS);
  mask.push(0);
  return { stream, mask };
}

// Deteksi apakah objek baris adalah percakapan role-aware (termasuk custom markers).
function isRoleAware(obj) {
  if (Array.isArray(obj.messages) && obj.messages.length > 0) return true;
  if (obj.prompt || obj.question || obj.instruction) return true;
  if (hasCustomMarkers(obj)) return true;
  return false;
}

// Enkan satu objek baris JSONL ke stream + mask.
function encodeJsonlRecord(obj, tokenizer, schema, lossOn) {
  // Jika ada skema mapping, terapkan mapping terlebih dahulu.
  let source = obj;
  if (schema) {
    source = applySchema(obj, schema);
  }
  // Custom markers ($.s, $.u, $.a) memiliki prioritas tertinggi.
  if (hasCustomMarkers(source)) {
    const messages = buildMessagesFromMarkers(source);
    return encodeConversation(messages, tokenizer, lossOn);
  }
  if (isRoleAware(source)) {
    const messages = source.messages || buildMessagesFromPairs(source);
    return encodeConversation(messages, tokenizer, lossOn);
  }
  // Teks bebas: gabungkan semua nilai string sebagai satu dokumen.
  const parts = [];
  for (const v of Object.values(source)) {
    if (typeof v === 'string' && v.length > 0) parts.push(v);
    else if (v != null) parts.push(String(v));
  }
  return encodePlainText(parts.join('\n'), tokenizer);
}

// Bangun messages dari pasangan prompt/response dll.
// Jika ada marker kustom ($.s, $.u, $.a) di dalam string, gunakan marker tersebut.
function buildMessagesFromPairs(obj) {
  // Jika ada marker kustom di dalam string, prioritas ke buildMessagesFromMarkers.
  if (hasCustomMarkers(obj)) return buildMessagesFromMarkers(obj);
  const messages = [];
  const sys = obj.system || obj.instruction;
  if (sys) messages.push({ role: 'system', content: String(sys) });
  const userParts = [];
  if (obj.prompt) userParts.push(String(obj.prompt));
  if (obj.question) userParts.push(String(obj.question));
  if (obj.instruction && !sys) userParts.push(String(obj.instruction));
  if (obj.input) userParts.push(String(obj.input));
  if (userParts.length > 0) messages.push({ role: 'user', content: userParts.join(' ') });
  const assistant = obj.response || obj.answer || obj.output;
  if (assistant) messages.push({ role: 'assistant', content: String(assistant) });
  if (messages.length === 0) {
    messages.push({ role: 'user', content: JSON.stringify(obj) });
  }
  return messages;
}

// Terapkan skema mapping (sederhana: records path dan turns dengan role const + text path).
function applySchema(obj, schema) {
  // schema: { records: '$.data[*]', turns: [{ role:{const:'user'}, text:'$.q' }, ...] }
  // Di sini kita hanya menangani objek tunggal yang sudah diekstrak record-nya; records diehandle di parseDataset.
  const turns = schema.turns || [];
  const messages = [];
  for (const turn of turns) {
    let role = 'user';
    if (turn.role && turn.role.const) role = String(turn.role.const).toLowerCase();
    let text = '';
    if (turn.text) {
      text = resolvePath(obj, turn.text) || '';
    }
    messages.push({ role, content: String(text) });
  }
  return { messages };
}

// Resolve path sederhana $.a.b atau [n].
function resolvePath(obj, expr) {
  if (obj == null) return undefined;
  let e = String(expr);
  if (e.startsWith('$.')) e = e.slice(2);
  const parts = e.split(/[.\[\]]/).filter((p) => p.length > 0);
  let cur = obj;
  for (const p of parts) {
    if (cur == null) return undefined;
    if (typeof p === 'number' || !isNaN(Number(p))) {
      if (!Array.isArray(cur)) return undefined;
      cur = cur[Number(p)];
    } else {
      cur = cur[p];
    }
  }
  return cur;
}

// Ekstrak record-array dari objek JSONL berdasarkan schema.records.
function extractRecords(obj, schema) {
  if (!schema || !schema.records) return [obj];
  const expr = String(schema.records);
  // Hanya mendukung $.data[*] atau $.data
  if (expr === '$.data[*]' || expr === '$.data') {
    return Array.isArray(obj.data) ? obj.data : [];
  }
  if (expr === '$') return [obj];
  // Coba resolve langsung
  const resolved = resolvePath(obj, expr);
  return Array.isArray(resolved) ? resolved : resolved == null ? [] : [resolved];
}

// Ekstensi file biner/media yang tidak boleh diproses tanpa multimodal.
const BINARY_EXTENSIONS = new Set([
  '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff', '.ico', '.svg',
  '.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac',
  '.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv',
  '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
  '.zip', '.tar', '.gz', '.rar', '.7z',
  '.bin', '.exe', '.dll', '.so', '.dylib',
  '.pyc', '.class', '.o', '.obj',
  '.db', '.sqlite', '.sqlite3',
  '.pt', '.pth', '.onnx', '.pb', '.h5', '.hdf5',
  '.parquet', '.avro', '.orc',
  '.ttf', '.otf', '.woff', '.woff2',
]);

function isBinaryFile(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  return BINARY_EXTENSIONS.has(ext);
}

function collectFiles(inputPath, options = {}) {
  const recursive = options.recursive !== false;
  const extensions = options.extensions || null;
  const stats = fs.statSync(inputPath);
  if (stats.isFile()) {
    return [inputPath];
  }
  // Diretori: baca rekursif
  const files = [];
  function walk(dir) {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (recursive) walk(full);
      } else if (entry.isFile()) {
        if (!extensions || extensions.some(e => full.toLowerCase().endsWith(e.toLowerCase()))) {
          files.push(full);
        }
      }
    }
  }
  walk(inputPath);
  return files.sort();
}

// Baca seluruh file teks.
function readTextFile(filePath) {
  return fs.readFileSync(filePath, 'utf-8');
}

// Parsing dataset lengkap.
// Opsi: { format, schema, lossOn: 'assistant'|'all', vocabCap, tokenizer, multimodal, recursive, extensions }
// Hasil: { stream: Int32Array, lossMask: Uint8Array, V, format, roleAware, recordCount, badLines, tokenizer, files }
function parseDataset(inputPath, options = {}) {
  const multimodal = options.multimodal || false;
  const files = collectFiles(inputPath, { recursive: options.recursive, extensions: options.extensions });
  
  if (files.length === 0) {
    throw new Error('Tidak ada file yang ditemukan di: ' + inputPath);
  }
  
  // Cek file biner
  const binaryFiles = files.filter(f => isBinaryFile(f));
  if (binaryFiles.length > 0 && !multimodal) {
    throw new Error('Ditemukan file biner/media: ' + binaryFiles.slice(0,5).join(', ') + (binaryFiles.length > 5 ? '...' : '') + '. Aktifkan multimodal: true di konfigurasi untuk melatih dengan data multimodal.');
  }
  
  const lossOn = options.lossOn || 'assistant';
  const tokenizer = options.tokenizer || new Tokenizer({ vocabCap: options.vocabCap || 0, specialTokens: options.specialTokens, newlineAsToken: options.newlineAsToken, lossOnSpecialTokens: options.lossOnSpecialTokens });
  
  const stream = [];
  const mask = [];
  let recordCount = 0;
  let badLines = 0;
  let roleAware = false;
  let totalFiles = files.length;
  
  for (const filePath of files) {
    const format = options.format || detectFormat(filePath);
    const text = readTextFile(filePath);
    
    if (format === 'jsonl') {
      const lines = text.split(/\r?\n/);
      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed.length === 0) continue;
        let obj;
        try {
          obj = JSON.parse(trimmed);
        } catch (_) {
          badLines++;
          continue;
        }
        recordCount++;
        const records = extractRecords(obj, options.schema);
        for (const rec of records) {
          if (rec == null || typeof rec !== 'object') continue;
          if (isRoleAware(rec)) roleAware = true;
          const enc = encodeJsonlRecord(rec, tokenizer, options.schema, lossOn);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      }
    } else if (format === 'csv') {
      const { rows } = parseCsv(text);
      for (const row of rows) {
        recordCount++;
        if (isRoleAware(row)) roleAware = true;
        const enc = encodeJsonlRecord(row, tokenizer, options.schema, lossOn);
        for (let i = 0; i < enc.stream.length; i++) {
          stream.push(enc.stream[i]);
          mask.push(enc.mask[i]);
        }
      }
    } else if (format === 'xml') {
      const records = parseXml(text);
      for (const rec of records) {
        recordCount++;
        if (isRoleAware(rec)) roleAware = true;
        const enc = encodeJsonlRecord(rec, tokenizer, options.schema, lossOn);
        for (let i = 0; i < enc.stream.length; i++) {
          stream.push(enc.stream[i]);
          mask.push(enc.mask[i]);
        }
      }
    } else {
      // Teks bebas: setiap baris non-kosong adalah satu dokumen.
      const lines = text.split(/\r?\n/);
      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed.length === 0) continue;
        recordCount++;
        const enc = encodePlainText(trimmed, tokenizer);
        for (let i = 0; i < enc.stream.length; i++) {
          stream.push(enc.stream[i]);
          mask.push(enc.mask[i]);
        }
      }
    }
  }
  
  // Pastikan ada setidaknya token spesial agar V >= 4.
  if (tokenizer.vocabSize < 4) {
    // Tokenizer sudah memiliki 8 token spesial, jadi selalu >= 8.
  }
  
  return {
    stream: Int32Array.from(stream),
    lossMask: Uint8Array.from(mask),
    V: tokenizer.vocabSize,
    format: files.length === 1 ? (options.format || detectFormat(files[0])) : 'mixed',
    roleAware,
    recordCount,
    badLines,
    tokenizer,
    files,
    totalFiles,
};
}
 
// Buat iterator batch untuk pelatihan streaming.
// Setiap batch: { inputs: Int32Array[] (batchSize x cw), targets: Int32Array (batchSize), lossMask: Uint8Array (batchSize) }
function* batchIterator(stream, lossMask, cw, batchSize, shuffle = false, seed = 1) {
  const n = stream.length;
  if (n <= cw) return;
  const maxIndex = n - 1; // target indeks [cw .. n-1]
  const indices = [];
  for (let i = cw; i <= maxIndex; i++) indices.push(i);
  if (shuffle) {
    // Fisher-Yates dengan srandom sederhana.
    let s = seed;
    const srandom = () => {
      s = (s * 16807 + 0) % 2147483647;
      return s / 2147483647;
    };
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(srandom() * (i + 1));
      const tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
    }
  }
  for (let start = 0; start < indices.length; start += batchSize) {
    const batch = indices.slice(start, start + batchSize);
    const inputs = new Int32Array(batch.length * cw);
    const targets = new Int32Array(batch.length);
    const lmask = new Uint8Array(batch.length);
    for (let b = 0; b < batch.length; b++) {
      const i = batch[b];
      for (let j = 0; j < cw; j++) {
        inputs[b * cw + j] = stream[i - cw + j];
      }
      targets[b] = stream[i];
      lmask[b] = lossMask[i];
    }
    yield { inputs, targets, lossMask: lmask, count: batch.length };
  }
}

// Estimasi jumlah token.
function estimateTokens(stream) {
  return stream.length;
}

// Streaming parse untuk file besar (>100MB).
// Mengembalikan async generator yang yield { stream: Int32Array, lossMask: Uint8Array, done: boolean }.
async function* parseDatasetStreaming(inputPath, options = {}) {
  const multimodal = options.multimodal || false;
  const files = collectFiles(inputPath, { recursive: options.recursive, extensions: options.extensions });
  
  if (files.length === 0) {
    throw new Error('Tidak ada file yang ditemukan di: ' + inputPath);
  }
  
  const binaryFiles = files.filter(f => isBinaryFile(f));
  if (binaryFiles.length > 0 && !multimodal) {
    throw new Error('Ditemukan file biner/media: ' + binaryFiles.slice(0,5).join(', ') + (binaryFiles.length > 5 ? '...' : '') + '. Aktifkan multimodal: true di konfigurasi untuk melatih dengan data multimodal.');
  }
  
  const lossOn = options.lossOn || 'assistant';
  const tokenizer = options.tokenizer || new Tokenizer({ vocabCap: options.vocabCap || 0, specialTokens: options.specialTokens, newlineAsToken: options.newlineAsToken, lossOnSpecialTokens: options.lossOnSpecialTokens });
  
  const CHUNK_SIZE = 10000; // token per chunk
  let stream = [];
  let mask = [];
  let recordCount = 0;
  let badLines = 0;
  let roleAware = false;
  let totalFiles = files.length;
  
  for (const filePath of files) {
    const format = options.format || detectFormat(filePath);
    const fileSize = fs.statSync(filePath).size;
    const useStreaming = fileSize > 50 * 1024 * 1024; // > 50MB
    
    if (useStreaming && format === 'jsonl') {
      // Streaming untuk JSONL besar
      const readline = require('readline');
      const fileStream = fs.createReadStream(filePath, { encoding: 'utf-8' });
      const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });
      
      for await (const line of rl) {
        const trimmed = line.trim();
        if (trimmed.length === 0) continue;
        let obj;
        try {
          obj = JSON.parse(trimmed);
        } catch (_) {
          badLines++;
          continue;
        }
        recordCount++;
        if (hasCustomMarkers(obj)) roleAware = true;
        else if (isRoleAware(obj)) roleAware = true;
        
        const enc = encodeJsonlRecord(obj, tokenizer, options.schema, lossOn);
        for (let i = 0; i < enc.stream.length; i++) {
          stream.push(enc.stream[i]);
          mask.push(enc.mask[i]);
        }
        
        if (stream.length >= CHUNK_SIZE) {
          yield {
            stream: Int32Array.from(stream),
            lossMask: Uint8Array.from(mask),
            done: false
          };
          stream = [];
          mask = [];
        }
      }
    } else {
      // Baca seluruh file (kecil atau non-JSONL)
      const text = readTextFile(filePath);
      
      if (format === 'jsonl') {
        const lines = text.split(/\r?\n/);
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.length === 0) continue;
          let obj;
          try {
            obj = JSON.parse(trimmed);
          } catch (_) {
            badLines++;
            continue;
          }
          recordCount++;
          if (hasCustomMarkers(obj)) roleAware = true;
          else if (isRoleAware(obj)) roleAware = true;
          const enc = encodeJsonlRecord(obj, tokenizer, options.schema, lossOn);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      } else if (format === 'csv') {
        const { rows } = parseCsv(text);
        for (const row of rows) {
          recordCount++;
          if (isRoleAware(row)) roleAware = true;
          const enc = encodeJsonlRecord(row, tokenizer, options.schema, lossOn);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      } else if (format === 'xml') {
        const records = parseXml(text);
        for (const rec of records) {
          recordCount++;
          if (isRoleAware(rec)) roleAware = true;
          const enc = encodeJsonlRecord(rec, tokenizer, options.schema, lossOn);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      } else {
        const lines = text.split(/\r?\n/);
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.length === 0) continue;
          recordCount++;
          const enc = encodePlainText(trimmed, tokenizer);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      }
    }
  }
  
  // Flush remaining
  if (stream.length > 0) {
    yield {
      stream: Int32Array.from(stream),
      lossMask: Uint8Array.from(mask),
      done: true
    };
  }
  
  // Return metadata via a final yield
  yield {
    stream: new Int32Array(0),
    lossMask: new Uint8Array(0),
    done: true,
    meta: {
      V: tokenizer.vocabSize,
      format: files.length === 1 ? (options.format || detectFormat(files[0])) : 'mixed',
      roleAware,
      recordCount,
      badLines,
      tokenizer,
      files,
      totalFiles,
    }
  };
}

const CHUNK_MIN = 1 * 1024 * 1024;   // 1 MB
const CHUNK_MAX = 10 * 1024 * 1024;  // 10 MB

// Pecah file menjadi chunk yang tidak memotong mid-word (teks) atau mid-line (JSONL).
// Mengembalikan array of { start, end, size, data }.
function chunkFile(filePath, options = {}) {
  const format = options.format || detectFormat(filePath);
  const text = fs.readFileSync(filePath, 'utf-8');
  const fileSize = Buffer.byteLength(text, 'utf-8');
  const isJsonl = format === 'jsonl';
  const isText = format === 'text';

  // Jika file kecil, satu chunk saja.
  if (fileSize <= CHUNK_MAX) {
    return [{ start: 0, end: text.length, size: fileSize, data: text }];
  }

  const chunks = [];
  let pos = 0;

  while (pos < text.length) {
    const remainingChars = text.length - pos;
    // Estimasi: 1 karakter ≈ 1-4 byte UTF-8. Gunakan 2 byte sebagai perkalian aman.
    let targetChars = Math.min(Math.floor(CHUNK_MAX / 2), remainingChars);
    let endPos = pos + targetChars;
    if (endPos > text.length) endPos = text.length;

    let chunkText = text.slice(pos, endPos);
    let cutPos = chunkText.length;

    // Cari potongan aman: tidak memotong kata atau baris.
    if (isJsonl) {
      const lastNewline = chunkText.lastIndexOf('\n');
      if (lastNewline !== -1) {
        cutPos = lastNewline + 1; // include newline
      }
    } else if (isText) {
      const lastSpace = chunkText.lastIndexOf(' ');
      const lastNewline = chunkText.lastIndexOf('\n');
      cutPos = Math.max(lastSpace, lastNewline) + 1;
      if (cutPos <= 0) cutPos = chunkText.length;
    }

    // Pastikan chunk tidak terlalu kecil (kecuali chunk terakhir).
    const chunkByteSize = Buffer.byteLength(chunkText.slice(0, cutPos), 'utf-8');
    if (chunkByteSize < CHUNK_MIN && pos + cutPos < text.length) {
      cutPos = Math.min(chunkText.length, cutPos + Math.floor(CHUNK_MIN / 2));
    }

    const finalChunk = chunkText.slice(0, cutPos);
    chunks.push({
      start: pos,
      end: pos + cutPos,
      size: Buffer.byteLength(finalChunk, 'utf-8'),
      data: finalChunk,
    });
    pos += cutPos;
  }

  return chunks;
}

// Proses dataset dengan sistem chunking berurutan.
// Load Chunk 1 → Training → Load Chunk 2 → Training → dst.
// Mengembalikan async generator yang yield { stream, lossMask, chunkIndex, done, meta }.
async function* parseDatasetChunked(inputPath, options = {}) {
  const files = collectFiles(inputPath, { recursive: options.recursive, extensions: options.extensions });

  if (files.length === 0) {
    throw new Error('Tidak ada file yang ditemukan di: ' + inputPath);
  }

  const lossOn = options.lossOn || 'assistant';
  const tokenizer = options.tokenizer || new Tokenizer({ vocabCap: options.vocabCap || 0, specialTokens: options.specialTokens, newlineAsToken: options.newlineAsToken, lossOnSpecialTokens: options.lossOnSpecialTokens });
  let recordCount = 0;
  let badLines = 0;
  let roleAware = false;

  for (const filePath of files) {
    const format = options.format || detectFormat(filePath);
    const fileSize = fs.statSync(filePath).size;
    const useChunking = fileSize > CHUNK_MIN && (format === 'jsonl' || format === 'text');

    if (useChunking) {
      const chunks = chunkFile(filePath, { format });
      let chunkIndex = 0;

      for (const chunk of chunks) {
        const stream = [];
        const mask = [];

        if (format === 'jsonl') {
          const lines = chunk.data.split(/\r?\n/);
          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed.length === 0) continue;
            let obj;
            try {
              obj = JSON.parse(trimmed);
            } catch (_) {
              badLines++;
              continue;
            }
            recordCount++;
            const records = extractRecords(obj, options.schema);
            for (const rec of records) {
              if (rec == null || typeof rec !== 'object') continue;
              if (isRoleAware(rec)) roleAware = true;
              const enc = encodeJsonlRecord(rec, tokenizer, options.schema, lossOn);
              for (let i = 0; i < enc.stream.length; i++) {
                stream.push(enc.stream[i]);
                mask.push(enc.mask[i]);
              }
            }
          }
        } else {
          // text
          const lines = chunk.data.split(/\r?\n/);
          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed.length === 0) continue;
            recordCount++;
            const enc = encodePlainText(trimmed, tokenizer);
            for (let i = 0; i < enc.stream.length; i++) {
              stream.push(enc.stream[i]);
              mask.push(enc.mask[i]);
            }
          }
        }

        if (stream.length > 0) {
          yield {
            stream: Int32Array.from(stream),
            lossMask: Uint8Array.from(mask),
            chunkIndex,
            chunkSize: chunk.size,
            done: false,
          };
          chunkIndex++;
        }
      }
    } else {
      // File kecil atau non-JSONL/text: proses seluruhnya sekaligus.
      const text = readTextFile(filePath);
      const stream = [];
      const mask = [];

      if (format === 'jsonl') {
        const lines = text.split(/\r?\n/);
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.length === 0) continue;
          let obj;
          try {
            obj = JSON.parse(trimmed);
          } catch (_) {
            badLines++;
            continue;
          }
          recordCount++;
          if (hasCustomMarkers(obj)) roleAware = true;
          else if (isRoleAware(obj)) roleAware = true;
          const enc = encodeJsonlRecord(obj, tokenizer, options.schema, lossOn);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      } else if (format === 'csv') {
        const { rows } = parseCsv(text);
        for (const row of rows) {
          recordCount++;
          if (isRoleAware(row)) roleAware = true;
          const enc = encodeJsonlRecord(row, tokenizer, options.schema, lossOn);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      } else if (format === 'xml') {
        const records = parseXml(text);
        for (const rec of records) {
          recordCount++;
          if (isRoleAware(rec)) roleAware = true;
          const enc = encodeJsonlRecord(rec, tokenizer, options.schema, lossOn);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      } else {
        const lines = text.split(/\r?\n/);
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.length === 0) continue;
          recordCount++;
          const enc = encodePlainText(trimmed, tokenizer);
          for (let i = 0; i < enc.stream.length; i++) {
            stream.push(enc.stream[i]);
            mask.push(enc.mask[i]);
          }
        }
      }

      if (stream.length > 0) {
        yield {
          stream: Int32Array.from(stream),
          lossMask: Uint8Array.from(mask),
          chunkIndex: 0,
          chunkSize: fileSize,
          done: true,
        };
      }
    }
  }

  // Final yield with metadata
  yield {
    stream: new Int32Array(0),
    lossMask: new Uint8Array(0),
    chunkIndex: -1,
    chunkSize: 0,
    done: true,
    meta: {
      V: tokenizer.vocabSize,
      format: files.length === 1 ? (options.format || detectFormat(files[0])) : 'mixed',
      roleAware,
      recordCount,
      badLines,
      tokenizer,
      files,
      totalFiles: files.length,
    },
  };
}

module.exports = {
  detectFormat,
  parseCsv,
  parseXml,
  encodeConversation,
  encodePlainText,
  isRoleAware,
  encodeJsonlRecord,
  buildMessagesFromPairs,
  applySchema,
  resolvePath,
  extractRecords,
  readTextFile,
  parseDataset,
  parseDatasetStreaming,
  parseDatasetChunked,
  chunkFile,
  batchIterator,
  estimateTokens,
  collectFiles,
  isBinaryFile,
  BOS, EOS, SYS, USER, ASST, END,
  TAG_SYSTEM_OPEN, TAG_SYSTEM_CLOSE, TAG_USER_OPEN, TAG_USER_CLOSE, TAG_ASSISTANT_OPEN, TAG_ASSISTANT_CLOSE,
};

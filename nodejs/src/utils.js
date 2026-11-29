'use strict';

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const i18n = require('./i18n');
const t = i18n.t;

// Aktifkan warna ANSI kecuali --no-color atau tidak ada dukungan TTY.
let useColor = true;
function setColor(enabled) {
  useColor = enabled;
}
function color(code, str) {
  if (!useColor) return str;
  return '\x1b[' + code + 'm' + str + '\x1b[0m';
}
const C = {
  reset: (s) => color(0, s),
  bold: (s) => color(1, s),
  dim: (s) => color(2, s),
  red: (s) => color(31, s),
  green: (s) => color(32, s),
  yellow: (s) => color(33, s),
  blue: (s) => color(34, s),
  magenta: (s) => color(35, s),
  cyan: (s) => color(36, s),
  gray: (s) => color(90, s),
};

// Baca file secara aman (teks utf-8).
function readFileSafe(filePath) {
  if (!fs.existsSync(filePath)) {
    throw new Error(t('err_file_not_found', { path: filePath }));
  }
  return fs.readFileSync(filePath, 'utf-8');
}

// Baca JSON secara aman.
function readJsonSafe(filePath) {
  const text = readFileSafe(filePath);
  try {
    return JSON.parse(text);
  } catch (err) {
    throw new Error(t('err_invalid_json', { path: filePath, detail: err.message }));
  }
}

// Tulis file (membuat direktori induk jika perlu).
function writeFileSafe(filePath, content) {
  const dir = path.dirname(filePath);
  if (dir && !fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  fs.writeFileSync(filePath, content, 'utf-8');
}

// Tulis JSON dengan indentasi rapi.
function writeJsonSafe(filePath, data) {
  writeFileSafe(filePath, JSON.stringify(data, null, 2) + '\n');
}

// Cek apakah direktori ada.
function dirExists(dir) {
  return fs.existsSync(dir) && fs.statSync(dir).isDirectory();
}

// List file dalam direktori (rekursif opsi).
function listFiles(dir, recursive) {
  const results = [];
  if (!dirExists(dir)) return results;
  function walk(d) {
    for (const entry of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, entry.name);
      if (entry.isDirectory()) {
        if (recursive) walk(full);
      } else {
        results.push(full);
      }
    }
  }
  walk(dir);
  return results;
}

// Buat tabel teks sederhana dari baris kolom.
function makeTable(headers, rows, align) {
  if (!align) align = headers.map(() => 'left');
  const cols = headers.length;
  const widths = headers.map((h, i) => h.length);
  for (const row of rows) {
    for (let i = 0; i < cols; i++) {
      const len = String(row[i] == null ? '' : row[i]).length;
      if (len > widths[i]) widths[i] = len;
    }
  }
  const pad = (text, width, al) => {
    const s = String(text == null ? '' : text);
    if (s.length >= width) return s;
    const diff = width - s.length;
    if (al === 'right') return ' '.repeat(diff) + s;
    if (al === 'center') {
      const left = Math.floor(diff / 2);
      return ' '.repeat(left) + s + ' '.repeat(diff - left);
    }
    return s + ' '.repeat(diff);
  };
  const line = widths.map((w) => '-'.repeat(w)).join('-+-');
  const out = [];
  out.push(headers.map((h, i) => pad(h, widths[i], 'center')).join(' | '));
  out.push(line);
  for (const row of rows) {
    out.push(row.map((v, i) => pad(v, widths[i], align[i])).join(' | '));
  }
  return out.join('\n');
}

// Progress bar sederhana (ramah terminal & Notebook).
function progressBar(current, total, width = 24) {
  const ratio = Math.max(0, Math.min(1, current / Math.max(1, total)));
  const filled = Math.floor(ratio * width);
  const bar = '#'.repeat(filled) + '-'.repeat(width - filled);
  const pct = Math.round(ratio * 100);
  return `[${bar}] ${pct}% (${current}/${total})`;
}

// Format angka dengan pemisah ribuan.
function formatNumber(n) {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, '.');
}

// Format ukuran memori.
function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return '-';
  const sizes = ['B', 'KiB', 'MiB', 'GiB'];
  let i = 0;
  let b = bytes;
  while (b >= 1024 && i < sizes.length - 1) {
    b /= 1024;
    i++;
  }
  return b.toFixed(2) + ' ' + sizes[i];
}

// Estimasi waktu tersisa sederhana.
function eta(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '-';
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  const parts = [];
  if (h > 0) parts.push(h + 'j');
  if (m > 0 || h > 0) parts.push(m + 'm');
  parts.push(s + 'd');
  return parts.join(' ');
}

// Parsing argumen CLI sederhana: { _: [], [key]: value }.
// Mendukung --key value, --key=value, --flag (boolean true), dan singkatan -k.
function parseArgs(argv) {
  const args = { _: [] };
  let i = 0;
  while (i < argv.length) {
    const a = argv[i];
    if (a === '--') {
      args._.push(...argv.slice(i + 1));
      break;
    }
    if (a.startsWith('--')) {
      const eq = a.indexOf('=');
      if (eq !== -1) {
        const key = a.slice(2, eq);
        args[key] = a.slice(eq + 1);
      } else {
        const key = a.slice(2);
        const next = argv[i + 1];
        if (next !== undefined && !next.startsWith('-')) {
          args[key] = next;
          i++;
        } else {
          args[key] = true;
        }
      }
    } else if (a.startsWith('-') && a.length > 1) {
      for (let c = 1; c < a.length; c++) {
        args[a[c]] = true;
      }
    } else {
      args._.push(a);
    }
    i++;
  }
  return args;
}

// Ambil opsi wajib, lempar error jika hilang.
function requireOption(args, name, label) {
  const val = args[name];
  if (val === undefined || val === true) {
    throw new Error(t('err_missing_option', { opt: name }) + ' (' + label + ')');
  }
  return val;
}

// Hash SHA-256 dari file (untuk integritas paket model).
function sha256File(filePath) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const stream = fs.createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('end', () => resolve(hash.digest('hex')));
    stream.on('error', reject);
  });
}

// Hash SHA-256 dari string/Buffer.
function sha256Data(data) {
  return crypto.createHash('sha256').update(data).digest('hex');
}

// Buat ID model singkat dari nama.
function modelId(name) {
  return String(name).replace(/[^a-zA-Z0-9_.-]/g, '_');
}

module.exports = {
  fs,
  path,
  setColor,
  color,
  C,
  readFileSafe,
  readJsonSafe,
  writeFileSafe,
  writeJsonSafe,
  dirExists,
  listFiles,
  makeTable,
  progressBar,
  formatNumber,
  formatBytes,
  eta,
  parseArgs,
  requireOption,
  sha256File,
  sha256Data,
  modelId,
};

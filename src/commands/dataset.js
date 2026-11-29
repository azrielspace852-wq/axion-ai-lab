'use strict';

const fs = require('fs');
const path = require('path');
const i18n = require('../i18n');
const t = i18n.t;
const { parseDataset, detectFormat, estimateTokens, isRoleAware } = require('../engine/dataset');
const { Tokenizer } = require('../engine/tokenizer');
const { readFileSafe, C, makeTable, formatNumber } = require('../utils');

function run(args) {
  const sub = args._[1];
  const inputPath = args._[2];
  if (!inputPath) {
    console.error(t('err_missing_arg', { arg: '<path>' }));
    console.error('Contoh: ai-lab dataset validate data/contoh.jsonl');
    console.error('        ai-lab dataset inspect data/multi/ --recursive --ext .txt,.jsonl');
    return 1;
  }
  if (!fs.existsSync(inputPath)) {
    console.error(t('err_file_not_found', { path: inputPath }));
    return 1;
  }

  const recursive = args.recursive !== false;
  const extensions = args.ext ? String(args.ext).split(',').map(e => e.trim()) : ['.txt', '.jsonl', '.csv', '.xml', '.md'];
  const multimodal = args.multimodal === true || args.multimodal === 'true';
  
  const tok = new Tokenizer();
  let data;
  try {
    data = parseDataset(inputPath, { tokenizer: tok, lossOn: 'all', recursive, extensions, multimodal });
  } catch (err) {
    console.error(String(err.message || err));
    return 1;
  }

  if (sub === 'inspect') {
    console.log(C.bold(C.cyan(t('ds_inspect_header'))));
    console.log(C.bold('Path: ') + inputPath);
    console.log(C.bold('Files: ') + data.totalFiles);
    console.log(t('ds_format', { fmt: data.format }));
    console.log(t('ds_lines', { n: formatNumber(data.recordCount) }));
    console.log(t('ds_tokens', { n: formatNumber(estimateTokens(data.stream)) }));
    console.log(t('ds_role_aware', { ya: data.roleAware ? 'ya' : 'tidak' }));
    console.log(t('ds_valid'));
    if (data.files && data.files.length > 1) {
      console.log(C.dim('File yang diproses:'));
      for (const f of data.files.slice(0, 20)) console.log('  - ' + f);
      if (data.files.length > 20) console.log('  ... dan ' + (data.files.length - 20) + ' file lainnya');
    }
    return 0;
  }

  if (sub === 'validate') {
    let issues = [];
    if (data.badLines > 0) issues.push(`${data.badLines} baris tidak dapat diuraikan`);
    if (data.recordCount === 0) issues.push('tidak ada record yang valid');
    if (!data.roleAware && data.format === 'jsonl') issues.push('tidak terdeteksi sebagai percakapan role-aware');
    if (issues.length > 0) {
      console.error(t('ds_invalid', { detail: issues.join('; ') }));
      return 1;
    }
    console.log(t('ds_valid'));
    console.log(C.bold('Format: ') + data.format + ' | File: ' + data.totalFiles + ' | Record: ' + formatNumber(data.recordCount) + ' | Token: ' + formatNumber(estimateTokens(data.stream)));
    return 0;
  }

  if (sub === 'convert') {
    console.log(C.yellow('Konversi: format ') + data.format + ' dibaca sebagai teks tokenisasi.');
    console.log('Hasil tokenisasi (50 token pertama):');
    const sample = Array.from(data.stream).slice(0, 50).map((id) => tok.id_to_token[id] || '?').join(' ');
    console.log(sample);
    return 0;
  }

  console.error(t('err_unknown_command', { cmd: 'dataset ' + (sub || '') }));
  console.error('Subcommand: inspect | validate | convert');
  return 1;
}

module.exports = { run };

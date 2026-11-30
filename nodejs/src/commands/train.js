'use strict';

const fs = require('fs');
const path = require('path');
const readline = require('readline');
const i18n = require('../i18n');
const t = i18n.t;
const { train, validateConfig } = require('../engine/train');
const { loadModelPackage } = require('../engine/storage');
const { parseDataset, collectFiles, isBinaryFile } = require('../engine/dataset');
const { C, requireOption } = require('../utils');

async function run(args) {
  const mode = args._[1];
  if (mode !== 'pre-train' && mode !== 'fine-tune') {
    console.error(t('err_missing_arg', { arg: '<pre-train|fine-tune>' }));
    console.error('Contoh: ai-lab train fine-tune --config config/fine-tune.json');
    return 1;
  }
  const configPath = requireOption(args, 'config', 'konfigurasi pelatihan');
  if (!fs.existsSync(configPath)) {
    console.error(t('err_file_not_found', { path: configPath }));
    return 1;
  }
  const resume = args.resume || args.r;
  const evalOnly = args['eval-only'] || args.eval;
  const force = args.force || args.f || args.y || args['no-interactive'] || args.ni;
  const quiet = args.quiet || args.silent || false;
  
  let cfg;
  try {
    cfg = JSON.parse(fs.readFileSync(configPath, 'utf-8'));
    validateConfig(cfg, mode);
  } catch (err) {
    console.error(String(err.message || err));
    return 1;
  }
  
  // Tampilkan daftar file dataset dan minta konfirmasi (kecuali --no-interactive / -y).
  const datasetPath = cfg.dataset || cfg.datasetPath;
  if (datasetPath && fs.existsSync(datasetPath)) {
    const files = collectFiles(datasetPath, { recursive: cfg.recursive, extensions: cfg.extensions });
    const binaryFiles = files.filter(f => isBinaryFile(f));
    
    if (!quiet) {
      console.log(C.bold(C.cyan('AI Lab — Pelatihan ' + mode)));
      console.log(C.gray('Dataset: ') + datasetPath);
      console.log(C.gray('Total file: ') + files.length);
      if (files.length <= 20) {
        files.forEach(f => console.log('  - ' + path.relative(process.cwd(), f)));
      } else {
        files.slice(0, 10).forEach(f => console.log('  - ' + path.relative(process.cwd(), f)));
        console.log(C.gray('  ... dan ') + (files.length - 10) + C.gray(' file lainnya'));
      }
    
      if (binaryFiles.length > 0) {
        console.log(C.yellow('\nPERINGATAN: Ditemukan ' + binaryFiles.length + ' file biner/media:'));
        binaryFiles.slice(0, 5).forEach(f => console.log('  - ' + path.relative(process.cwd(), f)));
        if (binaryFiles.length > 5) console.log('  ... dan ' + (binaryFiles.length - 5) + ' file lainnya');
        if (!cfg.multimodal) {
          console.error(C.red('Error: File biner terdeteksi tapi multimodal: false. Aktifkan multimodal: true di konfigurasi.'));
          return 1;
        }
        console.log(C.green('multimodal: true aktif — file biner akan diproses.'));
      }
    
      if (!force) {
        const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
        const answer = await new Promise(resolve => rl.question('\nLanjutkan pelatihan? [y/N] ', resolve));
        rl.close();
        if (answer.toLowerCase() !== 'y' && answer.toLowerCase() !== 'yes') {
          console.log(C.yellow('Pelatihan dibatalkan.'));
          return 0;
        }
      }
    }
  }
  
  if (evalOnly) {
    if (!quiet) console.log(C.yellow('Mode evaluasi saja (--eval-only) — belum diimplementasikan penuh.'));
    return 0;
  }
  
  const result = train(mode, configPath, { 
    log: (msg) => { if (!quiet) console.log(msg); },
    quiet: quiet,
    resume: resume
  });
  if (!quiet) console.log(C.green('Selesai. Model: ') + result.path);
  return 0;
}

module.exports = { run };

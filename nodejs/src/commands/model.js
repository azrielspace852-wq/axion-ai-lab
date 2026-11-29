'use strict';

const fs = require('fs');
const path = require('path');
const i18n = require('../i18n');
const t = i18n.t;
const { readZip, saveModelPackage, loadModelPackage } = require('../engine/storage');
const { C, writeFileSafe, readJsonSafe } = require('../utils');

const STATE_FILE = path.join(process.cwd(), 'models', 'active.json');

function ensureDir(dir) {
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
}

function run(args) {
  const sub = args._[1];
  if (sub === 'export') {
    const src = args._[2];
    const dest = args._[3];
    if (!src || !dest) {
      console.error(t('err_missing_arg', { arg: '<src> <dest>' }));
      console.error('Contoh: ai-lab model export models/model.bin models/model-paket.zip');
      return 1;
    }
    if (!fs.existsSync(src)) { console.error(t('err_file_not_found', { path: src })); return 1; }
    // Repackage: baca paket asal, tulis ulang ke dest dengan metadata baru.
    try {
      const pkg = loadModelPackage(src);
      const outName = path.basename(dest, path.extname(dest));
      saveModelPackage(dest, {
        name: outName,
        architecture: pkg.manifest.architecture || pkg.config.architectureType,
        config: pkg.config,
        tokenizer: pkg.tokenizer,
        _model: pkg.model,
        step: pkg.manifest.step || 0,
        loss: pkg.manifest.loss || null,
      });
      console.log(C.green(t('model_export_done', { path: dest })));
      return 0;
    } catch (err) {
      console.error(String(err.message || err));
      return 1;
    }
  }

  if (sub === 'import') {
    const zip = args._[2];
    const dir = args._[3] || './models';
    if (!zip) { console.error(t('err_missing_arg', { arg: '<zip>' })); return 1; }
    if (!fs.existsSync(zip)) { console.error(t('err_file_not_found', { path: zip })); return 1; }
    try {
      ensureDir(dir);
      const entries = readZip(zip);
      for (const [name, data] of Object.entries(entries)) {
        const target = path.join(dir, name);
        const targetDir = path.dirname(target);
        if (!fs.existsSync(targetDir)) fs.mkdirSync(targetDir, { recursive: true });
        fs.writeFileSync(target, data);
      }
      console.log(C.green(t('model_import_done', { path: zip })));
      console.log(C.dim('Diekstrak ke: ' + dir));
      return 0;
    } catch (err) {
      console.error(String(err.message || err));
      return 1;
    }
  }

  if (sub === 'list') {
    const dir = args._[2] || './models';
    if (!fs.existsSync(dir)) { console.log(C.yellow('Direktori tidak ditemukan: ' + dir)); return 0; }
    const files = fs.readdirSync(dir).filter((f) => f.endsWith('.bin') || f.endsWith('.zip'));
    console.log(C.bold(C.cyan(t('model_list_header'))));
    if (files.length === 0) console.log(C.dim('(kosong)'));
    for (const f of files) console.log('  - ' + f);
    return 0;
  }

  if (sub === 'activate') {
    const name = args._[2];
    if (!name) { console.error(t('err_missing_arg', { arg: '<name>' })); return 1; }
    ensureDir(path.dirname(STATE_FILE));
    writeFileSafe(STATE_FILE, JSON.stringify({ active: name, updated: new Date().toISOString() }, null, 2));
    console.log(C.green(t('model_activated', { name })));
    return 0;
  }

  console.error(t('err_unknown_command', { cmd: 'model ' + (sub || '') }));
  console.error('Subcommand: export | import | list | activate');
  return 1;
}

module.exports = { run };

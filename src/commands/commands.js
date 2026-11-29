'use strict';

const i18n = require('../i18n');
const t = i18n.t;
const { C } = require('../utils');

const LIST = [
  { name: 'help', desc: 'Tampilkan panduan lengkap penggunaan AI Lab.' },
  { name: 'commands / list-commands', desc: 'Daftarkan semua perintah beserta penjelasan singkat.' },
  { name: 'config <pre-train|fine-tune> --out <file>', desc: 'Hasilkan template konfigurasi JSON lengkap untuk pelatihan.' },
  { name: 'dataset <inspect|validate|convert> <file>', desc: 'Tinjau, validasi, atau konversi dataset pelatihan.' },
  { name: 'train pre-train --config <file>', desc: 'Pra-latihan model bahasa dari awal (CPU).' },
  { name: 'train fine-tune --config <file>', desc: 'Fine-tune model dasar dengan dataset percakapan/teks.' },
  { name: 'predict --model <path> --prompt <teks> [--temperature <n>] [--max-tokens <n>]', desc: 'Hasilkan teks / chat dengan model yang dilatih.' },
  { name: 'model export <dir> <zip>', desc: 'Ekspor model ke paket ZIP.' },
  { name: 'model import <zip> <dir>', desc: 'Impor paket model ZIP ke direktori.' },
  { name: 'model list [dir]', desc: 'Daftarkan model yang tersedia.' },
  { name: 'model activate <name>', desc: 'Setel model aktif.' },
];

function run(args) {
  const width = Math.max(...LIST.map((x) => x.name.length)) + 2;
  console.log(C.bold(C.cyan(t('commands_header'))));
  console.log(C.dim(t('commands_desc')));
  console.log('');
  for (const item of LIST) {
    const pad = item.name + ' '.repeat(Math.max(0, width - item.name.length));
    console.log(C.bold(pad) + '— ' + item.desc);
  }
  console.log('');
  console.log(C.dim(t('intro_note')));
  console.log(C.dim(t('no_color_hint')));
  return 0;
}

module.exports = { run, LIST };

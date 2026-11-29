'use strict';

const fs = require('fs');
const readline = require('readline');
const i18n = require('../i18n');
const t = i18n.t;
const { loadModelPackage } = require('../engine/storage');
const { Inferensi } = require('../engine/infer');
const { C, requireOption } = require('../utils');

function run(args) {
  const modelPath = requireOption(args, 'model', 'path model');
  let prompt = args.prompt || args._[2];
  if (!fs.existsSync(modelPath)) {
    console.error(t('err_file_not_found', { path: modelPath }));
    return 1;
  }
  const temperature = args.temperature ? parseFloat(args.temperature) : 0.8;
  const maxTokens = args['max-tokens'] ? parseInt(args['max-tokens'], 10) : 64;
  const topK = args['top-k'] ? parseInt(args['top-k'], 10) : 0;
  const topP = args['top-p'] ? parseFloat(args['top-p']) : 0;
  const stopSeq = args.stop ? String(args.stop).split(',') : [];
  const systemPrompt = args.system || '';
  const loop = args.loop === true || args.loop === 'true';
  
  if (!Number.isFinite(temperature) || temperature < 0) {
    console.error(t('err_invalid_value', { opt: 'temperature', val: args.temperature }));
    return 1;
  }
  if (!Number.isFinite(maxTokens) || maxTokens < 1) {
    console.error(t('err_invalid_value', { opt: 'max-tokens', val: args['max-tokens'] }));
    return 1;
  }
  if (topK !== 0 && (!Number.isSafeInteger(topK) || topK < 1)) {
    console.error(t('err_invalid_value', { opt: 'top-k', val: args['top-k'] }));
    return 1;
  }
  if (topP !== 0 && (!Number.isFinite(topP) || topP < 0 || topP > 1)) {
    console.error(t('err_invalid_value', { opt: 'top-p', val: args['top-p'] }));
    return 1;
  }

  let pkg;
  try {
    pkg = loadModelPackage(modelPath);
  } catch (err) {
    console.error(String(err.message || err));
    return 1;
  }
  const infer = new Inferensi({ model: pkg.model, tokenizer: pkg.tokenizer });
  
  const genOptions = { temperature, maxTokens, topK, topP, stopSeq };
  
  if (loop) {
    console.log(C.dim(t('pred_loop_start')));
    console.log(C.dim(t('pred_loop_hint')));
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
    const ask = () => rl.question(C.bold(C.cyan('> ')), (input) => {
      if (!input.trim()) { ask(); return; }
      if (input.trim().toLowerCase() === 'exit' || input.trim().toLowerCase() === 'quit') {
        console.log(C.dim(t('pred_loop_exit')));
        rl.close();
        return;
      }
      const fullPrompt = systemPrompt ? `<bos> <sys> ${systemPrompt} <end> <user> ${input} <end> <asst>` : input;
      const result = infer.generate(fullPrompt, genOptions);
      console.log(C.bold(C.green('> ')) + result);
      console.log('');
      ask();
    });
    ask();
    return 0;
  }
  
  if (!prompt) {
    console.error(t('err_missing_option', { opt: 'prompt' }));
    return 1;
  }
  
  console.log(C.dim(t('pred_generating')));
  const fullPrompt = systemPrompt ? `<bos> <sys> ${systemPrompt} <end> <user> ${prompt} <end> <asst>` : prompt;
  const result = infer.generate(fullPrompt, genOptions);
  console.log('');
  console.log(C.bold(C.cyan(t('pred_prompt', { text: prompt }))));
  console.log(C.bold(C.green(t('pred_output', { text: result }))));
  console.log('');
  return 0;
}

module.exports = { run };

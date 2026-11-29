#!/usr/bin/env node
'use strict';

const path = require('path');
const i18n = require('./i18n');
const t = i18n.t;
const { setColor, parseArgs, requireOption } = require('./utils');

const COMMANDS_DIR = path.join(__dirname, 'commands');

function loadCommand(name) {
  try {
    return require(path.join(COMMANDS_DIR, name + '.js'));
  } catch (err) {
    return null;
  }
}

function printHelp() {
  const help = loadCommand('help');
  if (help && typeof help.run === 'function') {
    help.run([]);
  } else {
    console.log(t('title'));
    console.log(t('subtitle'));
    console.log(t('intro_usage'));
    console.log(t('intro_note'));
  }
}

async function run(argv) {
  // Deteksi --no-color di mana saja.
  if (argv.includes('--no-color')) setColor(false);
  const args = parseArgs(argv);
  const cmd = args._[0];

  if (!cmd || cmd === 'help' || cmd === '--help' || cmd === '-h') {
    printHelp();
    return 0;
  }
  if (cmd === 'commands' || cmd === 'list-commands') {
    const commands = loadCommand('commands');
    if (commands && typeof commands.run === 'function') return commands.run(args);
    console.log(t('commands_desc'));
    console.log(t('cmd_help'));
    console.log(t('cmd_commands'));
    console.log(t('cmd_config'));
    console.log(t('cmd_dataset'));
    console.log(t('cmd_train'));
    console.log(t('cmd_predict'));
    console.log(t('cmd_model'));
    return 0;
  }

  const handler = loadCommand(cmd);
  if (!handler) {
    console.error(t('err_unknown_command', { cmd }));
    console.error(t('err_see_help'));
    return 1;
  }
  try {
    const result = handler.run(args);
    if (result && typeof result.then === 'function') {
      return await result;
    }
    return result || 0;
  } catch (err) {
    console.error(t('C') ? '' : '');
    console.error(String(err.message || err));
    return 1;
  }
}

if (require.main === module) {
  run(process.argv.slice(2)).then(code => process.exit(code)).catch(err => {
    console.error(String(err.message || err));
    process.exit(1);
  });
}

module.exports = { run, printHelp };

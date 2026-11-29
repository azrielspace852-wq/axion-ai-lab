# AI Lab CLI Commands

## Available Commands

| Command | Description | Example |
|---------|-------------|---------|
| `ai-lab config pre-train --out <file>` | Generate pre-training configuration template | `ai-lab config pre-train --out config/pre-train.json` |
| `ai-lab config fine-tune --out <file>` | Generate fine-tuning configuration template | `ai-lab config fine-tune --out config/fine-tune.json` |
| `ai-lab dataset inspect <file>` | Inspect dataset format and structure | `ai-lab dataset inspect examples/example.jsonl` |
| `ai-lab dataset validate <file>` | Validate dataset format (JSONL/CSV/XML) | `ai-lab dataset validate data/train.txt` |
| `ai-lab dataset convert <input> <output> <format>` | Convert dataset to desired format | `ai-lab dataset convert data.csv data.jsonl jsonl` |
| `ai-lab train pre-train --config <file>` | Train model from scratch (Pre-Train) | `ai-lab train pre-train --config config/pre-train.json` |
| `ai-lab train fine-tune --config <file>` | Fine-tune existing model (Fine-Tune) | `ai-lab train fine-tune --config config/fine-tune.json` |
| `ai-lab predict --model <path> --prompt <text>` | Generate text from prompt | `ai-lab predict --model models/test-tiny.bin --prompt "halo"` |
| `ai-lab predict --model <path> --loop --system <system-prompt>` | Interactive chat with system prompt | `ai-lab predict --model models/test-tiny.bin --loop --system "You are an AI assistant."` |
| `ai-lab model export <src> <dest>` | Export model to custom location | `ai-lab model export models/test-tiny.bin models/custom.bin` |
| `ai-lab model import <zip> <dir>` | Import model from ZIP archive | `ai-lab model import models/test-tiny.zip models/` |
| `ai-lab model list [dir]` | List available models in directory | `ai-lab model list models/` |
| `ai-lab model activate <name>` | Set active model for commands | `ai-lab model activate test-tiny` |

## Configuration Templates

- **Pre-Train Template**: Complete configuration for training from scratch.
- **Fine-Tune Template**: Complete configuration for fine-tuning existing models.

## Output Formats

- **Text**: Human-readable output for training logs and predictions.
- **JSON**: Machine-readable output for programmatic use.
- **TABULAR**: Formatted output for training progress and results.

## Features

- **Interactive Chat**: `--loop` for continuous conversation.
- **System Prompt**: `--system` parameter for defining AI behavior.
- **Sampling Options**: `--top-k`, `--top-p`, `--temperature` for text generation.
- **Checkpointing**: Automatic model saving during training.
- **Multi-File Dataset Support**: Process entire directories recursively.
- **Multi-Modal Support**: Detect and handle various file types when enabled.
- **Web Compatibility**: `--web` flag for standardized JSON output.

## Help System

All commands support `--help` for usage information.
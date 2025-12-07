# TRM Recursive Reasoning Engine

A full-stack TRM (Tree of Reasoning Method) recursive reasoning engine using Ollama's `tinyllama:latest` model. This engine implements iterative problem-solving with reflection, critique, and improvement cycles.

## Features

- **Recursive Reasoning**: Iterative solution refinement through reflection and critique
- **Self-Consistency Voting**: Run multiple parallel reasoning processes and vote on the best solution
- **Fine-Tuning Support**: Train the model on custom datasets using LoRA or full fine-tuning
- **GGUF Export**: Export trained models to GGUF format for efficient inference
- **REST API**: FastAPI server for programmatic access
- **CLI Interface**: Command-line tool for easy usage

## Installation

### Prerequisites

1. **Ollama**: Install from [https://ollama.ai](https://ollama.ai)
2. **Python 3.8+**
3. **llama.cpp** (for GGUF export): Install from [https://github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)

### Setup

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Pull the tinyllama model in Ollama:

```bash
ollama pull tinyllama
```

## Quick Start

### Using the CLI

Solve a problem with recursive reasoning:

```bash
trm solve "What is the capital of France?"
```

With custom options:

```bash
trm solve "Solve: 2x + 5 = 15" --model tinyllama:latest --steps 5 --temperature 0.7
```

Use self-consistency voting:

```bash
trm consistency "What is 10 * 10?" --votes 5 --steps 3
```

### Using Python

```python
from trm_engine.core.engine import TRMEngine

engine = TRMEngine(
    model="tinyllama:latest",
    temperature=0.7,
    max_iterations=4
)

state = engine.solve("What is the square root of 144?")
print(state.current_solution.content)
```

### Using the API

Start the API server:

```bash
python -m trm_engine.api.server
```

Or use uvicorn:

```bash
uvicorn trm_engine.api.server:app --host 0.0.0.0 --port 8000
```

Then make requests:

```bash
curl -X POST "http://localhost:8000/solve" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is 2+2?", "max_iterations": 3}'
```

## Architecture

### Core Components

- **`engine.py`**: Main TRMEngine class orchestrating the recursive loop
- **`recursion.py`**: Recursive reasoning controller
- **`critique.py`**: Reflection and critique generation
- **`consistency.py`**: Self-consistency voting
- **`models.py`**: Data models for reasoning states
- **`prompts.py`**: Centralized prompt templates

### Training Module

- **`dataset.py`**: Dataset loading and synthetic data generation
- **`finetune.py`**: Fine-tuning orchestration using LitGPT
- **`lora.py`**: LoRA adapter management
- **`export_gguf.py`**: GGUF export pipeline

## How TRM Reasoning Works

1. **Initial Reasoning**: Generate first solution using the model
2. **Reflection**: Analyze the solution to identify weaknesses and strengths
3. **Critique**: Perform formal error detection and generate improvement suggestions
4. **Improvement**: Rewrite the solution addressing identified issues
5. **Iteration**: Repeat steps 2-4 for N cycles
6. **Consistency** (optional): Run K parallel instances and vote on the best solution

## Training

### Generate Training Data

From reasoning traces:

```bash
trm generate-training-data traces.json --output training_data.jsonl --format jsonl
```

### Fine-Tune the Model

```bash
trm train training_data.jsonl \
  --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --epochs 3 \
  --batch-size 4 \
  --use-lora
```

This creates a training configuration. To actually train, use LitGPT:

```bash
litgpt finetune --config ./models/finetuned/training_config.json
```

### Export to GGUF

Export a fine-tuned model:

```bash
trm export-gguf \
  --base ./models/finetuned \
  --lora ./models/lora_adapters/default \
  --out ./output/tinyllama-trm.gguf \
  --outtype f16
```

Or export without LoRA:

```bash
trm export-gguf \
  --base ./models/finetuned \
  --out ./output/tinyllama-trm.gguf
```

## API Endpoints

- `POST /solve`: Solve a problem with recursive reasoning
- `POST /recursive`: Same as /solve (explicit recursive flag)
- `POST /consistency`: Solve with self-consistency voting
- `POST /train`: Fine-tune the model
- `POST /export-gguf`: Export model to GGUF format

See the API documentation at `http://localhost:8000/docs` when the server is running.

## CLI Commands

- `trm solve <question>`: Solve a problem
- `trm consistency <question>`: Solve with voting
- `trm train <dataset>`: Fine-tune the model
- `trm export-gguf`: Export to GGUF
- `trm generate-training-data`: Generate training data from traces

Use `trm <command> --help` for detailed options.

## Examples

Run the example scripts:

```bash
python trm_engine/examples/run_examples.py
```

Or import and use in your code:

```python
from trm_engine.examples.run_examples import example_recursive_reasoning
example_recursive_reasoning()
```

## Project Structure

```
trm_engine/
    core/           # Core reasoning engine
    training/       # Training and fine-tuning
    api/           # FastAPI server
    cli/           # Command-line interface
    examples/      # Example scripts
```

## Requirements

- `ollama`: Ollama Python client
- `litgpt`: For training (or transformers + peft as fallback)
- `fastapi`, `uvicorn`: API server
- `pydantic`: Data validation
- `click`: CLI framework
- `torch`: For training operations
- `peft`: For LoRA support

## Notes

- **Ollama Integration**: Uses the `ollama` Python package for model interaction
- **Training**: Uses LitGPT framework for fine-tuning. The training interface prepares configurations; actual training is done via LitGPT CLI
- **GGUF Export**: Requires llama.cpp to be installed. The exporter assumes `convert.py` is available in PATH or provides a path
- **Model Conversion**: For training, tinyllama from Ollama maps to `TinyLlama/TinyLlama-1.1B-Chat-v1.0` on HuggingFace

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a pull request.


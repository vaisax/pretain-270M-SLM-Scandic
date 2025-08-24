# Scandinavian Gemma 3

Training Gemma 3 from scratch on Scandinavian data because why not? This is a full implementation that actually works with real datasets like mC4, Swedish Reviews, ScandiQA, and the Nordic Pile.

## What's in here

- **Full Gemma 3 architecture** with sliding window attention and grouped query attention
- **Real Scandinavian datasets** - no toy data here
- **Production-ready training** with mixed precision, gradient accumulation, proper checkpointing
- **Custom tokenizer** trained on Scandinavian text
- **Streaming data pipeline** that won't eat all your RAM

## Quick start

```bash
# install dependencies
pip install -r requirements.txt

# or install in dev mode
pip install -e .

# train the model (this will take a while)
python scripts/train.py

# generate some text
python scripts/generate.py --prompt "Norge er et land"
```

## Project structure

```
scandinavian-gemma3/
├── config/                 # model and training configs
├── scandinavian_gemma3/    # main package
│   ├── model/              # gemma3 implementation
│   ├── data/               # data processing and tokenizer
│   ├── training/           # trainer class
│   └── utils/              # generation and other utils
├── scripts/                # training and generation scripts
├── tests/                  # unit tests
└── notebooks/              # jupyter notebooks for exploration
```

## Training options

```bash
# full training (default)
python scripts/train.py

# smaller model for testing
python scripts/train.py --model-size small

# debug mode with fewer steps
python scripts/train.py --debug

# resume from checkpoint
python scripts/train.py --resume checkpoint_step_10000.pt
```

## Generation

```bash
# interactive mode
python scripts/generate.py

# single prompt
python scripts/generate.py --prompt "Sverige är ett vackert land"

# adjust generation parameters
python scripts/generate.py --temperature 0.7 --top-k 40 --max-length 100
```

## Model configs

Two model sizes available:

- **Medium** (default): 1B params, 4096 context, bfloat16
- **Small**: 340M params, 2048 context, float32 (for testing)

## Datasets used

- **mC4**: Danish, Norwegian, Swedish
- **Swedish Reviews**: Product reviews in Swedish
- **ScandiQA**: Q&A pairs in all three languages
- **Nordic Pile**: General Scandinavian text

All datasets are loaded with streaming to handle the size efficiently.

## Requirements

- Python 3.8+
- PyTorch 2.0+ (for compilation and flash attention)
- At least 16GB RAM (32GB+ recommended)
- GPU with 12GB+ VRAM (for medium model)

## Architecture details

- **Sliding window attention** every 4th layer for efficiency
- **Grouped query attention** with 8 KV groups
- **RoPE** with different bases for local/global attention
- **RMSNorm** instead of LayerNorm
- **SwiGLU** activation in feedforward layers

## Training details

- **AdamW** optimizer with cosine annealing
- **Mixed precision** training with gradient scaling
- **Gradient accumulation** for large effective batch sizes
- **Label smoothing** to prevent overconfidence
- **Gradient clipping** for stability

## Performance tips

- Use `--compile-model` for 10-20% speedup (PyTorch 2.0+)
- Adjust batch size based on your GPU memory
- Use gradient accumulation to simulate larger batches
- Enable mixed precision training for speed

## Common issues

**Out of memory**: Reduce batch size or use gradient accumulation

**Slow training**: Make sure you have PyTorch 2.0+ and enable model compilation

**Dataset loading fails**: Some datasets might be temporarily unavailable - the code will skip them and continue

**Tokenizer issues**: Delete the tokenizer file to retrain from scratch

## Development

```bash
# install in dev mode
pip install -e ".[dev]"

# run tests
pytest

# format code
black .

# lint
flake8
```

## Contributing

PRs welcome! This is a chill project so don't stress too much about perfect code.

## License

MIT - do whatever you want with it

## Acknowledgments

- Original Gemma paper and implementation
- Hugging Face for the datasets
- The Scandinavian NLP community for the data
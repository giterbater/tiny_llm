# Tiny LLM (toy GPT)

This is a minimal, from-scratch Transformer language model (GPT-style) you can train on a local text file.

## Quickstart (Windows / PowerShell)

```powershell
cd tiny_llm
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py --data data\input.txt --out_dir out --max_iters 2000
python generate.py --ckpt out\ckpt.pt --prompt "Once upon a time"
```

Notes:
- CPU training works, but is slow. If you have an NVIDIA GPU + CUDA PyTorch, it will use it automatically.
- Swap `data\input.txt` with your own plain-text file for better results.

## What You Get
- `train.py`: trains a small GPT model on a text file and writes `out/ckpt.pt`
- `generate.py`: loads `ckpt.pt` and samples text from the model
- `model.py`: the GPT model
- `tokenizer.py`: simple character-level tokenizer (no external tokenizer dependency)


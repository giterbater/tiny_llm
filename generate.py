from __future__ import annotations

import argparse

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text from a trained tiny GPT checkpoint.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--prompt", type=str, default="")
    p.add_argument("--max_new_tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=80)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def pick_device(arg: str) -> str:
    if arg == "cpu":
        return "cpu"
    if arg == "cuda":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    args = parse_args()
    device = torch.device(pick_device(args.device))

    # Prefer the safer loader when available (PyTorch 2.4+).
    try:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(args.ckpt, map_location=device)
    config = GPTConfig(**ckpt["config"])
    tokenizer = CharTokenizer.from_chars(ckpt["chars"])

    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.prompt:
        prompt_ids = tokenizer.encode(args.prompt)
    else:
        prompt_ids = [0]  # arbitrary start token for char-level models

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=(args.top_k if args.top_k > 0 else None),
    )[0].tolist()
    print(tokenizer.decode(out))


if __name__ == "__main__":
    main()

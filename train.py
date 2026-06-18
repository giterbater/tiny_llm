from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a tiny GPT on a text file.")
    p.add_argument("--data", type=str, default=os.path.join("data", "input.txt"))
    p.add_argument("--out_dir", type=str, default="out")

    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_iters", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=1.0)

    p.add_argument("--eval_interval", type=int, default=200)
    p.add_argument("--eval_iters", type=int, default=50)

    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    return p.parse_args()


def pick_device(arg: str) -> str:
    if arg == "cpu":
        return "cpu"
    if arg == "cuda":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(pick_device(args.device))
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    if len(data) < 2:
        raise ValueError("Dataset too small: need at least 2 characters.")

    # Keep training resilient on small text files by shrinking block_size and,
    # if needed, reusing the full dataset as both train and val.
    block_size = min(args.block_size, len(data) - 1)

    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    if len(train_data) < block_size + 1 or len(val_data) < block_size + 1:
        train_data = data
        val_data = data

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
        src = train_data if split == "train" else val_data
        # Random contiguous chunks.
        max_start = len(src) - config.block_size - 1
        if max_start < 1:
            ix = torch.zeros(args.batch_size, dtype=torch.long)
        else:
            ix = torch.randint(0, max_start, (args.batch_size,))
        x = torch.stack([src[i : i + config.block_size] for i in ix])
        y = torch.stack([src[i + 1 : i + 1 + config.block_size] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        out: dict[str, float] = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters, device=device)
            for k in range(args.eval_iters):
                xb, yb = get_batch(split)
                _, loss = model(xb, yb)
                losses[k] = loss if loss is not None else float("nan")
            out[split] = float(losses.mean().item())
        model.train()
        return out

    print(
        f"device={device.type} vocab={config.vocab_size} "
        f"params={sum(p.numel() for p in model.parameters()):,}"
    )

    for it in range(args.max_iters + 1):
        if it % args.eval_interval == 0:
            losses = estimate_loss()
            ppl = math.exp(losses["val"]) if losses["val"] < 20 else float("inf")
            print(f"iter {it:6d} train {losses['train']:.4f} val {losses['val']:.4f} ppl {ppl:.2f}")

            ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "chars": tokenizer.chars,
                },
                ckpt_path,
            )

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        assert loss is not None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    print(f"wrote {os.path.join(args.out_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()

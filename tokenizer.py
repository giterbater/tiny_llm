from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CharTokenizer:
    chars: list[str]

    @staticmethod
    def from_text(text: str) -> "CharTokenizer":
        # Stable ordering makes checkpoints reproducible across machines.
        chars = sorted(set(text))
        return CharTokenizer(chars=chars)

    @staticmethod
    def from_chars(chars: list[str]) -> "CharTokenizer":
        # Stored in checkpoint; trust its ordering.
        return CharTokenizer(chars=list(chars))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        stoi = {ch: i for i, ch in enumerate(self.chars)}
        missing = {ch for ch in text if ch not in stoi}
        if missing:
            sample = "".join(sorted(list(missing))[:20])
            raise ValueError(
                f"Text contains {len(missing)} unseen characters. Example(s): {sample!r}. "
                "Rebuild the tokenizer on your full dataset (or clean the text)."
            )
        return [stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        itos = self.chars
        return "".join(itos[i] for i in ids)


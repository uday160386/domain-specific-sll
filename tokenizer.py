"""
tokenizer.py — Simple BPE-style tokenizer for the SLM project.
For simplicity, we use a character-level tokenizer with special tokens.
You can swap this with HuggingFace's tokenizers library for larger projects.
"""

import json
import re
from pathlib import Path


class CharTokenizer:
    """
    Character-level tokenizer with special tokens.
    Simple and transparent — great for learning and small datasets.
    """

    SPECIAL_TOKENS = ["<pad>", "<eos>", "<unk>", "<bos>"]

    def __init__(self):
        self.char2id: dict[str, int] = {}
        self.id2char: dict[int, str] = {}
        self.vocab_size: int = 0

    def train(self, text: str) -> None:
        """Build vocabulary from raw text."""
        unique_chars = sorted(set(text))
        vocab = self.SPECIAL_TOKENS + unique_chars

        self.char2id = {ch: i for i, ch in enumerate(vocab)}
        self.id2char = {i: ch for i, ch in enumerate(vocab)}
        self.vocab_size = len(vocab)

        print(f"[Tokenizer] Vocab size: {self.vocab_size} characters")

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Convert text string to list of token IDs."""
        unk_id = self.char2id["<unk>"]
        tokens = [self.char2id.get(ch, unk_id) for ch in text]
        if add_bos:
            tokens = [self.char2id["<bos>"]] + tokens
        if add_eos:
            tokens = tokens + [self.char2id["<eos>"]]
        return tokens

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """Convert list of token IDs back to text string."""
        special = set(self.SPECIAL_TOKENS)
        chars = []
        for i in ids:
            ch = self.id2char.get(i, "<unk>")
            if skip_special and ch in special:
                continue
            chars.append(ch)
        return "".join(chars)

    def save(self, path: str) -> None:
        """Save tokenizer vocab to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"char2id": self.char2id, "id2char": {str(k): v for k, v in self.id2char.items()}}, f, indent=2)
        print(f"[Tokenizer] Saved to {path}")

    def load(self, path: str) -> None:
        """Load tokenizer vocab from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.char2id = data["char2id"]
        self.id2char = {int(k): v for k, v in data["id2char"].items()}
        self.vocab_size = len(self.char2id)
        print(f"[Tokenizer] Loaded from {path} — vocab size: {self.vocab_size}")

    @property
    def pad_id(self) -> int:
        return self.char2id["<pad>"]

    @property
    def eos_id(self) -> int:
        return self.char2id["<eos>"]

    @property
    def bos_id(self) -> int:
        return self.char2id["<bos>"]

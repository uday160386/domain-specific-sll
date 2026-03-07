"""
model.py — Small Language Model (SLM) built from scratch using PyTorch.

Architecture: GPT-style decoder-only transformer
  - Token + Positional Embeddings
  - N x Transformer Blocks (Self-Attention + FFN)
  - Language Model Head (projects to vocab logits)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class SLMConfig:
    """Hyperparameters for the Small Language Model."""
    vocab_size: int = 256          # Set after tokenizer is trained
    d_model: int = 256             # Embedding / hidden dimension
    n_heads: int = 8               # Number of attention heads
    n_layers: int = 6              # Number of transformer blocks
    max_seq_len: int = 256         # Maximum context length
    dropout: float = 0.1           # Dropout probability
    ffn_mult: int = 4              # FFN hidden dim = ffn_mult * d_model

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def num_params(self, model: nn.Module) -> str:
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        return f"{n / 1_000:.1f}K"


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (simpler than LayerNorm)."""

    def __init__(self, d_model: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.
    'Causal' means each token can only attend to itself and previous tokens.
    """

    def __init__(self, config: SLMConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model

        # Single projection for Q, K, V (efficient)
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

        # Causal mask (upper triangle = -inf so future tokens are invisible)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.full((config.max_seq_len, config.max_seq_len), float("-inf")), diagonal=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, sequence length, channels

        # Project to Q, K, V and split
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape for multi-head: (B, T, C) -> (B, n_heads, T, head_dim)
        def reshape(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = reshape(q), reshape(k), reshape(v)

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale  # (B, n_heads, T, T)
        scores = scores + self.causal_mask[:T, :T]              # apply causal mask
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)

        # Aggregate values
        out = torch.matmul(weights, v)  # (B, n_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # reassemble heads
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network with GELU activation."""

    def __init__(self, config: SLMConfig):
        super().__init__()
        hidden = config.d_model * config.ffn_mult
        self.net = nn.Sequential(
            nn.Linear(config.d_model, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, config.d_model, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Single transformer block:
      x -> Norm -> Attention -> residual add
      x -> Norm -> FFN       -> residual add
    """

    def __init__(self, config: SLMConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))   # attention with residual
        x = x + self.ffn(self.norm2(x))    # FFN with residual
        return x


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class SmallLanguageModel(nn.Module):
    """
    GPT-style Small Language Model.

    Input:  token IDs  (B, T)  — integers
    Output: logits     (B, T, vocab_size) — unnormalized next-token scores
    """

    def __init__(self, config: SLMConfig):
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)
        self.embed_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])

        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie token embedding and lm_head weights (common trick, reduces params)
        self.lm_head.weight = self.token_embed.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor = None):
        """
        Args:
            input_ids: (B, T) token IDs
            targets:   (B, T) target token IDs for loss computation (optional)
        Returns:
            logits: (B, T, vocab_size)
            loss:   scalar cross-entropy loss (only if targets provided)
        """
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, f"Sequence length {T} > max {self.config.max_seq_len}"

        # Embeddings
        positions = torch.arange(T, device=input_ids.device)
        x = self.embed_drop(self.token_embed(input_ids) + self.pos_embed(positions))

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
        eos_id: int = None,
    ) -> torch.Tensor:
        """
        Auto-regressively generate tokens given a prompt.

        Args:
            input_ids:      (1, T) starting token IDs
            max_new_tokens: how many tokens to generate
            temperature:    >1 = more random, <1 = more focused
            top_k:          sample from top-k most likely tokens only
            eos_id:         stop early if this token is generated
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Trim context if too long
            ctx = input_ids[:, -self.config.max_seq_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :]  # only last token's logits

            # Apply temperature
            logits = logits / max(temperature, 1e-8)

            # Top-k filtering
            if top_k > 0:
                top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_vals[:, -1:]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)

            if eos_id is not None and next_token.item() == eos_id:
                break

        return input_ids

"""A small character-level GPT and LoRA adapters, written out in full."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

VOCAB, MAX_LEN = 128, 288  # ASCII


class LoRA(nn.Module):
    """A frozen linear layer plus a small trainable correction: W x + B A x * scale.

    B starts at zero, so an untrained adapter changes nothing.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(rank))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


def rotation(pos: torch.Tensor, width: int):
    """Angles for rotary position embeddings.

    Attention then depends on the distance between two characters, not on where they sit,
    which is what copying a value from any place in a document needs.
    """
    a = pos[..., None].float() * 10_000 ** (-torch.arange(0, width, 2).float() / width)
    a = a if a.dim() == 3 else a[None]
    return a.cos()[:, None], a.sin()[:, None]


def rotate(x: torch.Tensor, turn) -> torch.Tensor:
    cos, sin = turn
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads, self.qkv_width = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x, turn, mask, cache):
        b, t, d = x.shape
        q, k, v = (z.view(b, t, self.heads, -1).transpose(1, 2) for z in self.qkv(self.n1(x)).chunk(3, -1))
        q, k = rotate(q, turn), rotate(k, turn)
        if cache is not None:  # generation: reuse keys and values from earlier characters
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and t > 1)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class GPT(nn.Module):
    def __init__(self, d: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.blocks, self.norm = nn.ModuleList(Block(d, heads) for _ in range(layers)), nn.LayerNorm(d)
        self.apply(lambda m: nn.init.normal_(m.weight, std=0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)

    def forward(self, ids, pos, mask=None, caches=None):
        x, turn = self.tok(ids), rotation(pos, self.blocks[0].qkv_width)
        for i, b in enumerate(self.blocks):
            x = b(x, turn, mask, caches[i] if caches else None)
        return self.norm(x) @ self.tok.weight.T

    def add_lora(self, rank: int = 8, alpha: float = 16) -> "GPT":
        """Freeze the model and make only the adapters trainable."""
        self.requires_grad_(False)
        for b in self.blocks:
            for name in ("qkv", "out", "up", "down"):
                setattr(b, name, LoRA(getattr(b, name), rank, alpha))
        return self

    def adapters(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if k.endswith((".a", ".b"))}

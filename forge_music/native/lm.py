"""A Qwen3-style language model with a KV cache.

Forge Neo's own (backend/nn/llm/llama.py) encodes prompts in one pass and keeps no cache. Music models write a song token
by token, so they need one. The layers are plain torch.nn: built inside using_forge_operations they get Forge's casting,
offloading and quantization.
"""

from dataclasses import dataclass

import torch
from backend.operations import scaled_dot_product_attention
from torch import nn


@dataclass(frozen=True)
class LMConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int = 8
    head_dim: int = 128
    max_positions: int = 40960
    eps: float = 1e-6
    theta: float = 1000000.0
    merged: bool = False  # q, k, v in one matrix, and the two halves of the MLP in another
    lm_head: bool = False  # False: the embedding is also the output matrix


def config_of(shapes: dict[str, tuple], **fixed) -> LMConfig:
    """The size of a model, from the shapes of its weights (named as in LanguageModel)."""
    vocab_size, hidden_size = shapes.get("embed_tokens.weight", (0,))[0], shapes["norm.weight"][0]
    merged = "layers.0.self_attn.qkv_proj.weight" in shapes
    kv, dim = LMConfig.num_kv_heads, LMConfig.head_dim
    heads = shapes["layers.0.self_attn.qkv_proj.weight"][0] // dim - 2 * kv if merged else shapes["layers.0.self_attn.q_proj.weight"][0] // dim
    inner = shapes["layers.0.mlp.gate_up_proj.weight"][0] // 2 if merged else shapes["layers.0.mlp.gate_proj.weight"][0]
    layers = sum(k.startswith("layers.") and k.endswith(".input_layernorm.weight") for k in shapes)
    return LMConfig(vocab_size, hidden_size, inner, layers, heads, merged=merged, lm_head="lm_head.weight" in shapes, **fixed)


def rotary(positions: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin [B, 1, L, head_dim / 2] of the positions [B, L]."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim))
    angles = positions[:, None, :, None].float() * freqs
    return angles.cos(), angles.sin()


def rotate(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = (r.to(x.dtype) for r in rope)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class KVCache:
    """Keys and values of every layer, allocated once for the whole song."""

    def __init__(self, config: LMConfig, batch: int, capacity: int, device, dtype):
        shape = (config.num_layers, 2, batch, config.num_kv_heads, capacity, config.head_dim)
        self.data = torch.empty(shape, device=device, dtype=dtype)
        self.length = 0

    @staticmethod
    def size(config: LMConfig, batch: int, capacity: int, dtype: torch.dtype) -> int:
        return config.num_layers * 2 * batch * config.num_kv_heads * capacity * config.head_dim * dtype.itemsize

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        end = self.length + k.shape[2]
        keys, values = self.data[layer]
        keys[:, :, self.length:end] = k
        values[:, :, self.length:end] = v
        return keys[:, :, :end], values[:, :, :end]


class Attention(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim, self.merged = c.num_heads, c.num_kv_heads, c.head_dim, c.merged
        inner, kv = c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim
        self.sizes = (inner, kv, kv)
        if c.merged:
            self.qkv_proj = nn.Linear(c.hidden_size, inner + 2 * kv, bias=False)
        else:
            self.q_proj = nn.Linear(c.hidden_size, inner, bias=False)
            self.k_proj = nn.Linear(c.hidden_size, kv, bias=False)
            self.v_proj = nn.Linear(c.hidden_size, kv, bias=False)
        self.o_proj = nn.Linear(inner, c.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(c.head_dim, eps=c.eps)
        self.k_norm = nn.RMSNorm(c.head_dim, eps=c.eps)

    def forward(self, x, rope, mask, causal, extend):
        b, n, _ = x.shape
        q, k, v = self.qkv_proj(x).split(self.sizes, dim=-1) if self.merged else (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        q = self.q_norm(q.view(b, n, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(b, n, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = v.view(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = rotate(q, rope), rotate(k, rope)
        if extend is not None:
            k, v = extend(k, v)
        out = scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=self.heads != self.kv_heads)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.merged = c.merged
        if c.merged:
            self.gate_up_proj = nn.Linear(c.hidden_size, 2 * c.intermediate_size, bias=False)
        else:
            self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
            self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1) if self.merged else (self.gate_proj(x), self.up_proj(x))
        return self.down_proj(nn.functional.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c)
        self.input_layernorm = nn.RMSNorm(c.hidden_size, eps=c.eps)
        self.post_attention_layernorm = nn.RMSNorm(c.hidden_size, eps=c.eps)

    def forward(self, x, rope, mask=None, causal=False, extend=None):
        x = x + self.self_attn(self.input_layernorm(x), rope, mask, causal, extend)
        return x + self.mlp(self.post_attention_layernorm(x))


def prefill_mask(padding: torch.Tensor) -> torch.Tensor:
    """Causal mask of prompts with padding: [B, 1, L, L], True where a token may look. `padding` is True on real tokens."""
    n = padding.shape[1]
    mask = torch.ones(n, n, dtype=torch.bool, device=padding.device).tril() & padding[:, None, None, :]
    # padding on the left has nothing to look at, which gives NaN: it sees itself
    return mask | (~mask.any(-1, keepdim=True) & torch.eye(n, dtype=torch.bool, device=padding.device))


class HostEmbedding(nn.Module):
    """An embedding that stays in system RAM, out of sight of the memory manager. A song reads one row of it at a time, and
    in VRAM a large vocabulary would push the layers out."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.__dict__["weight"] = weight.detach()

    def forward(self, ids):
        return nn.functional.embedding(ids.cpu(), self.weight).to(ids.device)


class Backbone(nn.Module):
    """The layers, without a vocabulary."""

    def __init__(self, c: LMConfig):
        super().__init__()
        self.config = c
        self.layers = nn.ModuleList([Block(c) for _ in range(c.num_layers)])
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.eps)

    def run(self, x: torch.Tensor, cache: KVCache | None = None, padding: torch.Tensor | None = None) -> torch.Tensor:
        """Hidden states of the embeddings [B, L, size]. `padding` covers everything seen so far, the cache included."""
        n = x.shape[1]
        start = cache.length if cache is not None else 0
        # rotary positions are relative: prompts padded on the left need no positions of their own
        rope = rotary(torch.arange(start, start + n, device=x.device)[None], self.config.head_dim, self.config.theta)
        padded = padding is not None and not bool(padding.all())
        if n > 1:
            mask = prefill_mask(padding) if padded else None
        else:
            mask = padding[:, None, None, :] if padded else None

        for i, layer in enumerate(self.layers):
            extend = None if cache is None else lambda k, v, i=i: cache.append(i, k, v)
            x = layer(x, rope, mask, n > 1 and mask is None, extend)
        if cache is not None:
            cache.length += n
        return self.norm(x)


class LanguageModel(Backbone):
    def __init__(self, c: LMConfig):
        super().__init__(c)
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        if c.lm_head:
            self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

    def forward(self, ids: torch.Tensor, dtype: torch.dtype, cache: KVCache | None = None, padding: torch.Tensor | None = None) -> torch.Tensor:
        return self.run(self.embed_tokens(ids).to(dtype), cache, padding)

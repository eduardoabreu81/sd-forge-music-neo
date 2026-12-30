"""The layers of Qwen3.5: three of linear attention, which keep a memory of fixed size, and one of full attention.

Forge Neo has them for encoding a prompt (backend/nn/llm/llama.py). These can also go on token by token, look at a song from
its end, and lend their queries to the diffusion model of ACE Music.
"""

from dataclasses import dataclass

import torch
from backend.nn.llm.llama import torch_chunk_gated_delta_rule
from backend.operations import scaled_dot_product_attention
from torch import nn
from torch.nn.functional import normalize, pad, silu, softplus

from .lm import rotary, rotate

THETA = 10000000.0
KERNEL = 4  # of the convolution before the linear attention


@dataclass(frozen=True)
class Config:
    size: int
    inner: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    linear_heads: int
    linear_dim: int

    @property
    def turned(self) -> int:
        """How much of a head turns with the position."""
        return self.head_dim // 4

    @classmethod
    def of(cls, shapes: dict[str, tuple]) -> "Config":
        linear, full = "layers.0.linear_attn.", "layers.3.self_attn."
        dim = shapes[full + "q_norm.weight"][0]
        return cls(
            size=shapes["layers.0.input_layernorm.weight"][0], inner=shapes["layers.0.mlp.gate_proj.weight"][0],
            layers=sum(k.startswith("layers.") and k.endswith(".input_layernorm.weight") for k in shapes),
            heads=shapes[full + "q_proj.weight"][0] // (2 * dim), kv_heads=shapes[full + "k_proj.weight"][0] // dim, head_dim=dim,
            linear_heads=shapes[linear + "A_log"][0], linear_dim=shapes[linear + "norm.weight"][0],
        )


def is_linear(layer: int) -> bool:
    return layer % 4 != 3


def whole_norms(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Qwen3.5 keeps most of its norms as their distance from one: here they are ordinary norms."""
    ends = ("input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight")
    return {k: v + 1 if k.endswith(ends) or k in ("norm.weight", "final_norm.weight") else v for k, v in sd.items()}


class LinearState:
    """What a layer of linear attention remembers of everything it has read."""

    def __init__(self):
        self.last: torch.Tensor | None = None  # inputs the convolution still needs
        self.memory: torch.Tensor | None = None

    def advance(self, n):
        pass


class FullState:
    def __init__(self, c: Config, capacity: int, device, dtype):
        self.data = torch.empty(2, 1, c.kv_heads, capacity, c.head_dim, device=device, dtype=dtype)
        self.length = 0

    def append(self, k, v):
        end = self.length + k.shape[2]
        self.data[0][:, :, self.length:end], self.data[1][:, :, self.length:end] = k, v
        self.length = end
        return self.data[0][:, :, :end], self.data[1][:, :, :end]


def _step(q, k, v, decay, beta, memory):
    """The delta rule for one token: forget a little, write what is new about it, and read."""
    q, k = (normalize(t, dim=-1)[:, 0].float() for t in (q, k))  # [B, heads, dim]
    v, decay, beta = v[:, 0].float(), decay[:, 0], beta[:, 0].float()
    memory = memory * decay.exp()[..., None, None]
    new = (v - torch.einsum("bhd,bhde->bhe", k, memory)) * beta[..., None]
    memory = memory + k[..., None] * new[..., None, :]
    return torch.einsum("bhd,bhde->bhe", q * q.shape[-1] ** -0.5, memory)[:, None], memory


class LinearAttention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.heads, self.dim = c.linear_heads, c.linear_dim
        inner = c.linear_heads * c.linear_dim
        self.in_proj_qkv = nn.Linear(c.size, 3 * inner, bias=False)
        self.in_proj_z = nn.Linear(c.size, inner, bias=False)
        self.in_proj_b = nn.Linear(c.size, c.linear_heads, bias=False)
        self.in_proj_a = nn.Linear(c.size, c.linear_heads, bias=False)
        self.out_proj = nn.Linear(inner, c.size, bias=False)
        self.dt_bias = nn.Parameter(torch.empty(c.linear_heads))
        self.A_log = nn.Parameter(torch.empty(c.linear_heads))
        self.conv1d = nn.Conv1d(3 * inner, 3 * inner, KERNEL, groups=3 * inner, bias=False)
        self.norm = nn.RMSNorm(c.linear_dim, eps=1e-6)

    def forward(self, x, state: LinearState | None = None):
        """The output, and the queries [B, L, heads, dim]."""
        mixed = self.in_proj_qkv(x).transpose(1, 2)
        fresh = state is None or state.last is None
        mixed = pad(mixed, (KERNEL - 1, 0)) if fresh else torch.cat((state.last, mixed), dim=-1)
        if state is not None:
            state.last = mixed[..., 1 - KERNEL:].clone()
        q, k, v = (t.unflatten(-1, (self.heads, self.dim)) for t in silu(self.conv1d(mixed)).transpose(1, 2).chunk(3, dim=-1))
        beta = self.in_proj_b(x).sigmoid()
        decay = -self.A_log.to(x.device, torch.float32).exp() * softplus(self.in_proj_a(x).float() + self.dt_bias.to(x.device, torch.float32))

        if state is not None and state.memory is not None and x.shape[1] == 1:
            out, state.memory = _step(q, k, v, decay, beta, state.memory)
            out = out.to(x.dtype)
        else:
            out, memory = torch_chunk_gated_delta_rule(q, k, v, g=decay, beta=beta, initial_state=None if state is None else state.memory,
                                                       output_final_state=state is not None)
            if state is not None:
                state.memory = memory
        out = self.norm(out) * silu(self.in_proj_z(x)).unflatten(-1, (self.heads, self.dim))
        return self.out_proj(out.flatten(2)), q


class FullAttention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.size, 2 * c.heads * c.head_dim, bias=False)  # each query with its gate
        self.k_proj = nn.Linear(c.size, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.size, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.size, bias=False)
        self.q_norm = nn.RMSNorm(c.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(c.head_dim, eps=1e-6)

    def forward(self, x, rope, causal=False, state: FullState | None = None):
        """The output, and the queries [B, L, heads, dim]."""
        c = self.c
        q, gate = self.q_proj(x).unflatten(-1, (c.heads, 2 * c.head_dim)).chunk(2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).unflatten(-1, (c.kv_heads, c.head_dim))).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (c.kv_heads, c.head_dim)).transpose(1, 2)
        q, k = (torch.cat((rotate(t[..., :c.turned], rope), t[..., c.turned:]), dim=-1) for t in (q, k))
        if state is not None:
            k, v = state.append(k, v)
        out = scaled_dot_product_attention(q, k, v, is_causal=causal and x.shape[1] > 1, enable_gqa=c.heads != c.kv_heads).transpose(1, 2)
        return self.o_proj((out * gate.sigmoid()).flatten(2)), q.transpose(1, 2)


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.gate_proj = nn.Linear(c.size, c.inner, bias=False)
        self.up_proj = nn.Linear(c.size, c.inner, bias=False)
        self.down_proj = nn.Linear(c.inner, c.size, bias=False)

    def forward(self, x):
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c: Config, index: int):
        super().__init__()
        self.linear = is_linear(index)
        if self.linear:
            self.linear_attn = LinearAttention(c)
        else:
            self.self_attn = FullAttention(c)
        self.mlp = MLP(c)
        self.input_layernorm = nn.RMSNorm(c.size, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(c.size, eps=1e-6)

    def attend(self, x, rope, causal=True, state=None, backwards=False):
        x = self.input_layernorm(x)
        if not self.linear:
            return self.self_attn(x, rope, causal, state)
        if not backwards:
            return self.linear_attn(x, state)
        out, q = self.linear_attn(x.flip(1))
        return out.flip(1), q.flip(1)

    def forward(self, x, rope, causal=True, state=None, backwards=False):
        x = x + self.attend(x, rope, causal, state, backwards)[0]
        return x + self.mlp(self.post_attention_layernorm(x))


def positions(c: Config, start: int, end: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    return rotary(torch.arange(start, end, device=device)[None], c.turned, THETA)


class Encoder(nn.Module):
    """Reads a text once."""

    def __init__(self, c: Config, vocabulary: int):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(vocabulary, c.size)
        self.layers = nn.ModuleList([Block(c, i) for i in range(c.layers)])
        self.norm = nn.RMSNorm(c.size, eps=1e-6)

    def forward(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        x = self.embed_tokens(ids).to(dtype)
        rope = positions(self.config, 0, ids.shape[1], ids.device)
        for layer in self.layers:
            x = layer(x, rope)
        return self.norm(x)

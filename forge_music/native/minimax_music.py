"""MiniMax Music 3: a language model imagines the song frame by frame, and a diffusion model plays what it had in mind.

Adapted from ComfyUI (GPL-3.0), after MiniMax's Music 3.
"""

import hashlib
import math
import re
from dataclasses import dataclass

import torch
from backend.attention import attention_function
from backend.operations import scaled_dot_product_attention
from torch import nn

from .lm import Backbone, KVCache, LMConfig, rotate
from .oobleck import ConvTranspose1d, in_pieces

RATE = 44100
FRAMES_PER_SECOND = 25
MAX_FRAMES = 9000
MAX_PROMPT = 5000
BOOKS = 8  # codes per frame: the first from the language model, the others from the small decoder after it
CODES = 1024  # of each of the others
FIRST_CODES = 16384
CFG_TOKEN, START_TOKEN, END_TOKEN, FIRST_CODE = 151654, 151669, 151670, 151675
LATENT = 128
HOP = 512  # samples per latent frame
WINDOW, STRIDE = 200, 100  # frames the diffusion model sees at once, and how far it moves


# prompt

def _plain(text: str) -> str:
    """Without Markdown: the model was trained on plain text."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*[*+-]\s+", "", re.sub(r"^\s{0,3}#{1,6}\s+", "", line))
        while (bare := re.sub(r"\*\*([^*]+)\*\*", r"\1", line)) != line:
            line = bare
        lines.append(re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", line).rstrip())
    text = re.sub(r"^\s*[-*_]{3,}\s*$", "", "\n".join(lines), flags=re.MULTILINE)
    return text.replace("• ", "").replace("    ", "")


def _caption(text: str) -> str:
    def spelled(match):
        words = match.group(1).strip().split(None, 1)
        return " is ".join(words) if len(words) == 2 else match.group(1).strip()

    return re.sub(r"\n{2,}", "\n", _plain(re.sub(r"<\|([^|]*)\|>", spelled, text)))


def _lyrics(text: str) -> str:
    """Section tags on lines of their own, in lower case."""
    parts = re.split(r"\s*(\[[^\]]+\])\s*", text)
    return "[start]\n" + "\n".join(p.lower() if p.startswith("[") else p for p in parts if p).replace(" ^ ", "\n")


def prompt(style: str, lyrics: str) -> str:
    return (f"<|im_start|><|caption_start|>{_caption(style)}<|caption_end|><|lyrics_start|>{_lyrics(lyrics)}<|lyrics_end|>"
            "<|im_end|><|audio_start|>")


# language model

def derived_seed(seed: int) -> int:
    digest = hashlib.blake2b(seed.to_bytes(8, "little") + (2).to_bytes(4, "little") + b"ar", digest_size=8, person=b"minimax-ttm")
    return int.from_bytes(digest.digest(), "little") & (2**63 - 1)


class DepthAttention(nn.Module):
    def __init__(self, size, heads, merged):
        super().__init__()
        self.heads, self.merged = heads, merged
        if merged:
            self.qkv_proj = nn.Linear(size, 3 * size, bias=False)
        else:
            self.q_proj = nn.Linear(size, size, bias=False)
            self.k_proj = nn.Linear(size, size, bias=False)
            self.v_proj = nn.Linear(size, size, bias=False)
        self.o_proj = nn.Linear(size, size, bias=False)

    def forward(self, x):
        parts = self.qkv_proj(x).chunk(3, dim=-1) if self.merged else (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        q, k, v = (p.unflatten(-1, (self.heads, -1)).transpose(1, 2) for p in parts)
        return self.o_proj(scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2))


class DepthMLP(nn.Module):
    def __init__(self, size, inner, merged):
        super().__init__()
        self.merged = merged
        if merged:
            self.gate_up_proj = nn.Linear(size, 2 * inner, bias=False)
        else:
            self.gate_proj = nn.Linear(size, inner, bias=False)
            self.up_proj = nn.Linear(size, inner, bias=False)
        self.down_proj = nn.Linear(inner, size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1) if self.merged else (self.gate_proj(x), self.up_proj(x))
        return self.down_proj(nn.functional.silu(gate) * up)


class DepthBlock(nn.Module):
    def __init__(self, size, heads, inner, merged):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(size, eps=1e-6)
        self.self_attn = DepthAttention(size, heads, merged)
        self.post_attention_layernorm = nn.RMSNorm(size, eps=1e-6)
        self.mlp = DepthMLP(size, inner, merged)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class DepthDecoder(nn.Module):
    """Writes the other seven codes of a frame, one after the other."""

    def __init__(self, size, heads, inner, layers, merged):
        super().__init__()
        self.projection = nn.Linear(size, size, bias=False)
        self.pos_embedding = nn.Embedding(16, size)
        self.audio_heads = nn.ModuleList([nn.Linear(size, CODES, bias=False) for _ in range(BOOKS - 1)])
        self.layers = nn.ModuleList([DepthBlock(size, heads, inner, merged) for _ in range(layers)])
        self.norm = nn.RMSNorm(size, eps=1e-6)

    def forward(self, x):
        x = x + self.pos_embedding(torch.arange(x.shape[1], device=x.device)).to(x.dtype)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


@dataclass(frozen=True)
class DepthConfig:
    heads: int = 16
    inner: int = 6144
    layers: int = 4
    merged: bool = True

    @classmethod
    def of(cls, shapes: dict[str, tuple]) -> "DepthConfig":
        first = "audio_decoder.layers.0."
        merged = first + "self_attn.qkv_proj.weight" in shapes
        inner = shapes[first + "mlp.down_proj.weight"][1]
        return cls(inner=inner, merged=merged, layers=sum(k.startswith("audio_decoder.layers.") and k.endswith("input_layernorm.weight") for k in shapes))


def pruned(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The published files come with the whole vocabulary, or with only the rows the model uses: this gives the second."""
    if "embed_tokens.weight" in sd:
        rows = sd.pop("embed_tokens.weight")
        sd["embed_tokens_prefill.weight"], sd["embed_tokens_audio.weight"] = rows[:FIRST_CODE], rows[FIRST_CODE:FIRST_CODE + FIRST_CODES]
    if "lm_head.weight" in sd:
        rows = sd.pop("lm_head.weight")
        sd["lm_head_pruned.weight"] = torch.cat((rows[END_TOKEN:END_TOKEN + 1], rows[FIRST_CODE:FIRST_CODE + FIRST_CODES]))
    return sd


def _draw(logits: torch.Tensor, top_k: int, generator) -> torch.Tensor:
    logits = logits.masked_fill(logits < logits.topk(min(top_k, logits.shape[-1])).values[..., -1:], -torch.inf)
    return torch.multinomial(logits.softmax(-1), 1, generator=generator)[:, 0]


class Composer(Backbone):
    def __init__(self, c: LMConfig, depth: DepthConfig):
        super().__init__(c)
        size = c.hidden_size
        self.embed_tokens_prefill = nn.Embedding(FIRST_CODE, size)
        self.embed_tokens_audio = nn.Embedding(FIRST_CODES, size)
        self.audio_extra_embedding = nn.Embedding(CODES * (BOOKS - 1), size)
        self.lm_head_pruned = nn.Linear(size, FIRST_CODES + 1, bias=False)  # row 0 ends the song
        self.audio_decoder = DepthDecoder(size, depth.heads, depth.inner, depth.layers, depth.merged)

    def _rest_of_frame(self, hidden, first, generator, cfg, top_k, dtype):
        """The sum of the embeddings of the seven other codes, and what the decoder thought of each [1, 7 * size]."""
        decoder = self.audio_decoder
        line = torch.stack((decoder.projection(hidden), decoder.projection(first)), dim=1)
        total, thoughts = torch.zeros_like(first), []
        for i in range(BOOKS - 1):
            out = decoder(line)[:, -1]
            thoughts.append(out[:1])
            logits = decoder.audio_heads[i](out).float()
            code = _draw(logits[1:] + (logits[:1] - logits[1:]) * cfg, top_k, generator)
            embedded = self.audio_extra_embedding(code.expand(2) + i * CODES).to(dtype)
            total = total + embedded
            if i < BOOKS - 2:
                line = torch.cat((line, decoder.projection(embedded)[:, None]), dim=1)
        return total, torch.cat(thoughts, dim=-1)

    def compose(self, ids: list[int], seed: int, limit: int, device, dtype, on_frame, *, cfg: float = 1.7, top_k: int = 50) -> torch.Tensor:
        """The hidden states of every frame [1, frames, 8 * size], on the CPU. The model may end before `limit` frames."""
        if len(ids) > MAX_PROMPT:
            raise ValueError(f"The style and the lyrics take {len(ids)} tokens, and MiniMax Music 3 reads {MAX_PROMPT}: shorten them")
        limit = min(limit, MAX_FRAMES)
        rows = torch.tensor([ids, [ids[0], *[CFG_TOKEN] * (len(ids) - 3), *ids[-2:]]], device=device)
        cache = KVCache(self.config, 2, len(ids) + limit + 1, device, dtype)
        hidden = self.run(self.embed_tokens_prefill(rows).to(dtype), cache)[:, -1]
        generator = torch.Generator(device).manual_seed(derived_seed(seed))
        frames = []
        while len(frames) <= limit:
            logits = self.lm_head_pruned(hidden).float()
            wanted = logits[:1]
            guided = logits[1:] + (wanted - logits[1:]) * cfg
            # a guided choice, but only among what the prompt makes likely
            guided = guided.masked_fill(wanted < wanted.topk(min(top_k, wanted.shape[-1])).values[..., -1:], -torch.inf)
            code = _draw(guided, top_k, generator)
            if int(code) == 0:
                break
            first = self.embed_tokens_audio((code - 1).expand(2)).to(dtype)
            rest, thoughts = self._rest_of_frame(hidden, first, generator, cfg, top_k, dtype)
            frames.append(torch.cat((hidden[:1], thoughts), dim=-1))
            hidden = self.run(((first + rest) * BOOKS**-0.5)[:, None], cache)[:, -1]
            on_frame(len(frames) - 1)
        # the first frame only sets the model going
        if len(frames) < 2:
            raise ValueError("MiniMax Music 3 ended the song before it began: try another seed, or a richer style")
        return torch.stack(frames[1:], dim=1).cpu()


# diffusion

def latent_frames(frames: int) -> int:
    return max(1, int(frames * RATE / 24000 * 960 / HOP))


class ScaleShiftNorm(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(size))
        self.register_buffer("beta", torch.empty(size))

    def forward(self, x):
        return nn.functional.layer_norm(x, (x.shape[-1],), self.gamma.to(x), self.beta.to(x))


class Attention(nn.Module):
    def __init__(self, size, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.to_qkv = nn.Linear(size, 3 * size, bias=False)
        self.to_out = nn.Linear(size, size, bias=False)

    def forward(self, x, rope):
        q, k, v = (p.unflatten(-1, (-1, self.head_dim)).transpose(1, 2) for p in self.to_qkv(x).chunk(3, dim=-1))
        turned = 2 * rope[0].shape[-1]  # only the first half of a head turns with the position
        q, k = (torch.cat((rotate(t[..., :turned], rope), t[..., turned:]), dim=-1) for t in (q, k))
        return self.to_out(attention_function(q, k, v, q.shape[1], skip_reshape=True))


class GLU(nn.Module):
    def __init__(self, size, inner):
        super().__init__()
        self.proj = nn.Linear(size, 2 * inner)

    def forward(self, x):
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * nn.functional.silu(gate)


class FeedForward(nn.Module):
    def __init__(self, size, inner):
        super().__init__()
        self.ff = nn.Sequential(GLU(size, inner), nn.Identity(), nn.Linear(inner, size))

    def forward(self, x):
        return self.ff(x)


class DiTBlock(nn.Module):
    def __init__(self, size, head_dim, inner):
        super().__init__()
        self.pre_norm = ScaleShiftNorm(size)
        self.self_attn = Attention(size, head_dim)
        self.ff_norm = ScaleShiftNorm(size)
        self.ff = FeedForward(size, inner)

    def forward(self, x, rope):
        x = x + self.self_attn(self.pre_norm(x), rope)
        return x + self.ff(self.ff_norm(x))


@dataclass(frozen=True)
class DiTConfig:
    size: int = 2048
    inner: int = 8192
    layers: int = 36
    head_dim: int = 64
    hidden: int = 4096  # of the language model

    @classmethod
    def of(cls, shapes: dict[str, tuple]) -> "DiTConfig":
        size, hidden, _ = shapes["latent_conditioners.0.weight"]
        layers = "diffusion_transformer.transformer.layers."
        return cls(size=size, hidden=hidden, inner=shapes[layers + "0.ff.ff.2.weight"][1],
                   layers=sum(k.startswith(layers) and k.endswith("pre_norm.gamma") for k in shapes))


class Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", torch.empty(16))


class Transformer(nn.Module):
    def __init__(self, c: DiTConfig):
        super().__init__()
        self.project_in = nn.Linear(2 * LATENT + c.size, c.size, bias=False)
        self.project_out = nn.Linear(c.size, LATENT, bias=False)
        self.rotary_pos_emb = Rotary()
        self.layers = nn.ModuleList([DiTBlock(c.size, c.head_dim, c.inner) for _ in range(c.layers)])

    def forward(self, x, time):
        x = torch.cat((time[:, None], self.project_in(x)), dim=1)
        angles = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)[None, None, :, None] * self.rotary_pos_emb.inv_freq.to(x.device, torch.float32)
        rope = angles.cos(), angles.sin()
        for layer in self.layers:
            x = layer(x, rope)
        return self.project_out(x[:, 1:])


class Fourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(128, 1))

    def forward(self, t):
        angles = 2 * math.pi * t[:, None] @ self.weight.to(t).T
        return torch.cat((angles.cos(), angles.sin()), dim=-1)


class DiffusionTransformer(nn.Module):
    def __init__(self, c: DiTConfig):
        super().__init__()
        self.transformer = Transformer(c)
        self.timestep_features = Fourier()
        self.to_timestep_embed = nn.Sequential(nn.Linear(256, c.size), nn.SiLU(), nn.Linear(c.size, c.size))
        self.preprocess_conv = nn.Conv1d(2 * LATENT + c.size, 2 * LATENT + c.size, 1, bias=False)
        self.postprocess_conv = nn.Conv1d(LATENT, LATENT, 1, bias=False)

    def forward(self, x, t, condition):
        x = torch.cat((x, torch.zeros_like(x), condition), dim=1)
        x = self.preprocess_conv(x) + x
        x = self.transformer(x.transpose(1, 2), self.to_timestep_embed(self.timestep_features(t).to(x.dtype))).transpose(1, 2)
        return self.postprocess_conv(x) + x


class MiniMaxMusic3(nn.Module):
    def __init__(self, c: DiTConfig):
        super().__init__()
        self.latent_conditioners = nn.Sequential(nn.Conv1d(c.hidden, c.size, 3, padding=1))
        self.diffusion_transformer = DiffusionTransformer(c)
        self.cond_layer_logits = nn.Parameter(torch.empty(BOOKS))
        self.cond_layer_scale = nn.Parameter(torch.empty(1))

    def condition(self, hidden: torch.Tensor) -> torch.Tensor:
        """What the song follows [1, size, latent frames], from the hidden states of the composer."""
        layers = hidden.unflatten(-1, (BOOKS, -1))
        weights = self.cond_layer_logits.to(hidden).softmax(0)
        mixed = torch.einsum("btlh,l->bht", layers, weights) * self.cond_layer_scale.to(hidden)
        return nn.functional.interpolate(self.latent_conditioners(mixed), size=latent_frames(hidden.shape[1]), mode="nearest")

    def forward(self, x: torch.Tensor, sigma: float, condition: torch.Tensor) -> torch.Tensor:
        """The velocity. A song longer than eight seconds is seen through windows that overlap, and averaged."""
        t = torch.full((x.shape[0],), 1 - sigma, device=x.device, dtype=torch.float32)
        frames, window, stride = x.shape[-1], latent_frames(WINDOW), latent_frames(STRIDE)
        out, times = torch.zeros_like(x), torch.zeros(frames, device=x.device, dtype=x.dtype)
        for start in range(0, max(1, frames - window + stride), stride):
            part = slice(start, min(start + window, frames))
            out[..., part] -= self.diffusion_transformer(x[..., part], t, condition[..., part])
            times[part] += 1
        return out / times


# sound

class Snake(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1, channels, 1))

    def forward(self, x):
        alpha = self.alpha.to(x)
        return x + torch.sin(alpha * x).square() / (alpha + 1e-9)


class Steps(nn.Module):
    def __init__(self, *layers, residual=False):
        super().__init__()
        self.block, self.residual = nn.Sequential(*layers), residual

    def forward(self, x):
        return x + self.block(x) if self.residual else self.block(x)


class Decoder(nn.Module):
    def __init__(self, channels: list[int], strides: list[int]):
        super().__init__()
        layers = [nn.Conv1d(channels[0], channels[1], 7, padding=3)]
        for a, b, s in zip(channels[1:], channels[2:], strides):
            units = [Steps(Snake(b), nn.Conv1d(b, b, 7, dilation=d, padding=3 * d), Snake(b), nn.Conv1d(b, b, 1), residual=True) for d in (1, 3, 9)]
            layers.append(Steps(Snake(a), ConvTranspose1d(a, b, 2 * s, stride=s, padding=math.ceil(s / 2)), *units))
        self.model = nn.Sequential(*layers, Snake(channels[-1]), nn.Conv1d(channels[-1], 1, 7, padding=3), nn.Tanh())


class SoundDecoder(nn.Module):
    """Each half of the latent is one of the two channels."""

    chunk = 384
    working_memory = (384 + 32) * 6 * 2**20

    def __init__(self, channels: list[int], strides: list[int]):
        super().__init__()
        self.dec_in_proj = nn.Conv1d(LATENT // 2, channels[0], 1)
        self.decoder = Decoder(channels, strides)

    @staticmethod
    def shape_of(shapes: dict[str, tuple]) -> tuple[list[int], list[int]]:
        wide, first, _ = shapes["decoder.model.0.weight_v"]
        channels, strides, level = [first, wide], [], 1
        while (key := f"decoder.model.{level}.block.1.weight_v") in shapes:
            channels.append(shapes[key][1])
            strides.append(shapes[key][2] // 2)
            level += 1
        return channels, strides

    def _stereo(self, latent):
        return self.decoder.model(self.dec_in_proj(latent.unflatten(1, (2, -1)).flatten(0, 1))).unflatten(0, (-1, 2)).squeeze(2)

    def decode(self, latent: torch.Tensor, chunk: int | None = None, on_chunk=None) -> torch.Tensor:
        return in_pieces(self._stereo, latent, HOP, chunk or self.chunk, on_chunk)

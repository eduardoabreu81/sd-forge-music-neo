"""The diffusion model of ACE-Step 1.5. Adapted from ComfyUI (GPL-3.0), after ACE-Step (MIT).

ComfyUI encodes the lyrics, the voice and the plan of the song again on every step. None of them changes while the song
is sampled, so here condition() runs once and forward() only the transformer.
"""

import json
from dataclasses import dataclass
from math import ceil, prod
from pathlib import Path

import torch
from backend.attention import attention_function
from torch import nn
from torch.nn.functional import pad

from .lm import rotary, rotate
from .oobleck import ConvTranspose1d

THETA = 1000000.0
HEAD_DIM = 128
WINDOW = 128  # reach of the sliding attention, in patches
POOL = 5  # latent frames per audio code
LEVELS = (8, 8, 8, 5, 5, 5)  # of the audio codes
SILENT_CODE = 35847
LATENT = 64
FRAMES_PER_SECOND = 25


@dataclass(frozen=True)
class Config:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    heads: int = 16
    layers: int = 24
    encoder_hidden_size: int = 2048
    encoder_intermediate_size: int = 6144
    encoder_heads: int = 16
    kv_heads: int = 8
    text_size: int = 1024
    lyric_layers: int = 8
    timbre_layers: int = 4
    pooler_heads: int = 16

    @classmethod
    def of(cls, shapes: dict[str, tuple]) -> "Config":
        """The size of the model (2B or XL) from the shapes of its weights."""
        q, mlp = "self_attn.q_proj.weight", "mlp.gate_proj.weight"
        dit, lyric = "decoder.layers.0.", "encoder.lyric_encoder.layers.0."
        return cls(
            hidden_size=shapes[dit + q][1], intermediate_size=shapes[dit + mlp][0], heads=shapes[dit + q][0] // HEAD_DIM,
            layers=sum(k.startswith("decoder.layers.") and k.endswith(q) for k in shapes),
            encoder_hidden_size=shapes[lyric + q][1], encoder_intermediate_size=shapes[lyric + mlp][0],
            encoder_heads=shapes[lyric + q][0] // HEAD_DIM, text_size=shapes["encoder.text_projector.weight"][1],
        )


def silence(frames: int) -> torch.Tensor:
    """The latent of a silent song [1, 64, frames]. The VAE gives its first four frames other values."""
    values = torch.tensor(json.loads((Path(__file__).parent / "ace_silence.json").read_text()))
    return torch.cat((values, values[-1:].expand(max(0, frames - len(values)), -1)))[:frames].T[None].contiguous()


class MLP(nn.Module):
    def __init__(self, size, inner):
        super().__init__()
        self.gate_proj = nn.Linear(size, inner, bias=False)
        self.up_proj = nn.Linear(size, inner, bias=False)
        self.down_proj = nn.Linear(inner, size, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, size, heads, kv_heads):
        super().__init__()
        self.heads, self.kv_heads = heads, kv_heads
        self.q_proj = nn.Linear(size, heads * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(size, kv_heads * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(size, kv_heads * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(heads * HEAD_DIM, size, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM, eps=1e-6)
        self.k_norm = nn.RMSNorm(HEAD_DIM, eps=1e-6)

    def forward(self, x, context=None, rope=None, mask=None):
        context = x if context is None else context
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.heads, HEAD_DIM))).transpose(1, 2)
        k = self.k_norm(self.k_proj(context).unflatten(-1, (self.kv_heads, HEAD_DIM))).transpose(1, 2)
        v = self.v_proj(context).unflatten(-1, (self.kv_heads, HEAD_DIM)).transpose(1, 2)
        if rope is not None:
            q, k = rotate(q, rope), rotate(k, rope)
        return self.o_proj(attention_function(q, k, v, self.heads, mask=mask, skip_reshape=True, enable_gqa=self.heads != self.kv_heads))


class EncoderLayer(nn.Module):
    def __init__(self, size, inner, heads, kv_heads):
        super().__init__()
        self.self_attn = Attention(size, heads, kv_heads)
        self.input_layernorm = nn.RMSNorm(size, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(size, eps=1e-6)
        self.mlp = MLP(size, inner)

    def forward(self, x, rope):
        x = x + self.self_attn(self.input_layernorm(x), rope=rope)
        return x + self.mlp(self.post_attention_layernorm(x))


def _rope(x):
    return rotary(torch.arange(x.shape[1], device=x.device)[None], HEAD_DIM, THETA)


class Encoder(nn.Module):
    """Of the lyrics, and of the sound of the reference."""

    def __init__(self, c: Config, inputs, layers, special_token=False):
        super().__init__()
        self.embed_tokens = nn.Linear(inputs, c.encoder_hidden_size)
        self.layers = nn.ModuleList([
            EncoderLayer(c.encoder_hidden_size, c.encoder_intermediate_size, c.encoder_heads, c.kv_heads) for _ in range(layers)])
        self.norm = nn.RMSNorm(c.encoder_hidden_size, eps=1e-6)
        if special_token:  # in the published weights, unused
            self.special_token = nn.Parameter(torch.empty(1, 1, c.encoder_hidden_size))

    def forward(self, x):
        x = self.embed_tokens(x)
        rope = _rope(x)
        for layer in self.layers:
            x = layer(x, rope)
        return self.norm(x)


class ConditionEncoder(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.text_projector = nn.Linear(c.text_size, c.encoder_hidden_size, bias=False)
        self.lyric_encoder = Encoder(c, c.text_size, c.lyric_layers)
        self.timbre_encoder = Encoder(c, LATENT, c.timbre_layers, special_token=True)

    def forward(self, text, lyrics, timbre):
        return torch.cat((self.lyric_encoder(lyrics), self.timbre_encoder(timbre)[:, :1], self.text_projector(text)), dim=1)


class Pooler(nn.Module):
    """Five latent frames into the vector of one audio code."""

    def __init__(self, c: Config):
        super().__init__()
        size = c.encoder_hidden_size
        self.embed_tokens = nn.Linear(size, size)
        self.special_token = nn.Parameter(torch.empty(1, 1, size))
        self.layers = nn.ModuleList([EncoderLayer(size, size * 3, c.pooler_heads, 8) for _ in range(2)])
        self.norm = nn.RMSNorm(size, eps=1e-6)

    def forward(self, x):
        b, t, _, d = x.shape
        x = torch.cat((self.special_token.to(x).expand(b, t, 1, d), self.embed_tokens(x)), dim=2).flatten(0, 1)
        rope = _rope(x)
        for layer in self.layers:
            x = layer(x, rope)
        return self.norm(x)[:, 0].view(b, t, d)


class Quantizer(nn.Module):
    """Finite scalar quantization: a code is six small numbers, each on its own few levels."""

    def __init__(self, size):
        super().__init__()
        self.project_in = nn.Linear(size, len(LEVELS))
        self.project_out = nn.Linear(len(LEVELS), size)

    def decode(self, codes: torch.Tensor, dtype) -> torch.Tensor:
        levels = torch.tensor(LEVELS, device=codes.device)
        basis = torch.tensor([prod(LEVELS[:i]) for i in range(len(LEVELS))], device=codes.device)
        digits = (codes[..., None] // basis) % levels
        return self.project_out((digits.float() * (2 / (levels - 1)) - 1).to(dtype))

    def forward(self, x):
        """The nearest code of each vector, decoded."""
        top = torch.tensor(LEVELS, device=x.device, dtype=x.dtype) - 1
        limit = 1 + 1 / top
        x = (self.project_in(x) / limit).tanh() * limit
        digits = (top * (x.tanh() + 1) / 2 + 0.5).floor()
        return self.project_out(2 / top * digits - 1)


class Tokenizer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.audio_acoustic_proj = nn.Linear(LATENT, c.encoder_hidden_size)
        self.attention_pooler = Pooler(c)
        self.quantizer = Quantizer(c.encoder_hidden_size)

    def forward(self, latent):
        latent = pad(latent, (0, 0, 0, -latent.shape[1] % POOL))
        return self.quantizer(self.attention_pooler(self.audio_acoustic_proj(latent.unflatten(1, (-1, POOL)))))


class Detokenizer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        size = c.encoder_hidden_size
        self.embed_tokens = nn.Linear(size, size)
        self.special_tokens = nn.Parameter(torch.empty(1, POOL, size))
        self.layers = nn.ModuleList([EncoderLayer(size, size * 3, c.pooler_heads, 8) for _ in range(2)])
        self.norm = nn.RMSNorm(size, eps=1e-6)
        self.proj_out = nn.Linear(size, LATENT)

    def forward(self, x):
        b, t, _ = x.shape
        x = (self.embed_tokens(x)[:, :, None] + self.special_tokens.to(x)[None]).flatten(0, 1)
        rope = _rope(x)
        for layer in self.layers:
            x = layer(x, rope)
        return self.proj_out(self.norm(x)).view(b, t * POOL, LATENT)


class TimeEmbedding(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.linear_1 = nn.Linear(256, size)
        self.linear_2 = nn.Linear(size, size)
        self.time_proj = nn.Linear(size, size * 6)

    def forward(self, t, dtype):
        freqs = torch.exp(-9.210340371976184 * torch.arange(128, dtype=torch.float32, device=t.device) / 128)  # ln 10000
        angles = 1000 * t[:, None].float() * freqs
        x = self.linear_1(torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype))
        x = self.linear_2(nn.functional.silu(x))
        return x, self.time_proj(nn.functional.silu(x)).unflatten(-1, (6, -1))


class DiTLayer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        size = c.hidden_size
        self.self_attn_norm = nn.RMSNorm(size, eps=1e-6)
        self.self_attn = Attention(size, c.heads, c.kv_heads)
        self.cross_attn_norm = nn.RMSNorm(size, eps=1e-6)
        self.cross_attn = Attention(size, c.heads, c.kv_heads)
        self.mlp_norm = nn.RMSNorm(size, eps=1e-6)
        self.mlp = MLP(size, c.intermediate_size)
        self.scale_shift_table = nn.Parameter(torch.empty(1, 6, size))

    def forward(self, x, time, context, rope, mask):
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = (self.scale_shift_table.to(time) + time).chunk(6, dim=1)
        x = x + self.self_attn(self.self_attn_norm(x) * (1 + scale) + shift, rope=rope, mask=mask) * gate
        x = x + self.cross_attn(self.cross_attn_norm(x), context=context)
        return x + self.mlp(self.mlp_norm(x) * (1 + mlp_scale) + mlp_shift) * mlp_gate


class DiT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        size = c.hidden_size
        self.proj_in = nn.Sequential(nn.Identity(), nn.Conv1d(3 * LATENT, size, 2, stride=2))
        self.time_embed = TimeEmbedding(size)
        self.time_embed_r = TimeEmbedding(size)
        self.condition_embedder = nn.Linear(c.encoder_hidden_size, size)
        self.layers = nn.ModuleList([DiTLayer(c) for _ in range(c.layers)])
        self.norm_out = nn.RMSNorm(size, eps=1e-6)
        self.proj_out = nn.Sequential(nn.Identity(), ConvTranspose1d(size, LATENT, 2, stride=2))
        self.scale_shift_table = nn.Parameter(torch.empty(1, 2, size))

    def forward(self, x, t, context, plan):
        frames = x.shape[1]
        # the second time is how far the step jumps, for the distilled one-step models: always none here
        embeds = [self.time_embed(t, x.dtype), self.time_embed_r(torch.zeros_like(t), x.dtype)]
        time, modulation = (a + b for a, b in zip(*embeds))

        x = pad(torch.cat((plan, x), dim=-1), (0, 0, 0, frames % 2))
        x = self.proj_in(x.transpose(1, 2)).transpose(1, 2)
        context = self.condition_embedder(context)
        rope = _rope(x)
        window = None
        if x.shape[1] > WINDOW + 1:
            at = torch.arange(x.shape[1], device=x.device)
            window = torch.zeros(len(at), len(at), device=x.device, dtype=x.dtype)
            window = window.masked_fill_((at[:, None] - at).abs() > WINDOW, torch.finfo(x.dtype).min)[None, None]
        for i, layer in enumerate(self.layers):
            x = layer(x, modulation, context, rope, window if i % 2 == 0 else None)

        shift, scale = (self.scale_shift_table.to(time) + time[:, None]).chunk(2, dim=1)
        x = self.norm_out(x) * (1 + scale) + shift
        return self.proj_out(x.transpose(1, 2)).transpose(1, 2)[:, :frames]


@dataclass
class Condition:
    context: torch.Tensor  # what the transformer reads: lyrics, voice and style
    plan: torch.Tensor  # what it follows frame by frame


class AceStep15(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.decoder = DiT(c)
        self.encoder = ConditionEncoder(c)
        self.tokenizer = Tokenizer(c)
        self.detokenizer = Detokenizer(c)
        self.null_condition_emb = nn.Parameter(torch.empty(1, 1, c.encoder_hidden_size))

    def condition(self, text, lyrics, frames: int, codes: torch.Tensor | None = None, timbre: torch.Tensor | None = None,
                  cover: torch.Tensor | None = None) -> Condition:
        """Everything the song follows, in the dtype of `text`. The plan comes from the audio codes of the language model,
        from the latent of a song to cover, or from nowhere: silence. `timbre` is the latent of the voice to imitate."""
        still = silence(frames).to(text).transpose(1, 2)
        voice = still if timbre is None else timbre.to(text).transpose(1, 2)
        context = self.encoder(text, lyrics, voice)
        if cover is not None:
            song = cover.to(text).transpose(1, 2)[:, :frames]
            plan = self.detokenizer(self.tokenizer(torch.cat((song, still[:, song.shape[1]:]), dim=1)))
        elif codes is not None:
            codes = pad(codes, (0, max(0, ceil(frames / POOL) - codes.shape[1])), value=SILENT_CODE)
            plan = self.detokenizer(self.tokenizer.quantizer.decode(codes, text.dtype))
        else:
            plan = still
        plan = plan[:, :frames]
        return Condition(context, torch.cat((plan, torch.ones_like(plan)), dim=-1))

    def unconditional(self, condition: Condition) -> Condition:
        """The same song with no style and no lyrics, for CFG."""
        return Condition(self.null_condition_emb.to(condition.context).expand_as(condition.context), condition.plan)

    def forward(self, x: torch.Tensor, sigma: float, condition: Condition) -> torch.Tensor:
        t = torch.full((x.shape[0],), sigma, device=x.device, dtype=x.dtype)
        return self.decoder(x.transpose(1, 2), t, condition.context, condition.plan).transpose(1, 2)

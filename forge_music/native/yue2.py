"""YuE2: a language model writes the score and the music tokens, and a second transformer of the same shape turns them into
sound while it reads the first one's keys and values.

Adapted from ComfyUI (GPL-3.0), after M-A-P's YuE2 (Apache-2.0).
"""

from dataclasses import dataclass

import torch
from torch import nn

from .lm import Block, KVCache, LanguageModel, LMConfig, rotary

END = 151643
SCORE_START, SCORE_END = 151847, 151848
MUSIC_START, MUSIC_END = 151851, 151852
FIRST_CODE, CODES = 151853, 32768
FRAMES_PER_SECOND = 25
LATENT = 64
INSTRUCTIONS = {
    "off": "Generate music with codec tokens from the given conditions.",
    "melody": "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.",
    "full": "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.",
}
MAX_POSITIONS = 24576


@dataclass
class Prompt:
    song: list[int]  # everything up to the start of the score
    nothing: list[int]  # the instruction alone, for guidance


def prompt(tokenizer, style: str, lyrics: str, mode: str) -> Prompt:
    instruction = INSTRUCTIONS[mode]
    text = f"{instruction}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n"
    return Prompt([END, *tokenizer.encode(text).ids, SCORE_START], [END, *tokenizer.encode(instruction).ids])


@dataclass
class Draw:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 100
    repetition_penalty: float = 1.2
    window: int = 50  # recent tokens the penalty looks at


SCORE_DRAW = Draw(temperature=0.7, top_p=0.9, top_k=30, repetition_penalty=1.005, window=100)


def scores(logits: torch.Tensor, recent: torch.Tensor, draw: Draw, allowed: torch.Tensor, keep: int = 1) -> torch.Tensor:
    s = logits.float().masked_fill(~allowed, -torch.inf)
    if draw.repetition_penalty != 1:
        counts = torch.zeros_like(s).scatter_add_(-1, recent, torch.ones_like(recent, dtype=s.dtype))
        penalty = draw.repetition_penalty ** counts
        s = torch.where(s < 0, s * penalty, s / penalty)
    if draw.temperature == 0:
        return s
    s = s / draw.temperature
    s = s.masked_fill(s < s.topk(min(draw.top_k, s.shape[-1])).values[..., -1:], -torch.inf)
    if draw.top_p < 1:
        values, order = s.sort(descending=True)
        p = values.softmax(-1)
        removed = p.cumsum(-1) - p > draw.top_p
        removed[..., :keep] = False
        s = values.masked_fill(removed, -torch.inf).gather(-1, order.argsort(-1))
    return s


def write(lm: LanguageModel, song: list[int], limit: int, seed: int, device, dtype, on_token, draw: Draw, *, score: bool,
          nothing: list[int] | None = None, cfg: float = 1.0, keep: int = 1) -> list[int]:
    """Tokens of a score, or of the music, until the model ends it or `limit` arrives."""
    rows = [song] if cfg == 1 else [song, nothing]
    width = max(map(len, rows))
    if width + limit > lm.config.max_positions:
        raise ValueError("The prompt and the length do not fit the model: shorten the song, the lyrics or the score")
    end = SCORE_END if score else MUSIC_END
    vocabulary = torch.arange(lm.config.vocab_size, device=device)
    allowed = vocabulary < END if score else (vocabulary >= FIRST_CODE) & (vocabulary < FIRST_CODE + CODES)
    may_end = allowed | (vocabulary == end)
    earliest = min(32 if score else 200, limit)

    ids = torch.tensor([[0] * (width - len(row)) + row for row in rows], device=device)
    padding = torch.ones(len(rows), width + limit, dtype=torch.bool, device=device)
    for i, row in enumerate(rows):
        padding[i, :width - len(row)] = False
    cache = KVCache(lm.config, len(rows), width + limit, device, dtype)
    generator = torch.Generator(device).manual_seed(seed)
    recent = torch.full((1, draw.window), END, device=device)
    written = torch.empty(limit, dtype=torch.long, device=device)
    done = 0

    for i in range(limit):
        logits = lm.lm_head(lm(ids, dtype, cache, padding[:, :cache.length + ids.shape[1]])[:, -1])
        logits = logits if cfg == 1 else logits[1:] + cfg * (logits[:1] - logits[1:])
        s = scores(logits, recent, draw, may_end if i >= earliest else allowed, keep)
        token = s.argmax(-1, keepdim=True) if draw.temperature == 0 else torch.multinomial(s.softmax(-1), 1, generator=generator)
        written[i] = token[0, 0]
        recent[0, i % draw.window] = token[0, 0]
        ids = token.expand(len(rows), 1)
        on_token(i)
        # the GPU is asked for the tokens once in a while: a question per token would make it wait
        if (i + 1) % 16 == 0 or i + 1 == limit:
            new = written[done:i + 1].tolist()
            if end in new:
                return written[:done + new.index(end)].tolist()
            done = i + 1
    return written.tolist()


@dataclass
class Memory:
    """What the language model remembers of a stretch of the song, for the second transformer to read."""

    start: int
    end: int
    cache: torch.Tensor  # [layers, 2, 1, heads, tokens, head_dim]


def stretches(frames: int, prefix: int, context: int) -> list[tuple[int, int]]:
    """A frame takes a place in both models, and each stretch repeats the prompt and three marks."""
    size = (context - prefix - 3) // 2
    if frames < 1 or size < 1:
        raise ValueError("The prompt leaves no room for music: shorten the lyrics or the score")
    return [(start, min(start + size, frames)) for start in range(0, frames, size)]


def remember(lm: LanguageModel, prefix: list[int], music: list[int], device, dtype, keep_on, check) -> list[Memory]:
    out = []
    for start, end in stretches(len(music), len(prefix), lm.config.max_positions):
        check()
        ids = [*prefix, *music[start:end], MUSIC_END]
        cache = KVCache(lm.config, 1, len(ids), device, dtype)
        lm(torch.tensor([ids], device=device), dtype, cache)
        out.append(Memory(start, end, cache.data.to(keep_on)))
    return out


class TimeEmbedder(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, size), nn.SiLU(), nn.Linear(size, size))

    def forward(self, t, dtype):
        freqs = torch.exp(-9.210340371976184 * torch.arange(128, dtype=torch.float32, device=t.device) / 128)  # ln 10000
        angles = t[:, None].float() * freqs
        return self.mlp(torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype))


class Positions(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.register_buffer("pe", torch.empty(c.max_positions, c.hidden_size, dtype=torch.bfloat16))


class YuE2(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.config = c
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Block(c) for _ in range(c.num_layers)])
        self.model.norm = nn.RMSNorm(c.hidden_size, eps=c.eps)
        self.vae2llm = nn.Linear(LATENT, c.hidden_size)
        self.llm2vae = nn.Linear(c.hidden_size, LATENT)
        self.time_embedder = TimeEmbedder(c.hidden_size)
        self.latent_pos_embed = Positions(c)

    def forward(self, x: torch.Tensor, sigma: float, song: list[Memory]) -> torch.Tensor:
        time = self.time_embedder(torch.full((x.shape[0],), sigma, device=x.device), x.dtype)[:, None]
        out = torch.empty_like(x)
        for part in song:
            past, n = part.cache.shape[4], part.end - part.start + 2
            h = nn.functional.pad(x[..., part.start:part.end].transpose(1, 2), (0, 0, 1, 1))
            h = self.vae2llm(h) + time + self.latent_pos_embed.pe[:n].to(x)[None]
            rope = rotary(torch.arange(past, past + n, device=x.device)[None], self.config.head_dim, self.config.theta)
            for i, layer in enumerate(self.model.layers):
                keys, values = part.cache[i]
                h = layer(h, rope, extend=lambda k, v, keys=keys, values=values: (torch.cat((keys.to(k), k), dim=2), torch.cat((values.to(v), v), dim=2)))
            out[..., part.start:part.end] = self.llm2vae(self.model.norm(h))[:, 1:-1].transpose(1, 2)
        return out

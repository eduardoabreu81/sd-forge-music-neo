"""ACE Music v1 Flash: a language model that goes over its middle layers more than once plans the song and writes it as
codes, a diffusion model turns them into a latent, and a decoder of spectrograms into sound.

Adapted from ComfyUI (GPL-3.0), after ACE Music (Apache-2.0 code).
"""

import math
import re
from dataclasses import dataclass

import torch
import yaml
from backend.quant_ops import QuantizedTensor
from torch import nn
from torch.nn.functional import interpolate, linear, pad

from ..families.base import with_plan
from .qwen35 import Block, Config, FullState, LinearState, is_linear, positions

INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
FIRST_CODE = 248077
CODES = 32768
STOPS = (248044, 248046)
THOUGHT_END = 248069
FRAMES_PER_SECOND = 25
LATENT = 128
RATIO = 1920  # samples per latent frame, at 48 kHz
LOOP = slice(8, 16)  # the layers the language model repeats


# language model

@dataclass(frozen=True)
class Draw:
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float = 1.0
    window: int = 0


PLAN = Draw(1.0, 0.9, 30)
SCORE = Draw(0.7, 0.9, 30, 1.005, 100)


class Composer(nn.Module):
    def __init__(self, c: Config, reach: int = 24576, vocabulary: int = FIRST_CODE + CODES):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(vocabulary, c.size)
        self.layers = nn.ModuleList([Block(c, i) for i in range(c.layers)])
        self.norm = nn.RMSNorm(c.size, eps=1e-6)
        self.projection = nn.Linear(c.size, c.size, bias=False)
        self.initial_state = nn.Embedding(reach, c.size)
        self.scale = nn.Parameter(torch.empty(c.size))
        self.decay = nn.Parameter(torch.empty(c.size))

    def memory(self, capacity: int, depth: int, dtype: torch.dtype) -> int:
        """Bytes that a text of `capacity` tokens takes."""
        c = self.config
        full = sum(not is_linear(i) for i in self._path(depth))
        return full * 2 * c.kv_heads * capacity * c.head_dim * dtype.itemsize + (len(self._path(depth)) - full) * c.linear_heads * c.linear_dim**2 * 4

    def _path(self, depth: int) -> list[int]:
        order = list(range(self.config.layers))
        return [*order[:LOOP.start], *order[LOOP] * depth, *order[LOOP.stop:]]

    def _read(self, ids, start, path, states, rope, dtype):
        """The last hidden state after `ids`, the first of which is token number `start`."""
        n = ids.shape[1]
        x = self.embed_tokens(ids).to(dtype)
        rope = tuple(r[:, :, start:start + n] for r in rope)
        first, last = LOOP.start, len(path) - (self.config.layers - LOOP.stop)
        for i, (layer, state) in enumerate(zip(path, states)):
            if first <= i < last and (i - first) % (LOOP.stop - LOOP.start) == 0:
                if i == first:
                    # every round starts from the same thought, plus what the round before adds that is not already in it
                    thought = self.projection(x) * self.scale.to(x)
                    axis = thought.float()
                    length = axis.square().sum(-1, keepdim=True) + 1e-6
                    x = self.initial_state(torch.arange(start, start + n, device=ids.device)[None]).to(dtype)
                x = (x * self.decay.to(x)).float()
                x = (x - (x * axis).sum(-1, keepdim=True) / length * axis).to(dtype) + thought
            x = self.layers[layer](x, rope, state=state)
        return self.norm(x[:, -1:])

    def write(self, prompt: list[int], limit: int, seed: int, device, dtype, on_token, draw: Draw, depth: int, rows: torch.Tensor,
              ends) -> list[int]:
        """Token ids until `ends(ids)` or `limit`. `rows`: the tokens the model may choose from."""
        capacity = min(len(prompt) + limit, self.initial_state.weight.shape[0])
        limit = capacity - len(prompt)
        if limit < 1:
            raise ValueError("The style, the lyrics and the score are too long for ACE Music: shorten them")
        path = self._path(depth)
        states = [LinearState() if is_linear(i) else FullState(self.config, capacity, device, dtype) for i in path]
        rope = positions(self.config, 0, capacity, device)
        output = self.embed_tokens.weight
        output = (output.dequantize() if isinstance(output, QuantizedTensor) else output)[rows.to(output.device)].to(device, dtype)
        rows = rows.to(device)
        generator = torch.Generator(device).manual_seed(seed)
        window = min(draw.window, limit)
        punishes = window > 0 and draw.repetition_penalty != 1
        if punishes:
            recent = torch.full((window,), len(rows), device=device)  # one row too many: nothing yet
            factors = torch.tensor([draw.repetition_penalty**n for n in range(window + 1)], device=device)
        top_k = draw.top_k if draw.top_k > 0 else len(rows)

        ids, start = torch.tensor([prompt], device=device), 0
        written = torch.empty(limit, dtype=torch.long, device=device)
        history: list[int] = []
        for i in range(limit):
            hidden = self._read(ids, start, path, states, rope, dtype)
            start += ids.shape[1]
            logits = linear(hidden, output).flatten().float()
            if punishes:
                counts = torch.zeros(len(rows) + 1, dtype=torch.long, device=device).scatter_add_(0, recent, torch.ones_like(recent))
                factor = factors[counts[:-1]]
                logits = torch.where(logits < 0, logits * factor, logits / factor)
            if draw.temperature > 0:
                values, order = (logits / draw.temperature).softmax(-1).sort(descending=True, stable=True)
                keep = values.cumsum(0)[:top_k] - values[:top_k] < draw.top_p * values.sum()
                values = values[:top_k] * keep
                # drawn over the whole vocabulary: on a GPU the draw depends on its size, and seeds should match ComfyUI's
                chances = values.new_zeros(self.embed_tokens.weight.shape[0]).scatter_(0, rows[order[:top_k]], values / values.sum())
                token = torch.multinomial(chances, 1, generator=generator)
            else:
                token = rows[logits.argmax()][None]
            written[i] = token[0]
            if punishes:
                recent[i % window] = torch.searchsorted(rows, token)[0]
            ids = token[None]
            on_token(i)
            if (i + 1) % 8 == 0 or i + 1 == limit:  # the GPU is asked for the tokens once in a while
                for new in written[len(history):i + 1].tolist():
                    if new in STOPS:
                        return history
                    history.append(new)
                    if ends(history):
                        return history
        return history


@dataclass
class Song:
    """What the language model decided, for the diffusion model."""

    codes: torch.Tensor  # [1, frames]
    style: str
    lyrics: str


def chat(style: str, lyrics: str, score: bool) -> str:
    lyrics = "\n".join(line.strip() for line in lyrics.splitlines())
    if not re.sub(r"\[[^\]]*\]", "", lyrics).strip():
        lyrics = "[Instrumental]"
    user = f"# Caption\n{style.strip()}\n\n# Lyric\n{lyrics}\n"[:4096]
    return (f"<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\n"
            f"use_abc: {str(score).lower()}<|im_end|>\n<|im_start|>assistant\n")


def _fields(plan: str) -> dict:
    try:
        fields = yaml.safe_load(plan.removeprefix("<think>").removesuffix("</think>").strip())
    except yaml.YAMLError:
        fields = None
    if not isinstance(fields, dict):
        raise ValueError("The plan of the song has to be lines like `bpm: 120`")
    return fields


class Writer:
    """The conversation with the language model: a plan, a score if asked for, and the music."""

    def __init__(self, composer: Composer, tokenizer, seconds: float, seed: int, depth: int, device, dtype):
        self.composer, self.tokenizer = composer, tokenizer
        self.seconds, self.seed, self.depth, self.device, self.dtype = seconds, seed, depth, device, dtype

    def _write(self, text, limit, seed, draw, on_token, rows, ends=lambda ids: False):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return self.composer.write(ids, limit, seed % 2**64, self.device, self.dtype, on_token, draw, self.depth, rows, ends)

    def _text(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def plan(self, talk: str, on_token) -> str:
        """The thought of the model about the song, told how long it has to be."""
        everything = torch.arange(self.composer.embed_tokens.weight.shape[0])
        length = f"duration: {self.seconds:.15g}"

        def think(text, seed):
            return self._text(self._write(text, 1024, seed, PLAN, on_token, everything, lambda ids: ids[-1] == THOUGHT_END))

        for attempt in range(5):
            seed = self.seed + attempt * 1_000_003
            plan = think(talk, seed)
            found = re.search(r"(?m)^duration:.*$", plan)
            if plan.endswith("</think>") and (found is None or found[0] != length):
                # its own idea of the length goes, and it thinks on from there
                cut = found or re.search(r"(?m)^(keyscale|language|timesignature):|</think>", plan)
                begun = plan[:cut.start()] + length + "\n"
                plan = begun + think(talk + begun, seed)
            try:
                if not plan.endswith("</think>"):
                    raise ValueError("ACE Music did not finish the plan of the song: try another seed")
                _fields(plan)
                return plan
            except ValueError:
                if attempt == 4:
                    raise
        raise AssertionError

    def given_plan(self, text: str) -> str:
        """A plan the user kept or changed."""
        length = f"duration: {self.seconds:.15g}"
        body = text.strip()
        body = re.sub(r"(?m)^duration:.*$", length, body) if re.search(r"(?m)^duration:", body) else f"{body}\n{length}"
        plan = f"<think>\n{body}\n</think>"
        _fields(plan)
        return plan

    def score(self, talk: str, plan: str, limit: int, on_token) -> str:
        rows = torch.arange(STOPS[0])
        ids = self._write(f"{talk}{plan}\n<abc>\n", limit, self.seed, SCORE, on_token, rows, lambda ids: "</abc>" in self._text(ids[-8:]))
        text = self._text(ids)
        if "</abc>" in text:
            return text.split("</abc>", 1)[0]
        # it did not end: only the bars that did
        header, bar = re.search(r"(?m)^K:[^\n]*\n", text), text.rfind("|")
        return text[:bar + 1] + "\n" if header and bar >= header.end() else ""

    def music(self, style: str, lyrics: str, plan: str, score: str, draw: Draw, on_token) -> Song:
        talk = chat(style, lyrics, bool(score))
        text = talk + plan + (f"\n<abc>\n{score}</abc>" if score else "") + "\n\n"
        rows = torch.cat((torch.tensor(STOPS), torch.arange(FIRST_CODE, FIRST_CODE + CODES)))
        ids = self._write(text, max(1, math.floor(self.seconds * FRAMES_PER_SECOND)), self.seed + 1, draw, on_token, rows)
        if not ids:
            raise ValueError("ACE Music ended the song before it began: try another seed, or a richer style")
        return Song(torch.tensor([ids]) - FIRST_CODE, *self._for_diffusion(style, lyrics, _fields(plan)))

    def _for_diffusion(self, style, lyrics, fields) -> tuple[str, str]:
        def known(value, *unknown):
            text = str(value or "").strip()
            return "" if text.lower() in ("n/a", "none", "null", *unknown) else text

        sung = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
        language = (known(str(fields.get("language") or "").split(",")[0], "unknown", "und", "zxx") or "en") if sung else "zxx"
        caption = fields.get("caption")
        meter = str(fields.get("timesignature") or "N/A").replace("time signature", "").strip()
        return (f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{(isinstance(caption, str) and known(caption) and caption) or style}\n\n# Metas\n"
                f"- bpm: {fields.get('bpm') or 'N/A'}\n- timesignature: {meter}\n- keyscale: {fields.get('keyscale') or 'N/A'}\n"
                f"- duration: {math.ceil(self.seconds)} seconds\n<|endoftext|>\n",
                f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n")


def written_score(plan: str, score: str) -> str:
    """The score as the user sees it, with the plan it was written for on top."""
    return with_plan(plan.removeprefix("<think>").removesuffix("</think>").strip(), score)


# diffusion

class DiTBlock(Block):
    """The last layers also consult a small bank of what a good recording sounds like."""

    def __init__(self, c: Config, index: int, refines: bool):
        super().__init__(c, index)
        self.refines = refines
        if refines:
            self.refiner_key = nn.Parameter(torch.empty(16, c.size))
            self.refiner_value = nn.Parameter(torch.empty(16, c.size))
            self.refiner_scale = nn.Parameter(torch.empty(()))

    def forward(self, x, rope, song_start: int, backwards: bool):
        h, q = self.attend(x, rope, causal=False, backwards=backwards)
        if self.refines:
            q = q[:, song_start:].transpose(1, 2)
            key, value = (w.to(q).unflatten(-1, (q.shape[1], q.shape[3])).transpose(0, 1).expand(len(q), -1, -1, -1) for w in (self.refiner_key, self.refiner_value))
            advice = nn.functional.scaled_dot_product_attention(q, key, value).transpose(1, 2).flatten(2)
            h = torch.cat((h[:, :song_start], h[:, song_start:] + advice * self.refiner_scale.to(advice)), dim=1)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x))


@dataclass(frozen=True)
class DiTConfig:
    core: Config
    text: int  # size of the text encoders
    code: int  # size of a code before it is projected
    refiners_from: int

    @classmethod
    def of(cls, shapes: dict[str, tuple]) -> "DiTConfig":
        return cls(Config.of(shapes), shapes["prompt_proj.weight"][1], shapes["embeddings.hk_music_token_embed.weight"][1],
                   min(int(k.split(".")[1]) for k in shapes if k.endswith("refiner_key")))


@dataclass
class Condition:
    text: torch.Tensor
    fixed: torch.Tensor
    music: torch.Tensor


class AceMusicFlash(nn.Module):
    def __init__(self, c: DiTConfig):
        super().__init__()
        self.config = c.core
        size = c.core.size
        self.target_proj = nn.Linear(LATENT, size)
        self.src_proj = nn.Linear(LATENT, size)
        self.proj_in = nn.Linear(4 * size, size)
        self.proj_out = nn.Linear(size, size)
        self.prompt_proj = nn.Linear(c.text, size)
        self.lyric_proj = nn.Linear(c.text, size)
        self.flow_head = nn.Linear(size, LATENT)
        self.t_embed = nn.Module()
        self.t_embed.mlp = nn.Sequential(nn.Linear(256, size), nn.SiLU(), nn.Linear(size, size))
        self.embeddings = nn.Module()
        self.embeddings.time_embed = nn.Embedding(4096, size)
        self.embeddings.mask_embed = nn.Embedding(2, size)
        self.embeddings.hk_music_token_embed = nn.Embedding(CODES, c.code)
        self.embeddings.hk_music_token_pair_proj = nn.Linear(c.code, size, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, size))
        self.register_buffer("silence_latents", torch.empty(1, 10000, LATENT))
        self.layers = nn.ModuleList([DiTBlock(c.core, i, i >= c.refiners_from) for i in range(c.core.layers)])
        self.final_norm = nn.RMSNorm(size, eps=1e-6)

    def _silence(self, at: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return self.silence_latents[:, (at % self.silence_latents.shape[1]).to(self.silence_latents.device)].to(like)

    def condition(self, prompt: torch.Tensor, lyrics: torch.Tensor, codes: torch.Tensor, frames: int) -> Condition:
        """Everything the song follows, in the dtype of `prompt`: the same on every step."""
        at = torch.arange(frames + frames % 2, device=prompt.device)  # frames go in pairs
        e, dtype = self.embeddings, prompt.dtype
        fifths = torch.where(at % 5 == 0, (at // 5 + 1).clamp_max(4095), 0)
        fixed = torch.cat((self.src_proj(self._silence(at, prompt)), e.mask_embed((at < frames).long())[None].to(dtype), e.time_embed(fifths)[None].to(dtype)), dim=-1)
        music = e.hk_music_token_pair_proj(e.hk_music_token_embed(codes[:, at.clamp_max(codes.shape[1] - 1)]).to(dtype))
        text = torch.cat((self.prompt_proj(prompt), self.lyric_proj(lyrics), self.vocal_ref_encoder.null_token.to(prompt)), dim=1)
        return Condition(text, fixed, music)

    def forward(self, x: torch.Tensor, sigma: float, song: Condition) -> torch.Tensor:
        frames = x.shape[-1]
        h = x.transpose(1, 2)
        if frames % 2:
            h = torch.cat((h, self._silence(torch.tensor([frames]), h)), dim=1)
        h = self.proj_in(torch.cat((self.target_proj(h), song.fixed), dim=-1)) + song.music
        freqs = torch.exp(-9.210340371976184 * torch.arange(128, dtype=torch.float32, device=x.device) / 128)  # ln 10000
        time = self.t_embed.mlp(torch.cat(((sigma * freqs).cos(), (sigma * freqs).sin()))[None].to(x.dtype))
        h = torch.cat((song.text, time[:, None], h), dim=1)
        start = song.text.shape[1] + 1
        rope = positions(self.config, 0, h.shape[1], x.device)
        for i, layer in enumerate(self.layers):
            h = layer(h, rope, start, backwards=i % 4 == 1)
        return self.flow_head(self.proj_out(self.final_norm(h[:, start:start + frames]))).transpose(1, 2)


# sound

class Snake(nn.Module):
    def __init__(self, width, over_channels=False):
        super().__init__()
        self.register_buffer("alpha", torch.empty(width))
        self.register_buffer("inverse_beta", torch.empty(width))
        self.shape = (1, -1, 1) if over_channels else (1, 1, 1, -1)

    def forward(self, x):
        alpha, inverse_beta = (b.to(x).view(self.shape) for b in (self.alpha, self.inverse_beta))
        return (x * alpha).sin_().square_().mul_(inverse_beta).add_(x)


class ConvTranspose2d(nn.Module):
    """Forge has no casting ConvTranspose2d: this one follows its input."""

    def __init__(self, channels, kernel, stride):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, channels, *kernel))
        self.bias = nn.Parameter(torch.empty(channels))
        self.stride, self.padding = stride, tuple((k - s) // 2 for k, s in zip(kernel, stride))

    def forward(self, x):
        return nn.functional.conv_transpose2d(x, self.weight.to(x), self.bias.to(x), stride=self.stride, padding=self.padding)


class Bottleneck(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.act, self.act2 = Snake(LATENT, True), Snake(inner, True)
        self.conv1 = nn.Conv1d(LATENT, inner, 1)
        self.conv2 = nn.Conv1d(inner, inner, 1)
        self.shortcut = nn.Conv1d(LATENT, inner, 1)

    def forward(self, x):
        return self.conv2(self.act2(self.conv1(self.act(x)))) + self.shortcut(x)


@dataclass(frozen=True)
class Level:
    wide: int
    narrow: int
    bins: int  # of the spectrum
    stride: tuple[int, int]  # in time and in frequency

    @classmethod
    def of(cls, shapes: dict[str, tuple], name: str) -> "Level":
        narrow, wide, _, _ = shapes[name + "conv1.weight"]
        kernel = shapes[name + "transposed_conv.weight"][2:]
        return cls(wide, narrow, shapes[name + "act.alpha"][0], tuple(k // 2 for k in kernel))


class SpectralBlock(nn.Module):
    def __init__(self, level: Level):
        super().__init__()
        self.stride = level.stride
        self.act = Snake(level.bins)
        self.conv1 = nn.Conv2d(level.wide, level.narrow, 3, padding=1)
        self.transposed_conv = ConvTranspose2d(level.narrow, tuple(max(3, 2 * s) for s in level.stride), level.stride)
        self.projection = nn.Conv2d(level.wide, level.narrow, 1)

    def forward(self, x):
        # one line at a time, so that nothing stays in memory longer than it is needed
        h = self.act(x)
        h = self.conv1(h)
        h = self.act(h)
        h = self.transposed_conv(h)
        shortcut = self.projection(x)
        if self.stride != (1, 1):
            shortcut = interpolate(shortcut, scale_factor=self.stride, mode="nearest")
        return h.add_(shortcut)


@dataclass(frozen=True)
class DecoderConfig:
    split: Level
    levels: tuple[Level, ...]

    @classmethod
    def of(cls, shapes: dict[str, tuple]) -> "DecoderConfig":
        count = sum(k.startswith("decoder_stream.") and k.endswith(".act.alpha") for k in shapes)
        return cls(Level.of(shapes, "pre_split_block."), tuple(Level.of(shapes, f"decoder_stream.{i}.") for i in range(count)))


class SoundDecoder(nn.Module):
    """Draws the spectrum of the two channels, and plays it."""

    # Latent frames at a time, and how many are left out on each side of a cut: six are enough for it not to be heard.
    # ComfyUI takes 128 at a time, which needs more memory than an 8 GB GPU that also draws the screen has to spare.
    REACH, EDGE = 48, 8
    working_memory = 1200 * 2**20

    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.rows = c.split.bins
        self.bottleneck_block = Bottleneck(c.split.wide * c.split.bins)
        self.pre_split_block = SpectralBlock(c.split)
        self.decoder_stream = nn.Sequential(*(SpectralBlock(level) for level in c.levels))
        self.output_conv = nn.Conv2d(c.levels[-1].narrow, 2, 7, padding=3)

    def _piece(self, z, window):
        """Half precision is enough for it, except for the rare spectrum that does not fit in 16 bits."""
        sound = self._sound(z, window)
        return sound if z.dtype == torch.float32 or bool(sound.isfinite().all()) else self._sound(z.float(), window)

    def _sound(self, z, window):
        frames = z.shape[-1]
        h = self.bottleneck_block(z).unflatten(1, (-1, self.rows)).transpose(2, 3)
        sides = []
        for side in self.pre_split_block(h).chunk(2, dim=1):
            real, imaginary = self.output_conv(self.decoder_stream(side)).float().unbind(1)
            spectrum = pad(torch.complex(real, imaginary).transpose(1, 2), (0, 0, 0, 1))
            sides.append(torch.istft(spectrum, 4096, 480, window=window, length=frames * RATIO + 240)[:, :frames * RATIO])
        return torch.stack(sides, dim=1)

    def decode(self, latent: torch.Tensor, on_chunk=None) -> torch.Tensor:
        """[B, 2, samples] on the CPU."""
        frames, window = latent.shape[-1], torch.hann_window(4096, device=latent.device)
        last = max(0, frames - self.REACH)
        out, done = [], 0
        for start in (*range(0, last, self.REACH - 2 * self.EDGE), last):
            end = min(start + self.REACH, frames)
            sure = end if start == last else end - self.EDGE
            out.append(self._piece(latent[..., start:end], window)[..., (done - start) * RATIO:(sure - start) * RATIO].cpu())
            done = sure
            if on_chunk is not None:
                on_chunk(done / frames)
        return torch.cat(out, dim=-1)

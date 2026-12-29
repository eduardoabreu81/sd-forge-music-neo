"""What ACE-Step 1.5 reads and writes before the diffusion: prompts, and the audio codes of its language model.

Adapted from ComfyUI (GPL-3.0), after ACE-Step (MIT). The prompts are those the models were trained on, word for word.
"""

import math
from dataclasses import dataclass

import torch
from backend.quant_ops import QuantizedTensor

from .lm import KVCache, LanguageModel

PAD = 151643  # <|endoftext|>
FIRST_CODE, LAST_CODE = 151669, 215669
CODES_PER_SECOND = 5


@dataclass
class Prompts:
    style: str
    lyrics: str
    song: str
    nothing: str  # the song without its musical data, for the guidance of the composer


def prompts(style: str, lyrics: str, seconds: float, bpm: int, time_signature: str, key: str, language: str) -> Prompts:
    style = style.strip()
    seconds = math.ceil(seconds)
    instruction = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"

    def song(thought):
        return (f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n# Caption\n{style}\n\n# Lyric\n{lyrics.strip()}\n<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n{thought}\n</think>\n\n<|im_end|>\n")

    return Prompts(
        style=(f"{instruction}# Caption\n{style}\n\n# Metas\n- bpm: {bpm}\n- timesignature: {time_signature}\n- keyscale: {key}\n"
               f"- duration: {seconds} seconds\n<|endoftext|>\n<|endoftext|>"),
        lyrics=f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|><|endoftext|>",
        song=song(f"bpm: {bpm}\nduration: {seconds}\nkeyscale: {key}\ntimesignature: {time_signature}"),
        nothing=song(""),
    )


def real_tokens(ids: list[int], pad: int = PAD) -> list[bool]:
    """Which tokens count: the padding on the left does not, nor anything from the first <|endoftext|> on."""
    first = next((i for i, token in enumerate(ids) if token != pad), len(ids))
    end = next((i for i in range(first, len(ids)) if ids[i] == pad), len(ids))
    return [first <= i < end for i in range(len(ids))]


def encode(lm: LanguageModel, ids: list[int], device, dtype, pad: int = PAD) -> torch.Tensor:
    return lm(torch.tensor([ids], device=device), dtype, padding=torch.tensor([real_tokens(ids, pad)], device=device))


def filtered(logits: torch.Tensor, temperature: float, top_p: float, top_k: int, min_p: float) -> torch.Tensor:
    lowest = torch.finfo(logits.dtype).min
    if top_k > 0:
        logits = logits.masked_fill(logits < logits.topk(min(top_k, logits.shape[-1])).values[..., -1:], lowest)
    if min_p > 0:
        p = logits.softmax(-1)
        logits = logits.masked_fill(p < min_p * p.amax(-1, keepdim=True), lowest)
    if top_p < 1:
        values, order = logits.sort(descending=True)
        p = values.softmax(-1)
        # a token goes when the ones before it already add up to top_p
        logits = values.masked_fill(p.cumsum(-1) - p > top_p, lowest).gather(-1, order.argsort(-1))
    return logits / temperature


def compose(lm: LanguageModel, song: list[int], nothing: list[int], count: int, seed: int, device, dtype, on_token, *,
            cfg: float = 2.0, temperature: float = 0.85, top_p: float = 0.9, top_k: int = 0, min_p: float = 0.0,
            first: int = FIRST_CODE, last: int = LAST_CODE, pad: int = PAD) -> torch.Tensor:
    """`count` audio codes [1, count]. `on_token(i)` runs after each, and may stop by raising."""
    rows = [song] if cfg == 1 else [song, nothing]
    width = max(map(len, rows))
    rows = [[pad] * (width - len(row)) + row for row in rows]
    ids = torch.tensor(rows, device=device)
    padding = torch.ones(len(rows), width + count, dtype=torch.bool, device=device)
    padding[:, :width] = torch.tensor([real_tokens(row, pad) for row in rows], device=device)
    cache = KVCache(lm.config, len(rows), width + count, device, dtype)
    generator = torch.Generator(device).manual_seed(seed)
    codes = torch.empty(1, count, dtype=torch.long, device=device)
    # the scores are only for the audio codes: their rows of the embedding, which is also the output matrix. Kept on the
    # GPU, since the embedding itself may stay in system RAM
    output = lm.embed_tokens.weight
    output = (output.dequantize() if isinstance(output, QuantizedTensor) else output)[first:last].to(device, dtype)

    for i in range(count):
        hidden = lm(ids, dtype, cache, padding[:, :cache.length + ids.shape[1]])[:, -1:]
        logits = torch.nn.functional.linear(hidden, output)[:, 0]
        logits = logits[:1] if cfg == 1 else logits[1:] + cfg * (logits[:1] - logits[1:])
        if temperature > 0:
            # drawn over the whole vocabulary: on a GPU the draw depends on its size, and seeds should match ComfyUI's
            everything = logits.new_full((1, lm.config.vocab_size), torch.finfo(logits.dtype).min)
            everything[:, first:last] = filtered(logits, temperature, top_p, top_k, min_p)
            token = torch.multinomial(everything.softmax(-1), 1, generator=generator)
        else:
            token = filtered(logits, 1.0, top_p, top_k, min_p).argmax(-1, keepdim=True) + first
        codes[:, i] = token[:, 0] - first
        ids = token.expand(len(rows), 1)
        on_token(i)
    return codes


"""The Oobleck audio VAE of Stable Audio, shared by ACE-Step 1.5 and YuE2.

Adapted from ComfyUI (GPL-3.0), after Stability AI's stable-audio-tools (MIT). The published weights keep every convolution
as a direction and a length (weight norm): plain_weights() folds the two once, at load, instead of on every call.
"""

import math

import torch
from torch import nn

OVERLAP = 16  # latent frames each side: more than any sample of the output can see
CHUNK = 128  # latent frames at a time: larger ones are no faster
WORKING_MEMORY = (CHUNK + 2 * OVERLAP) * 11 * 2**20  # measured with ACE-Step's, the larger of the two


def in_pieces(decoder, latent: torch.Tensor, ratio: int, chunk: int, on_chunk=None) -> torch.Tensor:
    """Decodes a song of any length a stretch at a time. They join without a seam. `ratio`: samples per latent frame."""
    frames = latent.shape[-1]
    out = torch.empty(latent.shape[0], 2, frames * ratio, dtype=torch.float32)
    for start in range(0, frames, chunk):
        end = min(start + chunk, frames)
        left, right = max(0, start - OVERLAP), min(frames, end + OVERLAP)
        piece = decoder(latent[..., left:right])
        out[..., start * ratio:end * ratio] = piece[..., (start - left) * ratio:(end - left) * ratio].float().cpu()
        if on_chunk is not None:
            on_chunk(end / frames)
    return out


class Snake(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        alpha, beta = (p[None, :, None].to(x).exp() for p in (self.alpha, self.beta))
        return x + torch.sin(x * alpha).square() / (beta + 1e-9)


class ConvTranspose1d(nn.Module):
    """Forge has no casting ConvTranspose1d: this one follows its input."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels, kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.options = {"stride": stride, "padding": padding, "output_padding": output_padding}

    def forward(self, x):
        return nn.functional.conv_transpose1d(x, self.weight.to(x), self.bias.to(x), **self.options)


class ResidualUnit(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            Snake(channels), nn.Conv1d(channels, channels, 7, dilation=dilation, padding=3 * dilation),
            Snake(channels), nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x):
        return x + self.layers(x)


def _units(channels):
    return [ResidualUnit(channels, dilation) for dilation in (1, 3, 9)]


class Level(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class Oobleck(nn.Module):
    working_memory = WORKING_MEMORY

    def __init__(self, channels: list[int], strides: list[int], latent: int = 64, audio: int = 2):
        """`channels` of every level from the audio to the latent, one more than `strides`."""
        super().__init__()
        self.ratio = math.prod(strides)
        pairs = list(zip(channels, channels[1:], strides))
        self.encoder = Level(
            nn.Conv1d(audio, channels[0], 7, padding=3),
            *(Level(*_units(a), Snake(a), nn.Conv1d(a, b, 2 * s, stride=s, padding=math.ceil(s / 2))) for a, b, s in pairs),
            Snake(channels[-1]), nn.Conv1d(channels[-1], 2 * latent, 3, padding=1),
        )
        self.decoder = Level(
            nn.Conv1d(latent, channels[-1], 7, padding=3),
            *(Level(Snake(b), ConvTranspose1d(b, a, 2 * s, stride=s, padding=math.ceil(s / 2), output_padding=s % 2), *_units(a))
              for a, b, s in reversed(pairs)),
            Snake(channels[0]), nn.Conv1d(channels[0], audio, 7, padding=3, bias=False),
        )

    def encode(self, audio: torch.Tensor, chunk: int = CHUNK) -> torch.Tensor:
        """The mean latent [B, 64, T] of [B, 2, samples]: the same audio always gives the same latent."""
        frames = audio.shape[-1] // self.ratio
        out = []
        for start in range(0, frames, chunk):
            end = min(start + chunk, frames)
            left, right = max(0, start - OVERLAP), min(frames, end + OVERLAP)
            piece = self.encoder(audio[..., left * self.ratio:right * self.ratio]).chunk(2, dim=1)[0]
            out.append(piece[..., start - left:end - left])
        return torch.cat(out, dim=-1)

    def decode(self, latent: torch.Tensor, chunk: int = CHUNK, on_chunk=None) -> torch.Tensor:
        """[B, 2, samples] on the CPU."""
        return in_pieces(self.decoder, latent, self.ratio, chunk, on_chunk)


def _usual(names: dict) -> dict:
    """With the names weight norm used to have. Newer PyTorch gives it others, and the all-in-one checkpoint has those."""
    new = {"parametrizations.weight.original0": "weight_g", "parametrizations.weight.original1": "weight_v"}
    return {next((k[:-len(a)] + b for a, b in new.items() if k.endswith(a)), k): v for k, v in names.items()}


def plain_weights(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The state dict with weight norm folded into ordinary weights."""
    sd, out = _usual(sd), {}
    for key, value in sd.items():
        if key.endswith(".weight_g"):
            continue
        if key.endswith(".weight_v"):
            v = value.float()
            norm = torch.linalg.vector_norm(v, dim=tuple(range(1, v.ndim)), keepdim=True)
            out[key[:-2]] = v * (sd[key[:-1] + "g"].float() / norm)
        else:
            out[key] = value.float()
    return out


def shape_of(shapes: dict[str, tuple]) -> tuple[list[int], list[int]]:
    """Channels and strides, from the shapes of the weights: decoder.layers.N.layers.1 goes from the latent to the audio."""
    shapes, channels, strides = _usual(shapes), [], []
    level = 1
    while (key := f"decoder.layers.{level}.layers.1.weight_v") in shapes:
        wide, narrow, kernel = shapes[key]
        channels.append(wide)
        strides.append(kernel // 2)
        level += 1
    return [narrow, *reversed(channels)], strides[::-1]

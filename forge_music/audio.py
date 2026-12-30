"""Songs in and out of files."""

import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from scipy.signal import lfilter, resample_poly

RATE = 48000
LOUDNESS = -14.0  # LUFS, what the streaming services play at
PEAK = 10 ** (-1 / 20)  # 1 dB under the limit
FORMATS = {"flac": ("flac", "s32", None), "wav": ("pcm_s24le", "s32", None), "mp3": ("libmp3lame", "s16p", 320000)}
TAG = "forge_music"  # where the settings of the song are, as JSON

# ITU-R BS.1770: how the ear weighs a sound, for 48 kHz
SHELF = ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585])
HIGHPASS = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])


def loudness(audio: np.ndarray, rate: int = RATE) -> float:
    """Integrated loudness in LUFS of [channels, samples]."""
    if rate != RATE:
        audio = resample_poly(audio, RATE, rate, axis=1)
    block, step = int(0.4 * RATE), int(0.1 * RATE)
    if audio.shape[1] < block:
        return -np.inf
    weighted = lfilter(*HIGHPASS, lfilter(*SHELF, audio.astype(np.float64)))
    power = np.concatenate((np.zeros((len(audio), 1)), np.cumsum(weighted**2, axis=1)), axis=1)
    starts = np.arange(0, audio.shape[1] - block + 1, step)
    blocks = ((power[:, starts + block] - power[:, starts]) / block).sum(axis=0)
    level = -0.691 + 10 * np.log10(np.maximum(blocks, 1e-12))
    loud = blocks[level > -70]
    if not len(loud):
        return -np.inf
    # quiet passages do not count
    gate = -0.691 + 10 * np.log10(loud.mean()) - 10
    return float(-0.691 + 10 * np.log10(blocks[(level > -70) & (level > gate)].mean()))


def even(audio: torch.Tensor, rate: int = RATE) -> torch.Tensor:
    """The song at the same loudness as any other, without clipping."""
    level = loudness(audio.numpy(), rate)
    gain = 10 ** ((LOUDNESS - level) / 20) if np.isfinite(level) else 1.0
    peak = audio.abs().max().item()
    return audio * min(gain, PEAK / peak if peak > 0 else 1.0)


def save(audio: torch.Tensor, path: Path, tags: dict[str, str], rate: int = RATE) -> None:
    """[2, samples], in the format of the file name."""
    codec, sample_format, bit_rate = FORMATS[path.suffix[1:]]
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = audio.clamp(-1, 1).numpy()
    if sample_format == "s32":
        samples = (samples.astype(np.float64) * (2**23 - 1)).round().astype(np.int32) << 8
        data, layout = samples.T.reshape(1, -1).copy(), "s32"
    else:
        data, layout = (samples * 32767).round().astype(np.int16), "s16p"
    if path.suffix == ".wav" and TAG in tags:  # keeps only the fields it knows
        tags = {**tags, "comment": f"{tags.get('comment', '')}\n\n{TAG}: {tags[TAG]}"}
    with av.open(str(path), "w") as out:
        out.metadata.update(tags)
        stream = out.add_stream(codec, rate=rate, layout="stereo")
        stream.format = sample_format
        if bit_rate:
            stream.bit_rate = bit_rate
        frame = av.AudioFrame.from_ndarray(data, format=layout, layout="stereo")
        frame.sample_rate, frame.time_base, frame.pts = rate, Fraction(1, rate), 0
        fifo = av.AudioFifo()
        fifo.write(frame)
        size = stream.codec_context.frame_size or 4096
        while (piece := fifo.read(size, partial=True)) is not None:
            out.mux(stream.encode(piece))
        out.mux(stream.encode(None))


def load(path: str, seconds: float | None = None) -> torch.Tensor:
    """[1, 2, samples] at 48 kHz, whatever the file is. Only the first `seconds`, if given."""
    pieces, have, want = [], 0, None if seconds is None else int(seconds * RATE)
    with av.open(path) as source:
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        for frame in source.decode(audio=0):
            for out in resampler.resample(frame):
                pieces.append(out.to_ndarray())
                have += out.samples
            if want is not None and have >= want:
                break
    if not pieces:
        raise ValueError("There is no sound in this file")
    return torch.from_numpy(np.concatenate(pieces, axis=1)[:, :want].copy())[None]


def tags(path: str) -> dict:
    """The settings a song was made with, from its file."""
    with av.open(path) as source:
        found = {k.lower(): v for k, v in (*source.metadata.items(), *(source.streams.audio[0].metadata.items()))}
    text = found.get(TAG) or found.get("comment", "").rpartition(f"{TAG}: ")[2]
    return json.loads(text) if text.startswith("{") else {}

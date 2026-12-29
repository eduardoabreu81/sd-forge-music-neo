"""Finds the music models in Forge Neo's folders.

A file is known by the names and shapes of its weights, read from its header: what it is called does not matter.
"""

import json
import os
import struct
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .contracts import ModelFile

HEADER_LIMIT = 100 * 2**20
_headers: dict[tuple, dict] = {}


def header(path: Path) -> dict[str, dict]:
    """The header of a .safetensors file, or nothing if it cannot be read. Kept until the file changes."""
    try:
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in _headers:
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                _headers[key] = json.loads(f.read(size)) if size < HEADER_LIMIT else {}
                _headers[key].pop("__metadata__", None)
        return _headers[key]
    except (OSError, ValueError, struct.error):
        return {}


@dataclass(frozen=True)
class Part:
    """The weights of one network: a file, or the ones of a file that start with `prefix`."""

    path: Path
    prefix: str = ""

    def _own(self) -> dict[str, dict]:
        return {k[len(self.prefix):]: v for k, v in header(self.path).items() if k.startswith(self.prefix)}

    def shapes(self) -> dict[str, tuple]:
        return {k: tuple(v["shape"]) for k, v in self._own().items()}

    def size(self) -> int:
        return sum(end - start for start, end in (v["data_offsets"] for v in self._own().values()))


@dataclass
class Model:
    file: ModelFile
    parts: dict[str, Part] = field(default_factory=dict)


def _shape(path: Path, key: str) -> tuple:
    return tuple(header(path).get(key, {}).get("shape", ()))


# ACE-Step 1.5

ACE_LYRICS = "encoder.lyric_encoder.layers.0.input_layernorm.weight"
EMBED = "model.embed_tokens.weight"
ACE_NEEDS = {
    "text": "its text encoder (qwen_0.6b_ace15)",
    "composer": "its language model (qwen_1.7b_ace15 or qwen_4b_ace15)",
    "vae": "its VAE (ace_1.5_vae)",
}


def _ace_part(path: Path) -> str | None:
    embed = _shape(path, EMBED)
    if embed == (151669, 1024):
        return "text"
    if embed[:1] == (217204,):
        return "composer"
    # ten times up, then six: the first two levels of its decoder
    if _shape(path, "decoder.layers.1.layers.1.weight_v") == (2048, 1024, 20) and _shape(path, "decoder.layers.2.layers.1.weight_v")[-1:] == (12,):
        return "vae"
    return None


def _ace_step(path: Path, loose: dict[str, Part]) -> dict[str, Part] | None:
    names = header(path)
    if ACE_LYRICS in names:
        return {"dit": Part(path), **loose}
    if "model.diffusion_model." + ACE_LYRICS in names:
        parts = {"dit": Part(path, "model.diffusion_model."), "vae": Part(path, "vae.")}
        for prefix, name in (("text_encoders.qwen3_06b.transformer.", "text"), ("text_encoders.qwen3_2b.transformer.", "composer"),
                             ("text_encoders.qwen3_4b.transformer.", "composer")):
            if prefix + EMBED in names:
                parts[name] = Part(path, prefix + "model.")
        return parts
    return None


# YuE2


def _yue2(path: Path) -> dict[str, Part] | None:
    names = header(path)
    if "model.diffusion_model.latent_pos_embed.pe" not in names or "text_encoders.yue2_tokenizer_json" not in names:
        return None
    return {"dit": Part(path, "model.diffusion_model."), "composer": Part(path, "text_encoders.model."), "vae": Part(path, "vae."),
            "tokenizer": Part(path, "text_encoders.yue2_tokenizer_json")}


def files(folders: Iterable[str | os.PathLike]) -> list[Path]:
    found = {}
    for folder in folders:
        if folder and os.path.isdir(folder):
            for base, _, names in os.walk(folder, followlinks=True):
                found.update({os.path.normcase(os.path.abspath(os.path.join(base, n))): Path(base, n)
                              for n in names if n.lower().endswith((".safetensors", ".sft"))})
    return sorted(found.values(), key=lambda p: p.name.lower())


def scan(folders: Iterable[str | os.PathLike]) -> dict[str, Model]:
    paths = files(folders)
    loose: dict[str, Part] = {}
    for path in paths:
        name = _ace_part(path)
        # of several language models, the 1.7B: the 4B is slower, and needs twice the memory
        if name and (name not in loose or (name == "composer" and _shape(path, EMBED)[1] < _shape(loose[name].path, EMBED)[1])):
            loose[name] = Part(path, "" if name == "vae" else "model.")

    models = {}
    for path in paths:
        family, parts, needs = "ace_step_15", _ace_step(path, loose), ACE_NEEDS
        if parts is None:
            family, parts, needs = "yue2", _yue2(path), {}
        if parts is None:
            continue
        name = path.name if path.name not in models else str(path)
        missing = tuple(text for part, text in needs.items() if part not in parts)
        models[name] = Model(ModelFile(name, family, sum(p.size() for p in parts.values()), missing), parts)
    return models

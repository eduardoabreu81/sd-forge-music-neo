"""Finds the music models in Forge Neo's folders.

A file is known by the names and shapes of its weights, read from its header: what it is called does not matter.
"""

import json
import os
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import chain, count
from pathlib import Path

from .contracts import ModelFile

HEADER_LIMIT = 100 * 2**20
SUFFIXES = (".safetensors", ".sft")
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
    width: int = 0


@dataclass(frozen=True)
class LoraFile:
    path: Path
    family: str
    width: int

    def author(self) -> dict:
        """The configuration it came with, or nothing."""
        folder = self.path.parent
        places = [folder / f"{self.path.stem}{end}" for end in (".metadata.json", ".adapter_config.json", "_config.json")]
        if sum(p.suffix.lower() in SUFFIXES for p in folder.iterdir()) == 1:
            places.append(folder / "adapter_config.json")
        for place in places:
            try:
                found = json.loads(place.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(found, dict):
                return found
        return {}

    def scale(self) -> float | None:
        """Alpha / rank, if the configuration has them."""
        found = self.author()
        training = found.get("training") or {}
        rank, alpha = found.get("r") or training.get("rank"), found.get("lora_alpha") or training.get("alpha")
        return alpha / (rank**0.5 if found.get("use_rslora") else rank) if rank and alpha else None


def _shape(path: Path, key: str) -> tuple:
    return tuple(header(path).get(key, {}).get("shape", ()))


@dataclass(frozen=True)
class Kind:
    """How to know the files of a family. `own` gives the parts that come in the main file, or nothing if it is another file.
    `loose` names the part that a file of its own holds, and `needs` says what to download for each part."""

    family: str
    own: Callable[[Path], dict[str, Part] | None]
    loose: Callable[[Path], dict[str, Part]] = lambda path: {}
    needs: dict[str, str] = field(default_factory=dict)
    width: Callable[[Part], int] = lambda dit: 0  # of the diffusion model, which its LoRAs have to share
    lora_width: Callable[[Path], int] = lambda path: 0  # of the model a LoRA is for, or nothing if it is not one of these
    sizes: dict[int, str] = field(default_factory=dict)  # what people call each width
    variants: tuple[str, ...] = ()  # told apart by the file name, the first if it says nothing: their weights look the same


EMBED = "model.embed_tokens.weight"
DIFFUSION = "model.diffusion_model."
ACE_LYRICS = "encoder.lyric_encoder.layers.0.input_layernorm.weight"


def _ace_step(path: Path) -> dict[str, Part] | None:
    names = header(path)
    if ACE_LYRICS in names:
        return {"dit": Part(path)}
    if DIFFUSION + ACE_LYRICS not in names:
        return None
    parts = {"dit": Part(path, DIFFUSION), "vae": Part(path, "vae.")}
    for prefix, name in (("text_encoders.qwen3_06b.transformer.", "text"), ("text_encoders.qwen3_2b.transformer.", "composer"),
                         ("text_encoders.qwen3_4b.transformer.", "composer")):
        if prefix + EMBED in names:
            parts[name] = Part(path, prefix + "model.")
    return parts


def _ace_step_part(path: Path) -> dict[str, Part]:
    embed = _shape(path, EMBED)
    if embed == (151669, 1024):
        return {"text": Part(path, "model.")}
    if embed[:1] == (217204,):
        return {"composer": Part(path, "model.")}
    # ten times up, then six: the first two levels of its decoder
    if _shape(path, "decoder.layers.1.layers.1.weight_v") == (2048, 1024, 20) and _shape(path, "decoder.layers.2.layers.1.weight_v")[-1:] == (12,):
        return {"vae": Part(path)}
    return {}


def _ace_step_width(dit: Part) -> int:
    return dit.shapes().get("decoder.layers.0.self_attn_norm.weight", (0,))[0]


def _ace_step_lora_width(path: Path) -> int:
    names = header(path)
    for key, value in names.items():
        # both the ones of ACE-Step's trainer and of LyCORIS name the layers as the model does
        name = key.replace("_", ".")
        if "layers." not in name or "cross.attn." not in name or not any(f".{x}.proj." in name for x in "qkv"):
            continue
        if key.endswith((".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight", ".hada_w1_b")):
            width = value["shape"][1]
        elif key.endswith(".lokr_w1"):
            layer = key.removesuffix("lokr_w1")
            other = names.get(layer + "lokr_w2") or names.get(layer + "lokr_w2_b")
            width = value["shape"][1] * other["shape"][1] if other else 0
        else:
            continue
        return width if width in ACE_SIZES else 0
    return 0


ACE_SIZES = {2048: "2B", 2560: "XL"}


def _yue2(path: Path) -> dict[str, Part] | None:
    names = header(path)
    if DIFFUSION + "latent_pos_embed.pe" not in names or "text_encoders.yue2_tokenizer_json" not in names:
        return None
    return {"dit": Part(path, DIFFUSION), "composer": Part(path, "text_encoders.model."), "vae": Part(path, "vae."),
            "tokenizer": Part(path, "text_encoders.yue2_tokenizer_json")}


def _minimax(path: Path) -> dict[str, Part] | None:
    return {"dit": Part(path)} if "diffusion_transformer.transformer.layers.0.pre_norm.gamma" in header(path) else None


def _minimax_part(path: Path) -> dict[str, Part]:
    names = header(path)
    if "model.audio_decoder.norm.weight" in names and "tokenizer_json" in names:
        return {"composer": Part(path, "model."), "tokenizer": Part(path, "tokenizer_json")}
    return {"vae": Part(path)} if "dec_in_proj.weight" in names and "decoder.model.0.weight_g" in names else {}


def _ace_flash(path: Path) -> dict[str, Part] | None:
    if DIFFUSION + "embeddings.hk_music_token_pair_proj.weight" not in header(path):
        return None
    text = "text_encoders."
    return {"dit": Part(path, DIFFUSION), "vae": Part(path, "vae."), "composer": Part(path, text + "lm."), "style": Part(path, text + "prompt_encoder."),
            "lyrics": Part(path, text + "lyrics_encoder."), "tokenizer": Part(path, text + "ace_lm_tokenizer_json"),
            "text_tokenizer": Part(path, text + "ace_dit_tokenizer_json")}


KINDS = (
    Kind("ace_step_15", _ace_step, _ace_step_part, {
        "text": "its text encoder (qwen_0.6b_ace15)", "composer": "its language model (qwen_1.7b_ace15 or qwen_4b_ace15)", "vae": "its VAE (ace_1.5_vae)"},
        _ace_step_width, _ace_step_lora_width, ACE_SIZES, ("turbo", "sft", "base")),
    Kind("yue2", _yue2),
    Kind("minimax_music_3", _minimax, _minimax_part, {
        "composer": "its text encoder (minimax_music3_text_encoder_pruned_int8_convrot)", "vae": "its VAE (minimax_music3_dav)"}),
    Kind("ace_music_flash", _ace_flash),
)


def files(folders: Iterable[str | os.PathLike]) -> list[Path]:
    found = {}
    for folder in folders:
        if folder and os.path.isdir(folder):
            for base, _, names in os.walk(folder, followlinks=True):
                found.update({os.path.normcase(os.path.abspath(os.path.join(base, n))): Path(base, n)
                              for n in names if n.lower().endswith(SUFFIXES)})
    return sorted(found.values(), key=lambda p: p.name.lower())


def scan(folders: Iterable[str | os.PathLike]) -> dict[str, Model]:
    paths = files(folders)
    models = {}
    for kind in KINDS:
        loose: dict[str, Part] = {}
        for path in paths:
            for name, part in kind.loose(path).items():
                # of several that fit, the smallest: it is the quantized one, or the smaller language model
                if name not in loose or path.stat().st_size < loose[name].path.stat().st_size:
                    loose[name] = part
        for path in paths:
            parts = kind.own(path)
            if parts is None:
                continue
            parts = {**loose, **parts}
            name = path.name if path.name not in models else str(path)
            missing = tuple(text for part, text in kind.needs.items() if part not in parts)
            variant = next((v for v in kind.variants if v in path.stem.lower()), kind.variants[0] if kind.variants else "")
            file = ModelFile(name, kind.family, sum(p.size() for p in parts.values()), missing, variant)
            models[name] = Model(file, parts, kind.width(parts["dit"]))
    return models


def loras(folders: Iterable[str | os.PathLike]) -> dict[str, LoraFile]:
    """The LoRAs of the music models, under the names the interface gives them."""
    found: dict[str, LoraFile] = {}
    for path in files(folders):
        for kind in KINDS:
            if width := kind.lora_width(path):
                # adapter_model says nothing: the folder it came in does
                name = path.parent.name if path.stem in ("adapter_model", "pytorch_lora_weights") else path.stem
                if name in found:  # a path would not do: these names go in tags, which end the name at a colon
                    name = f"{path.parent.name}/{name}"
                tries = chain([name], (f"{name} ({i})" for i in count(2)))
                found[next(n for n in tries if n not in found)] = LoraFile(path, kind.family, width)
    return found


def size_name(family: str, width: int) -> str:
    return next(kind.sizes.get(width, "") for kind in KINDS if kind.family == family)

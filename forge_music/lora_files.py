"""What is known about a LoRA besides its weights: the files next to it, under its name.

The words, the strength and the notes are in the .json that Forge Neo writes for the LoRAs of images, and the cover has the names
it looks for. The sample is ours: a sound file with the name of the LoRA.
"""

import json
import shutil
from pathlib import Path

IMAGES = (".png", ".jpg", ".jpeg", ".webp")
SOUNDS = (".flac", ".mp3", ".wav", ".ogg", ".m4a")


def _json(path: Path) -> dict:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def beside(lora: Path, end: str) -> Path:
    return lora.with_name(lora.stem + end)


def _newest(lora: Path, ends: tuple[str, ...]) -> Path | None:
    found = [p for end in ends for p in (beside(lora, end), beside(lora, f".preview{end}")) if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime_ns, default=None)


def cover(lora: Path) -> Path | None:
    return _newest(lora, IMAGES)


def sample(lora: Path) -> Path | None:
    return _newest(lora, SOUNDS)


def notes(lora: Path, author: dict) -> tuple[str, float, str]:
    """The words it needs in the style, the strength to start from, and what there is to say about it. What the user wrote wins
    over `author`, the configuration it came with."""
    ours, inference = _json(beside(lora, ".json")), author.get("inference") or {}
    words = ours.get("activation text")
    if words is None:
        words = ", ".join(map(str, inference.get("trigger_words") or ()))
    note = ours.get("notes") or ours.get("description") or author.get("description") or ""
    try:
        strength = float(ours.get("preferred weight") or inference.get("recommended_strength") or 1.0)
    except (TypeError, ValueError):
        strength = 1.0
    return str(words).strip(), strength, str(note).strip()


def save(lora: Path, words: str, strength: float, note: str, new_cover: str | None, new_sample: str | None) -> None:
    path = beside(lora, ".json")
    kept = _json(path)
    if path.exists() and not kept and path.stat().st_size > 2:
        raise ValueError(f"{path.name} cannot be read, so it was left as it is")
    kept.update({"activation text": words.strip(), "preferred weight": float(strength), "notes": note.strip()})
    path.write_text(json.dumps(kept, indent=4, ensure_ascii=False), encoding="utf-8")
    if new_cover and not _same(new_cover, cover(lora)):
        _save_cover(lora, new_cover)
    if new_sample and not _same(new_sample, sample(lora)):
        # copyfile, so that it becomes the newest one
        shutil.copyfile(new_sample, beside(lora, Path(new_sample).suffix.lower()))


def _same(new: str, old: Path | None) -> bool:
    return old is not None and Path(new).stat().st_size == old.stat().st_size and Path(new).read_bytes() == old.read_bytes()


def _save_cover(lora: Path, source: str) -> None:
    from PIL import Image, ImageOps

    # over the one there is, as Forge does: with two, it might show the other
    target = cover(lora) or beside(lora, ".preview.png")
    with Image.open(source) as image:
        ImageOps.exif_transpose(image).convert("RGB").save(target)

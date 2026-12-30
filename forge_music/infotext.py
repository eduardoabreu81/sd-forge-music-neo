"""What a song was made with, for people and for files."""

import json
from dataclasses import asdict
from pathlib import Path

from .contracts import Request, Track
from .families import FAMILIES
from .lora_tags import written


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def details(track: Track) -> str:
    r = track.request
    parts = [f"Seed: {track.seed}", f"Length: {clock(track.seconds)}", f"Model: {r.model}"]
    # an advanced setting left at its default says nothing about the song
    parts += [f"{c.label}: {c.text(r.settings[c.name])}" for c in FAMILIES[r.family].controls
              if c.name in r.settings and not (c.advanced and r.settings[c.name] == c.default)]
    return ", ".join(parts)


def recipe(track: Track, indent: int | None = None) -> str:
    """All that is needed to make this one song again, as JSON."""
    return json.dumps({**asdict(track.request), "seed": track.seed, "songs": 1}, ensure_ascii=False, indent=indent)


def tags(track: Track) -> dict[str, str]:
    from .audio import TAG

    r: Request = track.request
    comment = "\n\n".join(filter(None, (written(r.style, r.loras), r.lyrics.strip(), details(track))))
    return {"title": r.style.splitlines()[0][:80], "comment": comment, TAG: recipe(track)}


def beside(track: Track, song: Path) -> None:
    """The same settings in a file next to the song, for who wants to read them without a player."""
    song.with_suffix(".json").write_text(recipe(track, indent=2) + "\n", encoding="utf-8")

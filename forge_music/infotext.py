"""What a song was made with, for people and for files."""

import json
from dataclasses import asdict

from .contracts import Request, Track
from .families import FAMILIES


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def details(track: Track) -> str:
    r = track.request
    parts = [f"Seed: {track.seed}", f"Length: {clock(track.seconds)}", f"Model: {r.model}"]
    # an advanced setting left at its default says nothing about the song
    parts += [f"{c.label}: {c.text(r.settings[c.name])}" for c in FAMILIES[r.family].controls
              if c.name in r.settings and not (c.advanced and r.settings[c.name] == c.default)]
    if r.loras:
        parts.append("LoRA: " + ", ".join(f"{name} ({strength:g})" for name, strength in r.loras))
    return ", ".join(parts)


def tags(track: Track) -> dict[str, str]:
    from .audio import TAG

    r: Request = track.request
    comment = "\n\n".join(filter(None, (r.style, r.lyrics.strip(), details(track))))
    return {"title": r.style.splitlines()[0][:80], "comment": comment, TAG: json.dumps({**asdict(r), "seed": track.seed, "songs": 1}, ensure_ascii=False)}

"""LoRAs in the style, written as in the prompt of an image: <lora:name:strength>."""

import re

from .contracts import LoraCard

TAG = re.compile(r"<lora:([^:>]+)(?::([^>]*))?>")


def names(style: str | None) -> list[str]:
    return [m[1] for m in TAG.finditer(style or "")]


def split(style: str | None) -> tuple[str, list[tuple[str, float]]]:
    """The style without the tags, which the model must not read, and the LoRAs with their strengths."""
    found = []
    for m in TAG.finditer(style or ""):
        try:
            found.append((m[1], float((m[2] or "1").split(":")[0])))
        except ValueError:
            raise ValueError(f"The strength of {m[1]} has to be a number, like 0.8.") from None
    return (_tidy(TAG.sub("", style)) if found else (style or "").strip()), found


def written(style: str, loras: list[tuple[str, float]]) -> str:
    """The other way around."""
    return ", ".join([*filter(None, [style]), *(f"<lora:{name}:{strength:g}>" for name, strength in loras)])


def toggle(style: str | None, card: LoraCard) -> str:
    """Puts the LoRA and its words in the style, or takes both off if it is there."""
    style = (style or "").strip()
    if card.name in names(style):
        style = _tidy(TAG.sub(lambda m: "" if m[1] == card.name else m[0], style))
        # only the words as they were put: a sentence that has them is the user's
        return _tidy(re.sub(rf"(^|,)\s*{re.escape(card.words)}\s*(?=,|$)", r"\1", style, count=1)) if card.words else style
    words = card.words if card.words.lower() not in TAG.sub("", style).lower() else ""
    return written(", ".join(filter(None, (style.rstrip(", "), words))), [(card.name, card.strength)])


def _tidy(text: str) -> str:
    """Without the commas and the spaces that a tag leaves behind. The lines stay."""
    lines = (", ".join(p for p in (p.strip() for p in line.split(",")) if p) for line in text.split("\n"))
    return "\n".join(lines).strip()

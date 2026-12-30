"""The cards of the LoRAs, as HTML. javascript/forge_music.js has what they do."""

import html
import os
from urllib.parse import urlencode

from .contracts import LoraCard

ROUTE = "./forge_music/lora"
PLACES = "Put them in models/Music, or in the LoRA folder of Forge Neo, and press \U0001f504."


def _url(card: LoraCard, kind: str, path: str) -> str:
    try:
        version = os.stat(path).st_mtime_ns  # a new cover under the old address would not show
    except OSError:
        version = 0
    return html.escape(f"{ROUTE}?{urlencode({'name': card.name, 'kind': kind, 'v': version})}")


def _card(card: LoraCard, used: bool) -> str:
    e = html.escape
    cover = f"<img src='{_url(card, 'cover', card.cover)}' alt='' loading='lazy'>" if card.cover else "<span class='forge-music-nocover'>♪</span>"
    play = "" if not card.sample else (
        "<button class='forge-music-play' title='Listen to its sample' onclick='event.stopPropagation(); forgeMusicPlay(this)'>▶</button>"
        f"<audio preload='none' src='{_url(card, 'sample', card.sample)}'></audio>")
    state = " used" if used else "" if card.fits else " other"
    title = "" if card.fits else f" title='Made for the {e(card.size)} model'"
    return (f"<div class='forge-music-card{state}' data-name='{e(card.name)}'{title} onclick='forgeMusicSend(\"use\", this)'>{cover}"
            f"<span class='forge-music-size'>{e(card.size)}</span>{play}"
            "<button class='forge-music-edit' title='Details' onclick='event.stopPropagation(); forgeMusicSend(\"open\", this)'>\U0001f6e0</button>"
            f"<div class='forge-music-about'><b>{e(card.name)}</b><small>{e(card.words or card.note)}</small></div></div>")


def _say(text: str) -> str:
    return f"<p class='forge-music-note'>{html.escape(text)}</p>"


def gallery(cards: list[LoraCard] | None, search: str, everything: bool, used: list[str]) -> str:
    if cards is None:
        return _say("This model takes no LoRAs. The ACE-Step 1.5 models do.")
    if not cards:
        return _say(f"No LoRA found for this model. {PLACES}")
    fit, search = [c for c in cards if c.fits], search.strip().lower()
    shown = [c for c in (cards if everything else fit) if search in f"{c.name} {c.words} {c.note}".lower()]
    shown.sort(key=lambda c: (not c.fits, c.name.lower()))
    left = len(cards) - len(fit)
    others = f"{left} more only work{'s' * (left == 1)} with the {' or '.join(sorted({c.size for c in cards if not c.fits}))} model." if left and not everything else ""
    if not fit and not everything:
        return _say(f"No LoRA for this size of model. {others}")
    if not shown:
        return _say("No LoRA with this name or these words.")
    return f"<div class='forge-music-cards'>{''.join(_card(c, c.name in used) for c in shown)}</div>{_say(others) if others else ''}"

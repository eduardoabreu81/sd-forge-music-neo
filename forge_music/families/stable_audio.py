"""Stable Audio Open and Stable Audio 3: instrumental music and sounds from text."""

from .base import Control, Family, cfg, steps

STABLE_AUDIO_3 = Family(
    key="stable_audio_3",
    title="Stable Audio 3",
    style_hint="Genre, instruments, mood and BPM. It does not sing",
    length=120,
    max_length=300,
    weights_license="Stability AI Community License",
    lyrics=False,
    negative=True,
    controls=(steps(8), cfg(1.0)),
)

STABLE_AUDIO_OPEN = Family(
    key="stable_audio_open",
    title="Stable Audio Open",
    style_hint="Genre, instruments, mood and BPM. It does not sing",
    length=47,
    max_length=47,
    weights_license="Stability AI Community License",
    lyrics=False,
    negative=True,
    controls=(
        steps(50),
        cfg(5.0),
        Control("seconds_start", "Start inside a longer song (seconds)", 0, 0, 300, 1, info="0 = the beginning", advanced=True),
    ),
)

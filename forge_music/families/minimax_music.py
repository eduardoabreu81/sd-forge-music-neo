"""MiniMax Music 3: songs from a caption and lyrics."""

from .base import Control, Family, cfg, steps

MINIMAX_MUSIC_3 = Family(
    key="minimax_music_3",
    title="MiniMax Music 3",
    style_hint="Describe the song in full sentences",
    length=60,
    max_length=360,
    weights_license="MiniMax-Music3 Community License",
    ends_by_itself=True,
    controls=(
        steps(30),
        cfg(1.7),
        Control("composer_cfg", "Composer CFG", 1.7, 1.0, 10.0, 0.1, advanced=True),
        Control("top_k", "Composer top K", 50, 1, 1000, 1, advanced=True),
    ),
)

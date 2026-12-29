"""The music models this extension knows, in the order the interface lists them."""

from .ace_step import ACE_MUSIC_FLASH, ACE_STEP_10, ACE_STEP_15
from .base import COVER, SCORE, TIMBRE, Control, Family
from .minimax_music import MINIMAX_MUSIC_3
from .stable_audio import STABLE_AUDIO_3, STABLE_AUDIO_OPEN
from .yue2 import YUE2

FAMILIES: dict[str, Family] = {
    f.key: f for f in (ACE_STEP_15, YUE2, MINIMAX_MUSIC_3, ACE_MUSIC_FLASH, STABLE_AUDIO_3, STABLE_AUDIO_OPEN, ACE_STEP_10)
}

__all__ = ["COVER", "FAMILIES", "SCORE", "TIMBRE", "Control", "Family"]

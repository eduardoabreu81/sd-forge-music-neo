"""From a request to a sound, one module for each family."""

from .ace_flash import AceFlashPipeline
from .ace_step15 import AceStep15Pipeline
from .minimax_music import MiniMaxMusicPipeline
from .yue2 import YuE2Pipeline

PIPELINES = {"ace_step_15": AceStep15Pipeline, "yue2": YuE2Pipeline, "minimax_music_3": MiniMaxMusicPipeline, "ace_music_flash": AceFlashPipeline}

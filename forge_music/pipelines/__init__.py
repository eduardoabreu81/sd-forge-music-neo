"""From a request to a sound, one module for each family."""

from .ace_step15 import AceStep15Pipeline
from .yue2 import YuE2Pipeline

PIPELINES = {"ace_step_15": AceStep15Pipeline, "yue2": YuE2Pipeline}

"""What the interface asks of the engine, and what it gets back."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ModelFile:
    name: str
    family: str
    size: int  # bytes, with the text encoder and the VAE it needs
    missing: tuple[str, ...] = ()  # what has to be downloaded before it can sing
    variant: str = ""  # for a family whose models want other settings, which one it is

    @property
    def label(self) -> str:
        return self.name.rsplit(".", 1)[0]


@dataclass(frozen=True)
class LoraCard:
    """A LoRA, as the interface shows it for a model."""

    name: str
    size: str = ""  # of the model it was made for, as people call it
    fits: bool = True
    words: str = ""  # what it needs in the style to work
    strength: float = 1.0  # to start from
    note: str = ""
    cover: str | None = None  # path
    sample: str | None = None  # path


@dataclass
class Request:
    model: str
    family: str
    style: str  # without the tags of the LoRAs
    lyrics: str = ""
    negative: str = ""
    length: float = 60
    seed: int = -1
    songs: int = 1
    score: str = ""
    score_mode: str = "full"
    reference: str | None = None
    reference_use: str | None = None
    settings: dict = field(default_factory=dict)
    loras: list[tuple[str, float]] = field(default_factory=list)  # names and strengths


@dataclass
class Track:
    path: str
    seconds: float
    seed: int
    request: Request


@dataclass
class Progress:
    done: float  # 0 to 1
    text: str


@dataclass
class Analysis:
    style: str
    lyrics: str
    bpm: int | None = None
    key: str | None = None


class Engine(Protocol):
    can_analyze: bool  # whether analyze() works

    def models(self) -> list[ModelFile]: ...

    def loras(self, model: str) -> list[LoraCard] | None:
        """The ones of its family, also for another size of model. Nothing for a model that takes none."""

    def save_lora(self, name: str, words: str, strength: float, note: str, cover: str | None, sample: str | None) -> None:
        """Keeps this next to the LoRA. Without a cover or a sample, the ones it has stay."""

    def generate(self, request: Request) -> Iterator[Progress | Track]: ...

    def stop(self) -> None:
        """Ends the running generate() or write_score() early: the songs already finished stay."""

    def write_score(self, request: Request) -> Iterator[Progress | str]: ...

    def analyze(self, path: str) -> Analysis: ...

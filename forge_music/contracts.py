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
class Loras:
    """The LoRAs that fit a model."""

    choices: tuple[tuple[str, float], ...] = ()  # each with the strength to start from
    note: str = ""


@dataclass
class Request:
    model: str
    family: str
    style: str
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

    def loras(self, model: str) -> Loras | None:
        """Nothing for a model that takes none."""

    def generate(self, request: Request) -> Iterator[Progress | Track]: ...

    def stop(self) -> None:
        """Ends the running generate() or write_score() early: the songs already finished stay."""

    def write_score(self, request: Request) -> Iterator[Progress | str]: ...

    def analyze(self, path: str) -> Analysis: ...

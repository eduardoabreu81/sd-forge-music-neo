import torch
from backend.quant_ops import QuantizedTensor

from ..contracts import Request
from ..library import LoraFile, Part
from ..native import loading, oobleck
from ..native.lm import HostEmbedding, LanguageModel, config_of


class Stopped(Exception):
    """The user asked to stop."""


class Report:
    """Takes the progress of a song. Each stage has its share of the bar."""

    def __init__(self, tell, stopped):
        self._tell, self._stopped = tell, stopped
        self._start, self._share, self._text = 0.0, 1.0, ""
        self._said = None

    def stage(self, text: str, start: float, share: float) -> None:
        self._text, self._start, self._share = text, start, share
        self.at(0, 0)

    def at(self, done: int, total: int, unit: str = "") -> None:
        """Called at every step: also where a song can stop."""
        if self._stopped():
            raise Stopped
        text = f"{self._text}: {done} of {total}{unit}" if total else self._text
        if text != self._said:  # many tokens go by in a second of music
            self._said = text
            self._tell(self._start + self._share * (done / total if total else 0), text)

    def check(self) -> None:
        if self._stopped():
            raise Stopped


class Vae:
    """The network between a latent and a sound. It runs in fp32 unless told otherwise: a rounding here is heard."""

    def __init__(self, factory, sd: dict[str, torch.Tensor], dtype: torch.dtype = torch.float32):
        self.dtype = dtype
        self.network = loading.Network("Audio VAE", factory, sd, dtype=dtype)

    @classmethod
    def oobleck(cls, part: Part) -> "Vae":
        channels, strides = oobleck.shape_of(part.shapes())
        return cls(lambda: oobleck.Oobleck(channels, strides), oobleck.plain_weights(loading.weights(part)))

    def _ready(self):
        self.network.to_gpu(self.network.model.working_memory)
        return self.network.model

    def decode(self, latent: torch.Tensor, report: Report) -> torch.Tensor:
        """[2, samples]."""
        return self._ready().decode(latent.to(loading.device(), self.dtype), on_chunk=lambda done: report.at(round(done * 100), 100, "%"))[0]

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        return self._ready().encode(audio.to(loading.device(), self.dtype))


class Pipeline:
    """Holds the networks of one model file. Each is read from disk when first used."""

    rate = 48000  # of the sound it makes

    def __init__(self, parts: dict[str, Part]):
        self.parts = parts
        self.loras: list[tuple[LoraFile, float]] = []  # with their strengths, for the next song

    def sing(self, request: Request, seed: int, report: Report) -> torch.Tensor:
        """The song [2, samples]."""
        raise NotImplementedError

    def write_score(self, request: Request, seed: int, report: Report) -> str:
        raise NotImplementedError


def read_lora(file: LoraFile) -> tuple[dict[str, torch.Tensor], float | None]:
    return loading.weights(Part(file.path)), file.settings()[0]


def keep_on_host(model, *names: str) -> None:
    """Large vocabularies stay in system RAM: a song reads one row of them at a time."""
    for name in names:
        weight = getattr(model, name).weight
        if not isinstance(weight, QuantizedTensor):
            setattr(model, name, HostEmbedding(weight))


def unpack(model) -> None:
    """Turns the INT8 weights of a small language model into whole ones, still small. It writes token by token, and preparing
    each INT8 layer costs the CPU more time than the GPU needs for it."""
    for module in model.modules():
        if isinstance(getattr(module, "weight", None), QuantizedTensor):
            module.weight = torch.nn.Parameter(module.weight.dequantize().to(torch.bfloat16), requires_grad=False)


def language_model(name: str, part: Part, on_host: tuple[str, ...] = (), **fixed) -> loading.Network:
    config = config_of(part.shapes(), **fixed)
    return loading.Network(name, lambda: LanguageModel(config), loading.weights(part), finish=lambda model: keep_on_host(model, *on_host))

import torch
from backend.quant_ops import QuantizedTensor

from ..contracts import Request
from ..library import Part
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
    def __init__(self, part: Part):
        channels, strides = oobleck.shape_of(part.shapes())
        self.network = loading.Network("Audio VAE", lambda: oobleck.Oobleck(channels, strides), oobleck.plain_weights(loading.weights(part)),
                                       dtype=torch.float32)

    def decode(self, latent: torch.Tensor, report: Report) -> torch.Tensor:
        """[2, samples] at 48 kHz."""
        self.network.to_gpu(oobleck.WORKING_MEMORY)
        latent = latent.to(loading.device(), torch.float32)
        return self.network.model.decode(latent, on_chunk=lambda done: report.at(round(done * 100), 100, "%"))[0]

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        self.network.to_gpu(oobleck.WORKING_MEMORY)
        return self.network.model.encode(audio.to(loading.device(), torch.float32))


class Pipeline:
    """Holds the networks of one model file. Each is read from disk when first used."""

    def __init__(self, parts: dict[str, Part]):
        self.parts = parts

    def sing(self, request: Request, seed: int, report: Report) -> torch.Tensor:
        """The song [2, samples] at 48 kHz."""
        raise NotImplementedError

    def write_score(self, request: Request, seed: int, report: Report) -> str:
        raise NotImplementedError


def language_model(name: str, part: Part, host_embedding: bool = False, **fixed) -> loading.Network:
    config = config_of(part.shapes(), **fixed)

    def finish(model):
        if host_embedding and not isinstance(model.embed_tokens.weight, QuantizedTensor):
            model.embed_tokens = HostEmbedding(model.embed_tokens.weight)

    return loading.Network(name, lambda: LanguageModel(config), loading.weights(part), finish=finish)

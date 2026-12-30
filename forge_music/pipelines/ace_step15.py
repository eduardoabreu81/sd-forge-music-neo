import math
from functools import cached_property

import torch

from ..audio import load
from ..contracts import Request
from ..families import COVER, TIMBRE
from ..native import ace_composer, loading, sampling
from ..native.ace_step15 import FRAMES_PER_SECOND, AceStep15, Config
from ..native.lm import KVCache
from ..native.tokenizers import qwen3
from .base import Pipeline, Report, Vae, language_model, read_lora

VOICE_SECONDS = 30  # of the reference, for its timbre
MEMORY_PER_FRAME = 0.1 * 2**20  # of the transformer, in 16 bits


class AceStep15Pipeline(Pipeline):
    @cached_property
    def text(self):
        return language_model("ACE-Step text encoder", self.parts["text"])

    @cached_property
    def composer(self):
        return language_model("ACE-Step language model", self.parts["composer"], on_host=("embed_tokens",))

    @cached_property
    def dit(self):
        config = Config.of(self.parts["dit"].shapes())
        return loading.Network("ACE-Step 1.5", lambda: AceStep15(config), loading.weights(self.parts["dit"]))

    @cached_property
    def vae(self):
        return Vae.oobleck(self.parts["vae"])

    def _encode(self, prompts: ace_composer.Prompts) -> tuple[torch.Tensor, torch.Tensor]:
        encode = qwen3().encode
        self.text.to_gpu(256 * 2**20)
        lm, device = self.text.model, loading.device()
        style = ace_composer.encode(lm, encode(prompts.style).ids, device, torch.float32)
        # the diffusion model has an encoder of its own for the lyrics: it takes the bare embeddings
        lyrics = lm.embed_tokens(torch.tensor([encode(prompts.lyrics).ids], device=device)).float()
        return style.cpu(), lyrics.cpu()

    def _compose(self, prompts: ace_composer.Prompts, seconds: float, seed: int, s: dict, report: Report) -> torch.Tensor:
        song, nothing = (qwen3().encode(p).ids for p in (prompts.song, prompts.nothing))
        count = math.ceil(seconds) * ace_composer.CODES_PER_SECOND
        dtype, config = loading.compute_dtype(), self.composer.model.config
        rows = 1 if s["composer_cfg"] == 1 else 2
        self.composer.to_gpu(1.2 * KVCache.size(config, rows, max(len(song), len(nothing)) + count, dtype) + 512 * 2**20)
        return ace_composer.compose(
            self.composer.model, song, nothing, count, seed, loading.device(), dtype,
            lambda i: report.at((i + 1) // ace_composer.CODES_PER_SECOND, count // ace_composer.CODES_PER_SECOND, " s"),
            cfg=s["composer_cfg"], temperature=s["temperature"], top_p=s["top_p"], top_k=int(s["top_k"])).cpu()

    @torch.inference_mode()
    def sing(self, request: Request, seed: int, report: Report) -> torch.Tensor:
        s = request.settings
        frames = round(request.length * FRAMES_PER_SECOND)
        covers, imitates = request.reference_use == COVER, request.reference_use == TIMBRE
        composes = s["compose"] and not covers
        prompts = ace_composer.prompts(request.style, request.lyrics, request.length, int(s["bpm"]), s["time_signature"], s["key"], s["language"])

        report.stage("Reading the lyrics", 0.0, 0.0)
        style, lyrics = self._encode(prompts)
        given = {}
        if covers or imitates:
            report.stage("Listening to the reference", 0.02, 0.0)
            latent = self.vae.encode(load(request.reference, request.length if covers else VOICE_SECONDS)).cpu()
            given = {"cover": latent, "timbre": latent[..., :VOICE_SECONDS * FRAMES_PER_SECOND]} if covers else {"timbre": latent}
        if composes:
            report.stage("Composing", 0.05, 0.45)
            given["codes"] = self._compose(prompts, request.length, seed, s, report)

        steps, guidance = int(s["steps"]), float(s["cfg"])
        report.stage("Playing", 0.5 if composes else 0.05, 0.4 if composes else 0.85)
        self.dit.set_loras(self.loras, read_lora)
        self.dit.to_gpu(frames * MEMORY_PER_FRAME * (1 if loading.compute_dtype().itemsize == 2 else 2) + 256 * 2**20)
        model, device, dtype = self.dit.model, loading.device(), loading.compute_dtype()
        given = {k: v.to(device) for k, v in given.items()}
        condition = model.condition(style.to(device, dtype), lyrics.to(device, dtype), frames, **given)
        nothing = model.unconditional(condition) if guidance != 1 else None

        guide = sampling.ProjectedGuidance(guidance)

        def velocity(x, sigma):
            v = model(x.to(dtype), sigma, condition).float()
            return v if nothing is None else guide(v, model(x.to(dtype), sigma, nothing).float())

        latent = sampling.euler(velocity, sampling.noise((1, 64, frames), seed).to(device), sampling.simple(steps, float(s["shift"])),
                                lambda i: report.at(i + 1, steps, " steps"))
        report.stage("Decoding", 0.9, 0.1)
        return self.vae.decode(latent, report)

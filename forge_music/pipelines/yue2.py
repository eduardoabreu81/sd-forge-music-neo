from functools import cached_property

import torch

from ..contracts import Request
from ..native import loading, sampling, yue2
from ..native.lm import KVCache, config_of
from ..native.tokenizers import embedded
from .base import Pipeline, Report, Vae, language_model

SCORE_TOKENS = 8192
MEMORY_PER_FRAME = 0.1 * 2**20
SAMPLERS = {"dpm_2": sampling.dpm_2, "heun": sampling.heun}


class YuE2Pipeline(Pipeline):
    @cached_property
    def tokenizer(self):
        return embedded(loading.weights(self.parts["tokenizer"])[""])

    @cached_property
    def composer(self):
        return language_model("YuE2 language model", self.parts["composer"], max_positions=yue2.MAX_POSITIONS)

    @cached_property
    def dit(self):
        config = config_of(self.parts["composer"].shapes(), max_positions=yue2.MAX_POSITIONS)
        return loading.Network("YuE2", lambda: yue2.YuE2(config), loading.weights(self.parts["dit"]))

    @cached_property
    def vae(self):
        return Vae.oobleck(self.parts["vae"])

    def _write(self, song: list[int], limit: int, seed: int, draw: yue2.Draw, on_token, nothing=None, **options) -> list[int]:
        dtype, config = loading.compute_dtype(), self.composer.model.config
        rows = 1 if nothing is None else 2
        self.composer.to_gpu(1.2 * KVCache.size(config, rows, max(len(song), len(nothing or ())) + limit, dtype) + 512 * 2**20)
        return yue2.write(self.composer.model, song, limit, seed, loading.device(), dtype, on_token, draw, nothing=nothing, **options)

    @torch.inference_mode()
    def write_score(self, request: Request, seed: int, report: Report) -> str:
        prompt = yue2.prompt(self.tokenizer, request.style, request.lyrics, request.score_mode)
        limit = min(SCORE_TOKENS, self.composer.model.config.max_positions - len(prompt.song))
        report.stage("Writing the score", 0.0, 1.0)
        ids = self._write(prompt.song, limit, seed, yue2.SCORE_DRAW, lambda i: report.at(i + 1, limit, " tokens at most"), score=True)
        return self.tokenizer.decode(ids).strip() + "\n"

    @torch.inference_mode()
    def sing(self, request: Request, seed: int, report: Report) -> torch.Tensor:
        s = request.settings
        score = request.score.strip()
        prompt = yue2.prompt(self.tokenizer, request.style, request.lyrics, request.score_mode if score else "off")
        song = [*prompt.song, *(self.tokenizer.encode(request.score).ids if score else ()), yue2.SCORE_END, yue2.MUSIC_START]
        # without a score YuE2 was made to be guided a little by the bare instruction
        options = {} if score else {"nothing": [*prompt.nothing, yue2.MUSIC_START], "cfg": 1.01, "keep": 3}

        report.stage("Reading the lyrics", 0.0, 0.0)
        room = self.composer.model.config.max_positions - len(song)
        limit = min(round(request.length * yue2.FRAMES_PER_SECOND), room)
        if limit < 1:
            raise ValueError("The prompt leaves no room for music: shorten the lyrics or the score")
        draw = yue2.Draw(s["temperature"], s["top_p"], max(1, int(s["top_k"])), s["repetition_penalty"])
        report.stage("Composing", 0.02, 0.48)
        per = yue2.FRAMES_PER_SECOND
        music = self._write(song, limit, seed, draw, lambda i: report.at((i + 1) // per, limit // per, " s at most"), score=False, **options)

        device, dtype = loading.device(), loading.compute_dtype()
        memory = yue2.remember(self.composer.model, song, music, device, dtype, "cpu", report.check)
        steps = int(s["steps"])
        report.stage("Playing", 0.5, 0.4)
        remembered = sum(m.cache.numel() for m in memory) * dtype.itemsize
        self.dit.to_gpu(remembered + len(music) * MEMORY_PER_FRAME * dtype.itemsize / 2 + 256 * 2**20)
        for m in memory:
            m.cache = m.cache.to(device)
        model = self.dit.model
        latent = SAMPLERS[s["sampler"]](lambda x, sigma: model(x.to(dtype), sigma, memory).float(),
                                        sampling.noise((1, yue2.LATENT, len(music)), seed).to(device), sampling.sgm_uniform(steps),
                                        lambda i: report.at(i + 1, steps, " steps"))
        del memory
        report.stage("Decoding", 0.9, 0.1)
        return self.vae.decode(latent, report)

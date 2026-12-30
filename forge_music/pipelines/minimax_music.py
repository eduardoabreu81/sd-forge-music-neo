from functools import cached_property

import torch

from ..contracts import Request
from ..native import loading, minimax_music, oobleck, sampling
from ..native.lm import KVCache, config_of
from ..native.tokenizers import embedded
from .base import Pipeline, Report, Vae, keep_on_host

MEMORY_PER_WINDOW = 512 * 2**20


class MiniMaxMusicPipeline(Pipeline):
    rate = minimax_music.RATE

    @cached_property
    def tokenizer(self):
        return embedded(loading.weights(self.parts["tokenizer"])[""])

    @cached_property
    def composer(self):
        shapes = self.parts["composer"].shapes()
        config, depth = config_of(shapes), minimax_music.DepthConfig.of(shapes)
        return loading.Network("MiniMax Music 3 language model", lambda: minimax_music.Composer(config, depth),
                               minimax_music.pruned(loading.weights(self.parts["composer"])), finish=lambda model: keep_on_host(model, "embed_tokens_prefill"))

    @cached_property
    def dit(self):
        config = minimax_music.DiTConfig.of(self.parts["dit"].shapes())
        return loading.Network("MiniMax Music 3", lambda: minimax_music.MiniMaxMusic3(config), loading.weights(self.parts["dit"]))

    @cached_property
    def vae(self):
        channels, strides = minimax_music.SoundDecoder.shape_of(self.parts["vae"].shapes())
        return Vae(lambda: minimax_music.SoundDecoder(channels, strides), oobleck.plain_weights(loading.weights(self.parts["vae"])))

    @torch.inference_mode()
    def sing(self, request: Request, seed: int, report: Report) -> torch.Tensor:
        s = request.settings
        device, dtype = loading.device(), loading.compute_dtype()
        report.stage("Reading the lyrics", 0.0, 0.0)
        ids = self.tokenizer.encode(minimax_music.prompt(request.style, request.lyrics), add_special_tokens=False).ids
        per = minimax_music.FRAMES_PER_SECOND
        limit = round(request.length * per)

        report.stage("Composing", 0.02, 0.58)
        config = self.composer.model.config
        self.composer.to_gpu(1.2 * KVCache.size(config, 2, len(ids) + limit + 1, dtype) + 512 * 2**20)
        hidden = self.composer.model.compose(ids, seed, limit, device, dtype, lambda i: report.at(i // per, limit // per, " s at most"),
                                             cfg=float(s["composer_cfg"]), top_k=max(1, int(s["top_k"])))

        steps, guidance = int(s["steps"]), float(s["cfg"])
        report.stage("Playing", 0.6, 0.3)
        self.dit.to_gpu(MEMORY_PER_WINDOW)
        model = self.dit.model
        condition = model.condition(hidden.to(device, dtype))
        nothing = torch.zeros_like(condition)

        def velocity(x, sigma):
            v = model(x.to(dtype), sigma, condition).float()
            if guidance == 1:
                return v
            without = model(x.to(dtype), sigma, nothing).float()
            return without + guidance * (v - without)

        start = sampling.noise((1, minimax_music.LATENT, condition.shape[-1]), seed).to(device)
        latent = sampling.euler(velocity, start, sampling.simple(steps), lambda i: report.at(i + 1, steps, " steps"))
        report.stage("Decoding", 0.9, 0.1)
        return self.vae.decode(latent, report)

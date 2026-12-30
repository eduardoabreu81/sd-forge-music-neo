from functools import cached_property

import torch

from ..contracts import Request
from ..families.base import split_plan
from ..native import ace_flash, loading, sampling
from ..native.qwen35 import Config, Encoder, whole_norms
from ..native.tokenizers import embedded
from .base import Pipeline, Report, Vae, keep_on_host, unpack

SCORE_TOKENS = 8192
LONGEST_STYLE, LONGEST_LYRICS = 512, 2048  # tokens the diffusion model reads
MEMORY = 1024 * 2**20


class AceFlashPipeline(Pipeline):
    @cached_property
    def tokenizer(self):
        return embedded(loading.weights(self.parts["tokenizer"])[""])

    @cached_property
    def text_tokenizer(self):
        return embedded(loading.weights(self.parts["text_tokenizer"])[""])

    @cached_property
    def composer(self):
        shapes = self.parts["composer"].shapes()
        config, reach, vocabulary = Config.of(shapes), shapes["initial_state.weight"][0], shapes["embed_tokens.weight"][0]
        return loading.Network("ACE Music language model", lambda: ace_flash.Composer(config, reach, vocabulary),
                               whole_norms(loading.weights(self.parts["composer"])), finish=self._prepare)

    @staticmethod
    def _prepare(composer):
        unpack(composer)
        keep_on_host(composer, "embed_tokens", "initial_state")

    def _encoder(self, name):
        shapes = self.parts[name].shapes()
        config, vocabulary = Config.of(shapes), shapes["embed_tokens.weight"][0]
        return loading.Network(f"ACE Music {name} encoder", lambda: Encoder(config, vocabulary), whole_norms(loading.weights(self.parts[name])),
                               finish=lambda model: keep_on_host(model, "embed_tokens"))

    @cached_property
    def style(self):
        return self._encoder("style")

    @cached_property
    def lyrics(self):
        return self._encoder("lyrics")

    @cached_property
    def dit(self):
        config = ace_flash.DiTConfig.of(self.parts["dit"].shapes())
        return loading.Network("ACE Music v1 Flash", lambda: ace_flash.AceMusicFlash(config), whole_norms(loading.weights(self.parts["dit"])))

    @cached_property
    def vae(self):
        config = ace_flash.DecoderConfig.of(self.parts["vae"].shapes())
        return Vae(lambda: ace_flash.SoundDecoder(config), loading.weights(self.parts["vae"]), loading.half_dtype())

    def _writer(self, request: Request, seed: int, tokens: int) -> ace_flash.Writer:
        """`tokens`: the most it will have to remember."""
        dtype, depth = loading.compute_dtype(), int(request.settings["loop_depth"])
        model = self.composer.model
        vocabulary = model.embed_tokens.weight.shape[0] * model.config.size * dtype.itemsize  # to choose any word it needs them all
        self.composer.to_gpu(vocabulary + 1.2 * model.memory(tokens, depth, dtype) + 512 * 2**20)
        return ace_flash.Writer(model, self.tokenizer, request.length, seed, depth, loading.device(), dtype)

    @torch.inference_mode()
    def write_score(self, request: Request, seed: int, report: Report) -> str:
        writer = self._writer(request, seed, SCORE_TOKENS + 2048)
        talk = ace_flash.chat(request.style, request.lyrics, True)
        report.stage("Planning the song", 0.0, 0.1)
        plan = writer.plan(talk, lambda i: report.check())
        report.stage("Writing the score", 0.1, 0.9)
        score = writer.score(talk, plan, SCORE_TOKENS, lambda i: report.at(i + 1, SCORE_TOKENS, " tokens at most"))
        return ace_flash.written_score(plan, score)

    def _read(self, network, text: str, longest: int) -> torch.Tensor:
        network.to_gpu(MEMORY)
        ids = self.text_tokenizer.encode(text, add_special_tokens=False).ids[:longest]
        return network.model(torch.tensor([ids], device=loading.device()), loading.compute_dtype())

    @torch.inference_mode()
    def sing(self, request: Request, seed: int, report: Report) -> torch.Tensor:
        s = request.settings
        device, dtype = loading.device(), loading.compute_dtype()
        plan, score = split_plan(request.score)
        score = score if score.strip() else ""
        per = ace_flash.FRAMES_PER_SECOND
        limit = int(request.length * per)

        report.stage("Planning the song", 0.0, 0.05)
        writer = self._writer(request, seed, limit + 2048 + len(score))
        plan = writer.given_plan(plan) if plan.strip() else writer.plan(ace_flash.chat(request.style, request.lyrics, bool(score)), lambda i: report.check())
        report.stage("Composing", 0.05, 0.5)
        draw = ace_flash.Draw(s["temperature"], s["top_p"], int(s["top_k"]), s["repetition_penalty"], 50)
        song = writer.music(request.style, request.lyrics, plan, score, draw, lambda i: report.at((i + 1) // per, limit // per, " s at most"))
        report.stage("Reading the lyrics", 0.55, 0.0)
        style, lyrics = self._read(self.style, song.style, LONGEST_STYLE), self._read(self.lyrics, song.lyrics, LONGEST_LYRICS)

        frames, steps = song.codes.shape[1], int(s["steps"])
        report.stage("Playing", 0.55, 0.35)
        self.dit.to_gpu(MEMORY + frames * 2**18)
        model = self.dit.model
        condition = model.condition(style, lyrics, song.codes.to(device), frames)
        latent = sampling.ab3(lambda x, sigma: model(x.to(dtype), sigma, condition).float(),
                              sampling.noise((1, ace_flash.LATENT, frames), seed).to(device), sampling.simple(steps), lambda i: report.at(i + 1, steps, " steps"))
        report.stage("Decoding", 0.9, 0.1)
        return self.vae.decode(latent, report)

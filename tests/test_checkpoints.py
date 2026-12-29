"""The networks against the published files: every weight has a place, and every place a weight."""

import gzip
import json
import unittest

import torch
from forge_env import FIXTURES, FORGE

if FORGE:
    from forge_music.native import ace_step15, oobleck, yue2
    from forge_music.native.lm import LanguageModel, config_of

SIDE = (".comfy_quant", ".weight_scale")


def shapes(name, prefix=""):
    with gzip.open(FIXTURES / "headers.json.gz", "rt") as f:
        header = json.load(f)[name]
    return {k[len(prefix):]: tuple(v) for k, v in header.items() if k.startswith(prefix) and not k.endswith(SIDE)}


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout in FORGE_DIR")
class Checkpoints(unittest.TestCase):
    def same(self, build, found, ignore=()):
        with torch.device("meta"):
            model = build()
        expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        self.assertEqual(expected, {k: v for k, v in found.items() if k not in ignore})

    def test_ace_step(self):
        for name in ("ace_turbo", "ace_xl"):
            with self.subTest(name):
                found = shapes(name)
                self.same(lambda f=found: ace_step15.AceStep15(ace_step15.Config.of(f)), found)

    def test_ace_step_language_models(self):
        for name in ("ace_te06", "ace_te17", "ace_te4"):
            with self.subTest(name):
                found = shapes(name, "model.")
                self.same(lambda f=found: LanguageModel(config_of(f)), found)

    def test_yue2(self):
        for name in ("yue2", "yue2_bf16"):
            with self.subTest(name):
                lm = shapes(name, "text_encoders.model.")
                config = config_of(lm, max_positions=yue2.MAX_POSITIONS)
                self.same(lambda c=config: LanguageModel(c), lm)
                self.same(lambda c=config: yue2.YuE2(c), shapes(name, "model.diffusion_model."))

    def test_vaes(self):
        for found in (shapes("ace_vae"), shapes("yue2", "vae.")):
            channels, strides = oobleck.shape_of(found)
            plain = {}
            for k, v in found.items():
                if not k.endswith("weight_g"):
                    plain[k.removesuffix("_v")] = v
            self.same(lambda c=channels, s=strides: oobleck.Oobleck(c, s), plain)
            self.assertEqual(oobleck.Oobleck(channels[:1] * len(channels), strides).ratio, 1920)


if __name__ == "__main__":
    unittest.main()

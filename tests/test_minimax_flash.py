"""MiniMax Music 3 and ACE Music v1 Flash against ComfyUI's answers (tools/make_references.py)."""

import unittest
from dataclasses import replace

import torch
from forge_env import FIXTURES, FORGE
from weights import fill

if FORGE:
    from forge_music.families.base import split_plan
    from forge_music.native import ace_flash, lm, minimax_music, oobleck, qwen35, sampling

CALM = 0.1  # as in tools/make_references.py
SMALL = dict(size=64, inner=48, layers=24, heads=2, kv_heads=1, head_dim=32, linear_heads=2, linear_dim=32)


def shapes(model):
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout in FORGE_DIR")
class Networks(unittest.TestCase):
    name = ""

    @classmethod
    def setUpClass(cls):
        cls.r = torch.load(FIXTURES / f"{cls.name}.pt", weights_only=False)

    def close(self, a, b, tolerance=1e-4):
        self.assertEqual(a.shape, b.shape)
        self.assertLess((a - b).abs().max().item(), tolerance * max(1.0, b.abs().max().item()))


class MiniMax(Networks):
    name = "minimax"

    def test_prompts(self):
        for (style, lyrics), expected in self.r["prompts"].items():
            self.assertEqual(minimax_music.prompt(style, lyrics), expected)

    def composer(self):
        model = minimax_music.Composer(
            lm.LMConfig(vocab_size=1, hidden_size=64, intermediate_size=96, num_layers=2, num_heads=8, merged=True), minimax_music.DepthConfig(4, 96, 2, True))
        model.load_state_dict({k[6:]: v for k, v in fill({"model." + k: s for k, s in shapes(model).items()}).items()})
        return model.eval()

    @torch.inference_mode()
    def test_same_songs(self):
        model = self.composer()
        for (seed, limit), hidden in self.r["songs"].items():
            got = model.compose(self.r["ids"], seed, limit, "cpu", torch.float32, lambda i: None, cfg=1.7, top_k=50)
            self.close(got[0], hidden)

    def test_depth_config(self):
        self.assertEqual(minimax_music.DepthConfig.of(shapes(self.composer())), minimax_music.DepthConfig(16, 96, 2, True))

    def test_the_whole_vocabulary_is_cut_to_what_is_used(self):
        rows = torch.arange(200000.0)[:, None]
        cut = minimax_music.pruned({"embed_tokens.weight": rows, "lm_head.weight": rows.clone()})
        self.assertEqual({k: len(v) for k, v in cut.items()}, {"embed_tokens_prefill.weight": 151675, "embed_tokens_audio.weight": 16384, "lm_head_pruned.weight": 16385})
        self.assertEqual((cut["embed_tokens_audio.weight"][0].item(), *cut["lm_head_pruned.weight"][:2, 0].tolist()), (151675, 151670, 151675))

    @torch.inference_mode()
    def test_diffusion(self):
        config = minimax_music.DiTConfig(size=128, inner=96, layers=2, hidden=48)
        model = minimax_music.MiniMaxMusic3(config)
        model.load_state_dict(fill(shapes(model)))
        self.assertEqual(minimax_music.DiTConfig.of(shapes(model)), config)
        for frames in (30, 520):  # one window, and several
            r = self.r[f"dit{frames}"]
            condition = model.condition(r["hidden"])
            self.close(model(r["x"], 0.6, condition), r["answer"])
            self.close(model(r["x"], 0.6, torch.zeros_like(condition)), r["nothing"])

    @torch.inference_mode()
    def test_sound(self):
        r = self.r["dav"]
        model = minimax_music.SoundDecoder(*minimax_music.SoundDecoder.shape_of(r["shapes"]))
        model.load_state_dict(oobleck.plain_weights(fill(r["shapes"])))
        self.close(model.decode(r["latent"]), r["decoded"])
        latent = torch.randn(1, 128, 100)
        self.close(model.decode(latent, chunk=30), model.decode(latent, chunk=100), 1e-5)


class Flash(Networks):
    name = "flash"

    @torch.inference_mode()
    def test_same_tokens(self):
        model = ace_flash.Composer(qwen35.Config(**SMALL), reach=400)
        model.load_state_dict(qwen35.whole_norms(fill(shapes(model), CALM)))
        rows = {"music": torch.cat((torch.tensor(ace_flash.STOPS), torch.arange(ace_flash.FIRST_CODE, ace_flash.FIRST_CODE + ace_flash.CODES))),
                "abc": torch.arange(ace_flash.STOPS[0]), "plan": torch.arange(ace_flash.FIRST_CODE + ace_flash.CODES)}
        draws = {"music": ace_flash.Draw(1.0, 0.95, 3, 1.2, 50), "abc": replace(ace_flash.SCORE, top_k=3), "plan": replace(ace_flash.PLAN, top_k=3)}
        read, heard = model._read, []
        model._read = lambda *a: (heard.append(read(*a)), heard[-1])[1]
        for key, value in self.r.items():
            if isinstance(key, tuple):
                (stage, limit, depth), (tokens, hidden) = key, value
                with self.subTest(key):
                    heard.clear()
                    got = model.write(self.r["prompt"], limit, 21, "cpu", torch.float32, lambda i: None, draws[stage], depth, rows[stage],
                                      lambda ids, s=stage: s == "plan" and ids[-1] == ace_flash.THOUGHT_END)
                    self.close(torch.cat(heard, dim=1), hidden)
                    self.assertEqual([t - ace_flash.FIRST_CODE for t in got] if stage == "music" else got, tokens)

    @torch.inference_mode()
    def test_text_encoder(self):
        model = qwen35.Encoder(qwen35.Config(**SMALL), 500)
        model.load_state_dict(qwen35.whole_norms(fill(shapes(model))))
        self.close(model(torch.tensor([list(range(7, 90))]), torch.float32), self.r["read"])

    @torch.inference_mode()
    def test_diffusion(self):
        config = ace_flash.DiTConfig(qwen35.Config(**SMALL), text=24, code=16, refiners_from=18)
        model = ace_flash.AceMusicFlash(config)
        model.load_state_dict(qwen35.whole_norms(fill(shapes(model), CALM)))
        self.assertEqual(ace_flash.DiTConfig.of(shapes(model)), config)
        for frames in (80, 91):  # odd songs get a frame of silence
            r = self.r[f"dit{frames}"]
            song = model.condition(self.r["text"], self.r["lyrics"], r["codes"], frames)
            self.close(model(r["x"], 0.3, song), r["answer"])

    @torch.inference_mode()
    def test_sound(self):
        level = ace_flash.Level
        config = ace_flash.DecoderConfig(level(16, 32, 8, (1, 1)), (
            level(16, 16, 8, (2, 2)), level(16, 8, 16, (2, 2)), level(8, 8, 32, (1, 2)), level(8, 8, 64, (1, 2)), level(8, 6, 128, (1, 4)),
            level(6, 6, 512, (1, 2)), level(6, 4, 1024, (1, 2))))
        model = ace_flash.SoundDecoder(config)
        model.load_state_dict(fill(shapes(model)))
        self.assertEqual(ace_flash.DecoderConfig.of(shapes(model)), config)
        r = self.r["decoder"]
        self.close(model.decode(r["latent"]), r["decoded"])
        self.close(model.decode(r["long"])[..., ::97], r["long_decoded"])
        # the cuts leave no trace, whatever their number
        latent = r["long"][..., :110]
        whole = model._piece(latent, torch.hann_window(4096))
        self.close(model.decode(latent), whole, 2e-5)

    def test_the_plan_is_told_the_length(self):
        answers = ["<think>\nbpm: 90\ncaption: calm\nduration: 200\nkeyscale: C major\n</think>", "keyscale: D minor\nlanguage: pt\n</think>"]
        asked = []
        writer = ace_flash.Writer(None, None, 30.0, 5, 2, "cpu", torch.float32)
        writer.composer = type("Composer", (), {"embed_tokens": type("E", (), {"weight": torch.zeros(9, 1)})})
        writer._write = lambda text, *a: (asked.append(text), answers.pop(0))[1]
        writer._text = lambda ids: ids
        plan = writer.plan("TALK ", None)
        self.assertEqual(plan, "<think>\nbpm: 90\ncaption: calm\nduration: 30\nkeyscale: D minor\nlanguage: pt\n</think>")
        self.assertEqual(asked, ["TALK ", "TALK <think>\nbpm: 90\ncaption: calm\nduration: 30\n"])
        style, lyrics = writer._for_diffusion("my style", "[Verse]\nolá", ace_flash._fields(plan))
        self.assertIn("# Caption\ncalm\n\n# Metas\n- bpm: 90\n- timesignature: N/A\n- keyscale: D minor\n- duration: 30 seconds\n", style)
        self.assertTrue(lyrics.startswith("# Languages\npt\n"))
        self.assertTrue(writer._for_diffusion("s", "[Intro]", {})[1].startswith("# Languages\nzxx\n"))
        self.assertEqual(writer.given_plan("bpm: 80\nduration: 99\n"), "<think>\nbpm: 80\nduration: 30\n</think>")
        self.assertRaises(ValueError, writer.given_plan, "just words")

    def test_the_score_carries_its_plan(self):
        plan, score = "bpm: 90\ncaption: slow", "X:1\nK:C\nCDEF|\n"
        self.assertEqual(split_plan(ace_flash.written_score(f"<think>\n{plan}\n</think>", score)), (plan + "\n", score))
        self.assertEqual(split_plan(score), ("", score))


class Solver(unittest.TestCase):
    def test_ab3(self):
        from scipy.integrate import quad

        nodes = [0.9, 0.7, 0.6]
        for j, weight in enumerate(sampling._weights(nodes, 0.6, 0.45)):
            rest = [n for n in nodes if n != nodes[j]]
            curve = quad(lambda t: (t - rest[0]) * (t - rest[1]) / (nodes[j] - rest[0]) / (nodes[j] - rest[1]), 0.6, 0.45)[0]  # noqa: B023
            self.assertAlmostEqual(weight, curve, places=9)
        start, goal = torch.randn(8), torch.randn(8)
        self.assertLess((sampling.ab3(lambda x, s: start - goal, start, sampling.simple(6), lambda i: None) - goal).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()

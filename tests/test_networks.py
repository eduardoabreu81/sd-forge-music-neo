"""Every network against ComfyUI's answers (tools/make_references.py)."""

import unittest
import json

import torch
from forge_env import FIXTURES, FORGE
from weights import fill

if FORGE:
    from forge_music.native import ace_composer, ace_step15, lm, oobleck, sampling, yue2
    from forge_music.native.tokenizers import qwen3


def load(name):
    return torch.load(FIXTURES / f"{name}.pt", weights_only=False)


def filled(model):
    model.load_state_dict(fill({k: tuple(v.shape) for k, v in model.state_dict().items()}))
    return model.eval()


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout in FORGE_DIR")
class Networks(unittest.TestCase):
    def close(self, a, b, tolerance=1e-4):
        self.assertEqual(a.shape, b.shape)
        self.assertLess((a - b).abs().max().item(), tolerance * max(1.0, b.abs().max().item()))


class AceStep(Networks):
    @classmethod
    def setUpClass(cls):
        cls.r = load("ace")
        config = ace_step15.Config(hidden_size=96, intermediate_size=128, heads=2, layers=2, encoder_hidden_size=64, encoder_intermediate_size=96,
                                   encoder_heads=2, kv_heads=1, text_size=32, lyric_layers=1, timbre_layers=1)
        cls.model = filled(ace_step15.AceStep15(config))
        cls.config = config

    def run_with(self, change=lambda c: c, **kw):
        r = self.r
        condition = self.model.condition(r["text"], r["lyrics"], r["x"].shape[-1], **kw)
        return self.model(r["x"], r["sigma"], change(condition))

    @torch.inference_mode()
    def test_composed(self):
        self.close(self.run_with(codes=self.r["codes"]), self.r["composed"])

    @torch.inference_mode()
    def test_plain(self):
        self.close(self.run_with(), self.r["plain"])

    @torch.inference_mode()
    def test_unconditional(self):
        self.close(self.run_with(self.model.unconditional, codes=self.r["codes"]), self.r["unconditional"])

    @torch.inference_mode()
    def test_cover(self):
        # ComfyUI also hands the covered song over as the voice
        song = self.r["song"]
        voice = torch.cat((song, ace_step15.silence(self.r["x"].shape[-1])[..., song.shape[-1]:]), dim=-1)
        self.close(self.run_with(cover=song, timbre=voice), self.r["cover"])

    def test_config_of(self):
        shapes = {k: tuple(v.shape) for k, v in self.model.state_dict().items()}
        found = ace_step15.Config.of(shapes)
        for name in ("hidden_size", "intermediate_size", "heads", "layers", "encoder_hidden_size", "encoder_intermediate_size", "encoder_heads"):
            self.assertEqual(getattr(found, name), getattr(self.config, name), name)


class Vae(Networks):
    @torch.inference_mode()
    def test_both(self):
        for name, r in load("vae").items():
            with self.subTest(name):
                channels, strides = oobleck.shape_of(r["shapes"])
                model = oobleck.Oobleck(channels, strides)
                model.load_state_dict(oobleck.plain_weights(fill(r["shapes"])))
                self.assertEqual(model.ratio, 1920)
                self.close(model.decode(r["latent"]), r["decoded"])
                self.close(model.encode(r["audio"]), r["encoded"])

    @torch.inference_mode()
    def test_pieces_join_without_a_seam(self):
        r = load("vae")["yue2"]
        model = oobleck.Oobleck(*oobleck.shape_of(r["shapes"]))
        model.load_state_dict(oobleck.plain_weights(fill(r["shapes"])))
        latent = torch.randn(1, 64, 90)
        self.close(model.decode(latent, chunk=25), model.decode(latent, chunk=90), 1e-5)
        audio = torch.randn(1, 2, 1920 * 90) * 0.2
        self.close(model.encode(audio, chunk=25), model.encode(audio, chunk=90), 1e-5)


class Composer(Networks):
    @classmethod
    def setUpClass(cls):
        cls.r = load("composer")
        cls.lm = filled(lm.LanguageModel(lm.LMConfig(vocab_size=900, hidden_size=64, intermediate_size=96, num_layers=2, num_heads=2, num_kv_heads=1)))

    @torch.inference_mode()
    def test_hidden_states(self):
        ids = torch.tensor(self.r["ids"])
        padding = torch.tensor([ace_composer.real_tokens(row, 0) for row in self.r["ids"]])
        hidden = self.lm(ids, torch.float32, padding=padding)
        self.close(hidden[0], self.r["hidden"][0])
        self.close(hidden[1, 13:], self.r["hidden"][1, 13:])

    @torch.inference_mode()
    def test_a_prompt_ends_at_its_first_padding(self):
        ending = ace_composer.encode(self.lm, self.r["ending"], "cpu", torch.float32, pad=0)
        self.close(ending[:, :3], self.r["ending_hidden"][:, :3])
        self.close(ending[:, 3:], self.r["ending_hidden"][:, 3:])

    @torch.inference_mode()
    def test_same_songs(self):
        for name, (options, codes) in self.r["songs"].items():
            with self.subTest(name):
                options = {("cfg" if k == "cfg_scale" else k): v for k, v in options.items()}
                got = ace_composer.compose(self.lm, self.r["ids"][0], list(range(30, 37)), 40, 11, "cpu", torch.float32, lambda i: None,
                                           first=100, last=900, pad=0, **options)
                self.assertEqual(got[0].tolist(), codes)


    def test_prompts(self):
        found = ace_composer.prompts("Lo-fi jazz, café, 雪", "[Verse]\nOlá mundo\n\n[Chorus]\nla la", 100.2, 96, "4", "A minor", "pt")
        expected = json.loads((FIXTURES / "ace_prompt_ids.json").read_text())
        for mine, theirs in (("song", "lm_prompt"), ("nothing", "lm_prompt_negative"), ("lyrics", "lyrics"), ("style", "qwen3_06b")):
            self.assertEqual(qwen3().encode(getattr(found, mine)).ids, expected[theirs], mine)


class YuE2(Networks):
    @classmethod
    def setUpClass(cls):
        cls.r = load("yue")
        config = lm.LMConfig(vocab_size=184704, hidden_size=64, intermediate_size=96, num_layers=2, num_heads=2, num_kv_heads=1, max_positions=200,
                             merged=True, lm_head=True)
        cls.lm = lm.LanguageModel(config)
        cls.lm.load_state_dict({k[6:]: v for k, v in fill({f"model.{k}": tuple(v.shape) for k, v in cls.lm.state_dict().items()}).items()})
        cls.dit = filled(yue2.YuE2(config))

    def write(self, song, limit, seed, draw, **kw):
        return yue2.write(self.lm, song, limit, seed, "cpu", torch.float32, lambda i: None, draw, **kw)

    @torch.inference_mode()
    def test_score(self):
        self.assertEqual(self.write(self.r["base"]["prefix"], 40, 9, yue2.SCORE_DRAW, score=True), self.r["score"])

    @torch.inference_mode()
    def test_music_and_sound(self):
        base = self.r["base"]
        for name in ("full", "off"):
            with self.subTest(name):
                r, off = self.r[name], name == "off"
                song = base["prefix"] + ([] if off else base["abc_ids"]) + [yue2.SCORE_END, yue2.MUSIC_START]
                kw = {"nothing": base["negative"] + [yue2.MUSIC_START], "cfg": 1.01, "keep": 3} if off else {}
                self.assertEqual(self.write(song, 120, 4, yue2.Draw(), score=False, **kw), r["music"])
                memory = yue2.remember(self.lm, song, r["music"], "cpu", torch.float32, "cpu", lambda: None)
                self.assertGreater(len(memory), 1)
                self.assertEqual([(m.start, m.end) for m in memory], [c[:2] for c in r["chunks"]])
                self.close(self.dit(r["x"], 0.6, memory), r["answer"], 2e-3)


class Sampling(unittest.TestCase):
    def test_schedules(self):
        self.assertEqual(sampling.simple(4).tolist(), [1.0, 0.75, 0.5, 0.25, 0.0])
        self.assertAlmostEqual(sampling.simple(8, 3.0)[1].item(), 3 * 0.875 / (1 + 2 * 0.875), places=5)
        levels = sampling.sgm_uniform(32).tolist()
        self.assertEqual((len(levels), levels[0], levels[-1]), (33, 1.0, 0.0))

    def test_solvers_reach_the_end(self):
        # the straight path of flow matching: from noise at 1 to the picture at 0
        start, goal = torch.randn(8), torch.randn(8)
        for solve in (sampling.euler, sampling.dpm_2, sampling.heun):
            steps = []
            out = solve(lambda x, s: start - goal, start, sampling.simple(5), steps.append)
            self.assertLess((out - goal).abs().max().item(), 1e-5)
            self.assertEqual(steps, list(range(5)))

    def test_heun_ends_with_euler(self):
        seen = []

        def velocity(x, sigma):
            seen.append(sigma)
            return x + sigma

        # by hand: 1 -> 0.5 with the mean of 2 and 0.5, then 0.5 -> 0 with the velocity at 0.5 alone
        out = sampling.heun(velocity, torch.ones(1), sampling.simple(2), lambda i: None)
        self.assertAlmostEqual(out.item(), -0.0625)
        self.assertEqual(seen, [1.0, 0.5, 0.5])


if __name__ == "__main__":
    unittest.main()

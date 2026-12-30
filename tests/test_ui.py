"""Every handler of the Music tab, for every family, with an engine that makes nothing. Needs Gradio."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from forge_music.contracts import Analysis, Loras, ModelFile, Progress, Track  # noqa: E402
from forge_music.families import FAMILIES, SCORE  # noqa: E402
from forge_music.ui import COMMON, LORA_ROWS, Missing, MusicTab  # noqa: E402


class Engine:
    can_analyze = True

    def models(self):
        return [*(ModelFile(f"{key}.safetensors", key, 10**9, variant=next(iter(f.variants), "")) for key, f in FAMILIES.items()),
                ModelFile("ace_sft.safetensors", "ace_step_15", 10**9, variant="sft")]

    def loras(self, model):
        return Loras((("phonk", 1.0), ("dnb", 0.2)), "a note") if model and model.startswith("ace_s") else None

    def generate(self, request):
        yield Progress(0.5, "half")
        for i in range(request.songs):
            yield Track(f"{i}.wav", 65, 7 + i, request)

    def write_score(self, request):
        yield Progress(0.5, "half")
        yield "X:1"

    def analyze(self, path):
        return Analysis("style", "lyrics", 96, "A minor")


class MusicTabTest(unittest.TestCase):
    def setUp(self):
        with gr.Blocks():
            self.tab = MusicTab(Engine())
            self.tab.build()

    def values(self, key, loras=(), **common):
        given = {"model": f"{key}.safetensors", "style": "jazz trio", "lyrics": "[Verse]", "negative": "noise", "length": 40, "songs": 2,
                 "seed": 7, "reference": None, "reference_use": "", "score": "X:1", "score_mode": "full"} | common
        rows = [*loras, *[("", 1.0)] * (LORA_ROWS - len(loras))]
        return [*(given[name] for name in COMMON), *(value for row in rows for value in row), *(control.default for _, control, _ in self.tab.controls)]

    def test_request_holds_only_what_the_family_takes(self):
        for key, family in FAMILIES.items():
            with self.subTest(family=key):
                request = self.tab._request(*self.values(key))
                self.assertEqual(request.settings, family.defaults())
                self.assertEqual(bool(request.lyrics), family.lyrics)
                self.assertEqual(bool(request.negative), family.negative)
                self.assertEqual(bool(request.score), SCORE in family.features)

    def test_generate_then_reuse(self):
        outputs = {name: i for i, name in enumerate(("generate", "stop", "status", "history", "tracks", "current"))}
        for key in FAMILIES:
            with self.subTest(family=key):
                steps = list(self.tab._generate([], *self.values(key)))
                self.assertTrue(all(len(step) == len(outputs) for step in steps))
                tracks = steps[-2][outputs["tracks"]]
                self.assertEqual([t.seed for t in tracks], [8, 7])
                reused = self.tab._reuse(tracks[0], {})
                self.assertEqual(reused[self.tab.seed], 8)
                self.assertEqual(reused[self.tab.style]["value"], "jazz trio")
                self.assertEqual(reused[self.tab.length]["maximum"], FAMILIES[key].max_length)

    def test_write_score(self):
        steps = list(self.tab._write_score(*self.values("yue2")))
        self.assertEqual([len(step) for step in steps], [4] * 4)
        self.assertEqual(steps[2][3], "X:1")
        self.assertTrue(steps[-1][0]["visible"])

    def test_shape_keeps_the_length_inside_the_family(self):
        for key, family in FAMILIES.items():
            with self.subTest(family=key):
                shape = self.tab._shape(f"{key}.safetensors", 5000, {})
                self.assertEqual(shape[self.tab.length]["value"], family.max_length)
                self.assertEqual([name for name, group in self.tab.groups if shape[group]["visible"]], [name for name, _ in self.tab.groups if name == key])

    def control(self, name, key="ace_step_15"):
        return next(component for family, c, component in self.tab.controls if (family, c.name) == (key, name))

    def test_settings_follow_the_kind_of_model(self):
        turbo, sft = "ace_step_15.safetensors", "ace_sft.safetensors"
        steps = self.control("steps")
        shape = self.tab._shape(sft, 60, {"ace_step_15": "turbo"})
        self.assertEqual((shape[steps], shape[self.control("cfg")], shape[self.control("shift")]), (50, 7.0, 1.0))
        self.assertNotIn(steps, self.tab._shape(sft, 60, shape[self.tab.variants]))  # the same kind again: what the user set stays
        self.assertEqual(self.tab._shape(turbo, 60, shape[self.tab.variants])[steps], 8)
        self.assertNotIn(steps, self.tab._shape("yue2.safetensors", 60, shape[self.tab.variants]))

    def test_loras(self):
        tab, ace = self.tab, "ace_step_15.safetensors"
        self.assertEqual(tab._pick_lora(ace, "dnb")[0], 0.2)
        self.assertTrue(tab._pick_lora(ace, "dnb")[1]["visible"])
        request = tab._request(*self.values("ace_step_15", loras=[("dnb", 0.3), ("", 1.0), ("gone", 1.0), ("phonk", 0.0)]))
        self.assertEqual(request.loras, [("dnb", 0.3)])
        self.assertEqual(tab._request(*self.values("yue2", loras=[("dnb", 0.3)])).loras, [])
        reused = tab._reuse(Track("a.wav", 5, 1, request), {})
        (first, name, strength), (second, *_), (third, *_) = tab.lora_rows[:3]
        self.assertEqual((reused[name]["value"], reused[strength]), ("dnb", 0.3))
        self.assertEqual([reused[row]["visible"] for row in (first, second, third)], [True, True, False])
        self.assertFalse(tab._shape("yue2.safetensors", 60, {})[tab.lora_block]["visible"])

    def test_mistakes_are_explained(self):
        for wrong in ({"style": " "}, {"model": "missing"}, {"reference_use": "cover"}):
            with self.subTest(wrong), self.assertRaises(Missing):
                self.tab._request(*self.values("ace_step_15", **wrong))

    def test_generate_gives_the_button_back(self):
        with mock.patch("gradio.Warning") as warning:
            (only,) = self.tab._generate([], *self.values("yue2", style=""))
        warning.assert_called_once()
        self.assertTrue(only[0]["visible"])
        with mock.patch.object(self.tab.engine, "generate", side_effect=RuntimeError):
            run = self.tab._generate([], *self.values("yue2"))
            next(run)
            self.assertTrue(next(run)[0]["visible"])
            self.assertRaises(gr.Error, next, run)

    def test_analysis_fills_only_the_selected_family(self):
        filled = self.tab._analyze("song.wav", "ace_step_15.safetensors")
        self.assertEqual(filled, ["style", "lyrics", 96, "A minor"])
        other = self.tab._analyze("song.wav", "yue2.safetensors")
        self.assertEqual(other[:2], ["style", "lyrics"])
        self.assertNotIn(96, other)


if __name__ == "__main__":
    unittest.main()

"""Every handler of the Music tab, for every family, with an engine that makes nothing. Needs Gradio."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
from gradio.data_classes import FileData  # noqa: E402

from forge_music.contracts import Analysis, LoraCard, ModelFile, Progress, Track  # noqa: E402
from forge_music.families import FAMILIES, SCORE  # noqa: E402
from forge_music.infotext import details  # noqa: E402
from forge_music.ui import COMMON, Missing, MusicTab  # noqa: E402


class Engine:
    can_analyze = True

    def models(self):
        return [*(ModelFile(f"{key}.safetensors", key, 10**9, variant=next(iter(f.variants), "")) for key, f in FAMILIES.items()),
                ModelFile("ace_sft.safetensors", "ace_step_15", 10**9, variant="sft")]

    def loras(self, model):
        return [LoraCard("dnb", "2B", True, "drum and bass", 0.2), LoraCard("phonk", "XL", False)] if model and model.startswith("ace_s") else None

    def save_lora(self, *given):
        self.saved = given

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

    def values(self, key, **common):
        given = {"model": f"{key}.safetensors", "style": "jazz trio", "lyrics": "[Verse]", "negative": "noise", "length": 40, "songs": 2,
                 "seed": 7, "reference": None, "reference_use": "", "score": "X:1", "score_mode": "full"} | common
        return [*(given[name] for name in COMMON), *(control.default for _, control, _ in self.tab.controls)]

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

    def test_the_sampler_of_yue2(self):
        sampler = self.control("sampler", "yue2")
        values = self.values("yue2")
        self.assertEqual(self.tab._request(*values).settings["sampler"], "dpm_2")
        values[len(COMMON) + [component for _, _, component in self.tab.controls].index(sampler)] = "heun"
        track = Track("a.wav", 65, 7, self.tab._request(*values))
        self.assertEqual(self.tab._reuse(track, {})[sampler], "heun")
        self.assertIn("Sampler: Heun", details(track))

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

    def test_loras_in_the_style(self):
        tab, ace = self.tab, "ace_step_15.safetensors"
        style = tab._use_lora("dnb|1", ace, "dark, slow")
        self.assertEqual(style, "dark, slow, drum and bass, <lora:dnb:0.2>")
        request = tab._request(*self.values("ace_step_15", style=style.replace("0.2", "0.35")))
        self.assertEqual((request.style, request.loras), ("dark, slow, drum and bass", [("dnb", 0.35)]))
        self.assertEqual(tab._reuse(Track("a.wav", 5, 1, request), {})[tab.style]["value"], "dark, slow, drum and bass, <lora:dnb:0.35>")
        self.assertEqual(tab._use_lora("dnb|2", ace, style), "dark, slow")
        with mock.patch("gradio.Warning") as warning:
            self.assertNotIsInstance(tab._use_lora("phonk|3", ace, ""), str)
        warning.assert_called_once()

    def test_loras_that_cannot_be_used_are_said(self):
        for key, tag, said in (("ace_step_15", "<lora:nothing:1>", "no LoRA called nothing"), ("ace_step_15", "<lora:phonk:1>", "XL"),
                               ("yue2", "<lora:dnb:1>", "takes no LoRAs"), ("ace_step_15", "<lora:dnb:much>", "a number"),
                               ("ace_step_15", "<lora:dnb:1>", "Describe the song")):
            with self.subTest(tag), self.assertRaisesRegex(Missing, said):
                self.tab._request(*self.values(key, style=tag if "Describe" in said else f"jazz, {tag}"))

    def test_the_shelf(self):
        tab, ace = self.tab, "ace_step_15.safetensors"
        shelf = tab._shelf(ace, "", False, "<lora:dnb:1>")
        self.assertIn("forge-music-card used", shelf)
        self.assertNotIn("phonk", shelf)
        self.assertIn("1 more only works with the XL model", shelf)
        self.assertIn("phonk", tab._shelf(ace, "", True, ""))
        self.assertNotIn("data-name", tab._shelf(ace, "polka", True, ""))
        self.assertIn("takes no LoRAs", tab._shelf("yue2.safetensors", "", False, None))

    def test_the_details_of_a_lora(self):
        tab, ace = self.tab, "ace_step_15.safetensors"
        opened = tab._open_lora("dnb|1", ace)
        self.assertEqual((opened[1], opened[4], opened[5]), ("dnb", "drum and bass", 0.2))
        with mock.patch("gradio.Info"):
            self.assertIn("dnb", tab._save_lora(ace, "", False, "", "dnb", "bass", 0.3, None, None, "a.flac"))
        self.assertEqual(tab.engine.saved, ("dnb", "bass", 0.3, "", None, "a.flac"))

    def test_files_come_as_they_are(self):
        # Gradio's sound box needs ffmpeg for anything but WAV, and its image box would write a cover again with every save
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            song = str(Path(folder, "song.flac"))
            Path(song).write_bytes(b"not even a song")
            for box in (self.tab.reference, self.tab.lora_sample, self.tab.lora_cover):
                self.assertEqual(box.preprocess(FileData(path=song)), song)
                self.assertIsNone(box.preprocess(None))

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

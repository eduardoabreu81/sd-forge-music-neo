import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_music import audio, infotext  # noqa: E402
from forge_music.contracts import Request, Track  # noqa: E402
from forge_music.families import FAMILIES  # noqa: E402


def sine(level, seconds=3, hertz=997):
    t = torch.arange(int(seconds * audio.RATE)) / audio.RATE
    return (level * torch.sin(2 * torch.pi * hertz * t)).expand(2, -1).clone()


class AudioTest(unittest.TestCase):
    def test_loudness_of_the_reference_tone(self):
        # EBU Tech 3341: a stereo 1 kHz sine at -23 dBFS peak measures -23 LUFS
        self.assertAlmostEqual(audio.loudness(sine(10 ** (-23 / 20)).numpy()), -23.0, delta=0.1)

    def test_even(self):
        for level in (0.001, 0.05, 0.9):
            out = audio.even(sine(level))
            self.assertAlmostEqual(audio.loudness(out.numpy()), audio.LOUDNESS, delta=0.1)
        spiky = sine(0.01)
        spiky[:, 1000] = 1.0
        self.assertLessEqual(audio.even(spiky).abs().max().item(), audio.PEAK + 1e-6)
        self.assertEqual(audio.even(torch.zeros(2, 96000)).abs().max().item(), 0)

    def test_files_keep_the_sound_and_the_settings(self):
        family = FAMILIES["ace_step_15"]
        request = Request("m.safetensors", family.key, "Fado, guitarra portuguesa\nslow", "[Verse]\nOlá, coração 雪", settings=family.defaults())
        track = Track("", 3.0, 42, request)
        sound = sine(0.3)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for name, closest in (("flac", 1e-6), ("wav", 1e-6), ("mp3", 0.02)):
                with self.subTest(name):
                    path = Path(folder, "sub", f"song.{name}")
                    audio.save(sound, path, infotext.tags(track))
                    back = audio.load(str(path))[0]
                    self.assertLess(abs(back.shape[1] - sound.shape[1]), 3000 if name == "mp3" else 1)
                    if name != "mp3":
                        self.assertLess((back - sound).abs().max().item(), closest)
                    found = audio.tags(str(path))
                    self.assertEqual((found.get("seed"), found.get("lyrics")), (42, request.lyrics))
                    infotext.beside(track, path)
                    text = path.with_suffix(".json").read_text(encoding="utf-8")
                    self.assertEqual(json.loads(text), found)
                    self.assertIn("coração 雪", text)
                    self.assertEqual(audio.load(str(path), 1.0).shape[-1], audio.RATE)


if __name__ == "__main__":
    unittest.main()

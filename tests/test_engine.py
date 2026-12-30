"""The files the engine writes, with a model that makes noise."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from forge_env import FORGE

if FORGE:
    # Forge reads the command line on import, and does not know the one of the tests
    argv, sys.argv = sys.argv, [sys.argv[0], "--cpu"]
    try:
        import torch

        from forge_music import audio, infotext
        from forge_music.contracts import Request
        from forge_music.engine import ForgeEngine
        from forge_music.families import FAMILIES
    finally:
        sys.argv = argv


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout in FORGE_DIR")
class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def sing(self, beside: bool) -> list:
        engine = ForgeEngine(list, list, lambda: self.folder, lambda: "flac", lambda: beside)
        engine._pipeline = lambda name: SimpleNamespace(rate=audio.RATE, sing=lambda *_: torch.randn(2, audio.RATE) * 0.1)
        told = []
        engine._songs(Request("m.safetensors", "yue2", "jazz", "Olá", seed=7, songs=2, settings=FAMILIES["yue2"].defaults()), told.append)
        return told

    def names(self) -> list[str]:
        return sorted(p.name for p in self.folder.rglob("*") if p.is_file())

    def test_the_settings_next_to_each_song(self):
        for track in self.sing(True):
            song = Path(track.path)
            self.assertEqual(json.loads(song.with_suffix(".json").read_text(encoding="utf-8")), audio.tags(track.path))
        self.assertEqual(self.names(), ["00001-7.flac", "00001-7.json", "00002-8.flac", "00002-8.json"])

    def test_only_the_songs(self):
        self.assertEqual(audio.tags(self.sing(False)[0].path)["seed"], 7)
        self.assertEqual(self.names(), ["00001-7.flac", "00002-8.flac"])

    def test_a_song_stays_when_its_settings_cannot_be_written(self):
        with mock.patch.object(infotext, "beside", side_effect=PermissionError("read only")), self.assertLogs("forge_music", "WARNING"):
            self.assertEqual(len(self.sing(True)), 2)


if __name__ == "__main__":
    unittest.main()

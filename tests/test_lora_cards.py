"""The LoRAs in the text of the style, and the files next to them."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from forge_music import lora_files, lora_tags  # noqa: E402
from forge_music.contracts import LoraCard  # noqa: E402
from forge_music.lora_gallery import gallery  # noqa: E402

AUTHOR = {"description": "by its author", "inference": {"trigger_words": ["drum and bass", "amen"], "recommended_strength": 0.2}}


class Tags(unittest.TestCase):
    def test_split_and_back(self):
        for text, style, loras in (("a, <lora:x y_1.5:0.8>, b", "a, b", [("x y_1.5", 0.8)]), ("<lora:a>", "", [("a", 1.0)]), (None, "", []),
                                   ("line one, <lora:a:-0.5:1>\nline, two <lora:b:2>", "line one\nline, two", [("a", -0.5), ("b", 2.0)]),
                                   ("a sentence,  as it is,", "a sentence,  as it is,", [])):
            with self.subTest(text):
                self.assertEqual(lora_tags.split(text), (style, loras))
        self.assertEqual(lora_tags.split(lora_tags.written("a, b", [("x", 0.8), ("y", 1.0)])), ("a, b", [("x", 0.8), ("y", 1.0)]))
        self.assertRaisesRegex(ValueError, "x has to be a number", lora_tags.split, "<lora:x:much>")

    def test_toggle(self):
        card = LoraCard("x (2)", words="drum and bass, amen", strength=0.2)
        for before, after in (("", "drum and bass, amen, <lora:x (2):0.2>"), ("dark,", "dark, drum and bass, amen, <lora:x (2):0.2>")):
            with self.subTest(before):
                self.assertEqual(lora_tags.toggle(before, card), after)
                self.assertEqual(lora_tags.toggle(after, card), before.rstrip(","))
        own = "Drum and bass, amen and more, <lora:x (2):1>, <lora:y:1>"
        self.assertEqual(lora_tags.toggle(own, card), "Drum and bass, amen and more, <lora:y:1>")
        self.assertEqual(lora_tags.toggle("slow", LoraCard("y")), "slow, <lora:y:1>")


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.lora = self.folder / "dnb_v1.5.safetensors"

    def image(self, name, color):
        path = self.folder / name
        Image.new("RGBA", (8, 8), color).save(path)
        return str(path)

    def test_the_user_wins_over_the_author(self):
        self.assertEqual(lora_files.notes(self.lora, {}), ("", 1.0, ""))
        self.assertEqual(lora_files.notes(self.lora, AUTHOR), ("drum and bass, amen", 0.2, "by its author"))
        side = self.folder / "dnb_v1.5.json"
        side.write_text(json.dumps({"sd version": "Unknown", "preferred weight": 0.0, "description": "mine"}))  # zero is Forge's for not set
        self.assertEqual(lora_files.notes(self.lora, AUTHOR), ("drum and bass, amen", 0.2, "mine"))
        lora_files.save(self.lora, " bass ", 0.4, "loud", None, None)
        self.assertEqual(lora_files.notes(self.lora, AUTHOR), ("bass", 0.4, "loud"))
        kept = json.loads(side.read_text(encoding="utf-8"))
        self.assertEqual((kept["sd version"], kept["description"]), ("Unknown", "mine"))
        lora_files.save(self.lora, "", 0.4, "", None, None)
        self.assertEqual(lora_files.notes(self.lora, AUTHOR)[0], "")

    def test_a_file_that_cannot_be_read_stays(self):
        side = self.folder / "dnb_v1.5.json"
        side.write_text("{ not json")
        self.assertRaises(ValueError, lora_files.save, self.lora, "a", 1, "", None, None)
        self.assertEqual(side.read_text(), "{ not json")

    def test_cover_and_sample(self):
        self.assertIsNone(lora_files.cover(self.lora))
        lora_files.save(self.lora, "", 1, "", self.image("new.png", "red"), None)
        self.assertEqual(lora_files.cover(self.lora).name, "dnb_v1.5.preview.png")
        jpg = self.folder / "dnb_v1.5.jpg"
        lora_files.cover(self.lora).replace(self.folder / "old.png")
        Image.new("RGB", (8, 8), "blue").save(jpg)
        lora_files.save(self.lora, "", 1, "", self.image("green.png", "green"), None)
        self.assertEqual(lora_files.cover(self.lora), jpg)
        self.assertEqual(sorted(p.name for p in self.folder.glob("dnb*")), ["dnb_v1.5.jpg", "dnb_v1.5.json"])
        self.assertGreater(Image.open(jpg).getpixel((4, 4))[1], 100)

        for name, sound in (("a.flac", b"one"), ("b.mp3", b"two")):
            (self.folder / name).write_bytes(sound)
            if (old := lora_files.sample(self.lora)) is not None:
                os.utime(old, (1, 1))
            lora_files.save(self.lora, "", 1, "", None, str(self.folder / name))
            self.assertEqual(lora_files.sample(self.lora).read_bytes(), sound)
        before = lora_files.sample(self.lora).stat().st_mtime_ns
        lora_files.save(self.lora, "", 1, "", None, str(lora_files.sample(self.lora)))  # what was already there
        self.assertEqual(lora_files.sample(self.lora).stat().st_mtime_ns, before)

    def test_names_are_only_text_on_the_page(self):
        page = gallery([LoraCard("<b>'x' & y", words="<script>", cover="c.png", sample="s.flac")], "", False, [])
        self.assertNotIn("<b>'x'", page)
        self.assertNotIn("<script>", page)
        self.assertIn("name=%3Cb%3E%27x%27+%26+y&amp;kind=cover", page)


if __name__ == "__main__":
    unittest.main()

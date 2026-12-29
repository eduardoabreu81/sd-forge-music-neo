import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_music.families import FAMILIES  # noqa: E402


class FamiliesTest(unittest.TestCase):
    def test_controls_are_valid(self):
        for family in FAMILIES.values():
            names = [c.name for c in family.controls]
            self.assertEqual(len(names), len(set(names)), family.key)
            for c in family.controls:
                with self.subTest(family=family.key, control=c.name):
                    if c.kind == "dropdown":
                        self.assertIn(c.default, c.values)
                        self.assertEqual(len(c.values), len(set(c.values)))
                    elif c.kind == "slider":
                        self.assertLess(c.minimum, c.maximum)
                        self.assertTrue(c.minimum <= c.default <= c.maximum)
                        self.assertGreater(c.step, 0)

    def test_lengths(self):
        for family in FAMILIES.values():
            self.assertTrue(5 <= family.length <= family.max_length, family.key)


if __name__ == "__main__":
    unittest.main()

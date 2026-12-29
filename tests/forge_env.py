"""Puts a Forge Neo checkout on the import path, in CPU mode.

FORGE_DIR points at it (default: the folder two levels up, where Forge keeps its extensions). Without one, the tests that
need Forge's backend skip.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORGE_DIR = Path(os.environ.get("FORGE_DIR", ROOT.parents[1]))
FIXTURES = Path(__file__).with_name("fixtures")
sys.path.insert(0, str(ROOT))


def setup() -> bool:
    if not (FORGE_DIR / "backend").is_dir():
        return False
    sys.path[:0] = [str(FORGE_DIR / "modules_forge" / "packages"), str(FORGE_DIR)]
    argv, sys.argv = sys.argv, [sys.argv[0], "--cpu"]
    try:
        import backend.memory_management
    finally:
        sys.argv = argv
    return True


FORGE = setup()

from functools import lru_cache
from pathlib import Path

import backend.args
import torch
from tokenizers import Tokenizer


@lru_cache(1)
def qwen3() -> Tokenizer:
    """Qwen3's, which Forge Neo carries for Anima."""
    path = Path(backend.args.__file__).parent / "huggingface" / "circlestone-labs" / "Anima" / "tokenizer" / "tokenizer.json"
    return Tokenizer.from_file(str(path))


def embedded(data: torch.Tensor) -> Tokenizer:
    """One that a checkpoint carries as bytes."""
    return Tokenizer.from_buffer(data.numpy().tobytes())

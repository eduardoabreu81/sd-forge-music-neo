"""Weights made from their names, so that two implementations of a network can be compared without storing any."""

import zlib

import torch


def fill(shapes: dict[str, tuple], scale: float = 0.5) -> dict[str, torch.Tensor]:
    out = {}
    for name, shape in shapes.items():
        generator = torch.Generator("cpu").manual_seed(zlib.crc32(name.encode()))
        value = torch.randn(tuple(shape), generator=generator)
        if len(shape) > 1:
            value = value * scale / (value[0].numel() ** 0.5)
        elif name.endswith("norm.weight") or name.endswith("_norm.weight") or name.endswith("layernorm.weight"):
            value = 1 + 0.1 * value
        else:
            value = value * 0.1
        out[name] = value
    return out

"""Flow matching: the noise levels and the solvers. They follow ComfyUI's, so its seeds and settings give the same song."""

import torch

RESOLUTION = 1000


def shifted(shift: float, t):
    return shift * t / (1 + (shift - 1) * t)


def simple(steps: int, shift: float = 1.0) -> torch.Tensor:
    levels = [shifted(shift, (RESOLUTION - int(i * RESOLUTION / steps)) / RESOLUTION) for i in range(steps)]
    return torch.tensor([*levels, 0.0])


def sgm_uniform(steps: int, shift: float = 1.0) -> torch.Tensor:
    first, last = 1.0, shifted(shift, 1 / RESOLUTION)
    return torch.tensor([*(shifted(shift, float(t)) for t in torch.linspace(first, last, steps + 1)[:-1]), 0.0])


def noise(shape: tuple, seed: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)


def euler(velocity, x: torch.Tensor, sigmas: torch.Tensor, on_step) -> torch.Tensor:
    """`velocity(x, sigma)` is the model. `on_step(i)` runs after each of the steps, and may stop by raising."""
    for i, (now, after) in enumerate(zip(sigmas.tolist(), sigmas.tolist()[1:])):
        x = x + velocity(x, now) * (after - now)
        on_step(i)
    return x


def dpm_2(velocity, x: torch.Tensor, sigmas: torch.Tensor, on_step) -> torch.Tensor:
    levels = sigmas.tolist()
    for i, (now, after) in enumerate(zip(levels, levels[1:])):
        v = velocity(x, now)
        if after > 0:
            middle = (now * after) ** 0.5
            v = velocity(x + v * (middle - now), middle)
        x = x + v * (after - now)
        on_step(i)
    return x

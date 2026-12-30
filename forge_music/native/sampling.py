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


def heun(velocity, x: torch.Tensor, sigmas: torch.Tensor, on_step) -> torch.Tensor:
    """Goes by the mean of the velocities at both ends of the step. The last step is Euler's, as in ComfyUI."""
    levels = sigmas.tolist()
    for i, (now, after) in enumerate(zip(levels, levels[1:])):
        v = velocity(x, now)
        if after > 0:
            v = (v + velocity(x + v * (after - now), after)) / 2
        x = x + v * (after - now)
        on_step(i)
    return x


class ProjectedGuidance:
    """How ACE-Step 1.5 follows the prompt more closely (APG, from its own code, MIT). Plain CFG adds everything the prompt
    changes, and burns the sound long before the 7 these models were tuned for. This one leaves out the part that only makes
    the song louder, holds the rest under a limit, and pushes against what it did in the steps before."""

    MOMENTUM, LIMIT = -0.75, 2.5

    def __init__(self, scale: float):
        self.scale = scale
        self.past: torch.Tensor | float = 0.0

    def __call__(self, wanted: torch.Tensor, without: torch.Tensor) -> torch.Tensor:
        """Of two velocities [B, channels, frames]. Called once per step, in order."""
        self.past = (wanted - without) + self.MOMENTUM * self.past
        change = self.past * (self.LIMIT / self.past.norm(dim=-1, keepdim=True)).clamp_max(1)
        along = torch.nn.functional.normalize(wanted, dim=-1)
        return wanted + (self.scale - 1) * (change - (change * along).sum(-1, keepdim=True) * along)


def _weights(nodes: list[float], start: float, end: float) -> list[float]:
    """What each past velocity adds to a step from `start` to `end`: the integral of the curve through them."""
    def basis(j, t):
        out = 1.0
        for k, node in enumerate(nodes):
            if k != j:
                out *= (t - node) / (nodes[j] - node)
        return out

    # Simpson's rule, which is exact up to the third degree
    return [(end - start) / 6 * (basis(j, start) + 4 * basis(j, (start + end) / 2) + basis(j, end)) for j in range(len(nodes))]


def ab3(velocity, x: torch.Tensor, sigmas: torch.Tensor, on_step) -> torch.Tensor:
    """Adams-Bashforth of the third order: every step looks at the last three velocities. The first goes by the midpoint."""
    levels = sigmas.tolist()
    past: list[tuple[float, torch.Tensor]] = []
    for i, (now, after) in enumerate(zip(levels, levels[1:])):
        past = [*past[-2:], (now, velocity(x, now))]
        if len(past) == 1:
            middle = (now + after) / 2
            x = x + velocity(x + past[0][1] * (middle - now), middle) * (after - now)
        else:
            x = x + sum(w * v for w, (_, v) in zip(_weights([t for t, _ in past], now, after), past))
        on_step(i)
    return x

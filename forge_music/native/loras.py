"""LoRAs for the networks of the music models, on Forge Neo's own merging of weights."""

import torch
from modules_forge.packages.comfy.lora import load_lora
from modules_forge.packages.comfy.weight_adapter.base import WeightAdapterBase

# what trainers put before the name of a layer
PREFIXES = ("base_model.model.", "diffusion_model.", "transformer.", "decoder.")
MAGNITUDE = (".lora_magnitude_vector.default.weight", ".lora_magnitude_vector.weight", ".lora_magnitude_vector")
DOWN = (".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight")
UP = (".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight")


class Dora(WeightAdapterBase):
    """A LoRA that also learned how long each row of the weight is. The formula is that of PEFT, which trains them: Forge's
    divides by the length the rows had before the change, and theirs is the one they have after it."""

    name = "dora"

    def __init__(self, up: torch.Tensor, down: torch.Tensor, magnitude: torch.Tensor, scale: float):
        self.loaded_keys = set()
        self.weights = (up, down, magnitude)
        self.scale = scale

    def calculate_weight(self, weight, key, strength, strength_model, offset, function, intermediate_dtype=torch.float32, original_weight=None):
        up, down, magnitude = (t.to(weight.device, intermediate_dtype) for t in self.weights)
        length = torch.linalg.vector_norm(weight, dim=1, keepdim=True)
        changed = weight + (strength * self.scale * (up @ down)).to(weight.dtype)
        # with no strength the weight stays as it was, and with all of it the rows get the length they learned
        wanted = length + strength * (magnitude.reshape(-1, 1).to(weight.dtype) - length)
        return changed * (wanted / torch.linalg.vector_norm(changed, dim=1, keepdim=True))


def bare(name: str) -> str:
    """The name of a layer without what the trainer put before it."""
    while (prefix := next((p for p in PREFIXES if name.startswith(p)), None)) is not None:
        name = name[len(prefix):]
    return name


def _first(sd: dict, layer: str, ends: tuple[str, ...]) -> str | None:
    return next((layer + end for end in ends if layer + end in sd), None)


def patches(sd: dict[str, torch.Tensor], keys: list[str], scale: float | None = None) -> tuple[dict[str, WeightAdapterBase], list[str]]:
    """What to add to the weights `keys` of a network, and the tensors that have no place in it. `scale`: alpha / rank, for
    files that leave it to a configuration next to them."""
    sd = {bare(k): v for k, v in sd.items()}
    layers = {bare(k.removesuffix(".weight")): k for k in keys if k.endswith(".weight")}
    found: dict[str, WeightAdapterBase] = {}
    for layer, key in layers.items():
        magnitude, up, down = (_first(sd, layer, ends) for ends in (MAGNITUDE, UP, DOWN))
        alpha = sd.get(layer + ".alpha")
        if magnitude and up and down:
            rank = sd[down].shape[0]
            own = scale if alpha is None and scale is not None else 1.0 if alpha is None else alpha.item() / rank
            found[key] = Dora(sd.pop(up), sd.pop(down), sd.pop(magnitude), own)
            sd.pop(layer + ".alpha", None)
        elif alpha is None and scale is not None and down:
            sd[layer + ".alpha"] = torch.tensor(scale * sd[down].shape[0])

    names = {**layers, **{"lycoris_" + layer.replace(".", "_"): key for layer, key in layers.items()}}
    others, rest = load_lora(sd, names)
    return {**others, **found}, list(rest)

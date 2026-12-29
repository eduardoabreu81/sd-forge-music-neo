"""Weights from a file into a network on Forge Neo's memory manager."""

import torch
from backend import memory_management, utils
from backend.operations import using_forge_operations
from backend.patcher.base import ModelPatcher
from backend.state_dict import detect_quantization, load_state_dict
from safetensors import safe_open
from transformers.modeling_utils import no_init_weights

from ..library import Part

PLAIN = (torch.bfloat16, torch.float16, torch.float32)


def device() -> torch.device:
    return memory_management.get_torch_device()


def compute_dtype() -> torch.dtype:
    """bf16 where the GPU has it. RTX 20 and older do not, and fp16 is too narrow for these models: they get fp32."""
    return torch.bfloat16 if memory_management.should_use_bf16(device()) else torch.float32


def weights(part: Part) -> dict[str, torch.Tensor]:
    with safe_open(part.path, "pt") as f:
        return {k[len(part.prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(part.prefix)}


class Network:
    """A network, and the patcher that moves it between system RAM and VRAM."""

    def __init__(self, name: str, factory, sd: dict[str, torch.Tensor], dtype: torch.dtype | None = None, finish=None):
        """`dtype`: keep and run the weights in it, whatever the file has. `finish(model)` runs when they are in place."""
        quantized = detect_quantization(sd, is_unet=True)
        given = utils.weight_dtype(sd)
        kept = dtype or (given if given in PLAIN and quantized is None else torch.bfloat16)
        if quantized is not None:
            quantized.pop("layout")
        cpu = memory_management.cpu
        with no_init_weights(), using_forge_operations(device=cpu, dtype=kept, manual_cast_enabled=True, sd_dtype=given, extra_dtype=quantized):
            self.model = factory().eval()
        load_state_dict(self.model, sd, log_name=name)
        if finish is not None:
            finish(self.model)
        self.patcher = ModelPatcher(self.model, load_device=device(), offload_device=cpu)

    def to_gpu(self, working_memory: float) -> None:
        """Loads it, or the part of it that leaves `working_memory` bytes free."""
        memory_management.load_models_gpu([self.patcher], memory_required=working_memory)

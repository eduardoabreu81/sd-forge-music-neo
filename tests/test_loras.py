"""LoRAs on the diffusion model, and the guidance of the models that are not turbo."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from forge_env import FORGE
from safetensors.torch import save_file
from test_checkpoints import shapes
from weights import fill

if FORGE:
    from forge_music import library
    from forge_music.native import ace_step15, loading, loras, sampling
    from forge_music.pipelines.base import read_lora

LAYERS = ("layers.0.self_attn.q_proj", "layers.1.cross_attn.o_proj", "layers.0.mlp.down_proj")


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout in FORGE_DIR")
class LorasTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        config = ace_step15.Config(hidden_size=96, intermediate_size=128, heads=2, layers=2, encoder_hidden_size=64, encoder_intermediate_size=96,
                                   encoder_heads=2, kv_heads=1, text_size=32, lyric_layers=1, timbre_layers=1)
        with torch.device("meta"):
            names = {k: tuple(v.shape) for k, v in ace_step15.AceStep15(config).state_dict().items()}
        self.weights = fill(names)
        self.network = loading.Network("tiny", lambda: ace_step15.AceStep15(config), {k: v.clone() for k, v in self.weights.items()}, dtype=torch.float32)

    def file(self, name, rank=4, prefix="base_model.model.", dora=False, alpha=None, **config):
        """A LoRA for three layers, and the weights they should end up with at each strength."""
        sd, parts = {}, {}
        for i, layer in enumerate(LAYERS):
            weight = self.weights[f"decoder.{layer}.weight"]
            g = torch.Generator().manual_seed(i)
            down, up = torch.randn(rank, weight.shape[1], generator=g) * 0.1, torch.randn(weight.shape[0], rank, generator=g) * 0.1
            sd[f"{prefix}{layer}.lora_A.weight"], sd[f"{prefix}{layer}.lora_B.weight"] = down, up
            parts[layer] = weight, up @ down
            if dora:
                sd[f"{prefix}{layer}.lora_magnitude_vector"] = weight.norm(dim=1) * (1 + 0.2 * torch.randn(weight.shape[0], generator=g))
            if alpha is not None:
                sd[f"{prefix}{layer}.alpha"] = torch.tensor(float(alpha))
        path = self.folder / name / "adapter_model.safetensors"
        path.parent.mkdir()
        save_file({k: v.contiguous() for k, v in sd.items()}, path)
        if config:
            (path.parent / "adapter_config.json").write_text(json.dumps(config))
        return library.LoraFile(path, "ace_step_15", 96), sd, parts

    def put(self, *used):
        self.network.set_loras(list(used), read_lora)
        self.network.to_gpu(0)
        return self.network.model.state_dict()

    def close(self, a, b, tolerance=1e-5):
        self.assertLess((a.float() - b.float()).abs().max().item(), tolerance)

    def test_a_lora_goes_on_and_comes_off(self):
        plain, _, parts = self.file("plain")
        half, _, others = self.file("half", rank=8, r=8, lora_alpha=4)
        now = self.put((plain, 0.6), (half, 1.0))
        for layer in LAYERS:
            weight, change = parts[layer]
            self.close(now[f"decoder.{layer}.weight"], weight + 0.6 * change + 0.5 * others[layer][1])
        self.close(now["decoder.layers.0.self_attn.k_proj.weight"], self.weights["decoder.layers.0.self_attn.k_proj.weight"], 1e-9)
        now = self.put((plain, 0.2))
        self.close(now[f"decoder.{LAYERS[0]}.weight"], parts[LAYERS[0]][0] + 0.2 * parts[LAYERS[0]][1])
        now = self.put()
        for key, weight in self.weights.items():
            self.assertTrue(torch.equal(now[key].float(), weight), key)

    def test_alpha_in_the_file_wins(self):
        file, _, parts = self.file("alpha", alpha=2, r=4, lora_alpha=400)
        self.close(self.put((file, 1.0))[f"decoder.{LAYERS[0]}.weight"], parts[LAYERS[0]][0] + 0.5 * parts[LAYERS[0]][1])

    def test_dora_as_peft_does_it(self):
        file, sd, parts = self.file("dora", dora=True, r=4, lora_alpha=8)
        now = self.put((file, 1.0))
        for layer in LAYERS:
            weight, change = parts[layer]
            changed = weight + 2 * change
            magnitude = sd[f"base_model.model.{layer}.lora_magnitude_vector"]
            self.close(now[f"decoder.{layer}.weight"], changed * (magnitude / changed.norm(dim=1))[:, None])
        found, rest = loras.patches(sd, [f"decoder.{x}.weight" for x in LAYERS])
        self.assertEqual((len(found), rest), (3, []))
        weight = parts[LAYERS[0]][0]
        self.close(found[f"decoder.{LAYERS[0]}.weight"].calculate_weight(weight.clone(), "", 0.0, 1.0, None, None), weight, 1e-6)

    def test_other_ways_to_name_the_layers(self):
        for i, prefix in enumerate(("diffusion_model.decoder.", "decoder.", "base_model.model.decoder.", "")):
            file, _, parts = self.file(f"p{i}", prefix=prefix)
            self.close(self.put((file, 1.0))[f"decoder.{LAYERS[1]}.weight"], sum(parts[LAYERS[1]]))

    def test_lycoris(self):
        layer = LAYERS[0]
        weight = self.weights[f"decoder.{layer}.weight"]
        rows, columns = weight.shape
        g = torch.Generator().manual_seed(3)
        name = f"lycoris_{layer.replace('.', '_')}"
        small, large = torch.randn(4, 4, generator=g) * 0.1, torch.randn(rows // 4, columns // 4, generator=g) * 0.1
        a, b, c, d = (torch.randn(*shape, generator=g) * 0.1 for shape in ((rows, 2), (2, columns), (rows, 2), (2, columns)))
        for kind, tensors, change in (("lokr", {"lokr_w1": small, "lokr_w2": large}, torch.kron(small, large)),
                                      ("loha", {"hada_w1_a": a, "hada_w1_b": b, "hada_w2_a": c, "hada_w2_b": d}, (a @ b) * (c @ d))):
            with self.subTest(kind):
                path = self.folder / f"{kind}.safetensors"
                save_file({f"{name}.{k}": v.contiguous() for k, v in tensors.items()}, path)
                now = self.put((library.LoraFile(path, "ace_step_15", 96), 0.5))
                self.close(now[f"decoder.{layer}.weight"], weight + 0.5 * change)

    def test_a_lora_of_something_else(self):
        path = self.folder / "other.safetensors"
        save_file({"transformer.blocks.0.attn.lora_A.weight": torch.zeros(4, 8), "transformer.blocks.0.attn.lora_B.weight": torch.zeros(8, 4)}, path)
        with self.assertRaisesRegex(ValueError, "nothing for this model"):
            self.put((library.LoraFile(path, "ace_step_15", 96), 1.0))

    def test_published_loras_fit_the_published_models(self):
        for lora, model, count in (("lora_dnb", "ace_turbo", 24 * 11), ("lora_psytrance", "ace_xl", 32 * 8)):
            with self.subTest(lora):
                sizes = shapes(model)
                found, rest = loras.patches({k: torch.empty(v, device="meta") for k, v in shapes(lora).items()}, list(sizes), 1.0)
                self.assertEqual((len(found), rest), (count, []))
                for key, patch in found.items():
                    self.assertEqual((patch.weights[0].shape[0], patch.weights[1].shape[1]), sizes[key])


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout in FORGE_DIR")
class LoraFilesTest(unittest.TestCase):
    def test_found_by_what_is_in_them(self):
        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.int8)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            folder = Path(folder)
            q = "layers.0.cross_attn.q_proj."
            for name, tensors in {
                "dnb.safetensors": {f"base_model.model.{q}lora_A.weight": zeros(4, 2048)},
                "house/adapter_model.safetensors": {f"base_model.model.{q}lora_A.weight": zeros(4, 2560)},
                "lokr.safetensors": {"lycoris_layers_0_cross_attn_q_proj.lokr_w1": zeros(4, 4), "lycoris_layers_0_cross_attn_q_proj.lokr_w2": zeros(9, 640)},
                "image.safetensors": {"lora_unet_blocks_0_cross_attn_q_proj.lora_down.weight": zeros(4, 2048)},
                "small.safetensors": {f"base_model.model.{q}lora_A.weight": zeros(4, 1024)},
            }.items():
                (folder / name).parent.mkdir(exist_ok=True)
                save_file(tensors, folder / name)
            (folder / "dnb.metadata.json").write_text(json.dumps({"training": {"rank": 64, "alpha": 128}, "inference": {"recommended_strength": 0.2}}))
            (folder / "house" / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "use_rslora": True}))
            (folder / "adapter_config.json").write_text(json.dumps({"r": 64, "lora_alpha": 1}))  # of which of them? nobody knows
            found = library.loras([folder])
            self.assertEqual({k: v.width for k, v in found.items()}, {"dnb": 2048, "house": 2560, "lokr": 2560})
            self.assertEqual({k: v.scale() for k, v in found.items()}, {"dnb": 2.0, "house": 8.0, "lokr": None})
            self.assertEqual(library.size_name("ace_step_15", 2560), "XL")


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout in FORGE_DIR")
class GuidanceTest(unittest.TestCase):
    def test_as_in_the_code_of_ace_step(self):
        # acestep/models/common/apg_guidance.py, with the time of the song in the second place
        average = 0

        def official(wanted, without, scale):
            nonlocal average
            average = (wanted - without) + -0.75 * average
            change = average * torch.minimum(torch.ones_like(average), 2.5 / average.norm(p=2, dim=1, keepdim=True))
            along = torch.nn.functional.normalize(wanted.double(), dim=1)
            change = change - ((change.double() * along).sum(dim=1, keepdim=True) * along).float()
            return wanted + (scale - 1) * change

        guide = sampling.ProjectedGuidance(7.0)
        for seed in range(4):
            wanted, without = torch.randn(2, 1, 64, 50, generator=torch.Generator().manual_seed(seed))
            theirs = official(wanted.transpose(1, 2), without.transpose(1, 2), 7.0).transpose(1, 2)
            self.assertLess((guide(wanted, without) - theirs).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()

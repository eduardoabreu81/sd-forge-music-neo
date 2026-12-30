import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_music import library  # noqa: E402

DIT = "encoder.lyric_encoder.layers.0.input_layernorm.weight"


def zeros(*shape):
    return torch.zeros(shape, dtype=torch.int8)


class LibraryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def put(self, name, **tensors):
        path = self.folder / name
        path.parent.mkdir(exist_ok=True)
        save_file({k.replace("__", "."): v for k, v in tensors.items()}, path)

    def scan(self):
        return library.scan([self.folder, self.folder / "missing"])

    def test_split_files_find_each_other(self):
        self.put("a/song.safetensors", **{DIT: zeros(8)})
        model = self.scan()["song.safetensors"]
        self.assertEqual((model.file.family, len(model.file.missing)), ("ace_step_15", 3))

        self.put("b/one.safetensors", **{"model.embed_tokens.weight": zeros(151669, 1024)})
        self.put("b/big.safetensors", **{"model.embed_tokens.weight": zeros(217204, 2560)})
        self.put("b/small.safetensors", **{"model.embed_tokens.weight": zeros(217204, 2048)})
        self.put("b/anima.safetensors", **{"model.embed_tokens.weight": zeros(151936, 1024)})
        self.put("c/two.safetensors", **{"decoder.layers.1.layers.1.weight_v": zeros(2048, 1024, 20), "decoder.layers.2.layers.1.weight_v": zeros(1024, 512, 12)})
        model = self.scan()["song.safetensors"]
        self.assertEqual(model.file.missing, ())
        self.assertEqual({k: v.path.name for k, v in model.parts.items()},
                         {"dit": "song.safetensors", "text": "one.safetensors", "composer": "small.safetensors", "vae": "two.safetensors"})
        self.assertEqual(model.parts["text"].shapes(), {"embed_tokens.weight": (151669, 1024)})
        self.assertEqual(model.file.size, sum(p.size() for p in model.parts.values()))

    def test_the_kind_and_the_size_of_a_model(self):
        for name in ("acestep_v1.5_xl_SFT_bf16", "acestep_v1.5_base", "my_mix"):
            self.put(f"{name}.safetensors", **{DIT: zeros(8), "decoder.layers.0.self_attn_norm.weight": zeros(2560 if "xl" in name else 2048)})
        self.assertEqual({k.removesuffix(".safetensors"): (m.file.variant, m.width) for k, m in self.scan().items()},
                         {"acestep_v1.5_xl_SFT_bf16": ("sft", 2560), "acestep_v1.5_base": ("base", 2048), "my_mix": ("turbo", 2048)})

    def test_everything_in_one_file(self):
        self.put("aio.safetensors", **{
            "model.diffusion_model." + DIT: zeros(8), "vae.decoder.x": zeros(3),
            "text_encoders.qwen3_06b.transformer.model.embed_tokens.weight": zeros(4, 2),
            "text_encoders.qwen3_2b.transformer.model.embed_tokens.weight": zeros(5, 2)})
        self.put("yue.safetensors", **{
            "model.diffusion_model.latent_pos_embed.pe": zeros(8), "text_encoders.yue2_tokenizer_json": zeros(9),
            "text_encoders.model.embed_tokens.weight": zeros(4, 2), "vae.decoder.x": zeros(3)})
        found = self.scan()
        self.assertEqual(found["aio.safetensors"].file.missing, ())
        self.assertEqual(found["aio.safetensors"].parts["composer"].shapes(), {"embed_tokens.weight": (5, 2)})
        self.assertEqual((found["yue.safetensors"].file.family, found["yue.safetensors"].file.size), ("yue2", 28))

    def test_minimax_and_flash(self):
        self.put("dit.safetensors", **{"diffusion_transformer.transformer.layers.0.pre_norm.gamma": zeros(4)})
        self.put("te.safetensors", **{"model.audio_decoder.norm.weight": zeros(4), "tokenizer_json": zeros(5)})
        self.put("te_big.safetensors", **{"model.audio_decoder.norm.weight": zeros(400), "tokenizer_json": zeros(5)})
        self.put("dav.safetensors", **{"dec_in_proj.weight": zeros(2), "decoder.model.0.weight_g": zeros(2)})
        self.put("flash.safetensors", **{"model.diffusion_model.embeddings.hk_music_token_pair_proj.weight": zeros(6), "text_encoders.lm.scale": zeros(3)})
        found = self.scan()
        self.assertEqual({k: (m.file.family, m.file.missing) for k, m in found.items()},
                         {"dit.safetensors": ("minimax_music_3", ()), "flash.safetensors": ("ace_music_flash", ())})
        self.assertEqual(found["dit.safetensors"].parts["composer"].path.name, "te.safetensors")
        self.assertEqual(found["dit.safetensors"].file.size, 4 + 4 + 5 + 4)

    def test_other_files_are_left_alone(self):
        self.put("image.safetensors", x=zeros(3))
        (self.folder / "broken.safetensors").write_bytes(b"not a model")
        self.assertEqual(self.scan(), {})


if __name__ == "__main__":
    unittest.main()

"""Writes tests/fixtures: what ComfyUI's code answers for tiny models with the weights of tests/weights.py.

Run it with the Python and the folder of an install that carries ComfyUI's music models (ComfyUI or reForge):
    python tools/make_references.py <install folder>
"""

import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
install, sys.argv = sys.argv[1], sys.argv[:1]
sys.path[:0] = [install, str(ROOT / "tests")]

from comfy.cli_args import args  # noqa: E402

args.cpu = True

import comfy.ops  # noqa: E402
import torch  # noqa: E402
from comfy.ldm.ace import ace_step15  # noqa: E402
from comfy.ldm.audio.autoencoder import AudioOobleckVAE  # noqa: E402
from comfy.ldm.yue2 import model as yue2_model  # noqa: E402
from comfy.text_encoders import ace15, llama, yue2  # noqa: E402
from weights import fill  # noqa: E402

OUT = ROOT / "tests" / "fixtures"
OPS = comfy.ops.manual_cast


def load(model):
    model.load_state_dict(fill({k: tuple(v.shape) for k, v in model.state_dict().items()}))
    return model.eval()


def random(*shape, seed=0):
    return torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed))


@torch.no_grad()
def ace():
    model = load(ace_step15.AceStepConditionGenerationModel(
        hidden_size=96, text_hidden_dim=32, num_dit_layers=2, num_lyric_layers=1, num_timbre_layers=1, num_heads=2, num_kv_heads=1,
        intermediate_size=128, fsq_dim=64, encoder_hidden_size=64, encoder_intermediate_size=96, encoder_num_heads=2,
        dtype=torch.float32, operations=OPS))
    frames = 603  # odd, and long enough for the sliding window
    x, text, lyrics = random(1, 64, frames), random(1, 7, 32, seed=1), random(1, 11, 32, seed=2)
    codes = torch.randint(0, 64000, (1, 100), generator=torch.Generator().manual_seed(3))
    song = random(1, 64, 300, seed=4)
    still = ace_step15.get_silence_latent(frames, "cpu")
    t = torch.tensor([0.7])
    run = lambda **kw: model(x, t, text, lyric_embed=lyrics, **kw).clone()  # noqa: E731
    padded = torch.cat([song, still[:, :, 300:]], dim=2)
    return {
        "x": x, "text": text, "lyrics": lyrics, "codes": codes, "song": song, "sigma": 0.7,
        "composed": run(refer_audio=still, audio_codes=codes), "plain": run(refer_audio=still, is_covers=False),
        "cover": run(refer_audio=padded, is_covers=True),
        "unconditional": run(refer_audio=still, audio_codes=codes, replace_with_null_embeds=True),
    }


@torch.no_grad()
def vae():
    out = {}
    for name, channels, mults, strides in (("ace", 4, [1, 2, 4, 8, 16], [2, 4, 4, 6, 10]), ("yue2", 4, [1, 2, 4, 8, 16, 32], [2, 2, 4, 4, 5, 6])):
        model = AudioOobleckVAE(channels=channels, c_mults=mults, strides=strides, sample_latent=False)
        # the published names of weight norm
        rename = lambda k: k.replace("parametrizations.weight.original0", "weight_g").replace("parametrizations.weight.original1", "weight_v")  # noqa: E731
        shapes = {rename(k): tuple(v.shape) for k, v in model.state_dict().items()}
        sd = fill(shapes)
        model.load_state_dict({k: sd[rename(k)] for k in model.state_dict()})
        latent = random(1, 64, 20, seed=5) * 2
        audio = random(1, 2, 1920 * 8, seed=6) * 0.2
        out[name] = {"shapes": shapes, "latent": latent, "decoded": model.decode(latent), "audio": audio, "encoded": model.encode(audio)}
    return out


def tiny_lm(base, **sizes):
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
    return type(base)(**{**fields, **sizes})


@torch.no_grad()
def composer():
    """The language model of ACE-Step 1.5: hidden states with and without padding, and a composed song."""
    config = tiny_lm(llama.Qwen3_2B_ACE15_lm_Config(), vocab_size=900, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                     num_attention_heads=2, num_key_value_heads=1)
    lm = load(llama.Llama2_(config, device="cpu", dtype=torch.float32, ops=OPS))

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = lm

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def forward(self, ids, *a, **kw):
            return self.model(ids, *a, **kw)

    class Host(ace15.sd1_clip.SDClipModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.transformer, self.special_tokens, self.execution_device = Transformer(), {"pad": 0}, torch.device("cpu")

    host = Host()
    long, short = list(range(5, 25)), list(range(30, 37))
    ids = [long, [0] * (len(long) - len(short)) + short]
    embeds, mask, _, _ = host.process_tokens(ids, "cpu")
    ending = [40, 41, 42, 0, 43, 0]  # the pad token inside a prompt ends it
    end_embeds, end_mask, _, _ = host.process_tokens([ending], "cpu")
    songs = {}
    for name, kw in (("cfg", dict(cfg_scale=2.0, temperature=0.85, top_p=0.9, top_k=0, min_p=0.0)),
                     ("no_cfg", dict(cfg_scale=1.0, temperature=1.1, top_p=1.0, top_k=20, min_p=0.05)),
                     ("greedy", dict(cfg_scale=2.0, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0))):
        songs[name] = (kw, ace15.sample_manual_loop_no_classes(
            host, ids if kw["cfg_scale"] != 1.0 else ids[:1], execution_dtype=torch.float32, seed=11, min_tokens=40, max_new_tokens=40,
            audio_start_id=100, audio_end_id=900, eos_token_id=50, **kw))
    return {
        "ids": ids, "hidden": lm(None, attention_mask=mask, embeds=embeds)[0], "ending": ending,
        "ending_hidden": lm(None, attention_mask=end_mask, embeds=end_embeds)[0], "songs": songs,
    }


@torch.no_grad()
def yue():
    """YuE2 end to end: the score, the music tokens, what the transformer reads and its answer."""
    sizes = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=200)
    te = yue2.YuE2TEModel(dtype=torch.float32, config=sizes)
    load(te)
    te.execution_device = torch.device("cpu")
    dit = load(yue2_model.YuE2(dtype=torch.float32, device="cpu", operations=OPS, config=sizes))
    base = {"prefix": list(range(10, 40)), "negative": list(range(50, 60)), "abc_ids": list(range(70, 85)), "seed": 4, "max_tokens": 120,
            "temperature": 1.0, "top_p": 0.95, "top_k": 100, "repetition_penalty": 1.2, "penalty_window": 100}
    heard, encode = [], te._acoustic_conditioning
    te._acoustic_conditioning = lambda prefix, music, dtype: (heard.append(list(music)), encode(prefix, music, dtype))[1]
    out = {"base": base, "score": te.generate(base, max_length=40, temperature=0.7, top_k=30, top_p=0.9, repetition_penalty=1.005, seed=9)}
    for name, extra in (("full", {"cot": "full", "cfg_scale": 1.0}), ("off", {"cot": "off", "cfg_scale": 1.01, "abc_ids": []})):
        tokens = {**base, **extra}
        context, _, info = te.encode_token_weights(tokens)
        music = heard.pop()
        x = random(1, 64, len(music), seed=8)
        out[name] = {"extra": extra, "music": music, "context": context, "chunks": info["yue2_chunks"], "x": x,
                     "answer": dit(x, torch.tensor([0.6]), context, yue2_chunks=info["yue2_chunks"])}
    return out


for make in (ace, vae, composer, yue):
    torch.save(make(), OUT / f"{make.__name__}.pt")
    print(make.__name__, "ok")

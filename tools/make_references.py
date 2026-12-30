"""Writes tests/fixtures: what ComfyUI's code answers for tiny models with the weights of tests/weights.py.

Run it with the Python and the folder of an install that carries ComfyUI's music models (ComfyUI or reForge):
    python tools/make_references.py <install folder> [name ...]
"""

import dataclasses
import importlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
install, asked, sys.argv = sys.argv[1], sys.argv[2:], sys.argv[:1]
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
CALM = 0.1  # the layers of ACE Music Flash, one after the other so many times, blow up the rounding of larger random weights


def load(model, scale=0.5):
    model.load_state_dict(fill({k: tuple(v.shape) for k, v in model.state_dict().items()}, scale))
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


def resized(name, *changes):
    """A module of the install with other sizes written in it: these networks have theirs fixed in the code."""
    path = Path(install, *name.split(".")).with_suffix(".py")
    source = path.read_text(encoding="utf-8")
    for old, new in changes:
        assert old in source, (name, old)
        source = source.replace(old, new)
    module = types.ModuleType(name + "_tiny")
    module.__package__ = name.rpartition(".")[0]
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def published(model):
    """The shapes under the published names of weight norm, and a way to load weights with those names."""
    rename = lambda k: k.replace("parametrizations.weight.original0", "weight_g").replace("parametrizations.weight.original1", "weight_v")  # noqa: E731
    shapes = {rename(k): tuple(v.shape) for k, v in model.state_dict().items()}
    sd = fill(shapes)
    model.load_state_dict({k: sd[rename(k)] for k in model.state_dict()})
    return shapes


@torch.no_grad()
def minimax():
    ar = importlib.import_module("comfy.ldm.minimax_music.ar")
    text = importlib.import_module("comfy.text_encoders.minimax_music")
    out = {"prompts": {}}
    build = importlib.import_module("comfy.ldm.minimax_music.prompt").build_prompt
    for style, lyrics in (("Bright **synth pop**, 120 BPM\n\n\n# Voice\n- airy <|mood happy|> *soft*\n---\nend", "[Verse]\nOne two ^ three\n\n[Chorus] La la"), ("jazz", "")):
        out["prompts"][style, lyrics] = build(style, lyrics)

    sizes = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=8, decoder_num_heads=4,
                 decoder_intermediate_size=96, decoder_num_layers=2, merged_qkv=True, merged_mlp=True, decoder_merged_qkv=True, decoder_merged_mlp=True)
    model = ar.MiniMaxMusic3AR({**text.MODEL_CONFIG, **sizes}, torch.float32, "cpu", OPS)
    del model.model.embed_tokens, model.model.lm_head
    model.model.pruned_embedding = model.model.pruned_lm_head = True
    model.model.fixed_kv = False
    load(model)
    ids = [151644, *range(100, 120), 151645, 151669]
    out["ids"] = ids
    out["songs"] = {(seed, limit): model.generate(torch.tensor([ids]), seed, limit, torch.device("cpu"), 1.7, 50) for seed, limit in ((3, 12), (2**63 + 5, 5))}

    dit = resized("comfy.ldm.minimax_music.dit", ("2304", "384"), ("2048", "128"), ("8192", "96"), ("4096", "48"), ("range(36)", "range(2)"))
    model = load(dit.MiniMaxMusic3DiT(dtype=torch.float32, device="cpu", operations=OPS))
    for frames in (30, 520):
        hidden = random(1, frames, 8 * 48, seed=frames)
        x = random(1, 128, dit.latent_length(frames), seed=9)
        out[f"dit{frames}"] = {"hidden": hidden, "x": x, "answer": model(x, torch.tensor([0.4]), hidden, torch.ones(1, 1, 1)),
                               "nothing": model(x, torch.tensor([0.4]), hidden * 0, torch.zeros(1, 1, 1))}

    dav = resized("comfy.ldm.minimax_music.dav", ("1024", "16"), ("1536", "32"))
    model = dav.MiniMaxMusic3DAV(dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    latent = random(1, 128, 40, seed=5)
    out["dav"] = {"shapes": published(model), "latent": latent, "decoded": model.decode(latent)}
    return out


@torch.no_grad()
def flash():
    qwen = importlib.import_module("comfy.text_encoders.qwen35")
    small = ("hidden_size=64, intermediate_size=48, num_attention_heads=2, num_key_value_heads=1, head_dim=32, linear_num_key_heads=2, "
             "linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32")
    te = resized("comfy.text_encoders.ace_music_flash", ("Qwen35Config(vocab_size=VOCAB)", f"Qwen35Config(vocab_size=VOCAB, {small})"),
                 ("(2048, 2048, bias", "(64, 64, bias"), ("Embedding(24576, 2048", "Embedding(400, 64"), ("torch.empty(2048,", "torch.empty(64,"))
    out = {}
    lm = load(te.FlashLM(torch.float32, "cpu", OPS), CALM)
    prompt = list(range(300, 370))
    out["prompt"] = prompt

    class Words:
        def decode(self, ids, skip_special_tokens=False):
            return ""

    # random weights make every token about as likely as any other: with a choice of few, a rounding does not change the song
    few = {name: draw._replace(top_k=3) for name, draw in te.SAMPLING_DEFAULTS.items()}
    step, heard = lm.step, []
    lm.step = lambda *a: (heard.append(step(*a).clone()), heard[-1])[1]
    for stage, limit, depth in (("music", 90, 2), ("music", 24, 3), ("abc", 40, 2), ("plan", 24, 1)):
        heard.clear()
        tokens = lm.generate_stage(prompt, limit, stage, 21, torch.device("cpu"), torch.float32, Words(), few[stage], depth)
        out[stage, limit, depth] = tokens, torch.cat(heard, dim=1)

    tower = load(qwen.Qwen35Transformer(eval(f"qwen.Qwen35Config(vocab_size=500, {small})"), "cpu", torch.float32, OPS))
    out["read"] = tower(torch.tensor([list(range(7, 90))]), dtype=torch.float32)[0]

    net = resized("comfy.ldm.ace.music_flash", ("8192", "256"), ("2048", "64"), ("1024", "24"), ("(512", "(16"), ("32768, 512", "32768, 16"),
                  ("precompute_freqs_cis(64", "precompute_freqs_cis(8"), ("Qwen35Config()", f"Qwen35Config({small})"))
    dit = load(net.AceMusicFlashDiT(device="cpu", dtype=torch.float32, operations=OPS), CALM)
    text, lyrics = random(1, 6, 24, seed=1), random(1, 9, 24, seed=2)
    out["text"], out["lyrics"] = text, lyrics
    for frames in (80, 91):
        codes = torch.randint(0, 32768, (1, frames - 3), generator=torch.Generator().manual_seed(frames))
        x = random(1, 128, frames, seed=3)
        context, fixed, music = dit.prepare(text, lyrics, codes, frames)
        out[f"dit{frames}"] = {"codes": codes, "x": x, "answer": dit(x, torch.tensor([0.3]), context, fixed, music)}

    levels = "(16, 16, 8, (2, 2)), (16, 8, 16, (2, 2)), (8, 8, 32, (1, 2)), (8, 8, 64, (1, 2)), (8, 6, 128, (1, 4)), (6, 6, 512, (1, 2)), (6, 4, 1024, (1, 2))"
    source = Path(install, "comfy/ldm/ace/music_flash_decoder.py").read_text(encoding="utf-8")
    wide = source[source.index("(1024, 1024, 8, (2, 2))"):source.index("(256, 128, 1024, (1, 2))") + len("(256, 128, 1024, (1, 2))")]
    dec = resized("comfy.ldm.ace.music_flash_decoder", (wide, levels), ("SpectralBlock(1024, 2048, 8", "SpectralBlock(16, 32, 8"), ("8192", "128"),
                  ("reshape(b, 1024, 8", "reshape(b, 16, 8"), ("Conv2d(128, 2, 7", "Conv2d(4, 2, 7"))
    model = load(dec.AceMusicFlashDecoder(comfy.ops.disable_weight_init))
    latent = random(1, 128, 20, seed=5)
    long = random(1, 128, 230, seed=6)
    out["decoder"] = {"latent": latent, "decoded": model.decode(latent), "long": long, "long_decoded": model.decode(long)[..., ::97].clone()}
    return out


wanted = asked or ["ace", "vae", "composer", "yue", "minimax", "flash"]
for name in wanted:
    torch.save(globals()[name](), OUT / f"{name}.pt")
    print(name, "ok")

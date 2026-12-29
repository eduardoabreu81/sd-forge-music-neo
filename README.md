# 🎵 Music for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
![Status](https://img.shields.io/badge/Status-Work_in_progress-orange)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

</div>

Write a style and lyrics, get a song. A **Music** tab for Forge Neo that runs open music models on your own GPU, next to your image models and without touching the checkpoint you have selected.

## 🎼 Models

| Model | What it does here | Download | License of the weights |
|---|---|---|---|
| **ACE-Step 1.5** (2B and XL) | Songs from a style and lyrics, with BPM, key and time signature. Covers of a song, and new songs with the sound of a reference | [Comfy-Org/ACE-Step-1.5](https://huggingface.co/Comfy-Org/ACE-Step-1.5) | MIT |
| **YuE2** | Songs from a style and lyrics. Writes the score first, if you want, for you to edit | [Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2) | CC BY-NC 4.0, non-commercial |

## ✨ Features

- **One tab, one model list.** The controls change with the model, and the files are recognized by what is in them, not by their names.
- **Editable scores.** YuE2 writes the melody and the chords as ABC notation. Change what you like and generate from it.
- **Covers and timbre.** Give ACE-Step 1.5 a song and it sings it again in another style, or borrows only its sound.
- **Compare by ear.** Every song comes out at the same loudness, and you can keep one next to the next.
- **Nothing is lost.** Style, lyrics, seed and settings are saved inside the FLAC, WAV or MP3 file.
- **Made for small GPUs too.** The models move between VRAM and system RAM as Forge's own do, and INT8 files work.

## 📦 Installation

1. In Forge Neo, open **Extensions > Install from URL** and paste the address of this repository.
2. Restart Forge Neo.
3. Download a model and put its files in `models/Music`, or in the usual folders for checkpoints, text encoders and VAEs.

**ACE-Step 1.5** needs four files: a diffusion model (`acestep_v1.5_turbo`), the text encoder (`qwen_0.6b_ace15`), a language model (`qwen_1.7b_ace15`) and the VAE (`ace_1.5_vae`). The `ace_step_1.5_turbo_aio` checkpoint has them all in one. **YuE2** is a single file: `yue2_3b_int8_convrot`.

## 💡 Tips

- Mark the parts of the lyrics with the buttons below them: `[Verse]`, `[Chorus]`, `[Bridge]`.
- Leave the lyrics empty for an instrumental.
- With YuE2 the length is a limit: the model decides where the song ends.
- Songs go to `output/music`. Change the folder and the format in **Settings > Music**.

## 🚫 Not supported

- Forge Neo on Gradio 6, and reForge, which has music models of its own.
- Covers with YuE2. Use ACE-Step 1.5 for them.
- LoRAs and GGUF files of music models.

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** - the implementations the networks were adapted from
- **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** by Panchovix - the first WebUI with these models
- **[ACE-Step](https://huggingface.co/ACE-Music/Ace-Step1.5)** and **[M-A-P's YuE2](https://huggingface.co/m-a-p/YuE2-3B)**
- **[Stability AI](https://github.com/Stability-AI/stable-audio-tools)** - the Oobleck audio VAE

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE). The models have their own licenses.

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/sd-forge-music-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/sd-forge-music-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>

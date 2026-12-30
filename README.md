# 🎵 Music for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![Gradio](https://img.shields.io/badge/Gradio-4.40-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.1.0-brightgreen)](https://github.com/eduardoabreu81/sd-forge-music-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

</div>

Write a style and lyrics, get a song. A **Music** tab for Forge Neo that runs open music models on your own GPU, next to your image models and without touching the checkpoint you have selected.

📖 The **[Wiki](https://github.com/eduardoabreu81/sd-forge-music-neo/wiki)** has the files of each model, what every setting does, LoRAs, covers and scores, memory and troubleshooting.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch) on Gradio 4.40.

## 🆕 What's New

### v0.1.0 - First Version

- **A Music tab in Forge Neo** - write a style and lyrics, get a song. It works next to your image models and leaves the checkpoint you have selected alone
- **Four music models** - ACE-Step 1.5 (2B and XL), YuE2, ACE Music v1 Flash and MiniMax Music 3, chosen inside the tab. Each shows only the controls it uses
- **LoRAs for ACE-Step 1.5, as in txt2img** - click a card and `<lora:name:strength>` goes to the style, with the words the LoRA needs. DoRAs work too
- **Hear a LoRA before using it** - keep a song as its sample and play it from the card, next to its cover, words, strength and your notes
- **Covers and timbre** - ACE-Step 1.5 sings a song again in another style, or makes a new one with its sound
- **Scores you can edit** - YuE2 and ACE Music v1 Flash write the music as ABC notation: change it and generate from it
- **Songs you can compare and repeat** - all come out at the same loudness, and the style, lyrics, seed and settings are saved inside the FLAC, WAV or MP3
- **Made for small GPUs too** - models move between VRAM and system RAM as needed, and INT8 files work

Full version history: [Changelog](https://github.com/eduardoabreu81/sd-forge-music-neo/wiki/Changelog) on the wiki.

## 🎼 Models

| Model | What it does here | Download | License of the weights |
|---|---|---|---|
| **ACE-Step 1.5** (2B and XL) | Songs from a style and lyrics, with BPM, key and time signature. Covers of a song, and new songs with the sound of a reference | [Comfy-Org/ACE-Step-1.5](https://huggingface.co/Comfy-Org/ACE-Step-1.5) | MIT |
| **YuE2** | Songs from a style and lyrics. Writes the score first, if you want, for you to edit | [Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2) | CC BY-NC 4.0, non-commercial |
| **ACE Music v1 Flash** | Songs from a style described in sentences and lyrics. Plans the song by itself, and can write its score first | [Comfy-Org/ACE-Music-V1-Flash](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash) | ACE Music v1 Flash Community License |
| **MiniMax Music 3** | Songs from a style and lyrics | [Comfy-Org/MiniMax-Music-3](https://huggingface.co/Comfy-Org/MiniMax-Music-3) | MiniMax-Music3 Community License |

## ✨ Features

- **One tab, one model list.** The controls change with the model, and the files are recognized by what is in them, not by their names.
- **Editable scores.** YuE2 and ACE Music v1 Flash write the music as ABC notation. Change what you like and generate from it.
- **Covers and timbre.** Give ACE-Step 1.5 a song and it sings it again in another style, or borrows only its sound.
- **LoRAs for ACE-Step 1.5, as in txt2img.** Click a card in the **LoRA** tab and `<lora:name:strength>` goes to the style, with the words the LoRA needs. DoRAs work too, and only the ones made for the size of your model are shown.
- **Hear a LoRA before using it.** Keep any song as its sample and play it from the card. The cover, the words, the strength and your notes are kept there too.
- **Compare by ear.** Every song comes out at the same loudness, and you can keep one next to the next.
- **Nothing is lost.** Style, lyrics, seed and settings are saved inside the FLAC, WAV or MP3 file, and in a `.json` file next to it.
- **Made for small GPUs too.** The models move between VRAM and system RAM as Forge's own do, and INT8 files work.

## 📦 Installation

1. In Forge Neo, open **Extensions > Install from URL** and paste the address of this repository.
2. Restart Forge Neo.
3. Download a model and put its files in `models/Music`, or in the usual folders for checkpoints, text encoders and VAEs.

**ACE-Step 1.5** needs four files: a diffusion model (`acestep_v1.5_turbo`), the text encoder (`qwen_0.6b_ace15`), a language model (`qwen_1.7b_ace15`) and the VAE (`ace_1.5_vae`). The `ace_step_1.5_turbo_aio` checkpoint has them all in one. **YuE2** and **ACE Music v1 Flash** are a single file each: `yue2_3b_int8_convrot` and `ace_music_v1_flash_int8_convrot`. **MiniMax Music 3** needs three: `minimax_music3_dit_int8_convrot`, `minimax_music3_text_encoder_pruned_int8_convrot` and `minimax_music3_dav`.

**LoRAs** go to `models/Music`. The usual LoRA folder of Forge Neo works too, but there they also show up among the LoRAs for images. If one comes with a `.json` file, keep it next to it: it can hold the right words and strength.

## 💡 Tips

- Mark the parts of the lyrics with the buttons below them: `[Verse]`, `[Chorus]`, `[Bridge]`.
- Leave the lyrics empty for an instrumental.
- With YuE2 and ACE Music v1 Flash the length is a limit: the model decides where the song ends.
- YuE2 has two samplers, DPM_2 and Heun. For the [YuE2-RS-FTW-4.6B v2](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B_v2) finetune, its author recommends Heun with 64 steps.
- ACE-Step 1.5 turbo is the fast one. The base and SFT models take longer and follow the style more closely: the tab sets the steps and the CFG for each.
- MiniMax Music 3 is the heaviest: its language model alone takes 7.7 GB. With less VRAM than that it still works, but composes several times slower. ACE-Step 1.5 turbo, YuE2 and ACE Music v1 Flash are the light ones.
- Without lyrics, ACE-Step 1.5 tends to end the song a few seconds before the length you ask for.
- To change the strength of a LoRA, change the number in the style: `<lora:name:0.6>`. The 🛠 on a card sets the one it starts with.
- A LoRA made for the 2B model does not work with the XL one, and the other way around.
- Songs go to `output/music`. Change the folder and the format in **Settings > Music**.

## 🚫 Not supported

- Forge Neo on Gradio 6, and reForge, which has music models of its own.
- Covers with YuE2. Use ACE-Step 1.5 for them.
- LoRAs for models other than ACE-Step 1.5, and GGUF files.

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** - the implementations the networks were adapted from
- **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** by Panchovix - the first WebUI with these models
- **[ACE-Step](https://huggingface.co/ACE-Music/Ace-Step1.5)**, **[M-A-P's YuE2](https://huggingface.co/m-a-p/YuE2-3B)** and **[MiniMax Music 3](https://huggingface.co/MiniMaxAI/MiniMax-Music3)**
- **[Stability AI](https://github.com/Stability-AI/stable-audio-tools)** - the Oobleck audio VAE

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE). The models have their own licenses.

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[📖 Wiki](https://github.com/eduardoabreu81/sd-forge-music-neo/wiki)** • **[Report Bug](https://github.com/eduardoabreu81/sd-forge-music-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/sd-forge-music-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>

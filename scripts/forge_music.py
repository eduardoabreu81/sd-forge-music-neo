"""Adds the Music tab to Forge Neo."""

import os
import sys
import traceback
from pathlib import Path

import gradio as gr
from fastapi.responses import FileResponse, Response

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import paths, script_callbacks, sd_models, shared, util
from modules.paths_internal import default_output_dir

SECTION = ("forge_music", "Music")


def folders():
    """Where Forge Neo keeps checkpoints, text encoders and VAEs, and a folder of our own for who prefers one."""
    return [sd_models.model_path, *shared.cmd_opts.ckpt_dirs, *(os.path.join(paths.models_path, name) for name in ("text_encoder", "VAE", "Music")),
            *shared.cmd_opts.vae_dirs, *shared.cmd_opts.text_encoder_dirs]


def lora_folders():
    return [shared.cmd_opts.lora_dir, *shared.cmd_opts.lora_dirs, os.path.join(paths.models_path, "Music")]


def output():
    folder = Path(shared.opts.forge_music_output or os.path.join(default_output_dir, "music"))
    return folder if folder.is_absolute() else Path(paths.data_path) / folder


engine = None


def tab():
    global engine
    try:
        from forge_music.engine import ForgeEngine
        from forge_music.ui import MusicTab

        engine = ForgeEngine(folders, lora_folders, output, lambda: shared.opts.forge_music_format, lambda: shared.opts.forge_music_json)
        with gr.Blocks(analytics_enabled=False) as blocks:
            MusicTab(engine).build()
        # Forge keeps defaults in ui-config.json under the label of a component: "Steps" of one model would become the default
        # of all of them
        for block in blocks.blocks.values():
            block.do_not_save_to_config = True
        return [(blocks, "Music", "forge_music")]
    except Exception:
        print("[Music] the tab could not be built, Forge Neo is unchanged:")
        traceback.print_exc()
        return []


def lora_file(name: str, kind: str):
    """The cover or the sample of a LoRA. Gradio serves no files from the folders of the models."""
    path = engine.lora_file(name, kind) if engine else None
    return FileResponse(path) if path else Response(status_code=404)


def routes(_, app):
    app.add_api_route("/forge_music/lora", lora_file, methods=["GET"])


def settings():
    shared.opts.add_option("forge_music_output", shared.OptionInfo(
        util.truncate_path(os.path.join(default_output_dir, "music")), "Output folder for songs", section=SECTION))
    shared.opts.add_option("forge_music_format", shared.OptionInfo(
        "flac", "File format", gr.Radio, {"choices": ["flac", "wav", "mp3"]}, section=SECTION))
    shared.opts.add_option("forge_music_json", shared.OptionInfo(
        True, "Save the settings in a .json file next to each song", section=SECTION).info("they are always inside the song too"))


script_callbacks.on_ui_settings(settings)
script_callbacks.on_ui_tabs(tab)
script_callbacks.on_app_started(routes)

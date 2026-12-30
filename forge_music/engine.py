"""Runs the requests of the Music tab inside Forge Neo: one at a time, in its queue and on its GPU thread."""

import gc
import logging
import queue
import random
import traceback
from collections.abc import Callable, Iterable, Iterator
from datetime import date
from pathlib import Path

from backend import memory_management
from modules import shared
from modules.call_queue import queue_lock
from modules_forge import main_thread

from . import audio, infotext, library, lora_files
from .contracts import Analysis, LoraCard, ModelFile, Progress, Request, Track
from .pipelines import PIPELINES
from .pipelines.base import Pipeline, Report, Stopped

logger = logging.getLogger("forge_music")


class ForgeEngine:
    can_analyze = False

    def __init__(self, folders: Callable[[], Iterable], lora_folders: Callable[[], Iterable], output: Callable[[], Path], extension: Callable[[], str],
                 beside: Callable[[], bool]):
        self._folders, self._lora_folders, self._output, self._extension = folders, lora_folders, output, extension
        self._beside = beside  # whether the settings also go to a file next to the song
        self._loras: dict[str, library.LoraFile] = {}
        self._library: dict[str, library.Model] = {}
        self._loaded: tuple[str, Pipeline] | None = None
        self._stop = False

    def models(self) -> list[ModelFile]:
        found = library.scan(self._folders())
        self._library = {name: m for name, m in found.items() if m.file.family in PIPELINES}
        self._loras = library.loras(self._lora_folders())
        return [m.file for m in self._library.values()]

    def loras(self, model: str) -> list[LoraCard] | None:
        found = self._library.get(model)
        if found is None or not found.width:
            return None
        return [self._card(name, lora, found.width) for name, lora in self._loras.items() if lora.family == found.file.family]

    @staticmethod
    def _card(name: str, lora: library.LoraFile, width: int) -> LoraCard:
        words, strength, note = lora_files.notes(lora.path, lora.author())
        cover, sample = lora_files.cover(lora.path), lora_files.sample(lora.path)
        return LoraCard(name, library.size_name(lora.family, lora.width), lora.width == width, words, strength, note,
                        str(cover) if cover else None, str(sample) if sample else None)

    def save_lora(self, name, words, strength, note, cover, sample) -> None:
        lora_files.save(self._loras[name].path, words, strength, note, cover, sample)

    def lora_file(self, name: str, kind: str) -> Path | None:
        """Its cover or its sample, for the page."""
        lora, find = self._loras.get(name), {"cover": lora_files.cover, "sample": lora_files.sample}.get(kind)
        return find(lora.path) if lora and find else None

    def stop(self) -> None:
        self._stop = True

    def generate(self, request: Request) -> Iterator[Progress | Track]:
        yield from self._run(lambda tell: self._songs(request, tell))

    def write_score(self, request: Request) -> Iterator[Progress | str]:
        yield from self._run(lambda tell: tell(self._pipeline(request.model).write_score(request, self._seed(request), self._report(tell))))

    def analyze(self, path: str) -> Analysis:
        raise NotImplementedError

    def _run(self, work) -> Iterator:
        """Hands what `work(tell)` tells from Forge's GPU thread to this one."""
        events: queue.SimpleQueue = queue.SimpleQueue()
        end = object()

        def task():
            try:
                work(events.put)
            except Stopped:
                pass
            except Exception as e:
                traceback.print_exc()
                if memory_management.is_oom(e):
                    memory_management.unload_all_models()
                    e = RuntimeError("Out of memory. Try a shorter song, or a quantized (int8) model")
                events.put(e)
            finally:
                events.put(end)

        with queue_lock:
            self._stop = False
            shared.state.begin(job="music")
            task_id = main_thread.async_run(task)
            try:
                while (event := events.get()) is not end:
                    if isinstance(event, Exception):
                        raise event
                    yield event
            finally:
                # also when the page is closed: the song has to end before the queue goes on
                self._stop = True
                with main_thread.condition:
                    main_thread.condition.wait_for(lambda: task_id in main_thread.finished_tasks)
                    main_thread.finished_tasks.pop(task_id)
                shared.state.end()

    def _report(self, tell, song: int = 0, songs: int = 1) -> Report:
        def step(done, text):
            tell(Progress((song + done) / songs, text if songs == 1 else f"Song {song + 1} of {songs}. {text}"))

        return Report(step, lambda: self._stop or shared.state.interrupted)

    @staticmethod
    def _seed(request: Request) -> int:
        return random.randrange(2**32) if request.seed < 0 else request.seed

    def _pipeline(self, name: str) -> Pipeline:
        if self._loaded is None or self._loaded[0] != name:
            if name not in self._library:
                self.models()
            model = self._library[name]
            if model.file.missing:
                raise ValueError(f"{model.file.label} still needs {', '.join(model.file.missing)}")
            self.forget()
            self._loaded = (name, PIPELINES[model.file.family](model.parts))
        return self._loaded[1]

    def forget(self) -> None:
        """Frees the memory of the last model."""
        self._loaded = None
        gc.collect()
        memory_management.cleanup_models()
        memory_management.soft_empty_cache()

    def _songs(self, request: Request, tell) -> None:
        pipeline = self._pipeline(request.model)
        gone = [name for name, _ in request.loras if name not in self._loras]
        if gone:
            raise ValueError(f"The LoRA {gone[0]} is not in the folders any more")
        pipeline.loras = [(self._loras[name], strength) for name, strength in request.loras if strength]
        first = self._seed(request)
        for i in range(request.songs):
            seed = (first + i) % 2**64
            report = self._report(tell, i, request.songs)
            sound = audio.even(pipeline.sing(request, seed, report), pipeline.rate)
            track = Track("", sound.shape[-1] / pipeline.rate, seed, request)
            path = self._name(seed)
            audio.save(sound, path, infotext.tags(track), pipeline.rate)
            if self._beside():
                try:
                    infotext.beside(track, path)
                except OSError as e:  # the song is saved, and has them inside
                    logger.warning(f"The settings could not be written next to {path.name}: {e}")
            track.path = str(path)
            tell(track)

    def _name(self, seed: int) -> Path:
        folder = Path(self._output()) / date.today().isoformat()
        number = max((int(p.name[:5]) for p in folder.glob("[0-9][0-9][0-9][0-9][0-9]-*")), default=0) + 1
        return folder / f"{number:05d}-{seed}.{self._extension()}"

"""The Music tab. It is drawn from the family descriptions and talks to the engine through contracts.py only."""

import html

import gradio as gr

from .contracts import Engine, Progress, Request, Track
from .families import COVER, FAMILIES, SCORE, TIMBRE, Control, Family
from .infotext import clock, details

SECTIONS = ("Intro", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Instrumental", "Outro")
REFERENCE_USES = {TIMBRE: "Timbre: a new song with its sound", COVER: "Cover: its melody in the new style"}
NO_REFERENCE = ""
COMMON = ("model", "style", "lyrics", "negative", "length", "songs", "seed", "reference", "reference_use", "score", "score_mode")
HISTORY_HEADERS = ["Song", "Model", "Length", "Seed"]

# puts the tag where the cursor is in the lyrics, on a line of its own
INSERT_SECTION = """(text) => {
    const box = document.querySelector('#forge_music_lyrics textarea');
    const at = box ? box.selectionStart : text.length;
    const before = text.slice(0, at).trimEnd();
    return (before ? before + '\\n\\n' : '') + '[%s]\\n' + text.slice(at).trimStart();
}"""


def _component(control: Control):
    if control.kind == "dropdown":
        return gr.Dropdown(label=control.label, choices=list(control.choices), value=control.default, info=control.info)
    if control.kind == "checkbox":
        return gr.Checkbox(label=control.label, value=control.default, info=control.info)
    return gr.Slider(label=control.label, value=control.default, minimum=control.minimum, maximum=control.maximum,
                     step=control.step, info=control.info)


def _infotext(track: Track) -> str:
    return "".join(f"<p class='forge-music-infotext'>{html.escape(line)}</p>" for line in (track.request.style, details(track)))


def _status(text: str, done: float | None = None) -> str:
    bar = "" if done is None else f"<div class='forge-music-bar'><div style='width:{done:.0%}'></div></div>"
    return f"<div class='forge-music-status'>{html.escape(text)}</div>{bar}"


class Missing(Exception):
    """Something the user still has to fill in. Shown as a warning: an error would cover the fields it was filling."""


class MusicTab:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.files = {}
        self.controls: list[tuple[str, Control, object]] = []  # (family key, description, component)
        self.groups: list[tuple[str, object]] = []  # (family key, the block with some of its controls)
        self._scan()

    # models

    def _scan(self) -> list[tuple[str, str]]:
        self.files = {f.name: f for f in self.engine.models()}
        return [(f"{FAMILIES[f.family].title}: {f.label}", f.name) for f in self.files.values()]

    def family(self, model: str | None) -> Family:
        file = self.files.get(model)
        return FAMILIES[file.family] if file else next(iter(FAMILIES.values()))

    def _model_info(self, model: str | None) -> str:
        file = self.files.get(model)
        if file is None:
            return ("No music model found. Put ACE-Step 1.5 or YuE2 in the model folders of Forge Neo, or in models/Music, and press "
                    "\U0001f504.")
        if file.missing:
            return f"Still needs {', '.join(file.missing)}."
        return f"{file.size / 1e9:.1f} GB with its text encoder and VAE. License of the weights: {self.family(model).weights_license}."

    # layout

    def build(self) -> None:
        choices = self._scan()
        model = choices[0][1] if choices else None
        family = self.family(model)

        with gr.Row(equal_height=False, elem_id="forge_music"):
            with gr.Column(scale=5):
                self._song(choices, model, family)
                self._settings(family)
            with gr.Column(scale=4):
                self._results()
        self._bind()

    def _song(self, choices, model, family: Family) -> None:
        with gr.Row(elem_classes="forge-music-line"):
            self.model = gr.Dropdown(label="Model", choices=choices, value=model, scale=8)
            self.refresh = gr.Button("\U0001f504", elem_classes=["tool", "forge-music-tool"], scale=0, min_width=40)
        self.model_info = gr.Markdown(self._model_info(model), elem_classes="forge-music-note")

        self.style = gr.Textbox(label="Style", placeholder=family.style_hint, lines=3, elem_id="forge_music_style")
        self.negative = gr.Textbox(label="Negative style", lines=1, visible=family.negative)
        with gr.Column(visible=family.lyrics) as self.lyrics_block:
            self.lyrics = gr.Textbox(label="Lyrics", placeholder="Leave empty for an instrumental", lines=12, max_lines=30,
                                     elem_id="forge_music_lyrics")
            with gr.Row(elem_classes="forge-music-sections"):
                self.sections = [gr.Button(name, size="sm", min_width=60) for name in SECTIONS]

    def _settings(self, family: Family) -> None:
        with gr.Row():
            self.length = gr.Slider(label=family.length_label, minimum=5, maximum=family.max_length, step=1, value=family.length, scale=3)
            self.songs = gr.Slider(label="Songs", minimum=1, maximum=8, step=1, value=1, scale=1)
        with gr.Row(elem_classes="forge-music-line"):
            self.seed = gr.Number(label="Seed", value=-1, precision=0, scale=8)
            self.random_seed = gr.Button("\U0001f3b2️", elem_classes=["tool", "forge-music-tool"], scale=0, min_width=40)
            self.last_seed = gr.Button("♻️", elem_classes=["tool", "forge-music-tool"], scale=0, min_width=40)

        self._family_controls(family, advanced=False)

        listens = self.engine.can_analyze or bool(self._reference_choices(family))
        with gr.Accordion("Reference song", open=False, visible=listens) as self.reference_block:
            self.reference = gr.Audio(label="Reference", type="filepath", sources=["upload"], elem_id="forge_music_reference")
            self.reference_use = gr.Radio(label="Use it as", choices=self._reference_choices(family), value=NO_REFERENCE,
                                          visible=bool(self._reference_choices(family)))
            self.analyze = gr.Button("Fill style and lyrics from this song", visible=self.engine.can_analyze)

        with gr.Accordion("Score", open=False, visible=SCORE in family.features) as self.score_block:
            self.score_mode = gr.Radio(label="Contents", choices=[("Melody and chords", "full"), ("Melody only", "melody")], value="full")
            self.score = gr.Textbox(label="ABC notation", lines=8, max_lines=24, elem_id="forge_music_score",
                                    placeholder="Leave empty to go straight to the music, or write a score, edit it and generate from it")
            self.write_score = gr.Button("Write a score")

        with gr.Accordion("Advanced", open=False) as self.advanced_block:
            self._family_controls(family, advanced=True)

    def _family_controls(self, selected: Family, advanced: bool) -> None:
        for family in FAMILIES.values():
            controls = [c for c in family.controls if c.advanced == advanced]
            if not controls:
                continue
            with gr.Column(visible=family is selected) as group:
                for i in range(0, len(controls), 2):
                    with gr.Row():
                        for control in controls[i:i + 2]:
                            self.controls.append((family.key, control, _component(control)))
            self.groups.append((family.key, group))

    def _results(self) -> None:
        self.tracks = gr.State([])  # newest first
        self.current = gr.State(None)
        self.generate = gr.Button("Generate", variant="primary", size="lg", elem_id="forge_music_generate")
        self.stop = gr.Button("Stop", variant="stop", size="lg", visible=False)
        self.status = gr.HTML()
        with gr.Column(visible=False) as self.result_block:
            self.player = gr.Audio(label="Song", type="filepath", interactive=False, elem_id="forge_music_player")
            self.infotext = gr.HTML()
            with gr.Row():
                self.keep = gr.Button("Keep to compare", size="sm")
                self.reuse = gr.Button("Reuse its settings", size="sm")
        with gr.Column(visible=False) as self.kept_block:
            self.kept = gr.Audio(label="Kept to compare", type="filepath", interactive=False)
            self.kept_info = gr.HTML()
        self.history = gr.Dataframe(label="Songs of this session", headers=HISTORY_HEADERS, datatype="str", interactive=False,
                                    col_count=(len(HISTORY_HEADERS), "fixed"), value=[], elem_id="forge_music_history",
                                    column_widths=["46%", "24%", "12%", "18%"], wrap=True, visible=False)

    # events

    def _bind(self) -> None:
        common = [getattr(self, name) for name in COMMON]
        values = [*common, *(component for _, _, component in self.controls)]
        shape = [self.model_info, self.style, self.negative, self.lyrics_block, self.length, self.reference_block, self.reference_use,
                 self.score_block, self.advanced_block, *(group for _, group in self.groups)]
        results = [self.generate, self.stop, self.status, self.history, self.tracks, self.current]

        self.model.change(self._shape, [self.model, self.length], shape, show_progress="hidden")
        self.refresh.click(self._refresh, self.model, self.model, show_progress="hidden")
        for name, button in zip(SECTIONS, self.sections):
            button.click(None, self.lyrics, self.lyrics, js=INSERT_SECTION % name)
        self.random_seed.click(lambda: -1, None, self.seed, show_progress="hidden")
        self.last_seed.click(lambda track, seed: track.seed if track else seed, [self.current, self.seed], self.seed, show_progress="hidden")

        run = self.generate.click(self._generate, [self.tracks, *values], results, show_progress="hidden")
        self.stop.click(self._stop, None, self.status, show_progress="hidden")
        # Gradio 4.40's player stays at 0:00 when a running generator hands it the file: a plain event has to
        shown = [self.result_block, self.player, self.infotext]
        run.then(self._show, self.current, shown, show_progress="hidden")
        self.history.select(self._open, self.tracks, [self.current, *shown], show_progress="hidden")
        self.keep.click(self._keep, self.current, [self.kept_block, self.kept, self.kept_info], show_progress="hidden")
        self.reuse.click(self._reuse, self.current, [*common, *(component for _, _, component in self.controls)], show_progress="hidden")

        self.write_score.click(self._write_score, values, [self.generate, self.stop, self.status, self.score], show_progress="hidden")
        self.analyze.click(self._analyze, [self.reference, self.model], [self.style, self.lyrics, *self._musical()])

    def _musical(self) -> list:
        return [component for _, control, component in self.controls if control.name in ("bpm", "key")]

    @staticmethod
    def _reference_choices(family: Family) -> list[tuple[str, str]]:
        uses = [(label, use) for use, label in REFERENCE_USES.items() if use in family.features]
        return [("Nothing", NO_REFERENCE), *uses] if uses else []

    def _shape(self, model, length):
        """The interface of the selected family. The text and the length the user has already set stay."""
        family = self.family(model)
        uses = self._reference_choices(family)
        return [
            self._model_info(model),
            gr.update(placeholder=family.style_hint),
            gr.update(visible=family.negative),
            gr.update(visible=family.lyrics),
            gr.update(label=family.length_label, maximum=family.max_length, value=min(length, family.max_length)),
            gr.update(visible=self.engine.can_analyze or bool(uses)),
            gr.update(choices=uses, value=NO_REFERENCE, visible=bool(uses)),
            gr.update(visible=SCORE in family.features),
            gr.update(visible=any(c.advanced for c in family.controls)),
            *(gr.update(visible=key == family.key) for key, _ in self.groups),
        ]

    def _refresh(self, model):
        choices = self._scan()
        names = [name for _, name in choices]
        return gr.update(choices=choices, value=model if model in names else next(iter(names), None))

    def _request(self, *values) -> Request:
        common = dict(zip(COMMON, values))
        if common["model"] not in self.files:
            raise Missing("Choose a music model first.")
        family, file = self.family(common["model"]), self.files[common["model"]]
        if file.missing:
            raise Missing(f"{file.label} still needs {', '.join(file.missing)}.")
        if not (common["style"] or "").strip():
            raise Missing("Describe the song in the Style box first.")
        settings = {control.name: value for (key, control, _), value in zip(self.controls, values[len(COMMON):]) if key == family.key}
        # what the selected model does not take stays out of the request, even if the hidden box has text
        if not family.lyrics:
            common["lyrics"] = ""
        if not family.negative:
            common["negative"] = ""
        if SCORE not in family.features:
            common["score"] = ""
        common.update({name: common[name] or "" for name in ("lyrics", "negative", "score")})  # an API call may leave them out
        common.update(songs=int(common["songs"]), seed=int(-1 if common["seed"] is None else common["seed"]),
                      reference_use=common["reference_use"] or None)
        if common["reference_use"] and not common["reference"]:
            raise Missing("Add the reference song first.")
        return Request(family=family.key, settings=settings, **common)

    def _generate(self, tracks, *values):
        def songs(request):
            songs_so_far = tracks
            for event in self.engine.generate(request):
                if isinstance(event, Track):
                    songs_so_far = [event, *songs_so_far]
                    yield [gr.update(value=self._rows(songs_so_far), visible=True), songs_so_far, event]
                else:
                    yield event

        yield from self._run(songs, values, outputs=3)

    def _write_score(self, *values):
        def score(request):
            for event in self.engine.write_score(request):
                yield [event] if isinstance(event, str) else event

        yield from self._run(score, values, outputs=1)

    def _run(self, work, values, outputs: int):
        """Shows the progress of `work(request)` with Stop in the place of Generate. What it yields besides progress goes to
        the outputs that follow the button, Stop and the status."""
        same = gr.update()
        idle = [gr.update(visible=True), gr.update(visible=False), "", *[same] * outputs]
        try:
            request = self._request(*values)
        except Missing as e:
            gr.Warning(str(e))
            yield idle
            return
        yield [gr.update(visible=False), gr.update(visible=True), _status("Loading the model"), *[same] * outputs]
        try:
            for event in work(request):
                yield [same, same, _status(event.text, event.done), *[same] * outputs] if isinstance(event, Progress) else [same, same, same, *event]
        except Exception as e:
            yield idle
            raise gr.Error(str(e)) from e
        yield idle

    def _stop(self):
        self.engine.stop()
        return _status("Stopping")

    @staticmethod
    def _rows(tracks: list[Track]) -> list[list[str]]:
        return [[t.request.style, FAMILIES[t.request.family].title, clock(t.seconds), str(t.seed)] for t in tracks]

    @staticmethod
    def _open(tracks, event: gr.SelectData):
        track = tracks[event.index[0]]
        return [track, *MusicTab._show(track)]

    @staticmethod
    def _show(track):
        if track is None:
            return gr.update(), gr.update(), gr.update()
        return gr.update(visible=True), track.path, _infotext(track)

    @staticmethod
    def _keep(track):
        return gr.update(visible=True), track.path, _infotext(track)

    def _reuse(self, track):
        r = track.request
        family = FAMILIES[r.family]
        uses = self._reference_choices(family)
        common = {
            "model": r.model, "style": r.style, "lyrics": r.lyrics, "negative": r.negative, "songs": r.songs, "seed": track.seed,
            "length": gr.update(label=family.length_label, maximum=family.max_length, value=r.length),
            "reference": r.reference, "score": r.score, "score_mode": r.score_mode,
            "reference_use": gr.update(choices=uses, value=r.reference_use or NO_REFERENCE, visible=bool(uses)),
        }
        return [*(common[name] for name in COMMON),
                *(r.settings.get(c.name, gr.update()) if key == r.family else gr.update() for key, c, _ in self.controls)]

    def _analyze(self, reference, model):
        musical = [(key, control.name) for key, control, _ in self.controls if control.name in ("bpm", "key")]
        if not reference:
            gr.Warning("Add the reference song first.")
            return [gr.update()] * (2 + len(musical))
        found = self.engine.analyze(reference)
        selected = self.family(model).key
        values = ((key, getattr(found, name)) for key, name in musical)
        return [found.style, found.lyrics, *(value if key == selected and value is not None else gr.update() for key, value in values)]

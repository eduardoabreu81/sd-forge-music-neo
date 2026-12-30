"""The Music tab. It is drawn from the family descriptions and talks to the engine through contracts.py only."""

import html

import gradio as gr

from . import lora_tags
from .contracts import Engine, LoraCard, Progress, Request, Track
from .families import COVER, FAMILIES, SCORE, TIMBRE, Control, Family
from .infotext import clock, details
from .lora_gallery import gallery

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


def _component(control: Control, value):
    if control.kind == "dropdown":
        return gr.Dropdown(label=control.label, choices=list(control.choices), value=value, info=control.info)
    if control.kind == "checkbox":
        return gr.Checkbox(label=control.label, value=value, info=control.info)
    return gr.Slider(label=control.label, value=value, minimum=control.minimum, maximum=control.maximum,
                     step=control.step, info=control.info)


def _file(box):
    """Makes a box hand over its file as it is. Gradio writes it again: a sound as WAV, for which it needs ffmpeg."""
    box.preprocess = lambda payload: payload.path if payload else None
    return box


def _infotext(track: Track) -> str:
    return "".join(f"<p class='forge-music-infotext'>{html.escape(line)}</p>" for line in (lora_tags.written(track.request.style, track.request.loras), details(track)))


def _status(text: str, done: float | None = None) -> str:
    bar = "" if done is None else f"<div class='forge-music-bar'><div style='width:{done:.0%}'></div></div>"
    return f"<div class='forge-music-status'>{html.escape(text)}</div>{bar}"


def _with_value(update: dict, value) -> dict:
    """An update that also sets the value, unless that is an update itself."""
    return {**update, **value} if isinstance(value, dict) and value.get("__type__") == "update" else {**update, "value": value}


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
            return ("No music model found. Put one in the model folders of Forge Neo, or in models/Music, and press "
                    "\U0001f504.")
        if file.missing:
            return f"Still needs {', '.join(file.missing)}."
        return f"{file.size / 1e9:.1f} GB with its text encoder and VAE. License of the weights: {self.family(model).weights_license}."

    # layout

    def build(self) -> None:
        """As in txt2img: what is written and Generate stay in sight, and the rest is in tabs below."""
        choices = self._scan()
        model = choices[0][1] if choices else None
        family, variant = self.family(model), self._variant(model)

        with gr.Row(equal_height=False, elem_id="forge_music"):
            with gr.Column(scale=6):
                self._song(choices, model, family)
            with gr.Column(scale=1, min_width=220):
                self.generate = gr.Button("Generate", variant="primary", size="lg", elem_id="forge_music_generate")
                self.stop = gr.Button("Stop", variant="stop", size="lg", visible=False)
                self.status = gr.HTML()
        with gr.Tabs():
            with gr.Tab("Generation"), gr.Row(equal_height=False):
                with gr.Column():
                    self._settings(family, variant)
                with gr.Column():
                    self._results()
            with gr.Tab("LoRA"):
                self._loras(model)
        self.variants = gr.State({family.key: variant} if variant else {})  # last one shown of each family
        self._bind()

    def _variant(self, model: str | None) -> str:
        file = self.files.get(model)
        return file.variant if file else ""

    def _song(self, choices, model, family: Family) -> None:
        with gr.Row(elem_classes="forge-music-line"):
            self.model = gr.Dropdown(label="Model", choices=choices, value=model, scale=8)
            self.refresh = gr.Button("\U0001f504", elem_classes=["tool", "forge-music-tool"], scale=0, min_width=40)
        self.model_info = gr.Markdown(self._model_info(model), elem_classes="forge-music-note")

        with gr.Row(equal_height=False):
            with gr.Column():
                self.style = gr.Textbox(label="Style", placeholder=family.style_hint, lines=7, max_lines=7, elem_id="forge_music_style")
                self.negative = gr.Textbox(label="Negative style", lines=1, visible=family.negative)
            with gr.Column(visible=family.lyrics) as self.lyrics_block:
                self.lyrics = gr.Textbox(label="Lyrics", placeholder="Leave empty for an instrumental", lines=7, max_lines=7,
                                         elem_id="forge_music_lyrics")
                with gr.Row(elem_classes="forge-music-sections"):
                    self.sections = [gr.Button(name, size="sm", min_width=60) for name in SECTIONS]

    def _settings(self, family: Family, variant: str) -> None:
        with gr.Row():
            self.length = gr.Slider(label=family.length_label, minimum=5, maximum=family.max_length, step=1, value=family.length, scale=3)
            self.songs = gr.Slider(label="Songs", minimum=1, maximum=8, step=1, value=1, scale=1)
        with gr.Row(elem_classes="forge-music-line"):
            self.seed = gr.Number(label="Seed", value=-1, precision=0, scale=8)
            self.random_seed = gr.Button("\U0001f3b2️", elem_classes=["tool", "forge-music-tool"], scale=0, min_width=40)
            self.last_seed = gr.Button("♻️", elem_classes=["tool", "forge-music-tool"], scale=0, min_width=40)

        self._family_controls(family, variant, advanced=False)

        listens = self.engine.can_analyze or bool(self._reference_choices(family))
        with gr.Accordion("Reference song", open=False, visible=listens) as self.reference_block:
            self.reference = _file(gr.Audio(label="Reference", sources=["upload"], elem_id="forge_music_reference"))
            self.reference_use = gr.Radio(label="Use it as", choices=self._reference_choices(family), value=NO_REFERENCE,
                                          visible=bool(self._reference_choices(family)))
            self.analyze = gr.Button("Fill style and lyrics from this song", visible=self.engine.can_analyze)

        with gr.Accordion("Score", open=False, visible=SCORE in family.features) as self.score_block:
            self.score_mode = gr.Radio(label="Contents", choices=[("Melody and chords", "full"), ("Melody only", "melody")], value="full",
                                       visible=family.melody_only)
            self.score = gr.Textbox(label="ABC notation", lines=8, max_lines=24, elem_id="forge_music_score",
                                    placeholder="Leave empty to go straight to the music, or write a score, edit it and generate from it")
            self.write_score = gr.Button("Write a score")

        with gr.Accordion("Advanced", open=False) as self.advanced_block:
            self._family_controls(family, variant, advanced=True)

    def _family_controls(self, selected: Family, variant: str, advanced: bool) -> None:
        for family in FAMILIES.values():
            controls = [c for c in family.controls if c.advanced == advanced]
            if not controls:
                continue
            defaults = family.defaults(variant if family is selected else "")
            with gr.Column(visible=family is selected) as group:
                for i in range(0, len(controls), 2):
                    with gr.Row():
                        for control in controls[i:i + 2]:
                            self.controls.append((family.key, control, _component(control, defaults[control.name])))
            self.groups.append((family.key, group))

    def _loras(self, model: str | None) -> None:
        # what the cards hand over: the name of one, see forge_music.js
        self.lora_use, self.lora_open = (gr.Textbox(elem_id=f"forge_music_lora_{what}", elem_classes="forge-music-hidden", container=False)
                                         for what in ("use", "open"))
        with gr.Row(equal_height=False):
            with gr.Column(scale=7):
                with gr.Row(elem_classes="forge-music-line"):
                    self.lora_search = gr.Textbox(show_label=False, placeholder="Search by name, words or notes", container=False, scale=6)
                    self.lora_all = gr.Checkbox(label="Show the other sizes too", value=False, container=False, scale=3)
                    self.lora_refresh = gr.Button("\U0001f504", elem_classes=["tool", "forge-music-tool"], scale=0, min_width=40)
                self.shelf = gr.HTML(self._shelf(model, "", False, ""), elem_id="forge_music_shelf")
            with gr.Column(scale=3, min_width=300, visible=False) as self.lora_panel:
                self.lora_name = gr.State("")
                self.lora_title = gr.Markdown()
                self.lora_cover = _file(gr.Image(label="Cover", sources=["upload", "clipboard"], height=180))
                self.lora_words = gr.Textbox(label="Words for the style", placeholder="What it needs in the style to work")
                self.lora_strength = gr.Slider(label="Recommended strength", minimum=0.0, maximum=2.0, step=0.05, value=1.0)
                self.lora_note = gr.Textbox(label="Notes", lines=2)
                self.lora_sample = _file(gr.Audio(label="Sample", sources=["upload"]))
                self.lora_take = gr.Button("Use the current song as the sample", size="sm")
                with gr.Row():
                    self.lora_save = gr.Button("Save", variant="primary", size="sm")
                    self.lora_close = gr.Button("Close", size="sm")

    def _results(self) -> None:
        self.tracks = gr.State([])  # newest first
        self.current = gr.State(None)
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
        # the order of _request()
        values = [*(getattr(self, name) for name in COMMON), *(component for _, _, component in self.controls)]
        shape = [self.model_info, self.lyrics_block, self.reference_block, self.score_block, self.advanced_block, self.variants,
                 *(group for _, group in self.groups), *values]
        results = [self.generate, self.stop, self.status, self.history, self.tracks, self.current]

        # input, and not change: when the code picks a model it also says how the rest has to look
        self.model.input(self._shape, [self.model, self.length, self.variants], shape, show_progress="hidden")
        self.refresh.click(self._refresh, [self.model, self.length, self.variants], shape, show_progress="hidden")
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
        self.reuse.click(self._reuse, [self.current, self.variants], shape, show_progress="hidden")

        self.write_score.click(self._write_score, values, [self.generate, self.stop, self.status, self.score], show_progress="hidden")
        self.analyze.click(self._analyze, [self.reference, self.model], [self.style, self.lyrics, *self._musical()])

        self._bind_loras()

    def _bind_loras(self) -> None:
        quiet = {"show_progress": "hidden"}
        view = [self.model, self.lora_search, self.lora_all, self.style]
        gr.on([self.model.change, self.lora_search.input, self.lora_all.change], self._shelf, view, self.shelf, trigger_mode="always_last", **quiet)
        self.lora_refresh.click(self._shelf_again, view, self.shelf, **quiet)
        self.style.change(None, self.style, None, js="forgeMusicMark")
        self.lora_use.input(self._use_lora, [self.lora_use, self.model, self.style], self.style, **quiet)

        panel = [self.lora_name, self.lora_title, self.lora_cover, self.lora_words, self.lora_strength, self.lora_note, self.lora_sample]
        self.lora_open.input(self._open_lora, [self.lora_open, self.model], [self.lora_panel, *panel], **quiet)
        self.lora_close.click(lambda: gr.update(visible=False), None, self.lora_panel, **quiet)
        self.lora_take.click(self._take_sample, self.current, self.lora_sample, **quiet)
        fields = [self.lora_name, self.lora_words, self.lora_strength, self.lora_note, self.lora_cover, self.lora_sample]
        self.lora_save.click(self._save_lora, [*view, *fields], self.shelf, **quiet)

    def _musical(self) -> list:
        return [component for _, control, component in self.controls if control.name in ("bpm", "key")]

    @staticmethod
    def _reference_choices(family: Family) -> list[tuple[str, str]]:
        uses = [(label, use) for use, label in REFERENCE_USES.items() if use in family.features]
        return [("Nothing", NO_REFERENCE), *uses] if uses else []

    def _shape(self, model, length, variants) -> dict:
        """The interface of the selected model. The text and the length the user has already set stay, and so do the settings,
        unless this model wants others than the last one of its family."""
        family, variant = self.family(model), self._variant(model)
        uses = self._reference_choices(family)
        out = {
            self.model_info: self._model_info(model),
            self.style: gr.update(placeholder=family.style_hint),
            self.negative: gr.update(visible=family.negative),
            self.lyrics_block: gr.update(visible=family.lyrics),
            self.length: gr.update(label=family.length_label, maximum=family.max_length, value=min(length, family.max_length)),
            self.reference_block: gr.update(visible=self.engine.can_analyze or bool(uses)),
            self.reference_use: gr.update(choices=uses, value=NO_REFERENCE, visible=bool(uses)),
            self.score_block: gr.update(visible=SCORE in family.features),
            self.score_mode: gr.update(visible=family.melody_only),
            self.advanced_block: gr.update(visible=any(c.advanced for c in family.controls)),
            **{group: gr.update(visible=key == family.key) for key, group in self.groups},
        }
        if variants.get(family.key, variant) != variant or (variant and family.key not in variants):
            defaults = family.defaults(variant)
            out.update({component: defaults[c.name] for key, c, component in self.controls if key == family.key and c.name in family.tuned})
        out[self.variants] = {**variants, family.key: variant}
        return out

    # LoRAs

    def _shelf(self, model, search, everything, style) -> str:
        return gallery(self.engine.loras(model), search or "", bool(everything), lora_tags.names(style))

    def _shelf_again(self, *view) -> str:
        self._scan()
        return self._shelf(*view)

    def _card(self, model, name) -> LoraCard | None:
        return next((card for card in self.engine.loras(model) or () if card.name == name), None)

    def _use_lora(self, clicked, model, style):
        card = self._card(model, clicked.rsplit("|", 1)[0])
        if card is None:
            return gr.update()
        # one that does not fit can still be taken off
        if not card.fits and card.name not in lora_tags.names(style):
            gr.Warning(html.escape(f"{card.name} was made for the {card.size} model."))
            return gr.update()
        return lora_tags.toggle(style, card)

    def _open_lora(self, clicked, model) -> list:
        card = self._card(model, clicked.rsplit("|", 1)[0])
        if card is None:
            return [gr.update()] * 8
        return [gr.update(visible=True), card.name, f"### {html.escape(card.name)}", card.cover, card.words, card.strength, card.note, card.sample]

    @staticmethod
    def _take_sample(track):
        if track is None:
            gr.Warning("Generate a song first, or open one of this session.")
            return gr.update()
        return track.path

    def _save_lora(self, model, search, everything, style, name, words, strength, note, cover, sample):
        try:
            self.engine.save_lora(name, words or "", strength, note or "", cover, sample)
        except (OSError, ValueError) as e:
            raise gr.Error(html.escape(str(e))) from e
        gr.Info("Saved next to the LoRA.")
        return self._shelf(model, search, everything, style)

    def _used_loras(self, model, found: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """The LoRAs of the style. One that cannot be used is said, and not left out in silence."""
        cards = self.engine.loras(model) if found else None
        for name, _ in found:
            card = next((c for c in cards or () if c.name == name), None)
            if cards is None:
                raise Missing(f"This model takes no LoRAs. Take {name} out of the style.")
            if card is None:
                raise Missing(f"There is no LoRA called {name} for this model.")
            if not card.fits:
                raise Missing(f"{name} was made for the {card.size} model.")
        return found

    def _refresh(self, model, length, variants) -> dict:
        choices = self._scan()
        names = [name for _, name in choices]
        model = model if model in names else next(iter(names), None)
        return {**self._shape(model, length, variants), self.model: gr.update(choices=choices, value=model)}

    def _request(self, *values) -> Request:
        common = dict(zip(COMMON, values))
        if common["model"] not in self.files:
            raise Missing("Choose a music model first.")
        family, file = self.family(common["model"]), self.files[common["model"]]
        if file.missing:
            raise Missing(f"{file.label} still needs {', '.join(file.missing)}.")
        try:
            common["style"], found = lora_tags.split(common["style"])
        except ValueError as e:
            raise Missing(str(e)) from None
        common["loras"] = self._used_loras(common["model"], found)
        if not common["style"]:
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
            gr.Warning(html.escape(str(e)))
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

    def _reuse(self, track, variants) -> dict:
        r = track.request
        out = self._shape(r.model, r.length, variants)
        values = {
            self.model: r.model, self.style: lora_tags.written(r.style, r.loras), self.lyrics: r.lyrics, self.negative: r.negative, self.songs: r.songs, self.seed: track.seed,
            self.reference: r.reference, self.score: r.score, self.score_mode: r.score_mode, self.reference_use: r.reference_use or NO_REFERENCE,
            **{component: r.settings[c.name] for key, c, component in self.controls if key == r.family and c.name in r.settings},
        }
        for component, value in values.items():
            out[component] = _with_value(out[component], value) if isinstance(out.get(component), dict) else value
        return out

    def _analyze(self, reference, model):
        musical = [(key, control.name) for key, control, _ in self.controls if control.name in ("bpm", "key")]
        if not reference:
            gr.Warning("Add the reference song first.")
            return [gr.update()] * (2 + len(musical))
        found = self.engine.analyze(reference)
        selected = self.family(model).key
        values = ((key, getattr(found, name)) for key, name in musical)
        return [found.style, found.lyrics, *(value if key == selected and value is not None else gr.update() for key, value in values)]

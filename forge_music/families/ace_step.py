"""ACE-Step 1.0, ACE-Step 1.5 and ACE Music v1 Flash."""

from .base import COVER, SCORE, TIMBRE, Control, Family, cfg, language_model, steps

LANGUAGES = (
    ("English", "en"), ("Arabic", "ar"), ("Azerbaijani", "az"), ("Bengali", "bn"), ("Bulgarian", "bg"), ("Cantonese", "yue"),
    ("Catalan", "ca"), ("Chinese", "zh"), ("Croatian", "hr"), ("Czech", "cs"), ("Danish", "da"), ("Dutch", "nl"),
    ("Finnish", "fi"), ("French", "fr"), ("German", "de"), ("Greek", "el"), ("Haitian Creole", "ht"), ("Hebrew", "he"),
    ("Hindi", "hi"), ("Hungarian", "hu"), ("Icelandic", "is"), ("Indonesian", "id"), ("Italian", "it"), ("Japanese", "ja"),
    ("Korean", "ko"), ("Latin", "la"), ("Lithuanian", "lt"), ("Malay", "ms"), ("Nepali", "ne"), ("Norwegian", "no"),
    ("Persian", "fa"), ("Polish", "pl"), ("Portuguese", "pt"), ("Punjabi", "pa"), ("Romanian", "ro"), ("Russian", "ru"),
    ("Sanskrit", "sa"), ("Serbian", "sr"), ("Slovak", "sk"), ("Spanish", "es"), ("Swahili", "sw"), ("Swedish", "sv"),
    ("Tagalog", "tl"), ("Tamil", "ta"), ("Telugu", "te"), ("Thai", "th"), ("Turkish", "tr"), ("Ukrainian", "uk"),
    ("Urdu", "ur"), ("Vietnamese", "vi"), ("Other", "unknown"),
)
ROOTS = ("C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B")
KEYS = tuple(f"{root} {quality}" for quality in ("major", "minor") for root in ROOTS)

ACE_STEP_15 = Family(
    key="ace_step_15",
    title="ACE-Step 1.5",
    style_hint="Tags or a sentence: genre, instruments, mood, voice",
    length=120,
    max_length=600,
    weights_license="MIT",
    features=frozenset({TIMBRE, COVER}),
    # the defaults below are for turbo: the others were not distilled, and need the steps and the guidance
    variants={"turbo": {}, "base": dict(steps=50, cfg=7.0, shift=1.0), "sft": dict(steps=50, cfg=7.0, shift=1.0)},
    controls=(
        Control("bpm", "BPM", 120, 10, 300, 1),
        Control("time_signature", "Time signature", "4", choices=(("2/4", "2"), ("3/4", "3"), ("4/4", "4"), ("6/8", "6"))),
        Control("key", "Key", "C major", choices=KEYS),
        Control("language", "Language of the lyrics", "en", choices=LANGUAGES),
        steps(8),
        cfg(1.0),
        Control("shift", "Shift", 3.0, 1.0, 10.0, 0.1, advanced=True),
        Control("compose", "Compose with the language model first", True, info="slower, better structure", advanced=True),
        Control("composer_cfg", "Composer CFG", 2.0, 1.0, 10.0, 0.1, advanced=True),
        *language_model(temperature=0.85, top_p=0.9, top_k=0, max_top_k=100),
    ),
)

ACE_STEP_10 = Family(
    key="ace_step_10",
    title="ACE-Step 1.0",
    style_hint="Tags separated by commas: genre, instruments, mood, BPM",
    length=120,
    max_length=240,
    weights_license="Apache 2.0",
    controls=(
        steps(50),
        cfg(5.0),
        Control("lyrics_strength", "Lyrics strength", 1.0, 0.0, 10.0, 0.05, advanced=True),
        Control("shift", "Shift", 5.0, 1.0, 10.0, 0.1, advanced=True),
        Control("tonemap", "Tame CFG peaks", True, info="Reinhard tonemap, as in the official workflow", advanced=True),
    ),
)

ACE_MUSIC_FLASH = Family(
    key="ace_music_flash",
    title="ACE Music v1 Flash",
    style_hint="Describe the song in full sentences",
    length=60,
    max_length=600,
    weights_license="ACE Music v1 Flash Community License",
    ends_by_itself=True,
    features=frozenset({SCORE}),
    controls=(
        steps(15),
        Control("loop_depth", "Loop depth", 2, 1, 20, 1, info="more = slower, more careful", advanced=True),
        *language_model(temperature=1.0, top_p=0.95, top_k=100, max_top_k=1000, repetition_penalty=1.2),
    ),
)

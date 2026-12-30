"""YuE2: songs from a style, lyrics and, optionally, an ABC score."""

from .base import SCORE, Control, Family, language_model, steps

YUE2 = Family(
    key="yue2",
    title="YuE2",
    style_hint="Genre, instruments, mood and voice, separated by commas",
    length=120,
    max_length=900,
    weights_license="non-commercial (CC BY-NC 4.0)",
    ends_by_itself=True,
    features=frozenset({SCORE}),
    melody_only=True,
    controls=(Control("sampler", "Sampler", "dpm_2", choices=(("DPM_2", "dpm_2"), ("Heun", "heun"))), steps(32),
              *language_model(temperature=1.0, top_p=0.95, top_k=100, max_top_k=1000, repetition_penalty=1.2)),
)

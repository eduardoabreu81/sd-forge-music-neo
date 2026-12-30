"""What a music model tells the interface about itself.

The Music tab is built from these descriptions alone, so a new model is a new module in this package.
"""

from dataclasses import dataclass, field

# things a family can do beyond text to music
SCORE = "score"  # writes or takes an ABC score
TIMBRE = "timbre"  # takes the sound of a reference song
COVER = "cover"  # sings a reference song again in another style


@dataclass(frozen=True)
class Control:
    """One setting of a family. `advanced` ones are drawn in the Advanced accordion."""

    name: str
    label: str
    default: object
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple = ()  # values, or (label, value) pairs
    info: str | None = None
    advanced: bool = False

    @property
    def kind(self) -> str:
        if self.choices:
            return "dropdown"
        return "checkbox" if isinstance(self.default, bool) else "slider"

    @property
    def values(self) -> list:
        return [c[1] if isinstance(c, tuple) else c for c in self.choices]

    def text(self, value) -> str:
        """The value as the interface shows it."""
        return next((c[0] for c in self.choices if isinstance(c, tuple) and c[1] == value), str(value))


@dataclass(frozen=True)
class Family:
    key: str
    title: str
    style_hint: str  # placeholder of the Style box: every family was trained on its own way of describing music
    length: float  # default, in seconds
    max_length: float
    controls: tuple[Control, ...]
    weights_license: str
    lyrics: bool = True
    negative: bool = False
    ends_by_itself: bool = False  # the language model decides where the song ends: the length is only a limit
    features: frozenset[str] = frozenset()
    melody_only: bool = False  # its scores can leave the chords out
    variants: dict[str, dict] = field(default_factory=dict)  # defaults of the models of the family that want others

    @property
    def length_label(self) -> str:
        return "Longest length (seconds)" if self.ends_by_itself else "Length (seconds)"

    def defaults(self, variant: str = "") -> dict:
        return {**{c.name: c.default for c in self.controls}, **self.variants.get(variant, {})}

    @property
    def tuned(self) -> set[str]:
        """The controls that depend on the variant."""
        return {name for changes in self.variants.values() for name in changes}


def steps(default: int) -> Control:
    return Control("steps", "Steps", default, 1, 100, 1)


def cfg(default: float) -> Control:
    return Control("cfg", "CFG Scale", default, 1.0, 15.0, 0.1)


def language_model(temperature: float, top_p: float, top_k: int, max_top_k: int, repetition_penalty: float | None = None) -> tuple[Control, ...]:
    """Sampling of the language model that composes the song before the diffusion model plays it."""
    controls = (
        Control("temperature", "Composer temperature", temperature, 0.05, 2.0, 0.05, info="higher = more surprising", advanced=True),
        Control("top_p", "Composer top P", top_p, 0.01, 1.0, 0.01, advanced=True),
        Control("top_k", "Composer top K", top_k, 0, max_top_k, 1, advanced=True),
    )
    if repetition_penalty is None:
        return controls
    return (*controls, Control("repetition_penalty", "Composer repetition penalty", repetition_penalty, 1.0, 2.0, 0.005, advanced=True))


PLAN_MARK = "%plan "


def with_plan(plan: str, score: str) -> str:
    """A score that carries the plan of its song, in comments of the ABC notation."""
    return "".join(f"{PLAN_MARK}{line}\n" for line in plan.splitlines()) + score


def split_plan(score: str) -> tuple[str, str]:
    """The plan and the score of with_plan()."""
    lines = score.splitlines(keepends=True)
    plan = "".join(line[len(PLAN_MARK):] for line in lines if line.startswith(PLAN_MARK))
    return plan, "".join(line for line in lines if not line.startswith(PLAN_MARK))

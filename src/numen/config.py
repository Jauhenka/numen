"""Immutable pack definitions with a snapshot of dialogue-eligible lore."""

from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

import yaml
from pydantic import Field, PrivateAttr, StrictBool, StringConstraints, field_validator

from .cast import normalized
from .contracts import Identifier, Intention, Record, SchemaVersion, SpeechText
from .objects import Reaction
from .policy import LORE_LABEL
from .riddles import PublicRiddle
from .state import Affect

Line = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=512, pattern=r"^[^\p{Cc}]*$"
    ),
]


class _PackLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("duplicate key in pack.yaml")
        return mapping


class Goal(Record):
    id: Identifier
    description: Line


class Persona(Record):
    identity: Line
    style: Line
    goals: tuple[Goal, ...] = Field(min_length=1, max_length=8)
    prohibitions: tuple[Identifier, ...] = Field(default=(), max_length=8)
    opening: SpeechText
    return_greeting: Line | None = None

    @field_validator("return_greeting")
    @classmethod
    def check_greeting(cls, value):
        if value is not None and value.count("{name}") != 1:
            raise ValueError("return_greeting requires exactly one {name}")
        return value


class Behavior(Record):
    max_response_tokens: int = Field(strict=True, ge=1, le=1024)
    affordances: tuple[Intention, ...] = Field(min_length=1, max_length=2)
    starting_affect: Affect
    proactive: StrictBool = False
    greeting_cooldown_seconds: float = Field(default=60, strict=True, ge=1, le=86400)
    arrival_delay_seconds: float = Field(default=2, strict=True, ge=0.1, le=60)
    object_reactions: tuple[Reaction, ...] = ()
    public_riddles: tuple[PublicRiddle, ...] = ()

    @field_validator("public_riddles")
    @classmethod
    def unique_names(cls, riddles):
        names = [normalized(name) for riddle in riddles for name in riddle.names]
        if len(set(names)) != len(names):
            raise ValueError("duplicate riddle name")
        return riddles

    @field_validator("object_reactions")
    @classmethod
    def unique_reactions(cls, rules):
        if len({rule.label for rule in rules}) != len(rules):
            raise ValueError("duplicate object reaction")
        return rules


class Source(Record):
    path: Line
    access: str = Field(pattern=LORE_LABEL)
    _text: str = PrivateAttr(default="")


class Knowledge(Record):
    sources: tuple[Source, ...] = ()


class Presentation(Record):
    adapter: Literal["terminal", "audio_only", "face"]
    voice_id: Identifier
    asset: Line | None = None
    avatar: Literal["oracle", "mirror"] = "oracle"


class CharacterDefinition(Record):
    schema_version: SchemaVersion
    id: Identifier
    display_name: Line
    language: Identifier
    persona: Persona
    behavior: Behavior
    knowledge: Knowledge
    presentation: Presentation
    mock_replies: tuple[SpeechText, ...] = ()


def _pack_file(root: Path, name: str) -> Path:
    relative = Path(name)
    if (
        relative.is_absolute()
        or PureWindowsPath(name).anchor
        or ".." in PureWindowsPath(name).parts
    ):
        raise ValueError(f"path escapes pack: {name!r}")
    try:
        target = (root / relative).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"invalid path: {name!r}") from exc
    if not target.is_relative_to(root):
        raise ValueError(f"path outside pack: {name!r}")
    if not target.is_file():
        raise ValueError(f"missing file: {name!r}")
    return target


def load_character(path: Path) -> CharacterDefinition:
    root = path.resolve()
    manifest = _pack_file(root, "pack.yaml")
    try:
        data = yaml.load(manifest.read_text(encoding="utf-8"), Loader=_PackLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid pack.yaml: {exc}") from exc
    character = CharacterDefinition.model_validate(data)
    if character.presentation.asset:
        _pack_file(root, character.presentation.asset)
    seen = set()
    for source in character.knowledge.sources:
        file = _pack_file(root, source.path)
        stat = file.stat()
        key = stat.st_dev, stat.st_ino
        if key in seen:
            raise ValueError(f"duplicate lore file: {source.path!r}")
        seen.add(key)
        if file.suffix.lower() not in {".txt", ".md"}:
            raise ValueError("lore must be a text or Markdown file")
        if source.access != "gm_only":
            source._text = file.read_text(encoding="utf-8")
    return character

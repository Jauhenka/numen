"""Immutable character data. Loading a pack never loads code or reads lore."""

from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

import yaml
from pydantic import Field, StringConstraints

from .contracts import Identifier, Intention, Record, SchemaVersion, SpeechText

Line = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=512, pattern=r"^[^\p{Cc}]*$"
    ),
]


class Goal(Record):
    id: Identifier
    description: Line


class Persona(Record):
    identity: Line
    style: Line
    goals: tuple[Goal, ...] = Field(min_length=1, max_length=8)
    prohibitions: tuple[Identifier, ...] = Field(default=(), max_length=8)
    opening: SpeechText


class StartingAffect(Record):
    valence: float = Field(strict=True, ge=-1, le=1)
    arousal: float = Field(strict=True, ge=0, le=1)
    dominance: float = Field(strict=True, ge=0, le=1)


class Behavior(Record):
    max_response_tokens: int = Field(strict=True, ge=1, le=1024)
    affordances: tuple[Intention, ...] = Field(min_length=1, max_length=2)
    starting_affect: StartingAffect


class Source(Record):
    path: Line
    access: str = Field(pattern=r"^(public|gm_only|faction:[a-zA-Z0-9_-]+)$")


class Knowledge(Record):
    sources: tuple[Source, ...] = ()


class Presentation(Record):
    adapter: Literal["terminal", "audio_only", "face"]
    voice_id: Identifier
    asset: Line | None = None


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
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid pack.yaml: {exc}") from exc
    character = CharacterDefinition.model_validate(data)
    if character.presentation.asset:
        _pack_file(root, character.presentation.asset)
    for source in character.knowledge.sources:
        _pack_file(root, source.path)
    return character

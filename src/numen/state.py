from typing import Literal, TypedDict

from pydantic import Field

from .contracts import Event, Identifier, Record, SchemaVersion


class CharacterState(Record):
    schema_version: SchemaVersion = 1
    character_id: Identifier
    session_id: Identifier
    run_id: Identifier
    turn_id: Identifier | None = None
    revision: int = Field(default=0, ge=0)
    status: Literal["idle", "proposed", "rejected"] = "idle"


class TurnState(TypedDict, total=False):
    """Ephemeral graph channels. Only character survives between invocations."""

    character: CharacterState
    event: Event
    turn_id: str
    addressed: bool
    generate_reply: bool
    candidate: str
    approved_text: str

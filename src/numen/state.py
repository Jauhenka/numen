from dataclasses import dataclass
from typing import Literal, TypedDict

from pydantic import Field

from .contracts import Event, Identifier, Record, SchemaVersion
from .policy import Audience


class CharacterState(Record):
    schema_version: SchemaVersion = 1
    character_id: Identifier
    session_id: Identifier
    run_id: Identifier
    turn_id: Identifier | None = None
    revision: int = Field(default=0, ge=0)
    status: Literal["idle", "proposed", "rejected"] = "idle"


@dataclass
class TurnContext:
    """Request-local data only. LangGraph does not checkpoint runtime context."""

    event: Event
    audience: Audience
    recent: tuple[str, ...] = ()
    candidate: str = ""
    approved_text: str = ""


class TurnState(TypedDict, total=False):
    """Only workflow metadata may enter the checkpointer."""

    character: dict
    turn_id: str
    addressed: bool
    generate_reply: bool


class Relationship(Record):
    """Organizer/game supplied snapshot. A speaker's words cannot update these values."""

    trust: float = Field(default=0, strict=True, ge=-1, le=1)
    affinity: float = Field(default=0, strict=True, ge=-1, le=1)
    respect: float = Field(default=0, strict=True, ge=0, le=1)
    fear: float = Field(default=0, strict=True, ge=0, le=1)

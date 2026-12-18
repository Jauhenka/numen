"""Version 1 wire formats for the text slice."""

from datetime import UTC, datetime
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    model_validator,
)

SchemaVersion = Annotated[int, Field(strict=True, ge=1, le=1)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")]
SpeechText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=1024, pattern=r"^[^\p{Cc}]*$"
    ),
]
Intention = Literal["speak", "wait"]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class TextInput(Record):
    text: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
    ]
    addressed: StrictBool = True
    remember: StrictBool = False


class Tick(Record):
    """No timer data required in P0."""


class Event(Record):
    schema_version: SchemaVersion = 1
    event_id: Identifier
    session_id: Identifier
    character_id: Identifier
    observed_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    type: Literal["text.input", "tick"]
    payload: TextInput | Tick

    @model_validator(mode="after")
    def match_payload(self) -> Self:
        if (self.type == "text.input") != isinstance(self.payload, TextInput):
            raise ValueError("payload does not match event type")
        return self


class SpeechSegment(Record):
    text: SpeechText
    voice_id: Identifier


class ActionEnvelope(Record):
    schema_version: SchemaVersion = 1
    action_id: Identifier
    run_id: Identifier
    turn_id: Identifier
    character_id: Identifier
    sequence: int = Field(ge=1)
    type: Literal["speech.segment"]
    payload: SpeechSegment


class TurnResult(Record):
    schema_version: SchemaVersion = 1
    turn_id: Identifier
    status: Literal["proposed", "idle", "rejected"]
    state_revision: int = Field(ge=0)
    action_ids: tuple[Identifier, ...] = ()

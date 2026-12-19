"""Version 1 semantic inputs and presentation actions."""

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
    """Time comes from the runtime clock."""


class TrackRef(Record):
    track_id: Identifier


class Position(TrackRef):
    x: float = Field(default=0, strict=True, ge=-1, le=1)
    y: float = Field(default=0, strict=True, ge=-1, le=1)
    confidence: float = Field(default=1, strict=True, ge=0, le=1)


class Arrival(Position):
    participant_id: Identifier | None = None


class SpeechStart(Record):
    track_id: Identifier | None = None


class Control(Record):
    command: Literal["pause", "resume"]


class Outcome(Record):
    """Trusted game observation, never parsed from player dialogue."""

    outcome: Literal["promise.kept", "promise.broken"]
    subject_id: Identifier


_PAYLOADS = {
    "text.input": TextInput,
    "speech.final": TextInput,
    "speech.started": SpeechStart,
    "speech.ended": Tick,
    "presence.entered": Arrival,
    "presence.left": TrackRef,
    "attention.changed": Position,
    "gm.command": Control,
    "world.changed": Outcome,
    "tick": Tick,
}


class Event(Record):
    schema_version: SchemaVersion = 1
    event_id: Identifier
    session_id: Identifier
    character_id: Identifier
    observed_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    type: Literal[
        "text.input",
        "speech.final",
        "speech.started",
        "speech.ended",
        "presence.entered",
        "presence.left",
        "attention.changed",
        "gm.command",
        "world.changed",
        "tick",
    ]
    payload: TextInput | Tick | Arrival | Position | TrackRef | SpeechStart | Control | Outcome

    @model_validator(mode="before")
    @classmethod
    def parse_payload(cls, data):
        if (
            isinstance(data, dict)
            and isinstance(data.get("type"), str)
            and data["type"] in _PAYLOADS
        ):
            raw = data.get("payload")
            # Revalidate typed inputs too. Some payloads share a base type.
            if isinstance(raw, Record):
                raw = raw.model_dump()
            payload = _PAYLOADS[data["type"]].model_validate(raw)
            return {**data, "payload": payload}
        return data


Expression = Literal[
    "idle", "surprise", "listening", "thinking", "curiosity", "joy", "sadness", "fear", "anger"
]


class ExpressionSet(Record):
    expression: Expression
    intensity: float = Field(ge=0, le=1)


class LookAt(Record):
    x: float = Field(ge=-1, le=1)
    y: float = Field(ge=-1, le=1)
    active: StrictBool


Emotion = Literal["neutral", "surprise", "curiosity", "joy", "sadness", "fear", "anger"]


class SpeechSegment(Record):
    text: SpeechText
    voice_id: Identifier
    emotion: Emotion = "neutral"


class SpeechCancel(Record):
    """Stop all playback for the envelope's turn, including pending synthesis."""


class DeliveryAck(Record):
    turn_id: Identifier
    action_id: Identifier
    status: Literal["segment.started", "segment.completed", "segment.cancelled"]
    # Exclusive end of a confirmed prefix in Unicode code points. None means unknown.
    delivered_end: int | None = Field(default=None, strict=True, ge=0, le=1024)


class ActionEnvelope(Record):
    schema_version: SchemaVersion = 1
    action_id: Identifier
    run_id: Identifier
    turn_id: Identifier
    character_id: Identifier
    sequence: int = Field(ge=1)
    type: Literal["speech.segment", "speech.cancel", "expression.set", "attention.look_at"]
    payload: SpeechSegment | SpeechCancel | ExpressionSet | LookAt

    @model_validator(mode="after")
    def match_payload(self) -> Self:
        expected = {
            "speech.segment": SpeechSegment,
            "speech.cancel": SpeechCancel,
            "expression.set": ExpressionSet,
            "attention.look_at": LookAt,
        }
        if not isinstance(self.payload, expected[self.type]):
            raise ValueError("payload does not match action type")  # noqa: TRY004 - Pydantic validation
        return self


class TurnResult(Record):
    schema_version: SchemaVersion = 1
    turn_id: Identifier
    status: Literal["proposed", "idle", "rejected"]
    state_revision: int = Field(ge=0)
    action_ids: tuple[Identifier, ...] = ()

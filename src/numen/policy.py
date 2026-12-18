"""Only the trusted session adapter may construct an audience."""

import re
from typing import Annotated, Self

from pydantic import Field, StrictBool, StringConstraints, model_validator

from .contracts import Identifier, Record

FACTION = r"faction:[a-zA-Z0-9_-]{1,128}"
LORE_LABEL = rf"^(public|gm_only|{FACTION})$"
Visibility = Annotated[
    str,
    StringConstraints(
        pattern=rf"^(public|gm_only|{FACTION}|private:[a-zA-Z0-9_.:-]{{1,128}})$"
    ),
]


class Audience(Record):
    known_ids: tuple[Identifier, ...] = ()
    verified_roles: dict[Identifier, tuple[Identifier, ...]] = Field(default_factory=dict)
    unknown_present: StrictBool = True
    speaker_id: Identifier | None = None

    @model_validator(mode="after")
    def check_members(self) -> Self:
        if self.speaker_id is not None and self.speaker_id not in self.known_ids:
            raise ValueError("speaker must be a known listener")
        return self


class Policy:
    @staticmethod
    def needs_clarification(audience: Audience, tracks: int) -> bool:
        return (tracks > 1 or len(audience.known_ids) > 1) and (
            audience.unknown_present or audience.speaker_id is None
        )

    @staticmethod
    def allowed_visibility(audience: Audience, visibility: str) -> bool:
        if visibility == "public":
            return True
        if audience.unknown_present or not audience.known_ids:
            return False
        if re.fullmatch(FACTION, visibility):
            role = visibility.removeprefix("faction:")
            return all(
                role in audience.verified_roles.get(who, ()) for who in audience.known_ids
            )
        speaker = audience.speaker_id
        return (
            speaker is not None
            and audience.known_ids == (speaker,)
            and visibility == f"private:{speaker}"
        )

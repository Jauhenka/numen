"""Replay trusted organizer-authored semantic fixtures, without devices or sleeps."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import Field, StrictBool

from .config import CharacterDefinition
from .contracts import DeliveryAck, Event, Identifier, Record
from .policy import Audience
from .providers.llm import LLMProvider
from .runtime import Runtime


class Step(Record):
    at_s: float = Field(strict=True, ge=0, le=86400)
    event_id: Identifier
    type: str
    payload: dict
    audience: Audience = Audience()
    defer_output: StrictBool = False


async def replay(
    path: Path,
    character: CharacterDefinition,
    provider: LLMProvider,
    session_id: str,
    db_path: Path | None,
) -> None:
    now = 0.0
    async with Runtime.open(
        character, provider, session_id=session_id, db_path=db_path, clock=lambda: now
    ) as runtime:
        with path.open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, 1):
                step = Step.model_validate_json(line)
                if step.at_s < now:
                    raise ValueError(f"replay time went backwards on line {number}")
                now = step.at_s
                event = Event(
                    event_id=step.event_id,
                    character_id=character.id,
                    session_id=session_id,
                    type=step.type,
                    payload=step.payload,
                    observed_at=datetime(2026, 12, 18, tzinfo=UTC) + timedelta(seconds=now),
                )
                result = await runtime.handle(event, audience=step.audience)
                await runtime.flush_reflection()
                actions = []
                if not step.defer_output:
                    async for action in runtime.actions():
                        actions.append(action.type)
                        if action.type == "speech.segment":
                            # Dry run. No player received any of this text.
                            await runtime.output.ack(
                                DeliveryAck(
                                    turn_id=action.turn_id,
                                    action_id=action.action_id,
                                    status="segment.cancelled",
                                    delivered_end=0,
                                )
                            )
                state = runtime.state
                # Report only semantic signals. Do not print private dialogue.
                print(
                    json.dumps(
                        {
                            "at_s": now,
                            "type": event.type,
                            "revision": result.state_revision,
                            "expression": state.expression,
                            "affect": state.affect.model_dump(),
                            "attention": state.attention.track_id,
                            "proposals": len(result.action_ids),
                            "actions": actions,
                        }
                    )
                )

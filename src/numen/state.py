"""Deterministic character dynamics. No device or wall-clock access."""

import math
from dataclasses import dataclass
from typing import Literal, TypedDict

from pydantic import Field

from .cast import Encounter
from .contracts import (
    Arrival,
    Control,
    Event,
    Expression,
    Identifier,
    Outcome,
    Position,
    Record,
    SchemaVersion,
    SpeechStart,
    TextInput,
    TrackRef,
)
from .objects import Reaction
from .output import ReplyStream
from .policy import Audience
from .riddles import Line, RiddleGame
from .window import DialogueWindow


class Affect(Record):
    valence: float = Field(strict=True, ge=-1, le=1)
    arousal: float = Field(strict=True, ge=0, le=1)
    dominance: float = Field(strict=True, ge=0, le=1)


class AffectCue(Record):
    valence: float = 0
    arousal: float = 0
    dominance: float = 0


def update_affect(prior: Affect, cue: AffectCue, elapsed_s: float, baseline: Affect) -> Affect:
    if not math.isfinite(elapsed_s) or elapsed_s < 0:
        raise ValueError("elapsed time must be finite and nonnegative")
    weight = math.exp(-elapsed_s / 30)

    def step(value, target, delta, lower=0):
        result = min(1, max(lower, target + (value - target) * weight + delta))
        # Stop producing idle work once the remaining difference is imperceptible.
        if not delta and elapsed_s > 0 and abs(result - target) < 1e-7:
            return target
        return result

    return Affect(
        valence=step(prior.valence, baseline.valence, cue.valence, -1),
        arousal=step(prior.arousal, baseline.arousal, cue.arousal),
        dominance=step(prior.dominance, baseline.dominance, cue.dominance),
    )


class Attention(Record):
    track_id: Identifier | None = None
    x: float = Field(default=0, ge=-1, le=1)
    y: float = Field(default=0, ge=-1, le=1)


class CharacterState(Record):
    schema_version: SchemaVersion = 1
    character_id: Identifier
    session_id: Identifier
    run_id: Identifier
    turn_id: Identifier | None = None
    revision: int = Field(default=0, ge=0)
    status: Literal["idle", "proposed", "rejected"] = "idle"
    baseline: Affect
    mood: Affect
    affect: Affect
    expression: Expression = "idle"
    attention: Attention = Attention()
    tracks: tuple[Arrival, ...] = ()
    overflow: bool = False
    last_known_speaker: Identifier | None = None
    speaking: bool = False
    speaking_track: Identifier | None = None
    uncertain_utterance: bool = False
    paused: bool = False
    proactive: bool = False
    cooldown_s: float = 60
    stable_s: float = 2
    occupied_since: float | None = None
    greeted: bool = False
    next_greeting: float = 0
    updated_at: float = 0

    def workflow(self) -> dict:
        # Live attention and identity are never LangGraph checkpoint channels.
        return self.model_dump(
            include={
                "schema_version",
                "session_id",
                "character_id",
                "run_id",
                "turn_id",
                "revision",
                "status",
                "affect",
                "mood",
                "paused",
            }
        )

    def effective_audience(self, audience: Audience, event: Event) -> Audience:
        """Tracking can narrow permissions. It cannot verify a claimed identity."""
        uncertain = (
            self.overflow
            or (self.uncertain_utterance and event.type == "speech.final")
            or len(self.tracks) > len(audience.known_ids)
            or any(
                t.participant_id not in audience.known_ids or t.confidence < 0.6
                for t in self.tracks
            )
        )
        if self.speaking_track and not any(
            t.track_id == self.speaking_track and t.participant_id == audience.speaker_id
            for t in self.tracks
        ):
            uncertain = True
        if uncertain:
            return audience.model_copy(update={"unknown_present": True, "speaker_id": None})
        return audience


class Disposition(Record):
    affect: Affect
    mood: Affect
    paused: bool
    cooldown_remaining: float = Field(ge=0)

    @classmethod
    def snapshot(cls, state: CharacterState):
        return cls(
            affect=state.affect,
            mood=state.mood,
            paused=state.paused,
            cooldown_remaining=max(0, state.next_greeting - state.updated_at),
        )


def should_initiate(
    state: CharacterState, event: Event, now: float, *, introduction=False
) -> bool:
    return (
        event.type == "tick"
        and state.proactive
        and not state.greeted
        and not state.paused
        and not state.speaking
        and state.occupied_since is not None
        and state.attention.track_id is not None
        and now >= state.occupied_since + state.stable_s
        and (introduction or now >= state.next_greeting)
    )


def _focus(tracks: tuple[Arrival, ...], previous: Attention, speaker: str | None) -> Attention:
    # Small changes in confidence should not cause bouncing between targets.
    def score(track: Arrival):
        return (
            track.track_id == speaker,
            track.confidence
            + 0.15 * (track.track_id == previous.track_id)
            - 0.05 * abs(track.x),
        )

    target = max((t for t in tracks if t.confidence >= 0.6), key=score, default=None)
    if target is None:
        return Attention()

    def smooth(old, new):
        return old if abs(new - old) < 0.01 else old + 0.5 * (new - old)

    return Attention(
        track_id=target.track_id, x=smooth(previous.x, target.x), y=smooth(previous.y, target.y)
    )


def advance(
    state: CharacterState, event: Event, audience: Audience, now: float
) -> CharacterState:
    elapsed = now - state.updated_at
    payload = event.payload
    tracks = {t.track_id: t for t in state.tracks}
    overflow = state.overflow
    speaking, speaker = state.speaking, state.speaking_track
    uncertain = state.uncertain_utterance
    known, paused = state.last_known_speaker, state.paused
    since, greeted = state.occupied_since, state.greeted
    cue = AffectCue()
    expression = state.expression

    if isinstance(payload, Arrival):
        if existing := tracks.get(payload.track_id):
            # An anonymous or conflicting re-entry cannot inherit a binding.
            if (
                payload.participant_id != existing.participant_id
                or payload.participant_id not in audience.known_ids
            ):
                payload = payload.model_copy(update={"participant_id": None})
            tracks[payload.track_id] = payload
        elif len(tracks) >= 32:
            overflow = True
        else:
            if payload.participant_id not in audience.known_ids:
                payload = payload.model_copy(update={"participant_id": None})
            tracks[payload.track_id] = payload
            cue = AffectCue(arousal=0.18, dominance=-0.04)
            expression = "surprise"
    elif isinstance(payload, Position):
        if current := tracks.get(payload.track_id):
            tracks[payload.track_id] = current.model_copy(update=payload.model_dump())
    elif isinstance(payload, TrackRef):
        tracks.pop(payload.track_id, None)
        if speaker == payload.track_id or not tracks:
            uncertain = uncertain or speaking
            speaking, speaker = False, None
        expression = "curiosity" if tracks else "idle"
    elif isinstance(payload, SpeechStart):
        uncertain = uncertain or speaking or audience.unknown_present
        speaking, speaker = True, payload.track_id
        cue = AffectCue(arousal=0.10)
    elif event.type == "speech.ended":
        # Recognition failed, or the input was empty. No invented transcript.
        speaking, speaker, uncertain = False, None, False
        expression = "idle"
    elif isinstance(payload, TextInput):
        if event.type == "speech.final":
            uncertain = False
            speaking, speaker = False, None
        if payload.addressed:
            known = audience.speaker_id or known
            greeted = True
            expression = "thinking"
            cue = AffectCue(arousal=0.06)
    elif isinstance(payload, Control):
        paused = payload.command == "pause"
    elif isinstance(payload, Outcome):
        kept = payload.outcome == "promise.kept"
        cue = AffectCue(valence=0.18 if kept else -0.22, arousal=0.1)
        expression = "joy" if kept else "sadness"
    elif event.type == "tick":
        expression = "curiosity" if tracks else "idle"

    present = tuple(tracks.values())
    if speaking:
        # Once attribution is lost, later position updates cannot retroactively
        # establish who spoke. Only a final transcript closes this utterance.
        uncertain = uncertain or audience.unknown_present
        if speaker is not None:
            track = tracks.get(speaker)
            if not track or track.confidence < 0.6 or track.participant_id is None:
                uncertain = True
    attention = _focus(present, state.attention, speaker)
    if not present:
        since, greeted = None, False
    elif attention.track_id is None:
        since = None
    elif since is None:
        since = now
    # A slower, weaker response changes mood. Fast reactions settle towards it.
    slow = AffectCue(**{key: value * 0.1 for key, value in cue.model_dump().items()})
    mood = update_affect(state.mood, slow, elapsed / 10, state.baseline)
    affect = update_affect(state.affect, cue, elapsed, mood)
    return state.model_copy(
        update={
            "tracks": present,
            "overflow": overflow,
            "speaking": speaking,
            "speaking_track": speaker,
            "uncertain_utterance": uncertain,
            "last_known_speaker": known,
            "mood": mood,
            "affect": affect,
            "paused": paused,
            "attention": attention,
            "updated_at": now,
            "expression": "idle" if paused else "listening" if speaking else expression,
            "occupied_since": since,
            "greeted": greeted,
        }
    )


@dataclass
class TurnContext:
    """Request-local data only. LangGraph does not checkpoint runtime context."""

    event: Event
    audience: Audience
    character: CharacterState
    now: float
    reply: ReplyStream
    recent: tuple[str, ...] = ()
    window: DialogueWindow | None = None
    restricted_reply: bool = False
    arrival_name: str | None = None
    reaction: Reaction | None = None
    reacting: bool = False
    encounter: Encounter | None = None
    riddles: RiddleGame | None = None
    riddle_line: Line | None = None
    quest_stage: int | None = None
    introduction: str | None = None
    awaiting_match: bool = False
    defer_greeting: bool = False
    dialogue: tuple[tuple[str, str], ...] = ()
    proactive: bool = False
    listeners: int = 0
    buffered: bool = False
    valid: bool = False
    preempted: bool = False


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

"""Transient object attention, separate from people, identity and the audience."""

from typing import Literal

from pydantic import Field

from .contracts import Emotion, LookAt, Record, SpeechText

Label = Literal["cat", "dog", "knife", "book", "clock", "bottle", "cup", "bird"]
MIN_CONFIDENCE = 0.45


class Detection(Record):
    label: Label
    x: float = Field(ge=-1, le=1)
    y: float = Field(ge=-1, le=1)
    confidence: float = Field(ge=0, le=1)


class Reaction(Record):
    label: Label
    text: SpeechText
    emotion: Emotion = "curiosity"
    priority: int = Field(default=1, ge=1, le=10)
    cooldown_s: float = Field(default=60, ge=5, le=3600)
    # A fleeting sighting can trigger a complete line, even after gaze moves on.
    hold_s: float = Field(default=0, ge=0, le=15)
    single_frame_confidence: float | None = Field(default=None, ge=MIN_CONFIDENCE, le=1)


class ObjectFocus:
    """One target. Require two sightings unless a rule allows a confident first hit."""

    def __init__(self, rules):
        self.rules = {r.label: r for r in rules}
        self.cooldowns = {}
        self.next_line = 0
        self.clear()

    def clear(self):
        self.held = None
        self.target = None
        self.last = None
        self.gaze = None
        self.spoken = False

    def expire(self, now):
        if self.held and self.held[1] is not None and now > self.held[1]:
            self.held = None
        if self.last is not None and now - self.last > 1:
            self.target = self.last = self.gaze = None
            self.spoken = False

    def observe(self, objects, now):
        self.expire(now)
        best = max(
            (d for d in objects if d.confidence >= MIN_CONFIDENCE and d.label in self.rules),
            key=lambda d: (self.rules[d.label].priority, d.confidence),
            default=None,
        )
        if not best:
            return
        if self.target and best.label != self.target.label:
            self.clear()
        rule = self.rules[best.label]
        if self.target and now - self.last >= 0.1:
            base = self.gaze or self.target
            self.gaze = LookAt(x=(base.x + best.x) / 2, y=(base.y + best.y) / 2, active=True)
        elif rule.single_frame_confidence and best.confidence >= rule.single_frame_confidence:
            self.gaze = LookAt(x=best.x, y=best.y, active=True)
        self.target = best
        self.last = now
        if rule.hold_s and self.gaze and not self.spoken:
            self.held = (rule, now + rule.hold_s)

    def _ready(self, rule, now):
        return not self.spoken and now >= max(self.next_line, self.cooldowns.get(rule.label, 0))

    def update_speech(self, now, *, busy):
        """Count the grace period only when the conversation has room for the line."""
        if not self.held:
            return
        rule, deadline = self.held
        if busy and self._ready(rule, now):
            self.held = (rule, None)
        elif not busy and deadline is None:
            self.held = (rule, now + rule.hold_s)

    def pending(self, now):
        self.expire(now)
        if self.gaze:
            rule = self.rules[self.target.label]
        elif self.held:
            rule = self.held[0]
        else:
            return None
        if self._ready(rule, now):
            return rule

    def mark(self, rule, now):
        self.held = None
        self.spoken = bool(self.target and self.target.label == rule.label)
        self.next_line = now + 8
        self.cooldowns[rule.label] = now + rule.cooldown_s

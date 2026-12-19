"""Transient object attention, separate from people, identity and the audience."""

from typing import Literal

from pydantic import Field

from .contracts import Emotion, LookAt, Record, SpeechText

Label = Literal["cat", "dog", "knife", "book", "clock", "bottle", "cup", "bird"]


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


class ObjectFocus:
    """One target. Require two consistent sightings and coalesce small movements."""

    def __init__(self, rules):
        self.rules = {r.label: r for r in rules}
        self.cooldowns = {}
        self.next_line = 0
        self.clear()

    def clear(self):
        self.target = None
        self.last = None
        self.gaze = None
        self.spoken = False

    def expire(self, now):
        if self.last is not None and now - self.last > 1:
            self.clear()

    def observe(self, objects, now):
        self.expire(now)
        best = max(
            (d for d in objects if d.confidence >= 0.45 and d.label in self.rules),
            key=lambda d: (self.rules[d.label].priority, d.confidence),
            default=None,
        )
        if not best:
            return
        if not self.target or best.label != self.target.label:
            self.clear()
        elif now - self.last >= 0.1:
            base = self.gaze or self.target
            self.gaze = LookAt(x=(base.x + best.x) / 2, y=(base.y + best.y) / 2, active=True)
        self.target = best
        self.last = now

    def pending(self, now):
        self.expire(now)
        if (
            self.gaze
            and not self.spoken
            and now >= max(self.next_line, self.cooldowns.get(self.target.label, 0))
        ):
            return self.rules[self.target.label]

    def mark(self, rule, now):
        self.spoken = True
        self.next_line = now + 8
        self.cooldowns[rule.label] = now + rule.cooldown_s

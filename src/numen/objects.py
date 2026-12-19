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


class ObjectFocus:
    """One target. Require two consistent sightings and coalesce small movements."""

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
        if self.held and now > self.held[1]:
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
        if self.target and now - self.last >= 0.1:
            base = self.gaze or self.target
            self.gaze = LookAt(x=(base.x + best.x) / 2, y=(base.y + best.y) / 2, active=True)
        self.target = best
        self.last = now
        rule = self.rules[best.label]
        if rule.hold_s and self.gaze and not self.spoken:
            self.held = (rule, now + rule.hold_s)

    def pending(self, now):
        self.expire(now)
        if self.gaze:
            rule = self.rules[self.target.label]
        elif self.held:
            rule = self.held[0]
        else:
            return None
        if not self.spoken and now >= max(self.next_line, self.cooldowns.get(rule.label, 0)):
            return rule

    def mark(self, rule, now):
        self.held = None
        self.spoken = bool(self.target and self.target.label == rule.label)
        self.next_line = now + 8
        self.cooldowns[rule.label] = now + rule.cooldown_s

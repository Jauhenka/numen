"""Per-turn local diagnostics, without prompt, response or identity."""

from dataclasses import dataclass, field


@dataclass
class TurnTimings:
    ttft_ms: float | None = None
    segment_ms: list[float] = field(default_factory=list)

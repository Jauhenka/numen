"""Per-turn local diagnostics, without prompt, response or identity."""

from dataclasses import dataclass, field


@dataclass
class TurnTimings:
    ttft_ms: float | None = None
    segment_ms: list[float] = field(default_factory=list)


class Inspector:
    """Bounded operator view. Keep only allowlisted scalars, never event payloads."""

    def __init__(self):
        from collections import deque

        self.history = deque(maxlen=32)
        self.node = None
        self.recalled = 0

    def snapshot(self, runtime):
        state = runtime.state
        receipts = runtime.output.receipts
        return {
            "character": state.character_id,
            "revision": state.revision,
            "status": "paused" if state.paused else state.status,
            "expression": state.expression,
            "affect": state.affect.model_dump(),
            "tracks": len(state.tracks),
            "camera": runtime.camera_status,
            "memory": "off"
            if runtime.memory is None
            else "semantic"
            if runtime.memory.semantic
            else "lexical",
            "recalled": self.recalled,
            "node": self.node,
            "nodes": dict(runtime.last_node_ms),
            "ttft": runtime.timings.ttft_ms,
            "segments": len(runtime.timings.segment_ms),
            "delivery": receipts[-1].status if receipts else None,
            "events": list(reversed(self.history)),
        }

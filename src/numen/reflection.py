"""One bounded, evidence-based relationship update, with no model call."""

from uuid import NAMESPACE_URL, uuid5

from .contracts import Identifier, Record, SchemaVersion
from .memory import MemoryRecord, MemoryRepository, MemoryScope
from .state import Relationship


class ReflectionProposal(Record):
    schema_version: SchemaVersion = 1
    session_id: Identifier
    character_id: Identifier
    turn_id: Identifier
    source_event_id: Identifier


def consolidate(
    repo: MemoryRepository,
    scope: MemoryScope,
    proposal: ReflectionProposal,
    expected_revision: int,
) -> bool:
    """Caller holds the turn writer. Never take a subject, text or delta from a proposal."""
    if (proposal.session_id, proposal.character_id) != (scope.session_id, scope.character_id):
        return False
    receipt = repo.receipt(scope, proposal.source_event_id)
    if (
        receipt is None
        or receipt.turn_id != proposal.turn_id
        or receipt.state_revision != expected_revision
        or repo.latest(scope) != receipt
    ):
        return False
    source = repo.source(scope, proposal.source_event_id)
    if (
        not source
        or not source.usable_at(repo.clock())
        or source.provenance != "game"
        or source.kind != "observation"
        or source.text not in {"promise.kept", "promise.broken"}
        or len(source.subject_ids) != 1
        or source.visibility != f"private:{source.subject_ids[0]}"
    ):
        return False
    key = str(uuid5(NAMESPACE_URL, f"numen:{scope.thread_id}/{proposal.turn_id}/relationship"))
    if repo.source(scope, key):
        return False
    previous = repo.latest_relationship(scope, source.subject_ids[0])
    if previous and previous.observed_at > source.observed_at:
        return False
    prior = (
        previous.relationship
        if previous and previous.usable_at(repo.clock())
        else Relationship()
    )
    kept = source.text == "promise.kept"
    updated = Relationship(
        trust=min(1, max(-1, prior.trust + (0.1 if kept else -0.2))),
        affinity=prior.affinity,
        respect=min(1, max(0, prior.respect + (0.05 if kept else -0.1))),
        fear=prior.fear,
    )
    repo.record_reflection(
        MemoryRecord(
            session_id=scope.session_id,
            character_id=scope.character_id,
            subject_ids=source.subject_ids,
            source_event_id=key,
            source_ids=(source.source_event_id,),
            kind="relationship",
            text="Promise kept" if kept else "Promise broken",
            observed_at=source.observed_at,
            provenance="game",
            visibility=source.visibility,
            relationship=updated,
        )
    )
    return True

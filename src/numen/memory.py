"""SQLite domain store. Graph execution data lives in a separate SQLite file."""

import hashlib
import os
import sqlite3
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import AwareDatetime, Field, TypeAdapter, model_validator

from .contracts import (
    ActionEnvelope,
    DeliveryAck,
    Identifier,
    Record,
    SchemaVersion,
    TurnResult,
)
from .knowledge import words
from .policy import Audience, Policy, Visibility
from .state import Disposition, Relationship

_identifier = TypeAdapter(Identifier)


def _now() -> datetime:
    return datetime.now(UTC)


class MemoryScope(Record):
    session_id: Identifier
    character_id: Identifier
    subject_id: Identifier | None = None

    @property
    def thread_id(self) -> str:
        # Neither ID may contain a slash.
        return f"{self.session_id}/{self.character_id}"


class MemoryRecord(Record):
    schema_version: SchemaVersion = 1
    id: Identifier = Field(default_factory=lambda: str(uuid4()))
    session_id: Identifier
    character_id: Identifier
    subject_ids: tuple[Identifier, ...] = ()
    source_event_id: Identifier
    source_ids: tuple[Identifier, ...] = ()
    kind: Literal[
        "observation", "player_claim", "world_fact", "belief", "fiction", "relationship"
    ]
    text: str = Field(min_length=1, max_length=4096)
    observed_at: AwareDatetime
    confidence: float = Field(default=1, strict=True, ge=0, le=1)
    visibility: Visibility
    provenance: Literal["gm", "game", "player", "character"]
    expires_at: AwareDatetime | None = None
    relationship: Relationship | None = None

    def usable_at(self, now: datetime) -> bool:
        return self.confidence >= 0.8 and (self.expires_at is None or self.expires_at > now)

    @model_validator(mode="after")
    def check_origin(self) -> Self:
        if self.visibility.startswith("private:") and self.subject_ids != (
            self.visibility.removeprefix("private:"),
        ):
            raise ValueError("private record requires its sole owner")
        if self.kind in ("world_fact", "relationship") and self.provenance not in (
            "gm",
            "game",
        ):
            raise ValueError("authoritative changes require an organizer or game event")
        if (self.kind == "relationship") != (self.relationship is not None):
            raise ValueError("relationship snapshot required only for relationship events")
        if self.relationship and not self.visibility.startswith("private:"):
            raise ValueError("relationships are personal")
        return self


class MemoryRepository:
    """One local writer. Use as a context manager to close the connection."""

    def __init__(self, path: Path, *, clock: Callable[[], datetime] = _now):
        self.semantic = None
        self.path = path.resolve()
        self.checkpoint_path = self.path.with_name(self.path.name + ".checkpoints.sqlite")
        self.identity_path = self.path.with_name(self.path.name + ".identity.sqlite")
        self._attached = False
        self.clock = clock
        for file in (self.path, self.checkpoint_path):
            if not file.exists():
                file.touch(mode=0o600, exist_ok=False)
        self._db = sqlite3.connect(self.path, isolation_level=None, timeout=0)
        self._db.executescript("""
            PRAGMA secure_delete = ON;
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS embeddings(
                session TEXT, character TEXT, source TEXT, model TEXT, vector TEXT NOT NULL,
                PRIMARY KEY(session, character, source),
                FOREIGN KEY(session, character, source)
                  REFERENCES memories(session, character, source) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS memories(
                session TEXT, character TEXT, source TEXT, data TEXT NOT NULL,
                PRIMARY KEY(session, character, source)
            );
            CREATE TABLE IF NOT EXISTS turns(
                session TEXT, character TEXT, event_hash TEXT, revision INTEGER, result TEXT,
                PRIMARY KEY(session, character, event_hash),
                UNIQUE(session, character, revision)
            );
            CREATE TABLE IF NOT EXISTS dispositions(
                session TEXT, character TEXT, turn_id TEXT, data TEXT NOT NULL,
                PRIMARY KEY(session, character)
            );
            CREATE TABLE IF NOT EXISTS segments(
                session TEXT, character TEXT, event_hash TEXT, turn_id TEXT, action_id TEXT,
                sequence INTEGER, length INTEGER, ack TEXT,
                PRIMARY KEY(session, character, event_hash, sequence),
                UNIQUE(session, character, action_id)
            );
            CREATE TABLE IF NOT EXISTS maintenance(
                session_hash TEXT PRIMARY KEY, operation_id TEXT, provenance TEXT
            );
        """)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc):
        self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        # Reserve the writer before invoking the graph. A second process fails
        # fast rather than dispatching the same event from an outdated revision.
        if self._db.in_transaction:
            raise sqlite3.OperationalError("writer busy, retry after completion")
        self._db.execute("BEGIN IMMEDIATE")
        with self._db:
            yield

    def record(self, memory: MemoryRecord) -> None:
        if self._db.in_transaction:
            raise sqlite3.OperationalError(
                "memory writer busy with a turn, retry after completion"
            )
        with self.transaction():
            self._record(memory)

    def _record(self, memory: MemoryRecord) -> None:
        key = (memory.session_id, memory.character_id, memory.source_event_id)
        inserted = self._db.execute(
            """INSERT INTO memories VALUES(?,?,?,?)
               ON CONFLICT(session, character, source) DO NOTHING""",
            (*key, memory.model_dump_json()),
        )
        if not inserted.rowcount:
            row = self._db.execute(
                "SELECT data FROM memories WHERE session=? AND character=? AND source=?", key
            ).fetchone()
            existing = MemoryRecord.model_validate_json(row[0])
            if existing != memory.model_copy(update={"id": existing.id}):
                raise ValueError("conflicting memory for source event")

    async def recall(self, scope, query, audience, limit):
        if self.semantic is None:
            return self.retrieve(scope, query, audience, limit)
        candidates = self.retrieve(scope, query, audience, None)
        return await self.semantic.rank(self._db, query, candidates, limit)

    def retrieve(
        self, scope: MemoryScope, query: str, audience: Audience, limit: int | None
    ) -> list[MemoryRecord]:
        terms = words(query)
        now = self.clock()
        ranked = []
        relationship = None
        rows = self._db.execute(
            """SELECT data FROM memories WHERE session=? AND character=? ORDER BY rowid DESC""",
            (scope.session_id, scope.character_id),
        )
        for (data,) in rows:
            item = MemoryRecord.model_validate_json(data)
            if not Policy.allowed_visibility(audience, item.visibility):
                continue
            if item.subject_ids and (
                scope.subject_id != audience.speaker_id
                or scope.subject_id not in item.subject_ids
            ):
                continue
            if item.relationship:
                if relationship is None or item.observed_at > relationship.observed_at:
                    relationship = item
                continue
            if not item.usable_at(now):
                continue
            ranked.append((len(words(item.text) & terms), item.observed_at, item))
        if relationship and relationship.usable_at(now):
            ranked.append(
                (len(words(relationship.text) & terms), relationship.observed_at, relationship)
            )
        ranked.sort(key=lambda entry: entry[:2], reverse=True)
        return [item for _, _, item in ranked[: None if limit is None else max(0, limit)]]

    def latest(self, scope: MemoryScope) -> TurnResult | None:
        row = self._db.execute(
            "SELECT result FROM turns WHERE session=? AND character=? ORDER BY revision DESC LIMIT 1",
            (scope.session_id, scope.character_id),
        ).fetchone()
        return TurnResult.model_validate_json(row[0]) if row else None

    def receipt(self, scope: MemoryScope, event_id: str) -> TurnResult | None:
        row = self._db.execute(
            "SELECT result FROM turns WHERE session=? AND character=? AND event_hash=?",
            (
                scope.session_id,
                scope.character_id,
                hashlib.sha256(event_id.encode()).hexdigest(),
            ),
        ).fetchone()
        return TurnResult.model_validate_json(row[0]) if row else None

    def disposition(self, scope: MemoryScope) -> Disposition | None:
        row = self._db.execute(
            "SELECT data FROM dispositions WHERE session=? AND character=?",
            (scope.session_id, scope.character_id),
        ).fetchone()
        return Disposition.model_validate_json(row[0]) if row else None

    def interrupted(
        self, scope: MemoryScope, event_id: str, revision: int
    ) -> TurnResult | None:
        """No final turn receipt, but some output may already have been heard."""
        rows = self._db.execute(
            "SELECT turn_id, action_id FROM segments WHERE session=? AND character=? "
            "AND event_hash=? ORDER BY sequence",
            (
                scope.session_id,
                scope.character_id,
                hashlib.sha256(event_id.encode()).hexdigest(),
            ),
        ).fetchall()
        if rows:
            return TurnResult(
                turn_id=rows[0][0],
                status="idle",
                state_revision=revision,
                action_ids=tuple(row[1] for row in rows),
            )
        return None

    def _flush_delivery(self) -> None:
        # During generation ONLY delivery metadata has been written. Make it
        # durable before yielding control. Never commit draft character state.
        if self._db.in_transaction:
            version = self._db.execute("PRAGMA data_version").fetchone()
            self._db.commit()
            self._db.execute("BEGIN IMMEDIATE")
            if version != self._db.execute("PRAGMA data_version").fetchone():
                raise RuntimeError("concurrent database change")

    def propose(
        self, scope: MemoryScope, event_id: str, action: ActionEnvelope, *, streaming: bool
    ) -> None:
        self._db.execute(
            "INSERT INTO segments VALUES (?,?,?,?,?,?,?,NULL)",
            (
                scope.session_id,
                scope.character_id,
                hashlib.sha256(event_id.encode()).hexdigest(),
                action.turn_id,
                action.action_id,
                action.sequence,
                len(action.payload.text),
            ),
        )
        if streaming:
            self._flush_delivery()

    def acknowledge(self, scope: MemoryScope, receipt: DeliveryAck) -> None:
        self._db.execute(
            "UPDATE segments SET ack=? WHERE session=? AND character=? AND turn_id=? AND action_id=? "
            "AND (ack IS NULL OR json_extract(ack, '$.status')='segment.started')",
            (
                receipt.model_dump_json(),
                scope.session_id,
                scope.character_id,
                receipt.turn_id,
                receipt.action_id,
            ),
        )
        self._flush_delivery()

    def deliveries(self, scope: MemoryScope, turn_id: str) -> list[DeliveryAck]:
        rows = self._db.execute(
            "SELECT ack FROM segments WHERE session=? AND character=? AND turn_id=? "
            "AND ack IS NOT NULL ORDER BY sequence",
            (scope.session_id, scope.character_id, turn_id),
        )
        return [DeliveryAck.model_validate_json(row[0]) for row in rows]

    def source(self, scope: MemoryScope, source_id: str) -> MemoryRecord | None:
        row = self._db.execute(
            "SELECT data FROM memories WHERE session=? AND character=? AND source=?",
            (scope.session_id, scope.character_id, source_id),
        ).fetchone()
        return MemoryRecord.model_validate_json(row[0]) if row else None

    def latest_relationship(self, scope: MemoryScope, subject: str) -> MemoryRecord | None:
        row = self._db.execute(
            """
            SELECT data FROM memories WHERE session=? AND character=?
            AND json_extract(data,'$.kind')='relationship'
            AND json_extract(data,'$.visibility')=?
            ORDER BY julianday(json_extract(data,'$.observed_at')) DESC, rowid DESC LIMIT 1
        """,
            (scope.session_id, scope.character_id, f"private:{subject}"),
        ).fetchone()
        return MemoryRecord.model_validate_json(row[0]) if row else None

    def record_reflection(self, snapshot: MemoryRecord) -> None:
        if not self._db.in_transaction or not snapshot.relationship:
            raise RuntimeError("reflection requires a transaction and relationship")
        self._record(snapshot)

    def commit_turn(
        self,
        scope: MemoryScope,
        event_id: str,
        result: TurnResult,
        record: MemoryRecord | None,
        disposition: Disposition,
    ) -> None:
        if not self._db.in_transaction:
            raise RuntimeError("turn commit requires a transaction")
        if record:
            self._record(record)
        self._db.execute(
            "INSERT OR REPLACE INTO dispositions VALUES (?,?,?,?)",
            (
                scope.session_id,
                scope.character_id,
                result.turn_id,
                disposition.model_dump_json(),
            ),
        )
        self._db.execute(
            "INSERT INTO turns VALUES (?,?,?,?,?)",
            (
                scope.session_id,
                scope.character_id,
                hashlib.sha256(event_id.encode()).hexdigest(),
                result.state_revision,
                result.model_dump_json(),
            ),
        )

    def export(self, session_id: str) -> dict:
        """Organizer-only export, including restricted material."""
        session_id = _identifier.validate_python(session_id)
        revisions = self._db.execute(
            "SELECT character,max(revision) FROM turns WHERE session=? GROUP BY character",
            (session_id,),
        ).fetchall()
        records = self._db.execute(
            "SELECT data FROM memories WHERE session=? ORDER BY rowid", (session_id,)
        )
        return {
            "schema_version": 1,
            "session_id": session_id,
            "revisions": dict(revisions),
            "memories": [
                MemoryRecord.model_validate_json(r[0]).model_dump(mode="json") for r in records
            ],
        }

    def privacy_version(self, session_id: str) -> str | None:
        row = self._db.execute(
            "SELECT operation_id FROM maintenance WHERE session_hash=?",
            (hashlib.sha256(session_id.encode()).hexdigest(),),
        ).fetchone()
        return row[0] if row else None

    def _clear_threads(self, session_id: str, operation: str) -> None:
        # A person may have visited multiple characters. Clear the whole game's
        # execution history, including interrupted runs without domain receipts.
        with SqliteSaver.from_conn_string(str(self.checkpoint_path)) as saver:
            saver.setup()
            rows = saver.conn.execute(
                "SELECT thread_id FROM checkpoints UNION SELECT thread_id FROM writes"
            ).fetchall()
            for (thread_id,) in rows:
                if thread_id.startswith(session_id + "/"):
                    saver.delete_thread(thread_id)
        self.invalidate_session(session_id, operation)

    def invalidate_session(self, session_id: str, operation: str) -> None:
        # One non-player receipt per game invalidates active adapters' local buffers.
        self._db.execute(
            "INSERT OR REPLACE INTO maintenance VALUES (?,?,?)",
            (hashlib.sha256(session_id.encode()).hexdigest(), str(uuid4()), operation),
        )

    def identity_db(self) -> sqlite3.Connection:
        """Attach only for enrollment or cleanup. Never export the sidecar."""
        path = self.identity_path
        if not self._attached:
            try:
                path.touch(mode=0o600, exist_ok=False)
            except FileExistsError:
                pass
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600
        ):
            raise PermissionError("identity store requires a private owner-only file")
        if self._attached and self._identity_node != (info.st_dev, info.st_ino):
            raise PermissionError("identity file replaced")
        if not self._attached:
            self._identity_node = (info.st_dev, info.st_ino)
            self._db.execute("ATTACH DATABASE ? AS identity", (str(path),))
            self._db.execute("PRAGMA identity.secure_delete = ON")
            self._db.execute("""CREATE TABLE IF NOT EXISTS identity.enrollments(
                session TEXT, player TEXT, token TEXT, granted REAL, expires REAL,
                templates BLOB NOT NULL, PRIMARY KEY(session, player)
            )""")
            columns = self._db.execute("PRAGMA identity.table_info(enrollments)")
            fields = {row[1] for row in columns}
            if "arrival_name" not in fields:
                # Existing check-in consent never implies opt-in to live comparisons.
                self._db.execute(
                    "ALTER TABLE identity.enrollments ADD COLUMN arrival_name TEXT"
                )
            if "dialogue" not in fields:
                self._db.execute(
                    "ALTER TABLE identity.enrollments ADD COLUMN dialogue INTEGER NOT NULL DEFAULT 0"
                )
            self._db.execute("""CREATE TABLE IF NOT EXISTS identity.dialogue(
                session TEXT, character TEXT, token TEXT, source TEXT, role TEXT, text TEXT,
                UNIQUE(session, character, token, source)
            )""")
            self._db.execute("""CREATE TRIGGER IF NOT EXISTS identity.erase_dialogue
                AFTER DELETE ON enrollments BEGIN
                DELETE FROM dialogue WHERE session=old.session AND token=old.token;
                END""")
            self._db.execute("""CREATE TABLE IF NOT EXISTS identity.cast_profiles(
                session TEXT, character TEXT, token TEXT, profile TEXT NOT NULL, stage INTEGER NOT NULL,
                PRIMARY KEY(session, character, token)
            )""")
            self._db.execute("""CREATE TRIGGER IF NOT EXISTS identity.erase_cast
                AFTER DELETE ON enrollments BEGIN
                DELETE FROM cast_profiles WHERE session=old.session AND token=old.token;
                END""")
            self._attached = True
        return self._db

    def delete_subject(self, session_id: str, subject_id: str) -> None:
        session_id = _identifier.validate_python(session_id)
        subject_id = _identifier.validate_python(subject_id)
        with self.transaction():
            if self._attached or self.identity_path.exists():
                self.identity_db().execute(
                    "DELETE FROM identity.enrollments WHERE session=? AND player=?",
                    (session_id, subject_id),
                )
            self._clear_threads(session_id, "organizer.delete_subject")
            self._db.execute(
                """
                DELETE FROM memories WHERE session=? AND EXISTS (
                    SELECT 1 FROM json_each(memories.data, '$.subject_ids') WHERE value=?
                )""",
                (session_id, subject_id),
            )

    def reset(self, session_id: str) -> None:
        session_id = _identifier.validate_python(session_id)
        with self.transaction():
            if self._attached or self.identity_path.exists():
                self.identity_db().execute(
                    "DELETE FROM identity.enrollments WHERE session=?", (session_id,)
                )
            self._clear_threads(session_id, "organizer.reset")
            self._db.execute("DELETE FROM memories WHERE session=?", (session_id,))
            self._db.execute("DELETE FROM turns WHERE session=?", (session_id,))
            self._db.execute("DELETE FROM segments WHERE session=?", (session_id,))
            self._db.execute("DELETE FROM dispositions WHERE session=?", (session_id,))

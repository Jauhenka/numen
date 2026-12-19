"""Protected, game-local enrollment. Check-in and automatic arrival matching have distinct grants."""

import asyncio
import heapq
import json
import math
import sqlite3
from collections.abc import Callable
from contextlib import aclosing
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, StrictBool, field_validator

from .cast import YEAR_MINUTES, CastProfile, Encounter, PublicName
from .contracts import Identifier, Record, SchemaVersion
from .knowledge import words
from .memory import MemoryRepository

ArrivalName = Annotated[str, Field(max_length=32, pattern=r"^\p{L}+(-\p{L}+)?$")]


class ConsentRecord(Record):
    schema_version: SchemaVersion = 1
    session_id: Identifier
    player_id: Identifier
    purpose: Literal["game.face_check_in"] = "game.face_check_in"
    # An explicit additional grant for live matching and public spoken greetings.
    arrival_name: PublicName | None = None
    dialogue: StrictBool = False
    granted: StrictBool
    granted_at: AwareDatetime
    expires_at: AwareDatetime

    def require(self, session: str, player: str, now):
        if not (
            self.granted
            and self.session_id == session
            and self.player_id == player
            and self.granted_at <= now < self.expires_at
            and self.expires_at.timestamp() - self.granted_at.timestamp() <= YEAR_MINUTES * 60
        ):
            raise ValueError("active game and player consent required")


class Embedding(Record):
    """Media-local object. Never use as a graph, logging or wire payload."""

    track_id: Identifier
    at_s: float = Field(ge=0)
    values: tuple[float, ...] = Field(min_length=2, max_length=2048, repr=False, exclude=True)

    @field_validator("values")
    @classmethod
    def normalize(cls, values):
        norm = math.hypot(*values)
        if not norm or not math.isfinite(norm):
            raise ValueError("invalid sample")
        return tuple(x / norm for x in values)


class IdentityMatch(Record):
    schema_version: SchemaVersion = 1
    status: Literal["unknown", "ambiguous", "matched"] = "unknown"
    player_id: Identifier | None = None


class Matcher:
    """One controlled check-in at a time. Retain one opaque vote, never a probe."""

    def __init__(self, threshold: float = 0.55, margin: float = 0.1):
        if not (0 < threshold <= 1 and 0 < margin <= 1):
            raise ValueError("invalid match limits")
        self.threshold, self.margin = threshold, margin
        self.reset()

    def reset(self):
        self.previous = None
        self.last_time = None

    def compare(self, session, embedding, rows) -> IdentityMatch:
        previous, self.previous = self.previous, None
        stream = (session, embedding.track_id)
        if (
            self.last_time
            and self.last_time[0] == stream
            and embedding.at_s <= self.last_time[1]
        ):
            return IdentityMatch()
        self.last_time = (stream, embedding.at_s)
        probe = embedding.values
        scores = []
        for player, token, templates in rows:
            score = max(
                (math.sumprod(probe, v) for v in templates if len(v) == len(probe)), default=-1
            )
            scores.append((score, player, token))
        scores.sort(reverse=True)
        if not scores or scores[0][0] < self.threshold:
            return IdentityMatch()
        score, player, token = scores[0]
        if len(scores) > 1 and score - scores[1][0] < self.margin:
            return IdentityMatch(status="ambiguous")
        key = (session, embedding.track_id, token)
        self.previous = (key, embedding.at_s)
        if previous and previous[0] == key and 0.25 <= embedding.at_s - previous[1] <= 2:
            return IdentityMatch(status="matched", player_id=player)
        return IdentityMatch()


class IdentityStore:
    def __init__(self, repository: MemoryRepository, *, matcher: Matcher | None = None):
        self.repository = repository
        self.path = repository.identity_path
        self.matcher = matcher or Matcher()
        self.purge_expired()

    @property
    def db(self):
        return self.repository.identity_db()

    def purge_expired(self):
        now = self.repository.clock().timestamp()
        self.db.execute("DELETE FROM identity.enrollments WHERE expires<=?", (now,))
        return now

    def has_consent(self, session_id: str, player_id: str) -> bool:
        return self.enrollment_token(session_id, player_id) is not None

    def enrollment_token(self, session_id: str, player_id: str) -> str | None:
        now = self.purge_expired()
        row = self.db.execute(
            "SELECT token FROM identity.enrollments WHERE session=? AND player=? AND granted<=? AND expires>?",
            (session_id, player_id, now, now),
        ).fetchone()
        return row[0] if row else None

    def enroll(
        self,
        session_id: str,
        player_id: str,
        consent: ConsentRecord,
        templates: list[Embedding],
    ) -> None:
        with self.repository.transaction():
            self._enroll(session_id, player_id, consent, templates)

    def _enroll(self, session_id, player_id, consent, templates):
        if not isinstance(consent, ConsentRecord):
            raise TypeError("consent required")
        consent.require(session_id, player_id, self.repository.clock())
        if (
            not 1 <= len(templates) <= 8
            or len({(t.track_id, len(t.values)) for t in templates}) != 1
        ):
            raise ValueError("expected samples from one check-in")
        if consent.dialogue and not consent.arrival_name:
            raise ValueError("dialogue consent requires a public name")
        self.db.execute(
            "DELETE FROM identity.enrollments WHERE session=? AND player=?",
            (session_id, player_id),
        )
        self.db.execute(
            """INSERT INTO identity.enrollments
            (session,player,token,granted,expires,templates,arrival_name,dialogue)
            VALUES (?,?,?,?,?,?,?,?)""",
            (
                session_id,
                player_id,
                str(uuid4()),
                consent.granted_at.timestamp(),
                consent.expires_at.timestamp(),
                json.dumps([t.values for t in templates]).encode(),
                consent.arrival_name,
                consent.dialogue,
            ),
        )
        self.matcher.reset()

    def cast(self, session, character, token):
        now = self.repository.clock().timestamp()
        row = self.db.execute(
            """SELECT profile,stage FROM identity.cast_profiles
            JOIN identity.enrollments USING(session,token)
            WHERE session=? AND character=? AND token=? AND granted<=? AND expires>?""",
            (session, character, token, now, now),
        ).fetchone()
        if row:
            return Encounter(profile=CastProfile.model_validate_json(row[0]), stage=row[1])

    def advance_quest(self, session, character, token, stage):
        now = self.repository.clock().timestamp()
        self.db.execute(
            """UPDATE identity.cast_profiles SET stage=?
            WHERE session=? AND character=? AND token=? AND stage=? AND token IN
            (SELECT token FROM identity.enrollments WHERE session=? AND granted<=? AND expires>?)""",
            (stage, session, character, token, stage - 1, session, now, now),
        )

    def allows_dialogue(self, session, token):
        now = self.repository.clock().timestamp()
        return (
            self.db.execute(
                """SELECT 1 FROM identity.enrollments
            WHERE session=? AND token=? AND dialogue=1 AND granted<=? AND expires>?""",
                (session, token, now, now),
            ).fetchone()
            is not None
        )

    def append_line(self, session, character, token, source, role, text):
        # Test the grant in the same statement, including late delivery receipts.
        now = self.repository.clock().timestamp()
        self.db.execute(
            """INSERT OR IGNORE INTO identity.dialogue
            SELECT session,?,token,?,?,? FROM identity.enrollments
            WHERE session=? AND token=? AND dialogue=1 AND granted<=? AND expires>?""",
            (character, source, role, text, session, token, now, now),
        )

    def dialogue(self, session, character, token, limit=32, *, query=""):
        now = self.repository.clock().timestamp()
        rows = self.db.execute(
            """SELECT d.role,d.text FROM identity.dialogue d
            JOIN identity.enrollments e USING(session,token)
            WHERE d.session=? AND d.character=? AND d.token=? AND e.dialogue=1
            AND e.granted<=? AND e.expires>? ORDER BY d.rowid DESC LIMIT ?""",
            (session, character, token, now, now, -1 if query else limit),
        )
        # Include the newest exchange and retrieve older lines by the same
        # lexical overlap used for game memory. Keep the working set bounded.
        terms = words(query)
        ranked = heapq.nlargest(
            limit,
            (
                (i < 2, len(terms & words(text)), -i, role, text)
                for i, (role, text) in enumerate(rows)
            ),
        )
        return [(role, text) for _, _, _, role, text in reversed(ranked)]

    def recognize(self, session_id: str, embedding: Embedding) -> IdentityMatch:
        now = self.purge_expired()
        rows = self.db.execute(
            "SELECT player,token,templates FROM identity.enrollments WHERE session=? AND granted<=? AND expires>?",
            (session_id, now, now),
        )
        return self.matcher.compare(
            session_id, embedding, ((p, k, json.loads(blob)) for p, k, blob in rows)
        )

    def revoke(self, session_id: str, player_id: str) -> None:
        self.matcher.reset()
        self.repository.delete_subject(session_id, player_id)

    def end_session(self, session_id: str) -> None:
        self.matcher.reset()
        with self.repository.transaction():
            self.repository.invalidate_session(session_id, "organizer.end_identity")
            self.db.execute("DELETE FROM identity.enrollments WHERE session=?", (session_id,))


async def check_in(
    store: IdentityStore,
    session: str,
    player: str,
    samples,
    *,
    confirmed: bool,
    enrollment: ConsentRecord | None = None,
) -> IdentityMatch:
    """One attended ceremony. Never report another player's ID to the claimant."""

    repo = store.repository
    version = repo.privacy_version(session)
    initial = store.enrollment_token(session, player)

    def require_consent():
        if (
            version != repo.privacy_version(session)
            or store.enrollment_token(session, player) != initial
        ):
            raise ValueError("check-in superseded")
        if confirmed is not True:
            raise ValueError("explicit confirmation required")
        if enrollment is not None:
            enrollment.require(session, player, store.repository.clock())
        elif not initial:
            raise ValueError("no active enrollment")

    require_consent()
    templates = []
    store.matcher.reset()
    try:
        # A hardware factory checks the same grant on the event loop immediately
        # before extracting features. Synthetic vectors are already available.
        source = samples(require_consent) if callable(samples) else samples
        async with asyncio.timeout(15), aclosing(source) as stream:
            async for sample in stream:
                require_consent()
                if enrollment is not None:
                    templates.append(sample)
                    if len(templates) == 3:
                        with repo.transaction():
                            require_consent()
                            store._enroll(session, player, enrollment, templates)
                        return IdentityMatch()
                else:
                    match = store.recognize(session, sample)
                    if match.player_id is not None:
                        return match if match.player_id == player else IdentityMatch()
                    if match.status == "ambiguous":
                        return match
    finally:
        store.matcher.reset()
    if enrollment is not None:
        raise ValueError("incomplete enrollment")
    return IdentityMatch()


class ArrivalMatcher:
    """Event-loop only. Opted-in roster frozen for one controlled-area run."""

    allow_empty = False

    def __init__(
        self,
        store: IdentityStore,
        session: str,
        *,
        confirmed: bool,
        notify: Callable[[str], None] | None = None,
    ):
        if confirmed is not True:
            raise ValueError("confirm a controlled, opted-in area before recognition")
        self.notify = notify
        self.store = store
        self.session = session
        self.matcher = Matcher()
        self.reset()
        self._roster = self._active()
        self._armed = True
        if not self._roster and not self.allow_empty:
            raise ValueError("no active arrival enrollment for this session")
        if len(set(self._roster.values())) != len(self._roster):
            raise ValueError("choose distinct public names for this session")

    def _active(self):
        now = self.store.repository.clock().timestamp()
        return dict(
            self.store.db.execute(
                """SELECT token,arrival_name FROM identity.enrollments
            WHERE session=? AND arrival_name IS NOT NULL AND granted<=? AND expires>?""",
                (self.session, now, now),
            )
        )

    def permitted(self) -> bool:
        if not self._armed:
            return False
        try:
            if self._active() == self._roster:
                return True
        except (OSError, sqlite3.Error):
            pass
        self.close()
        if self.notify:
            self.notify(
                "Arrival recognition OFF · check enrollment and permission before restarting."
            )
        return False

    def reset(self):
        self.matcher.reset()
        self._track = None
        self._token = None
        self._quest = None
        self._at = None

    def close(self):
        self.reset()
        self._armed = False
        self._roster.clear()

    def observe(self, sample: Embedding):
        if not self.permitted():
            return
        rows = self.store.db.execute(
            """SELECT token,templates FROM identity.enrollments
            WHERE session=? AND arrival_name IS NOT NULL""",
            (self.session,),
        )
        # The opaque enrollment token is sufficient. No player ID reaches the character.
        match = self.matcher.compare(
            self.session,
            sample,
            ((token, token, json.loads(blob)) for token, blob in rows if token in self._roster),
        )
        if self.notify and match.player_id and match.player_id != self._token:
            self.notify("Arrival matched · public greeting subject to cooldown.")
        self._track = sample.track_id
        self._token = match.player_id
        self._at = sample.at_s
        return match

    def encounter(self, character, now):
        if self.name(now):
            return self.store.cast(self.session, character, self._token)

    def expect_stage(self, action, stage, revoked):
        self._quest = (action.action_id, self._token, stage, revoked)

    def acknowledge_stage(self, ack, character, now):
        if (
            not self._quest
            or ack.action_id != self._quest[0]
            or ack.status == "segment.started"
        ):
            return
        _, token, stage, revoked = self._quest
        self._quest = None
        if (
            ack.status == "segment.completed"
            and not revoked.is_set()
            and self.name(now)
            and token == self._token
        ):
            self.store.advance_quest(self.session, character, token, stage)

    def visit(self, now: float) -> tuple[str, str] | None:
        name = self.name(now)
        return (self._track, name) if name else None

    def name(self, now: float) -> str | None:
        if self._at is None or not self.permitted():
            return None
        if not 0 <= now - self._at <= 1.25:
            self.reset()
            return None
        return self._roster.get(self._token)


class SessionFaces:
    """Opted-in solo visitors. Only public names leave this in-memory matcher."""

    def __init__(
        self, session: str, *, confirmed: bool, notify: Callable[[str], None] | None = None
    ):
        if confirmed is not True:
            raise ValueError("confirm consent for session face matching")
        self.session = session
        self.matcher = Matcher()
        self.notify = notify
        self._armed = True
        self._names = {}
        self._templates = {}
        self.reset()

    def permitted(self):
        return self._armed

    def reset(self):
        self.matcher.reset()
        self._samples = []
        self._visit = None
        self._visit_id = None

    def close(self):
        self._armed = False
        self.reset()
        self._names.clear()
        self._templates.clear()

    def observe(self, sample: Embedding):
        if not self._armed:
            return
        if self._samples:
            last = self._samples[-1]
            if (
                last.track_id != sample.track_id
                or not 0.25 <= sample.at_s - last.at_s <= 2
                or any(
                    len(old.values) != len(sample.values)
                    or math.sumprod(old.values, sample.values) < self.matcher.threshold
                    for old in self._samples
                )
            ):
                self.reset()
        if not self._samples:
            self._visit_id = str(uuid4())
        self._samples = [*self._samples[-2:], sample]
        match = self.matcher.compare(
            self.session,
            sample,
            ((key, key, values) for key, values in self._templates.items()),
        )
        if match.status == "ambiguous":
            self.reset()
            return
        if match.player_id is not None:
            self._visit = (self._visit_id, self._names[match.player_id])
        elif len(self._samples) >= 2 and self.matcher.previous is None:
            self._visit = (self._visit_id, "")
        else:
            self._visit = None

    def visit(self, now):
        if self._samples and not 0 <= now - self._samples[-1].at_s <= 1.25:
            self.reset()
        return self._visit

    def remember(self, visit, key, name, now):
        if not visit or self.visit(now) != visit:
            if self.notify:
                self.notify(
                    "Лицо не запомнено. Для узнавания представьтесь в кадре по одному после приветствия."
                )
            return False
        if visit[1] or key in self._templates:
            return False
        self._names[key] = name
        self._templates[key] = tuple(s.values for s in self._samples)
        # Re-evaluate the two most recent samples against the new roster.
        samples = self._samples[-2:]
        self.reset()
        for sample in samples:
            self.observe(sample)
        if self.notify:
            self.notify("Зеркало запомнило лицо до отключения камеры.")
        return True

"""Controlled solo introductions. Raw probes never go to the dialogue model."""

import asyncio
import math
import re
import sqlite3
from datetime import timedelta
from uuid import uuid4

from pydantic import TypeAdapter

from .cast import YEAR_MINUTES, duration
from .identity import ArrivalMatcher, ArrivalName, ConsentRecord

_NAME = TypeAdapter(ArrivalName)
_PREFIX = re.compile(
    r"^(?:(?:меня зовут|зови меня|мо[её] имя|я|my name is|call me|i am|i['’]m)\s*[,—:–-]?\s+)?(\S+)$",
    re.IGNORECASE,
)
_NON_NAMES = """
нет да не отказ отказываюсь аноним анонимно гость никто неизвестно привет здравствуй
здравствуйте пока хорошо спасибо пожалуйста ладно конечно может кажется как что кто имя
зачем почему куда здесь там ответ оракул друг пришёл пришел пришла знаю хочу готов
согласен согласна подожди стоп забыл забыла забудь молчу молчание ничего потом меня тебя я
ты он она yes no nope anonymous guest nobody hello hi hey okay ok please thanks thank
goodbye stop skip decline never why what who where how maybe later unknown name i me you
forget нетушки пас отстань прекрати тишина отказался нельзя забудьте молчать позже
незнакомец неважно приветствую ну ага угу это давай слушаю безымянный none nah negative
pass secret private refuse whatever cancel quiet silence sorry nevermind
"""
_OTHER = frozenset(_NON_NAMES.split())


def parse_name(answer: str) -> str | None:
    match = _PREFIX.fullmatch(answer.strip().rstrip(".!").strip())
    if not match:
        return None
    word = match[1]
    if len(word) < 2 or word.casefold() in _OTHER:
        return None
    try:
        return _NAME.validate_python(word.title())
    except ValueError:
        return None


class Introductions(ArrivalMatcher):
    """An empty game can accept the first player after a delivered invitation."""

    allow_empty = True

    def __init__(self, *args, minutes=YEAR_MINUTES, **kwargs):
        if not 1 <= minutes <= YEAR_MINUTES:
            raise ValueError("choose 1–525600 minutes")
        super().__init__(*args, **kwargs)
        self.minutes = minutes
        self.version = self.store.repository.privacy_version(self.session)
        self._next_expiry = self.next_expiry()

    def next_expiry(self):
        return self.store.db.execute(
            "SELECT min(expires) FROM identity.enrollments WHERE session=?", (self.session,)
        ).fetchone()[0]

    def expire(self):
        if (
            self._next_expiry is None
            or self.store.repository.clock().timestamp() < self._next_expiry
        ):
            return
        try:
            self.store.purge_expired()
            self._next_expiry = self.next_expiry()
        except (OSError, sqlite3.Error):
            self.close()
            return
        self.permitted()

    def permitted(self):
        if self._armed and self.version != self.store.repository.privacy_version(self.session):
            self.close()
            if self.notify:
                self.notify("Arrival recognition OFF · game permissions changed.")
        return super().permitted()

    def reset(self):
        super().reset()
        self.unknown_votes = 0
        self.invitation = None
        self.pending = {}
        if getattr(self, "capture", None) is not None:
            self.capture.set()
        self.capture = None
        self.samples = []

    def observe(self, sample):
        continuous = self._track == sample.track_id and 0.25 <= sample.at_s - self._at <= 2
        if not continuous:
            self.reset()
        match = super().observe(sample)
        if match and match.status == "unknown" and self.matcher.previous is None:
            self.unknown_votes = self.unknown_votes + 1 if continuous else 1
        else:
            self.unknown_votes = 0

        if self.capture and not self.capture.is_set():
            if not self.unknown_votes or any(
                len(s.values) != len(sample.values)
                or math.sumprod(s.values, sample.values) < self.matcher.threshold
                for s in self.samples
            ):
                self.reset()
            else:
                self.samples.append(sample)
                if len(self.samples) == 3:
                    self.capture.set()
        if not self.unknown_votes:
            self.invitation = None

    def visit(self, now):
        known = super().visit(now)
        if known:
            return known
        if self.unknown_votes >= 2 and self._track:
            return (self._track, "")
        return None

    def question(self, language):
        if language == "ru":
            return (
                f"Как твоё имя? Назови его, и я запомню твоё лицо и наши слова на {duration(self.minutes, 'ru')}, "
                "но не дольше игры. Можешь остаться без имени."
            )
        return (
            f"What is your name? Tell me and I will remember your face and our words for {duration(self.minutes)}, "
            "or until the game ends. You may stay anonymous."
        )

    def token(self):
        return (
            self._token
            if self._token and self.store.allows_dialogue(self.session, self._token)
            else None
        )

    def sending(self, action, visit, revoked):
        self.pending[action.action_id] = (visit, action.payload.text, self.token(), revoked)

    def delivered(self, ack, now, character):
        item = self.pending.get(ack.action_id)
        if not item or ack.status == "segment.started":
            return
        del self.pending[ack.action_id]
        visit, text, token, revoked = item
        if self.visit(now) != visit:
            return
        if not visit[1]:
            if ack.status == "segment.completed" and not revoked.is_set():
                self.invitation = (visit, now + 30, text)
        elif token and token == self.token() and ack.delivered_end:
            self.store.append_line(
                self.session,
                character,
                token,
                ack.action_id,
                "character",
                text[: ack.delivered_end],
            )

    async def answer(self, text, clock, current, character, language):
        invitation, self.invitation = self.invitation, None
        if not invitation:
            return None
        visit, deadline, question = invitation
        if clock() > deadline or self.visit(clock()) != visit or not current():
            return None
        name = parse_name(text)
        anonymous = (
            "Можешь остаться без имени. О чём ты хочешь спросить?"
            if language == "ru"
            else "You may remain anonymous. What do you ask?"
        )
        if not name or name.casefold() in {n.casefold() for n in self._roster.values()}:
            return anonymous, None
        # Discard pre-consent probes. Collect only the next three on this same solo track.
        capture = self.capture = asyncio.Event()
        try:
            async with asyncio.timeout(5):
                await capture.wait()
            if (
                self.capture is not capture
                or len(self.samples) != 3
                or not current()
                or self.visit(clock()) != visit
            ):
                return anonymous, None
            repo = self.store.repository
            player = "visitor-" + str(uuid4())
            now = repo.clock()
            grant = ConsentRecord(
                session_id=self.session,
                player_id=player,
                granted=True,
                granted_at=now,
                expires_at=now + timedelta(minutes=self.minutes),
                arrival_name=name,
                dialogue=True,
            )
            with repo.transaction():
                if not self.permitted():
                    return anonymous, None
                self.store._enroll(self.session, player, grant, self.samples)
                token = self.store.enrollment_token(self.session, player)
                self.store.append_line(
                    self.session, character, token, "invitation", "character", question
                )
            self._next_expiry = self.next_expiry()
            self._roster[token] = name
            self._token = token
            self.unknown_votes = 0
            # Prime the next vote with the final confirmed sample.
            self.matcher.reset()
            self.matcher.compare(
                self.session,
                self.samples[-1],
                [(token, token, [s.values for s in self.samples])],
            )
            if self.notify:
                self.notify(f"Introduction saved · revoke using --player {player}")
            welcome = (
                f"Я запомню тебя, {name}. О чём ты хочешь спросить?"
                if language == "ru"
                else f"I will remember you, {name}. What do you ask?"
            )
            return welcome, (self._track, name)
        except TimeoutError:
            return anonymous, None
        finally:
            self.capture = None
            self.samples.clear()

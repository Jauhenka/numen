"""Organizer-authored public encounters. No authority over private game lore."""

import json
import math
import re
from datetime import timedelta
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, field_validator

from .contracts import Identifier, Record

YEAR_MINUTES = 365 * 24 * 60
PublicName = Annotated[str, Field(max_length=32, pattern=r"^\p{L}+([ -]\p{L}+)*$")]
Phrase = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\p{C}<>]*$"
    ),
]


def duration(minutes, language="en"):
    if minutes == YEAR_MINUTES:
        return "один год" if language == "ru" else "one year"
    return f"{minutes} минут" if language == "ru" else f"{minutes} minutes"


def normalized(value):
    return " ".join(re.findall(r"\w+", value.casefold().replace("ё", "е")))


class Quest(Record):
    question: Phrase
    answers: tuple[Phrase, ...] = Field(min_length=1, max_length=10)
    reward: Phrase

    @field_validator("answers")
    @classmethod
    def check_answers(cls, values):
        if not all(normalized(v) for v in values):
            raise ValueError("empty answer")
        return values


_GREETINGS = {
    "love": (
        "{name}, свет мой! Как долго я ждал тебя.",
        "My dear {name}, how I have missed you!",
        "joy",
    ),
    "hate": (
        "{name}! Ненавижу тебя! Даже видеть твоё отражение не желаю.",
        "I despise you, {name}. Even your reflection offends me.",
        "anger",
    ),
    "fear": (
        "{name}… Не подходи ближе! Я боюсь тебя.",
        "{name}… Stay back! I fear you.",
        "fear",
    ),
    "neutral": ("Здравствуй, {name}.", "Greetings, {name}.", "curiosity"),
}


class CastProfile(Record):
    name: PublicName
    character: Identifier = "oracle"
    relation: Literal["neutral", "love", "fear", "hate"] = "neutral"
    background: Annotated[str, Field(max_length=600, pattern=r"^[^\p{C}<>]*$")] = ""
    greeting: Phrase | None = None
    quest: Quest | None = None

    @field_validator("greeting")
    @classmethod
    def valid_template(cls, value):
        if value and value.count("{name}") != 1:
            raise ValueError("include {name} once in a custom greeting")
        return value


class Encounter(Record):
    profile: CastProfile
    stage: Literal[0, 1, 2]

    def line(self, language, text=None):
        """Return authored text, expression and stage to commit on full delivery."""
        ru = language == "ru"
        profile, quest = self.profile, self.profile.quest
        if text is None:
            russian, english, emotion = _GREETINGS[profile.relation]
            greeting = (profile.greeting or (russian if ru else english)).replace(
                "{name}", profile.name
            )
            if quest and self.stage < 2:
                return greeting + " " + quest.question, emotion, 1
            return greeting, emotion, None
        if not quest:
            return None
        answer = normalized(text)
        if answer in {"загадка", "повтори загадку", "riddle", "repeat the riddle"}:
            if self.stage == 2:
                return (
                    ("Загадка уже разгадана." if ru else "You already solved it."),
                    "joy",
                    None,
                )
            return quest.question, "curiosity", 1
        if self.stage != 1:
            return None
        candidate = re.sub(r"^(?:мой ответ|ответ|my answer is|answer) ", "", answer)
        accepted = {normalized(v) for v in quest.answers}
        if candidate in accepted or answer in accepted:
            return quest.reward, "joy", 2
        if candidate != answer:
            return ("Нет. Попробуй ещё." if ru else "No. Try again."), "curiosity", None
        return None


def import_photos(
    store, session, player, profile: CastProfile, photos, extract, *, confirmed, dialogue=False
):
    from .identity import ConsentRecord

    if confirmed is not True or not 1 <= len(photos) <= 8:
        raise ValueError("Confirm permission and select 1–8 photos.")
    repo = store.repository
    now = repo.clock()
    grant = ConsentRecord(
        session_id=session,
        player_id=player,
        granted=True,
        granted_at=now,
        expires_at=now + timedelta(minutes=YEAR_MINUTES),
        arrival_name=profile.name,
        dialogue=dialogue,
    )
    version = repo.privacy_version(session)
    samples = []
    threshold = store.matcher.threshold
    for photo in photos:
        sample = extract(photo)
        if any(
            len(sample.values) != len(old.values)
            or math.sumprod(sample.values, old.values) < threshold
            for old in samples
        ):
            raise ValueError("Faces disagree. Choose clearer photos of one person.")
        samples.append(sample)
    with repo.transaction():
        if version != repo.privacy_version(session):
            raise ValueError("Game permissions changed. Start again.")
        store.purge_expired()
        rows = store.db.execute(
            "SELECT player,arrival_name,templates FROM identity.enrollments WHERE session=?",
            (session,),
        )
        for existing, name, blob in rows:
            if existing == player or (name and name.casefold() == profile.name.casefold()):
                raise ValueError("That ID or game name is already enrolled.")
            if name and any(
                len(t) == len(s.values) and math.sumprod(t, s.values) >= threshold
                for t in json.loads(blob)
                for s in samples
            ):
                raise ValueError("Possible duplicate face. Check the existing enrollment.")
        store._enroll(session, player, grant, samples)
        token = store.enrollment_token(session, player)
        store.db.execute(
            "INSERT INTO identity.cast_profiles VALUES (?,?,?,?,0)",
            (session, profile.character, token, profile.model_dump_json()),
        )
    return grant.expires_at

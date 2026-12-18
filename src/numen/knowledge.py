"""Deterministic pack-local lexical retrieval."""

import re
from dataclasses import dataclass
from textwrap import wrap

from .config import CharacterDefinition
from .policy import Audience, Policy


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


@dataclass(frozen=True)
class LoreChunk:
    character_id: str
    source_id: str
    visibility: str
    text: str


class KnowledgeIndex:
    def __init__(self, character: CharacterDefinition):
        self._chunks = [
            LoreChunk(character.id, f"{source.path}#{number}", source.access, fragment)
            for source in character.knowledge.sources
            for number, fragment in enumerate(wrap(source._text, width=768), 1)
        ]

    def search(
        self, character_id: str, query: str, audience: Audience, limit: int
    ) -> list[LoreChunk]:
        terms = words(query)
        ranked = []
        for chunk in self._chunks:
            if chunk.character_id != character_id or not Policy.allowed_visibility(
                audience, chunk.visibility
            ):
                continue
            matches = len(terms & words(chunk.text))
            if matches:
                ranked.append((matches, chunk))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].source_id))
        return [chunk for _, chunk in ranked[: max(0, limit)]]

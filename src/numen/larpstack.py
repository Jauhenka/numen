"""Reviewed LarpStack Markdown snapshots, scoped to a single Numen character."""

import hashlib
import json
import math
import re
from pathlib import Path
from textwrap import wrap

from pydantic import Field

from .contracts import Identifier, Record
from .knowledge import LoreChunk
from .policy import Audience, Policy, Visibility
from .semantic import SemanticSearch

ANCHOR = re.compile(r"^<!-- id:([a-z][a-z0-9_-]*) -->$", re.MULTILINE)


class Document(Record):
    sha256: str = Field(pattern="^[0-9a-f]{64}$")
    sections: dict[str, Visibility]


class AccessPlan(Record):
    character: Identifier
    files: dict[str, Document]


def _read(path: Path):
    text = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    parts = ANCHOR.split(text)
    if len(parts) == 1:
        return digest, {"": text}
    sections = dict(zip(parts[1::2], parts[2::2], strict=True))
    if len(sections) != len(parts) // 2:
        raise ValueError(f"duplicate LarpStack anchor in {path.name}")
    return digest, sections


def plan(game: Path, character: str) -> AccessPlan:
    files = {}
    for path in sorted(game.rglob("*.md")):
        if path.is_symlink() or not path.is_file():
            continue
        digest, sections = _read(path)
        files[path.relative_to(game).as_posix()] = Document(
            sha256=digest, sections=dict.fromkeys(sections, "gm_only")
        )
    if not files:
        raise ValueError("no LarpStack Markdown found")
    return AccessPlan(character=character, files=files)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate LarpStack access key")
    return result


def load_chunks(game: Path, access: Path, character: str) -> list[LoreChunk]:
    grants = AccessPlan.model_validate(
        json.loads(access.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    )
    if grants.character != character:
        raise ValueError("LarpStack access belongs to another character")
    root = game.resolve(strict=True)
    chunks = []
    for name, doc in grants.files.items():
        if all(label == "gm_only" for label in doc.sections.values()):
            continue
        path = root / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or path.suffix != ".md"
            or path.resolve(strict=True) != path
            or not path.is_file()
        ):
            raise ValueError("invalid LarpStack source")
        digest, sections = _read(path)
        if digest != doc.sha256 or doc.sections.keys() - sections.keys():
            raise ValueError(f"review changed LarpStack source: {name}")
        for key, visibility in doc.sections.items():
            if visibility == "gm_only":
                continue
            for fragment in wrap(sections[key], width=400):
                # Paths and anchor names can themselves contain spoilers.
                chunks.append(LoreChunk(character, f"game-{len(chunks)}", visibility, fragment))
    return chunks


class GameIndex:
    def __init__(self, chunks: list[LoreChunk], encoder: SemanticSearch):
        self.chunks = tuple(chunks)
        self.encoder = encoder
        self.vectors = {}
        self.model = None

    async def prepare(self, character: str, audience: Audience):
        allowed = [
            chunk
            for chunk in self.chunks
            if chunk.character_id == character
            and Policy.allowed_visibility(audience, chunk.visibility)
        ]
        missing = [chunk for chunk in allowed if chunk not in self.vectors]
        for start in range(0, len(missing), 8):
            batch = missing[start : start + 8]
            vectors = await self._encode(["passage: " + chunk.text for chunk in batch])
            self.vectors.update(zip(batch, vectors, strict=True))
        return allowed

    async def _encode(self, texts):
        model, vectors = await self.encoder.encode(texts)
        if self.model is not None and self.model != model:
            raise RuntimeError("LarpStack embedding model changed")
        self.model = model
        return vectors

    async def search(self, character: str, query: str, audience: Audience, limit: int):
        allowed = await self.prepare(character, audience)
        if not allowed:
            return []
        (target,) = await self._encode(["query: " + query[:400]])
        return sorted(
            allowed, key=lambda chunk: math.sumprod(target, self.vectors[chunk]), reverse=True
        )[: max(0, limit)]

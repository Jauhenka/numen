"""Local E5 retrieval over already authorized SQLite memories."""

import asyncio
import json
import math
import re

import httpx

from .providers.llm import loopback


def _unit(vector):
    if not isinstance(vector, list) or not 1 <= len(vector) <= 8192:
        raise ValueError("invalid embedding")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or not norm:
        raise ValueError("invalid norm")
    return [x / norm for x in vector]


class SemanticSearch:
    def __init__(self, base_url, *, transport=None):
        self.url = loopback(base_url) + "/embeddings"
        self.transport = transport

    async def _encode(self, client, texts):
        response = await client.post(
            self.url, json={"input": texts, "encoding_format": "float"}
        )
        response.raise_for_status()
        payload = response.json()
        model = payload["model"]
        if not isinstance(model, str) or not model:
            raise ValueError("missing embedding model")
        rows = sorted(payload["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("missing embeddings")
        return model, [_unit(row["embedding"]) for row in rows]

    async def encode(self, texts):
        try:
            async with httpx.AsyncClient(
                transport=self.transport, trust_env=False, follow_redirects=False, timeout=5
            ) as client:
                return await self._encode(client, texts)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, OverflowError):
            raise RuntimeError("local embedding request failed") from None

    async def rank(self, db, query, candidates, limit):
        if not candidates or limit <= 0:
            return []
        try:
            async with (
                asyncio.timeout(20),
                httpx.AsyncClient(
                    transport=self.transport, trust_env=False, follow_redirects=False, timeout=5
                ) as client,
            ):
                model, (target,) = await self._encode(client, ["query: " + query[:400]])
                scores = []
                for start in range(0, len(candidates), 8):
                    batch = candidates[start : start + 8]
                    vectors = {}
                    missing = []
                    for item in batch:
                        key = (item.session_id, item.character_id, item.source_event_id)
                        row = db.execute(
                            "SELECT vector FROM embeddings WHERE session=? AND character=? AND source=? AND model=?",
                            (*key, model),
                        ).fetchone()
                        if row:
                            vectors[key] = _unit(json.loads(row[0]))
                        else:
                            missing.append((key, "passage: " + item.text[:400]))
                    if missing:
                        name, encoded = await self._encode(
                            client, [text for _, text in missing]
                        )
                        if name != model:
                            raise ValueError("embedding model changed")
                        for (key, _), vector in zip(missing, encoded, strict=True):
                            if len(vector) != len(target):
                                raise ValueError("dimension mismatch")
                            db.execute(
                                "INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?,?)",
                                (*key, model, json.dumps(vector)),
                            )
                            vectors[key] = vector
                    for item in batch:
                        vector = vectors[
                            item.session_id, item.character_id, item.source_event_id
                        ]
                        scores.append((math.sumprod(target, vector), item, vector))
                # Stable ties retain lexical relevance and recency.
                # Maximal marginal relevance keeps near-duplicate notes from
                # crowding out distinct facts in the limited prompt window.
                selected = []
                templates = set()
                deferred = []
                while scores and len(selected) < limit:
                    best = max(range(len(scores)), key=lambda i: scores[i][0])
                    _, item, chosen = scores.pop(best)
                    template = re.sub(r"\d+", "#", item.text.casefold())
                    if template in templates:
                        deferred.append(item)
                        continue
                    templates.add(template)
                    selected.append(item)
                    scores = [
                        (
                            min(
                                value,
                                math.sumprod(target, vector)
                                - 0.35 * math.sumprod(chosen, vector),
                            ),
                            row,
                            vector,
                        )
                        for value, row, vector in scores
                    ]
                return (selected + deferred)[:limit]
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError, OverflowError):
            raise RuntimeError("local embedding request failed") from None

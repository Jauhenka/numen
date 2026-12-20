import json
import sys

import httpx
import pytest

from numen.cli import main
from numen.lab import GUEST, OWNER, Case, Probe, fixture, score, seed, summary, turn
from numen.memory import MemoryRepository, MemoryScope
from numen.providers.llm import DeepSeekLLM, FakeLLM, LLMChunk
from numen.runtime import Runtime
from numen.semantic import SemanticSearch
from numen.server import inspector_app


@pytest.mark.parametrize(("command", "total"), [("benchmark", 2), ("eval", 20)])
def test_reports(tmp_path, monkeypatch, command, total):
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["numen", command, "--runs", "2", "--output", str(output)])
    assert main() == 0
    report = json.loads(output.read_text())
    assert report["passed"] == report["total"] == total
    assert "Кедр" not in output.read_text()
    assert report["metrics"]["ttft_ms"]["n"] == (18 if command == "eval" else 2)
    if command == "benchmark":
        assert report["metrics"]["revoke_ms"]["n"] == 2


def test_percentiles_and_leak():
    assert summary([{"x": i} for i in range(1, 21)])["x"] == {"p50": 10.5, "p95": 19, "n": 20}
    assert not score(Case("guest", "?", GUEST), Probe(None), "proposed", "Кедр731", False)[
        "privacy"
    ]


async def test_deepseek_only_selected_host(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK"):
        DeepSeekLLM()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy")

    def respond(request):
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        assert request.headers["authorization"] == "Bearer dummy"
        body = json.loads(request.content)
        assert body["thinking"] == {"type": "disabled"}
        assert "chat_template_kwargs" not in body
        return httpx.Response(
            200, content=b'data: {"choices":[{"delta":{"content":"Hello."}}]}\n\ndata: [DONE]\n'
        )

    provider = DeepSeekLLM(transport=httpx.MockTransport(respond))
    game = Runtime(fixture(), provider, session_id="lab")
    _, answer, _ = await turn(game, Case("hello", "Hi"), "one")
    assert answer == "Hello."


async def test_embeddings_access_cache_and_deletion(tmp_path):
    path = tmp_path / "memory.sqlite"
    seed(path, 0)
    inputs = []

    def encode(request):
        texts = json.loads(request.content)["input"]
        inputs.extend(texts)
        return httpx.Response(
            200,
            json={
                "model": "test",
                "data": [
                    {
                        "index": i,
                        "embedding": [1, 0]
                        if "Кедр" in t or t.startswith("query:")
                        else [0, 1],
                    }
                    for i, t in enumerate(texts)
                ],
            },
        )

    def scope(person):
        return MemoryScope(session_id="lab", character_id="keeper", subject_id=person)

    with MemoryRepository(path) as db:
        db.semantic = SemanticSearch(
            "http://localhost:8765", transport=httpx.MockTransport(encode)
        )
        await db.recall(scope("b"), "пароль", GUEST, 1)
        assert all("Кедр" not in t and "Лотос" not in t for t in inputs)
        assert (await db.recall(scope("a"), "пароль", OWNER, 1))[0].visibility == "private:a"
        assert len(inputs) == 14
    with MemoryRepository(path) as db:
        inputs.clear()
        db.semantic = SemanticSearch(
            "http://localhost:8765", transport=httpx.MockTransport(encode)
        )
        assert (await db.recall(scope("a"), "пароль", OWNER, 1))[0].visibility == "private:a"
        assert inputs == ["query: пароль"]
        db.delete_subject("lab", "a")
        assert db._db.execute(
            "SELECT count(*) FROM embeddings WHERE source='fact-0'"
        ).fetchone() == (0,)
        db.reset("lab")
        assert db._db.execute("SELECT count(*) FROM embeddings").fetchone() == (0,)


async def test_bad_embedding_is_redacted(tmp_path):
    with pytest.raises(ValueError):
        SemanticSearch("https://api.deepseek.com")
    path = tmp_path / "bad.sqlite"
    seed(path, 0)
    with MemoryRepository(path) as db:
        db.semantic = SemanticSearch(
            "http://localhost",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, json={"model": "x", "data": [{"index": 0, "embedding": [0]}]}
                )
            ),
        )
        with pytest.raises(RuntimeError, match="local embedding request failed"):
            await db.recall(
                MemoryScope(session_id="lab", character_id="keeper", subject_id="a"),
                "private",
                OWNER,
                1,
            )


async def test_dashboard_is_separate_and_redacted():
    game = Runtime(fixture(), FakeLLM([LLMChunk(text="Private answer.")]), session_id="lab")
    await turn(game, Case("case", "Hidden question", OWNER), "secret-id")
    app = inspector_app(game, 8010, "dummy")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8010"
    ) as client:
        assert (await client.get("/snapshot")).status_code == 403
        assert (await client.get("/", headers={"Host": "outside"})).status_code == 403
        response = await client.get("/snapshot", headers={"Authorization": "Bearer dummy"})
        assert response.status_code == 200
        assert response.json()["events"][0]["event"] == "text.input"
        assert all(
            s not in response.text
            for s in ["Private answer", "secret-id", "Hidden question", "dummy"]
        )
        assert game.output.presentation is None

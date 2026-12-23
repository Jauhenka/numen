import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from numen.config import load_character
from numen.contracts import Event
from numen.larpstack import GameIndex, load_chunks, plan
from numen.policy import Audience
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime
from numen.semantic import SemanticSearch


@pytest.fixture
def game(tmp_path):
    root = tmp_path / "game"
    root.mkdir()
    (root / "past.md").write_text(
        "# Hidden title\n<!-- id:room -->\nLOBBY\n<!-- id:notice -->\n"
        "DEADLINE\n<!-- id:vote -->\nBALLOT\n<!-- id:gm -->\nSPOILER"
    )
    (root / "rules.md").write_text("PAUSE")
    access = tmp_path / "access.json"
    draft = plan(root, "oracle")
    access.write_text(draft.model_dump_json())
    assert not load_chunks(root, access, "oracle")
    draft.files["past.md"].sections.update(
        room="public", notice="private:mara", vote="faction:crew"
    )
    draft.files["rules.md"].sections[""] = "public"
    access.write_text(draft.model_dump_json())
    return root, access


def test_review_required(game):
    root, access = game
    with pytest.raises(ValueError, match="another character"):
        load_chunks(root, access, "radio_operator")
    (root / "past.md").write_text("SECRET")
    with pytest.raises(ValueError, match="review changed"):
        load_chunks(root, access, "oracle")


def test_no_escape_or_ambiguous_grants(game):
    root, access = game
    source = root / "rules.md"
    source.rename(root.parent / "outside.md")
    source.symlink_to(root.parent / "outside.md")
    with pytest.raises(ValueError, match="invalid LarpStack source"):
        load_chunks(root, access, "oracle")
    access.write_text('{"character":"oracle","character":"other","files":{}}')
    with pytest.raises(ValueError, match="duplicate"):
        load_chunks(root, access, "oracle")


async def test_filter_before_embedding_ranking_and_prompt(game):
    calls = []

    def embed(request):
        texts = json.loads(request.content)["input"]
        calls.extend(texts)
        rows = [
            {
                "index": i,
                "embedding": [1, 0]
                if "DEADLINE" in text or text.startswith("query:")
                else [0, 1],
            }
            for i, text in enumerate(texts)
        ]
        return httpx.Response(200, json={"model": "test", "data": rows})

    index = GameIndex(
        load_chunks(*game, "oracle"),
        SemanticSearch("http://localhost", transport=httpx.MockTransport(embed)),
    )
    mara = Audience(
        known_ids=("mara",),
        speaker_id="mara",
        unknown_present=False,
        verified_roles={"mara": ("crew",)},
    )
    crew = Audience(
        known_ids=("mara", "dev"),
        unknown_present=False,
        verified_roles={"mara": ("crew",), "dev": ("crew",)},
    )
    mixed = crew.model_copy(update={"verified_roles": mara.verified_roles})
    assert not await index.search("other", "when", mara, 4)
    assert not calls
    await index.prepare("oracle", Audience())
    assert len(calls) == 2 and "DEADLINE" not in str(calls) and "BALLOT" not in str(calls)
    best = await index.search("oracle", "when", mara, 1)
    assert best[0].text.strip() == "DEADLINE"
    character = load_character(Path(__file__).resolve().parents[2] / "characters/oracle")
    for audience, private, faction in [
        (mara, True, True),
        (crew, False, True),
        (mixed, False, False),
        (mara.model_copy(update={"unknown_present": True}), False, False),
    ]:
        llm = FakeLLM([LLMChunk(text="OK.")])
        async with Runtime.open(character, llm, session_id="test", game=index) as runtime:
            await runtime.handle(
                Event(
                    event_id="question",
                    session_id="test",
                    character_id="oracle",
                    observed_at=datetime.now(UTC),
                    type="text.input",
                    payload={"text": "when"},
                ),
                audience=audience,
            )
        prompt = str(llm.requests[0].messages)
        assert "LOBBY" in prompt and "PAUSE" in prompt
        assert ("DEADLINE" in prompt) == private
        assert ("BALLOT" in prompt) == faction
    assert sum(s.startswith("passage:") for s in calls) == 4
    assert "SPOILER" not in str(calls) and "Hidden title" not in str(calls)

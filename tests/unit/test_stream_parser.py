import pytest

from numen.output import SpeechParser
from numen.providers.llm import LLMChunk


def parse(*parts):
    parser = SpeechParser("voice")
    segments = [s for text in parts if text for s in parser.feed(LLMChunk(text=text))]
    return segments + parser.finish()


def test_split_directive_never_spoken():
    line = '<emotion="joy">Здравствуй!<emotion="root">Постой.'
    for cut in range(len(line) + 1):
        segments = parse(line[:cut], line[cut:])
        assert [(s.text, s.emotion) for s in segments] == [
            ("Здравствуй!", "joy"),
            ("Постой.", "neutral"),
        ]


def test_hidden_reasoning_and_command_markup_never_spoken():
    line = '<think>private. details!</think><tool>{"run":"bad"}</tool>Welcome.'
    assert [s.text for s in parse(*line)] == ["Welcome."]


@pytest.mark.parametrize(
    "bad", ["<think>secret", "Hello <emo", "<" + "a" * 129 + ">", "x\x1b", '{"action":"go"}']
)
def test_reject_unsafe_or_incomplete_stream(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_cap_long_phrases():
    segments = parse("word " * 150)
    assert all(len(s.text) <= 240 for s in segments)
    assert " ".join(s.text for s in segments) == ("word " * 150).strip()


async def test_coordinator_is_bounded_and_rejects_late_actions_and_bad_ranges():
    from numen.contracts import ActionEnvelope, DeliveryAck
    from numen.output import OutputCoordinator

    output = OutputCoordinator(capacity=1)
    turn = output.begin("r")
    action = ActionEnvelope(
        action_id="a",
        turn_id=turn,
        run_id="r",
        sequence=1,
        character_id="c",
        type="speech.segment",
        payload=parse("Hi.")[0],
    )
    await output.submit(action)
    late = action.model_copy(update={"action_id": "b", "sequence": 2})
    with pytest.raises(BufferError):
        await output.submit(late)
    assert output.pop() == action
    invalid = DeliveryAck(
        turn_id=turn, action_id="a", status="segment.cancelled", delivered_end=4
    )
    with pytest.raises(ValueError):
        await output.ack(invalid)
    await output.cancel(turn)
    await output.cancel(turn)
    await output.submit(late)
    assert output.pop().type == "speech.cancel"
    assert output.pop() is None


def test_arbitrary_typed_directive_fragments():
    parser = SpeechParser("voice")
    for part in ["s", "ad", "ness"]:
        assert not parser.feed(LLMChunk(directive=part))
    assert parser.feed(LLMChunk(text="Oh."))[0].emotion == "sadness"


def test_paragraph_breaks_between_sentences_never_reach_speech():
    assert [s.text for s in parse("Кто ты? ", "\n", "\nЯ слушаю.\r\n")] == [
        "Кто ты?",
        "Я слушаю.",
    ]
    with pytest.raises(ValueError):
        parse("unsafe\nline")

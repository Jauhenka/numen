"""Separate model-only and attended live checks. No image files or face logs."""

import asyncio
import os
from pathlib import Path

import pytest

ROOT = Path(os.getenv("NUMEN_VISION_MODELS", ".tools/vision"))


@pytest.mark.skipif(os.getenv("NUMEN_TEST_VISION") != "1", reason="local OpenCV Zoo models")
def test_local_models():
    import numpy as np

    from numen.providers.vision import OpenCV

    model = OpenCV(ROOT, matching=True)
    blank = np.zeros((320, 320, 3), np.uint8)
    assert not model.detect(blank)
    synthetic = np.array(
        [30, 30, 170, 170, 70, 90, 145, 90, 110, 120, 80, 150, 140, 150, 1], dtype=np.float32
    )
    vector = model.embed(blank, synthetic)
    assert len(vector) == 128 and np.isfinite(vector).all()


@pytest.mark.skipif(
    os.getenv("NUMEN_CAMERA_CONSENT") != "detection", reason="consenting participants only"
)
async def test_detection():
    from numen.providers.vision import Device

    counts = []
    async with asyncio.timeout(10):
        async for faces in Device(ROOT).frames():
            counts.append(len(faces))
            if len(counts) == 30:
                break
    print("frames", len(counts), "with a detection", sum(bool(n) for n in counts))
    assert len(counts) == 30 and any(counts)


@pytest.mark.skipif(
    os.getenv("NUMEN_CAMERA_CONSENT") != "solo-match", reason="one consenting participant only"
)
async def test_sole_participant_in_memory():
    from contextlib import aclosing

    from numen.identity import Matcher
    from numen.providers.vision import Device

    async with asyncio.timeout(14), aclosing(Device(ROOT).samples(lambda: None)) as source:
        first = await anext(source)
        matcher = Matcher()
        for _ in range(2):
            probe = await anext(source)
            result = matcher.compare("demo", probe, [("p", "temp", [first.values])])
        assert result.player_id == "p"


@pytest.mark.skipif(
    not os.getenv("NUMEN_CAT_IMAGE"), reason="local NanoDet model and cat fixture"
)
def test_local_cat():
    import cv2

    from numen.providers.objects import NanoDet

    model = NanoDet(ROOT)
    detections = model.detect(cv2.imread(os.environ["NUMEN_CAT_IMAGE"]))
    print(detections)
    assert any(d.label == "cat" and d.confidence >= 0.45 for d in detections)


@pytest.mark.skipif(os.getenv("NUMEN_TEST_VISION") != "1", reason="local OpenCV Zoo models")
def test_photo_reader_rejects_blank(tmp_path):
    import cv2
    import numpy as np

    from numen.providers.vision import OpenCV, read_photo

    path = tmp_path / "blank.png"
    assert cv2.imwrite(str(path), np.zeros((320, 320, 3), np.uint8))
    with pytest.raises(ValueError, match="exactly one"):
        read_photo(OpenCV(ROOT, matching=True), path)


@pytest.fixture(
    params=[
        "nanodet",
        pytest.param(
            "apple",
            marks=pytest.mark.skipif(
                os.getenv("NUMEN_TEST_APPLE_VISION") != "1", reason="local Apple Vision"
            ),
        ),
    ]
)
def cat_scene(request, character):
    from numen.config import load_character
    from numen.providers.objects import LocalObjects, NanoDet

    pack = load_character(Path(__file__).resolve().parents[2] / "characters" / character)
    if request.param == "nanodet":
        yield pack, NanoDet(ROOT)
        return
    detector = LocalObjects(ROOT, {rule.label for rule in pack.behavior.object_reactions})
    assert detector.apple and "cat" in detector.apple.labels
    yield pack, detector
    assert detector.apple, "Apple Vision fell back to NanoDet"


@pytest.mark.skipif(not os.getenv("NUMEN_CAT_IMAGE"), reason="local models and cat fixture")
@pytest.mark.parametrize(
    ("character", "emotion", "word"),
    [("oracle", "joy", "Кошка"), ("mirror", "fear", "разбивает зеркала")],
)
async def test_cat_frame_drives_character_without_camera(
    monkeypatch, character, emotion, word, cat_scene
):
    from types import SimpleNamespace

    import cv2

    from numen.presentation import Presentation
    from numen.providers.llm import FakeLLM
    from numen.providers.vision import Camera, Device
    from numen.runtime import Runtime

    frame = cv2.imread(os.environ["NUMEN_CAT_IMAGE"])
    capture = SimpleNamespace(
        isOpened=lambda: True, read=lambda: (True, frame), release=lambda: None
    )
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    pack, detector = cat_scene
    game = Runtime(pack, FakeLLM([]), session_id="fixture")
    screen = Presentation(game)
    device = Device(ROOT, detector=detector, on_objects=game.observe_objects)
    stop = asyncio.Event()
    watch = asyncio.create_task(
        game.watch_camera(Camera("fixture", character, device.frames()))
    )
    timer = asyncio.create_task(game.run_timer(stop, interval_s=0.2))
    try:
        async with asyncio.timeout(8):
            while True:
                await game.output.ready.wait()
                async for action in game.actions():
                    if action.type == "speech.segment":
                        assert screen.frame.gaze.active and not game.state.tracks
                        assert action.payload.emotion == emotion and word in action.payload.text
                        return
    finally:
        stop.set()
        await game.disable_camera()
        await asyncio.gather(timer, watch)


@pytest.mark.skipif(
    not os.getenv("NUMEN_CAT_IMAGE") or os.getenv("NUMEN_TEST_VOICE") != "1",
    reason="needs a local cat photo, object detector and Piper",
)
@pytest.mark.parametrize("character", ["mirror"])
async def test_brief_photo_of_cat_produces_complete_mirror_audio(cat_scene):
    import cv2
    import numpy as np

    from numen.contracts import Event
    from numen.providers.audio import FakeSink, Piper
    from numen.providers.llm import FakeLLM
    from numen.runtime import Runtime
    from numen.voice import VoiceSession

    pack, detector = cat_scene
    now = 1.0
    game = Runtime(pack, FakeLLM([]), session_id="photo", clock=lambda: now)
    game.camera_status = "active"
    image = cv2.imread(os.environ["NUMEN_CAT_IMAGE"])
    models = Path(os.getenv("NUMEN_AUDIO_MODELS", ".tools/voices"))
    tts = Piper(models / "vits-piper-ru_RU-dmitri-medium", speed=0.96)
    sink = FakeSink()
    async with asyncio.timeout(10), VoiceSession(game, None, tts, sink, vad=None) as voice:
        game.observe_objects(detector.detect(image))
        now += 0.4
        game.observe_objects(detector.detect(image))
        now += 1.2
        game.observe_objects([])
        await game.handle(
            Event(
                event_id="tick",
                session_id="photo",
                character_id="mirror",
                type="tick",
                payload={},
            )
        )
        await voice.flush()
        (clip,) = sink.played
        audio = np.frombuffer(clip.pcm, dtype="<i2")
        assert len(audio) > 3 * clip.sample_rate
        assert np.abs(audio).max() > 1000
        (ack,) = game.output.receipts
        assert ack.status == "segment.completed"
        assert ack.delivered_end == len(pack.behavior.object_reactions[0].text)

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

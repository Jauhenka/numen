"""Exercise both inference paths without native libraries or a camera."""

from unittest.mock import MagicMock, Mock

import pytest

from numen.objects import Detection
from numen.providers import apple_vision, objects


@pytest.fixture
def vision(monkeypatch):
    monkeypatch.setattr(objects.sys, "platform", "darwin")
    monkeypatch.setattr(apple_vision, "_supported_labels", lambda: {"cat", "dog"})
    recognize = Mock(return_value=[])
    monkeypatch.setattr(apple_vision, "_recognize", recognize)
    return recognize


@pytest.fixture
def nano(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr(objects, "NanoDet", constructor)
    return constructor


def frame(height=360, width=640):
    image = MagicMock(shape=(height, width, 3))
    image.__getitem__.return_value.shape = (min(height, width),) * 2 + (3,)
    return image


@pytest.mark.parametrize(
    ("height", "width", "top", "left", "x", "y"),
    [(360, 640, 0, 140, 0.28125, -0.5), (640, 360, 140, 0, 0.5, -0.28125)],
)
def test_center_recovers_weak_cat_in_full_frame_coordinates(
    vision, nano, height, width, top, left, x, y
):
    image = frame(height, width)
    vision.side_effect = [
        [("cat", 0.44, (0, 0, 1, 1))],
        [("cat", 0.45, (0.5, 0.5, 0.5, 0.5))],
    ]
    detector = objects.LocalObjects(None, {"cat"})
    assert detector.detect(image) == [Detection(label="cat", confidence=0.45, x=x, y=y)]
    image.__getitem__.assert_called_once_with((slice(top, top + 360), slice(left, left + 360)))
    nano.assert_not_called()


def test_mixed_pack_rechecks_only_missing_animals_and_keeps_props(vision, nano):
    detector = objects.LocalObjects(None, {"cat", "dog", "book"})
    center = (0, 0, 1, 1)
    vision.side_effect = [
        [("cat", 0.7, center), ("cat", 0.8, center)],
        [("cat", 0.99, center), ("dog", 0.9, center)],
    ]
    book = Detection(label="book", confidence=0.5, x=0, y=0)
    nano.return_value.detect.return_value = [book, book.model_copy(update={"label": "cat"})]
    assert detector.detect(frame()) == [
        Detection(label="cat", confidence=0.8, x=0, y=0),
        Detection(label="dog", confidence=0.9, x=0, y=0),
        book,
    ]


def test_no_recheck_after_hit_or_for_square_and_no_nano_override(vision, nano):
    detector = objects.LocalObjects(None, {"dog", "bird"})
    nano.return_value.detect.return_value = [Detection(label="dog", confidence=1, x=0, y=0)]
    vision.side_effect = [[("dog", 0.6, (0, 0, 1, 1))], []]
    assert detector.detect(frame()) == [Detection(label="dog", confidence=0.6, x=0, y=0)]
    assert detector.detect(frame(360, 360)) == []
    assert vision.call_count == 2


def test_apple_failure_switches_once_on_same_frame(vision, nano):
    image = frame()
    vision.side_effect = RuntimeError()
    cat = Detection(label="cat", confidence=0.7, x=0, y=0)
    nano.return_value.detect.return_value = [cat]
    detector = objects.LocalObjects(None, {"cat"})
    assert detector.detect(image) == [cat]
    nano.return_value.detect.assert_called_once_with(image)
    assert detector.detect(frame()) == [cat]
    vision.assert_called_once_with(image)
    nano.assert_called_once()


def test_prop_detector_failure_leaves_vision_running(vision, nano):
    vision.return_value = [("cat", 0.9, (0, 0, 1, 1))]
    nano.return_value.detect.side_effect = RuntimeError()
    detector = objects.LocalObjects(None, {"cat", "clock"})
    for _ in range(2):
        assert detector.detect(frame()) == [Detection(label="cat", confidence=0.9, x=0, y=0)]
    nano.return_value.detect.assert_called_once()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_missing_vision_uses_nano(monkeypatch, nano, platform):
    monkeypatch.setattr(objects.sys, "platform", platform)
    init = Mock(side_effect=ImportError())
    monkeypatch.setattr(objects, "AppleVision", init)
    dog = Detection(label="dog", confidence=0.7, x=0, y=0)
    nano.return_value.detect.return_value = [dog]
    assert objects.LocalObjects(None, {"dog"}).detect(frame()) == [dog]
    assert init.call_count == int(platform == "darwin")

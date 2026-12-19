"""Geometry only. No images, speaker assignment or biometric probes on the event bus."""

import math
from collections.abc import AsyncIterable, AsyncIterator
from contextlib import aclosing
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from pydantic import Field

from numen.contracts import Event, Record

if TYPE_CHECKING:
    from .objects import ObjectDetector


class VisionProvider(Protocol):
    def events(self) -> AsyncIterator[Event]: ...


class Face(Record):
    x: float = Field(ge=-1, le=1)
    y: float = Field(ge=-1, le=1)
    confidence: float = Field(ge=0, le=1)

    def distance(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)


class Camera:
    def __init__(self, session_id: str, character_id: str, frames: AsyncIterable[list[Face]]):
        self.session_id = session_id
        self.character_id = character_id
        self.frames = frames

    def _event(self, kind, track, face=None):
        payload = face.model_dump() if face else {}
        return Event(
            session_id=self.session_id,
            character_id=self.character_id,
            event_id=str(uuid4()),
            type=kind,
            payload=dict(track_id=track, **payload),
        )

    async def events(self) -> AsyncIterator[Event]:
        # Geometry continuity is for gaze only. Retire lost tracks immediately.
        previous = {}
        reported = {}
        async with aclosing(aiter(self.frames)) as source:
            async for faces in source:
                if len(faces) > 32:
                    raise OSError("camera capacity exceeded")
                current = {}
                for face in faces:
                    key = min(previous, key=lambda k: face.distance(previous[k]), default=None)
                    if key is None or face.distance(previous[key]) > 0.35:
                        key = str(uuid4())
                        reported[key] = face
                        yield self._event("presence.entered", key, face)
                    else:
                        del previous[key]
                        old = reported[key]
                        if face.distance(old) > 0.08 or (old.confidence < 0.6) != (
                            face.confidence < 0.6
                        ):
                            reported[key] = face
                            yield self._event("attention.changed", key, face)
                    current[key] = face
                for key in previous:
                    del reported[key]
                    yield self._event("presence.left", key)
                previous = current
        for key in previous:
            yield self._event("presence.left", key)


class SampleGate:
    """A short, attended solo interaction. Never follow a replacement face."""

    def __init__(self):
        self.last = None
        self.count = 0
        self.last_sample = None

    def ready(self, faces: list[Face], now: float) -> bool:
        if len(faces) > 1:
            raise ValueError("multiple faces")
        if (
            not faces
            or faces[0].confidence < 0.9
            or (self.last and faces[0].distance(self.last) > 0.12)
        ):
            if self.last_sample is not None:
                raise ValueError("lost stable track")
            self.count = 0
            self.last = None
            return False
        self.last = faces[0]
        self.count += 1
        if self.count < 3 or (self.last_sample is not None and now - self.last_sample < 0.5):
            return False
        self.last_sample = now
        return True


def checked_model(folder, name, sha):
    import hashlib

    path = folder / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError("vision checksum mismatch")
    return str(path)


class OpenCV:
    """Trusted operator model directory. Lazy native imports, pinned CPU models."""

    def __init__(self, folder, *, matching=False):
        detection = checked_model(
            folder,
            "face_detection_yunet_2023mar.onnx",
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        )
        import cv2

        self.detector = cv2.FaceDetectorYN.create(detection, "", (320, 320), 0.8)
        self.encoder = None
        if matching:
            path = checked_model(
                folder,
                "face_recognition_sface_2021dec.onnx",
                "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
            )
            self.encoder = cv2.FaceRecognizerSF.create(path, "")

    def detect(self, image):
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, rows = self.detector.detect(image)
        if rows is None:
            return []

        def center(start, length, extent):
            return max(-1.0, min(1.0, (2 * float(start) + float(length)) / extent - 1))

        return [
            (
                Face(
                    x=center(row[0], row[2], w),
                    y=center(row[1], row[3], h),
                    confidence=float(row[-1]),
                ),
                row,
            )
            for row in rows
        ]

    def embed(self, image, row):
        if self.encoder is None:
            raise ValueError("recognition disabled")
        crop = self.encoder.alignCrop(image, row)
        return tuple(self.encoder.feature(crop).flatten().tolist())


def check_crop(image, row):
    x, y, w, h = row[:4]
    if min(w, h) < 90 or min(x, y) < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError("Use a larger, fully visible face.")


def photo_sample(model, image):
    from numen.identity import Embedding

    found = model.detect(image)
    if len(found) != 1 or found[0][0].confidence < 0.9:
        raise ValueError("Each photo needs exactly one clearly visible face.")
    _, row = found[0]
    check_crop(image, row)
    return Embedding(track_id="photo", at_s=0, values=model.embed(image, row))


def read_photo(model, path):
    import cv2
    import numpy as np

    with path.open("rb") as f:
        data = f.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024 or not data.startswith(
        (bytes.fromhex("ffd8ff"), bytes.fromhex("89504e470d0a1a0a"))
    ):
        raise ValueError("Select JPEG or PNG files up to 16 MiB each.")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unreadable photo.")
        h, w = image.shape[:2]
        scale = min(1, 1280 / max(h, w))
        if scale < 1:
            image = cv2.resize(image, (round(w * scale), round(h * scale)))
        return photo_sample(model, image)
    except cv2.error:
        raise ValueError("Cannot process this image.") from None


class Device:
    """A single owner thread with a latest-only geometry slot and bounded lifetime."""

    def __init__(
        self,
        folder,
        *,
        index=0,
        clock=None,
        detector: "ObjectDetector | None" = None,
        on_objects=None,
    ):
        self.detector = detector
        self.on_objects = on_objects
        self.folder = folder
        self.index = index
        self.clock = clock

    async def frames(self, *, arrivals=None):
        async with aclosing(self._stream(None, arrivals)) as source:
            async for faces in source:
                yield faces

    async def samples(self, authorize):
        async with aclosing(self._stream(authorize)) as source:
            async for sample in source:
                yield sample

    async def _stream(self, authorize, arrivals=None):
        import asyncio
        from collections import deque
        from threading import Event as Stop
        from threading import Thread
        from time import monotonic

        from numen.identity import Embedding

        matching = authorize is not None or arrivals is not None
        loop = asyncio.get_running_loop()
        clock = self.clock or monotonic
        latest = deque(maxlen=1)
        objects = deque(maxlen=1)
        last = clock()

        async def permitted():
            if stop.is_set():
                return False
            if arrivals is not None:
                return arrivals.permitted()
            authorize()
            return True

        async def update_arrival(sample=None):
            # Apply a lost vote before publishing the corresponding geometry.
            if not stop.is_set():
                if sample is None:
                    arrivals.reset()
                else:
                    arrivals.observe(sample)

        stop = Stop()
        done = Stop()

        def worker():
            nonlocal last, matching
            capture = None
            try:
                model = OpenCV(self.folder, matching=matching)
                import cv2

                if stop.is_set():
                    return
                capture = cv2.VideoCapture(self.index)
                if not capture.isOpened():
                    return
                detector = self.detector if authorize is None else None
                next_detection = 0.0
                gate = SampleGate()
                track = str(uuid4())
                while not stop.is_set():
                    start = monotonic()
                    ok, image = capture.read()
                    if not ok or stop.is_set():
                        return
                    height, width = image.shape[:2]
                    if width > 640:
                        image = cv2.resize(image, (640, round(height * 640 / width)))
                    found = model.detect(image)
                    faces = [f for f, _ in found]
                    if matching:
                        try:
                            ready = gate.ready(faces, start)
                            if ready:
                                _, row = found[0]
                                check_crop(image, row)
                        except ValueError:
                            if arrivals is None:
                                return
                            # A crossing, loss or poor image breaks vote continuity.
                            gate = SampleGate()
                            track = str(uuid4())
                            asyncio.run_coroutine_threadsafe(update_arrival(), loop).result(1)
                            ready = False
                        if ready:
                            allowed = asyncio.run_coroutine_threadsafe(
                                permitted(), loop
                            ).result(1)
                            if stop.is_set():
                                return
                            if not allowed:
                                matching = False
                            else:
                                sample = Embedding(
                                    track_id=track, at_s=start, values=model.embed(image, row)
                                )
                                if arrivals is None:
                                    latest.append(sample)
                                    last = clock()
                                else:
                                    asyncio.run_coroutine_threadsafe(
                                        update_arrival(sample), loop
                                    ).result(1)
                                del sample
                    if detector and start >= next_detection:
                        next_detection = start + 0.3
                        try:
                            objects.append((start, detector.detect(image)))
                        except Exception:  # noqa: BLE001 - object failure must not stop face tracking
                            import sys

                            print(
                                "Object detection stopped. Continuing face tracking.",
                                file=sys.stderr,
                            )
                            detector = None
                            objects.append((start, []))
                    if authorize is None:
                        latest.append(faces)
                        last = clock()
                    del image, found
                    stop.wait(max(0, 0.05 - (monotonic() - start)))
            except Exception:  # noqa: BLE001 - no device or model data in diagnostics
                return
            finally:
                try:
                    if capture is not None:
                        capture.release()
                finally:
                    done.set()

        thread = Thread(target=worker, daemon=True, name="numen-camera")
        thread.start()
        try:
            while not done.is_set() and clock() - last < 5:
                if objects and self.on_objects:
                    at, detections = objects.popleft()
                    if monotonic() - at < 1:
                        self.on_objects(detections)
                if latest:
                    yield latest.popleft()
                else:
                    await asyncio.sleep(0.01)
            raise OSError("camera unavailable or lost stable view")
        finally:
            stop.set()
            if arrivals is not None:
                arrivals.close()
            latest.clear()
            await asyncio.to_thread(thread.join, 1)

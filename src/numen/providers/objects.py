"""Route each configured object class to one local detector."""

import sys
from typing import Protocol

from numen.objects import MIN_CONFIDENCE, Detection

from .apple_vision import AppleVision
from .vision import checked_model

_CLASSES = {
    14: "bird",
    15: "cat",
    16: "dog",
    39: "bottle",
    41: "cup",
    43: "knife",
    73: "book",
    74: "clock",
}


class ObjectDetector(Protocol):
    def detect(self, image) -> list[Detection]: ...


class LocalObjects:
    def __init__(self, folder, labels):
        self.folder = folder
        self.nano_labels = set(labels)
        self.apple = self.nano = None
        if sys.platform == "darwin":
            try:
                apple = AppleVision(self.nano_labels)
                if apple.labels:
                    self.apple = apple
                    self.nano_labels -= apple.labels
                    print("Apple Vision:", ", ".join(sorted(apple.labels)), file=sys.stderr)
            except Exception:  # noqa: BLE001 - optional OS framework or bridge missing
                print("Apple Vision unavailable. Trying NanoDet.", file=sys.stderr)
        if self.nano_labels:
            self._load_nano()

    def _load_nano(self):
        try:
            self.nano = NanoDet(self.folder)
            print("NanoDet ON.", file=sys.stderr)
        except Exception:  # noqa: BLE001 - an unavailable model must not disable Vision
            print("NanoDet unavailable.", file=sys.stderr)

    def detect(self, image) -> list[Detection]:
        hits = []
        if self.apple:
            try:
                hits = self.apple.detect(image)
            except Exception:  # noqa: BLE001 - isolate native inference failures
                print("Apple Vision stopped. Trying NanoDet.", file=sys.stderr)
                if not self.nano_labels:
                    self._load_nano()
                self.nano_labels.update(self.apple.labels)
                self.apple = None
        if self.nano:
            try:
                hits.extend(d for d in self.nano.detect(image) if d.label in self.nano_labels)
            except Exception:  # noqa: BLE001 - isolate native inference failures
                self.nano = None
                print("NanoDet stopped.", file=sys.stderr)
        return hits


class NanoDet:
    def __init__(self, folder):
        import cv2

        path = checked_model(
            folder,
            "object_detection_nanodet_2022nov.onnx",
            "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186",
        )
        self.net = cv2.dnn.readNet(path)

    def detect(self, image):
        import cv2
        import numpy as np

        height, width = image.shape[:2]
        scale = 416 / max(height, width)
        w, h = round(width * scale), round(height * scale)
        left, top = (416 - w) // 2, (416 - h) // 2
        rgb = np.zeros((416, 416, 3), dtype=np.uint8)
        rgb[top : top + h, left : left + w] = cv2.resize(image, (w, h))[:, :, ::-1]
        normalized = (rgb - np.array([103.53, 116.28, 123.675], np.float32)) / np.array(
            [57.375, 57.12, 58.395], np.float32
        )
        self.net.setInput(cv2.dnn.blobFromImage(normalized))
        outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        hits = {}
        # Each cell predicts class scores plus four distributions over edge distances.
        for scores, edges in zip(outputs[::2], outputs[1::2], strict=True):
            scores = scores.reshape(-1, 80)
            cells = round(len(scores) ** 0.5)
            stride = 416 // cells
            for index, label in _CLASSES.items():
                cell = int(scores[:, index].argmax())
                confidence = float(scores[cell, index])
                if confidence < MIN_CONFIDENCE or (
                    label in hits and hits[label].confidence >= confidence
                ):
                    continue
                logits = edges.reshape(-1, 4, 8)[cell]
                weights = np.exp(logits - logits.max(axis=1, keepdims=True))
                distances = stride * (weights @ np.arange(8)) / weights.sum(axis=1)
                anchor = (np.array([cell % cells, cell // cells]) + 0.5) * stride - 0.5
                # Clip to visible image before undoing letterboxing.
                extent = np.array([w, h])
                anchor = anchor - [left, top]
                low = np.clip(anchor - distances[:2], 0, extent)
                high = np.clip(anchor + distances[2:], 0, extent)
                if (high <= low).any():
                    continue
                x, y = (low + high) / extent - 1
                hits[label] = Detection(label=label, x=x, y=y, confidence=confidence)
        return list(hits.values())

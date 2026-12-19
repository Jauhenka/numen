"""Local animal observations. Keep native images and observations on the camera thread."""

from numen.objects import MIN_CONFIDENCE, Detection


def _supported_labels():
    import objc
    import Vision

    with objc.autorelease_pool():
        request = Vision.VNRecognizeAnimalsRequest.alloc().init()
        identifiers, error = request.supportedIdentifiersAndReturnError_(None)
        if error is not None:
            raise RuntimeError("Cannot query Vision animal identifiers")
        return {name.lower() for name in identifiers}


def _recognize(image):
    import cv2
    import objc
    import Quartz
    import Vision

    with objc.autorelease_pool():
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        source = Quartz.CGDataProviderCreateWithCFData(rgb.tobytes())
        frame = Quartz.CGImageCreate(
            width,
            height,
            8,
            24,
            width * 3,
            Quartz.CGColorSpaceCreateDeviceRGB(),
            Quartz.kCGImageAlphaNone,
            source,
            None,
            False,
            Quartz.kCGRenderingIntentDefault,
        )
        request = Vision.VNRecognizeAnimalsRequest.alloc().init()
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(frame, {})
        success, _ = handler.performRequests_error_([request], None)
        if not success:
            raise RuntimeError("Vision animal recognition failed")
        results = []
        for observation in request.results():
            (x, y), (w, h) = observation.boundingBox()
            for label in observation.labels():
                results.append((label.identifier().lower(), label.confidence(), (x, y, w, h)))
        return results


class AppleVision:
    def __init__(self, labels):
        self.labels = _supported_labels().intersection(labels)

    def detect(self, image) -> list[Detection]:
        height, width = image.shape[:2]
        side = min(height, width)
        hits = {}

        def scan(region, left, top, wanted):
            h, w = region.shape[:2]
            for label, score, box in _recognize(region):
                if label not in wanted or score < MIN_CONFIDENCE:
                    continue
                if label in hits and hits[label].confidence >= score:
                    continue
                # Vision measures from the lower left. Camera gaze uses the upper left.
                bx, by, bw, bh = box
                x, y = bx + bw / 2, 1 - by - bh / 2
                hits[label] = Detection(
                    label=label,
                    confidence=score,
                    x=max(-1, min(1, 2 * (left + x * w) / width - 1)),
                    y=max(-1, min(1, 2 * (top + y * h) / height - 1)),
                )

        scan(image, 0, 0, self.labels)
        missing = self.labels - hits.keys()
        if missing and width != height:
            left, top = (width - side) // 2, (height - side) // 2
            scan(image[top : top + side, left : left + side], left, top, missing)
        return list(hits.values())

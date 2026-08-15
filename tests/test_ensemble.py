from pathlib import Path

import pytest

from cargo_inspection.detector import Detection, EnsembleDetector


class FakeDetector:
    def __init__(self, detections: list[Detection]):
        self._detections = detections

    def detect(self, image_path: Path) -> list[Detection]:
        return self._detections


def test_agreement_is_kept_with_agreement_count_2():
    """両方の検出器が同じクラスを検出したら、agreement=2として採用される。"""
    a = FakeDetector([Detection(raw_class="knife", confidence=0.9, bbox=(0, 0, 1, 1))])
    b = FakeDetector([Detection(raw_class="knife", confidence=0.6, bbox=(0, 0, 1, 1))])

    result = EnsembleDetector([a, b]).detect(Path("dummy.jpg"))

    assert len(result) == 1
    assert result[0].raw_class == "knife"
    assert result[0].agreement == 2


def test_single_detector_detection_is_still_kept_with_agreement_count_1():
    """片方の検出器しか検出していないクラスも、取りこぼさずagreement=1として残す。

    docs/model_comparison.md の knife.jpg（Faster R-CNNが「chair」と誤認識し、
    RF-DETRだけが正しく knife を検出したケース）で、AND方式だと本物の危険物を
    見逃す事故になったため、この挙動に変更した。
    """
    a = FakeDetector([Detection(raw_class="baseball bat", confidence=0.665, bbox=(0, 0, 1, 1))])
    b = FakeDetector([Detection(raw_class="person", confidence=0.8, bbox=(0, 0, 1, 1))])

    result = EnsembleDetector([a, b]).detect(Path("dummy.jpg"))

    raw_classes = {det.raw_class: det for det in result}
    assert "baseball bat" in raw_classes
    assert raw_classes["baseball bat"].agreement == 1
    assert raw_classes["baseball bat"].confidence == pytest.approx(0.665)
    assert "person" in raw_classes
    assert raw_classes["person"].agreement == 1


def test_agreed_confidence_is_the_weaker_of_the_two():
    """一致した検出のconfidenceは、より保守的な（低い方の）値を採用する。"""
    a = FakeDetector([Detection(raw_class="knife", confidence=0.95, bbox=(0, 0, 1, 1))])
    b = FakeDetector([Detection(raw_class="knife", confidence=0.40, bbox=(0, 0, 1, 1))])

    result = EnsembleDetector([a, b]).detect(Path("dummy.jpg"))

    assert result[0].confidence == pytest.approx(0.40)


def test_requires_at_least_two_detectors():
    with pytest.raises(ValueError):
        EnsembleDetector([FakeDetector([])])

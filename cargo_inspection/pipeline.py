"""検査パイプライン: 検出 -> ラベル付け -> 止めるべきものリスト照合。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .annotations import AnnotationTable
from .detector import Detection, Detector
from .stop_list import StopList


@dataclass(frozen=True)
class InspectedObject:
    raw_class: str
    label: str
    category: str
    confidence: float
    bbox: tuple[float, float, float, float]
    flagged: bool
    agreement: int
    danger_level: float | None  # stop_list.yamlで設定された危険度。非flaggedはNone
    priority: float | None  # flagged時のみ danger_level × confidence。非flaggedはNone


@dataclass(frozen=True)
class InspectionResult:
    image_path: str
    inspected_at: str
    objects: list[InspectedObject]
    flagged: bool
    # 画像全体の優先度 = 検出された危険物のうち最も優先度が高いもの。
    # 検査目的のため、平均ではなく最大値を採用する（1画像に危険物が複数写っていても、
    # 無害な検出で薄まらないようにするため）。非flaggedならNone。
    priority: float | None

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "inspected_at": self.inspected_at,
            "flagged": self.flagged,
            "priority": self.priority,
            "objects": [asdict(obj) for obj in self.objects],
        }


class InspectionPipeline:
    def __init__(self, detector: Detector, annotations: AnnotationTable, stop_list: StopList):
        self._detector = detector
        self._annotations = annotations
        self._stop_list = stop_list

    def inspect(self, image_path: Path) -> InspectionResult:
        objects = []
        for detection in self._detector.detect(image_path):
            annotation = self._annotations.lookup(detection.raw_class)
            danger_level = self._stop_list.danger_level(annotation.label, annotation.category)
            flagged = danger_level is not None
            priority = danger_level * detection.confidence if flagged else None
            objects.append(
                InspectedObject(
                    raw_class=detection.raw_class,
                    label=annotation.label,
                    category=annotation.category,
                    confidence=detection.confidence,
                    bbox=detection.bbox,
                    flagged=flagged,
                    agreement=detection.agreement,
                    danger_level=danger_level,
                    priority=priority,
                )
            )
        # 優先度の高いものを先頭に（要確認一覧を人間が見やすい順に並べる）
        objects.sort(key=lambda o: (o.priority is None, -(o.priority or 0.0)))
        priorities = [o.priority for o in objects if o.priority is not None]
        return InspectionResult(
            image_path=str(image_path),
            inspected_at=datetime.now(timezone.utc).isoformat(),
            objects=objects,
            flagged=any(obj.flagged for obj in objects),
            priority=max(priorities) if priorities else None,
        )

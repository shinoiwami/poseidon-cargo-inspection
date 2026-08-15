from pathlib import Path

import pytest

from cargo_inspection.annotations import AnnotationTable
from cargo_inspection.detector import Detection
from cargo_inspection.pipeline import InspectionPipeline
from cargo_inspection.stop_list import StopList


class FakeDetector:
    """detect() が固定の Detection 一覧を返すテスト用ダミー検出器。"""

    def __init__(self, detections: list[Detection]):
        self._detections = detections

    def detect(self, image_path: Path) -> list[Detection]:
        return self._detections


@pytest.fixture
def annotations(tmp_path: Path) -> AnnotationTable:
    path = tmp_path / "annotations.yaml"
    path.write_text(
        """
annotations:
  knife:
    label: "刃物"
    category: "blade"
  bottle:
    label: "びん"
    category: "container"
""",
        encoding="utf-8",
    )
    return AnnotationTable(path)


@pytest.fixture
def stop_list(tmp_path: Path) -> StopList:
    path = tmp_path / "stop_list.yaml"
    path.write_text(
        """
stop_labels:
  刃物: 1
stop_categories: {}
""",
        encoding="utf-8",
    )
    return StopList(path)


def _pipeline(detections: list[Detection], annotations: AnnotationTable, stop_list: StopList) -> InspectionPipeline:
    return InspectionPipeline(detector=FakeDetector(detections), annotations=annotations, stop_list=stop_list)


def test_flags_object_on_stop_label(annotations, stop_list):
    pipeline = _pipeline(
        [Detection(raw_class="knife", confidence=0.9, bbox=(0, 0, 1, 1))], annotations, stop_list
    )

    result = pipeline.inspect(Path("dummy.jpg"))

    assert result.flagged is True
    assert result.objects[0].label == "刃物"
    assert result.objects[0].flagged is True


def test_does_not_flag_unlisted_object(annotations, stop_list):
    pipeline = _pipeline(
        [Detection(raw_class="bottle", confidence=0.8, bbox=(0, 0, 1, 1))], annotations, stop_list
    )

    result = pipeline.inspect(Path("dummy.jpg"))

    assert result.flagged is False
    assert result.objects[0].flagged is False


def test_unknown_class_falls_back_to_raw_name(annotations, stop_list):
    pipeline = _pipeline(
        [Detection(raw_class="airplane", confidence=0.7, bbox=(0, 0, 1, 1))], annotations, stop_list
    )

    result = pipeline.inspect(Path("dummy.jpg"))

    assert result.objects[0].label == "airplane"
    assert result.objects[0].category == "unclassified"
    assert result.flagged is False


def test_stop_list_reload_picks_up_maintenance_edit(annotations, stop_list):
    """stop_list.yaml をメンテナンスで書き換えたら、reload() 後に判定へ反映される。"""
    pipeline = _pipeline(
        [Detection(raw_class="bottle", confidence=0.8, bbox=(0, 0, 1, 1))], annotations, stop_list
    )
    assert pipeline.inspect(Path("dummy.jpg")).flagged is False

    stop_list.path.write_text(
        """
stop_labels: {}
stop_categories:
  container: 1
""",
        encoding="utf-8",
    )
    stop_list.reload()

    assert pipeline.inspect(Path("dummy.jpg")).flagged is True


def test_priority_is_danger_level_times_confidence(annotations, tmp_path: Path):
    path = tmp_path / "stop_list_weighted.yaml"
    path.write_text(
        """
stop_labels:
  刃物: 0.8
stop_categories: {}
""",
        encoding="utf-8",
    )
    weighted_stop_list = StopList(path)
    pipeline = _pipeline(
        [Detection(raw_class="knife", confidence=0.5, bbox=(0, 0, 1, 1))], annotations, weighted_stop_list
    )

    result = pipeline.inspect(Path("dummy.jpg"))

    assert result.objects[0].priority == pytest.approx(0.4)  # 0.8 * 0.5


def test_result_priority_is_max_among_flagged_objects(tmp_path: Path):
    """1画像に複数の危険物が写っていたら、画像全体の優先度は最大値を採用する
    （検査目的のため、平均で薄めない）。"""
    annotations_path = tmp_path / "annotations.yaml"
    annotations_path.write_text(
        """
annotations:
  knife:
    label: "刃物"
    category: "blade"
  baseball_bat:
    label: "バット"
    category: "blunt"
""",
        encoding="utf-8",
    )
    stop_list_path = tmp_path / "stop_list.yaml"
    stop_list_path.write_text(
        """
stop_labels: {}
stop_categories:
  blade: 1
  blunt: 0.5
""",
        encoding="utf-8",
    )
    annotations = AnnotationTable(annotations_path)
    weighted_stop_list = StopList(stop_list_path)

    pipeline = _pipeline(
        [
            Detection(raw_class="baseball_bat", confidence=0.9, bbox=(0, 0, 1, 1)),  # priority 0.5*0.9=0.45
            Detection(raw_class="knife", confidence=0.6, bbox=(0, 0, 1, 1)),  # priority 1*0.6=0.6 (こちらが最大)
        ],
        annotations,
        weighted_stop_list,
    )

    result = pipeline.inspect(Path("dummy.jpg"))

    assert result.priority == pytest.approx(0.6)
    assert result.objects[0].raw_class == "knife"  # 優先度順ソートで先頭に来る


def test_unflagged_object_has_no_priority(annotations, stop_list):
    pipeline = _pipeline(
        [Detection(raw_class="bottle", confidence=0.8, bbox=(0, 0, 1, 1))], annotations, stop_list
    )

    result = pipeline.inspect(Path("dummy.jpg"))

    assert result.objects[0].priority is None


def test_annotation_reload_picks_up_maintenance_edit(annotations, stop_list):
    """annotations.yaml をメンテナンスで書き換えたら、reload() 後にラベル付けへ反映される。"""
    pipeline = _pipeline(
        [Detection(raw_class="bottle", confidence=0.8, bbox=(0, 0, 1, 1))], annotations, stop_list
    )
    assert pipeline.inspect(Path("dummy.jpg")).objects[0].label == "びん"

    annotations.path.write_text(
        """
annotations:
  bottle:
    label: "水筒"
    category: "container"
""",
        encoding="utf-8",
    )
    annotations.reload()

    assert pipeline.inspect(Path("dummy.jpg")).objects[0].label == "水筒"

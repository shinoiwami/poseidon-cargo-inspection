"""AND方式（全メンバー一致）のアンサンブルを、学習前(COCO事前学習のまま)のモデルで
mAP計測する。scripts/run_measurement_and.py の学習前版。

使い方:
    python scripts/run_measurement_and_pre.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # cargo_inspectionをimport可能にする

from run_measurement_and import AndEnsembleDetector, measure_detector

from cargo_inspection.detector import FasterRcnnDetector, RfDetrDetector, YoloDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
CONF_THRESHOLD = 0.25


def _weight_size_mb(path: Path) -> float | None:
    return path.stat().st_size / (1024 * 1024) if path.exists() else None


def main() -> None:
    print("loading detectors (COCO pretrained, no fine-tuning)...", flush=True)
    yolo26s = YoloDetector(weights="yolo26s.pt", confidence_threshold=CONF_THRESHOLD)
    rfdetr = RfDetrDetector(variant="nano", confidence_threshold=CONF_THRESHOLD)
    faster_rcnn = FasterRcnnDetector(confidence_threshold=CONF_THRESHOLD)

    size_yolo26s = _weight_size_mb(REPO_ROOT / "yolo26s.pt")
    size_rfdetr = _weight_size_mb(Path.home() / ".roboflow" / "models" / "rf-detr-nano.pth")
    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    faster_rcnn_files = list(cache_dir.glob("fasterrcnn_resnet50_fpn*")) if cache_dir.exists() else []
    size_faster_rcnn = (
        sum(f.stat().st_size for f in faster_rcnn_files) / (1024 * 1024) if faster_rcnn_files else None
    )

    combos = {
        "YOLO26s+RF-DETR": ([yolo26s, rfdetr], size_yolo26s + size_rfdetr),
        "YOLO26s+FasterRCNN": ([yolo26s, faster_rcnn], size_yolo26s + size_faster_rcnn),
        "RF-DETR+FasterRCNN": ([rfdetr, faster_rcnn], size_rfdetr + size_faster_rcnn),
        "YOLO26s+RF-DETR+FasterRCNN": (
            [yolo26s, rfdetr, faster_rcnn],
            size_yolo26s + size_rfdetr + size_faster_rcnn,
        ),
    }

    results = {"stage": "pre_finetune", "mode": "AND(intersection)", "2_ensemble_and": {}}
    for combo_name, (members, total_size) in combos.items():
        ensemble = AndEnsembleDetector(members)
        results["2_ensemble_and"][combo_name] = measure_detector(f"{combo_name}(AND,pre)", ensemble, total_size)

    out_path = REPO_ROOT / "docs" / "experiments" / "2026-08-08_measurement_2_and_pre_finetune.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_path}", flush=True)


if __name__ == "__main__":
    main()

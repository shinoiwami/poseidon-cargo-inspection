"""アンサンブルのYOLO26s部分をYOLO26nに差し替えた場合のOR/AND計測（研究比較専用）。

学習は不要（既存のfinal200チェックポイントを使い回す推論のみ）。RF-DETR+FasterRCNNの
組み合わせはYOLOを含まないため既存結果と同一になるので、ここでは再計測しない。

使い方:
    python scripts/run_measurement_ensemble_yolo26n.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_measurement_and import AndEnsembleDetector, measure_detector  # noqa: E402
from run_measurement_post import (  # noqa: E402
    FASTER_RCNN_CKPT,
    FASTER_RCNN_CLASSES,
    RFDETR_CKPT,
    YOLO26N_CKPT,
)

from cargo_inspection.detector import EnsembleDetector, FasterRcnnDetector, RfDetrDetector, YoloDetector  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CONF_THRESHOLD = 0.25


def _weight_size_mb(path: Path) -> float | None:
    return path.stat().st_size / (1024 * 1024) if path.exists() else None


def main() -> None:
    print("loading fine-tuned detectors (YOLO26n instead of YOLO26s)...", flush=True)
    yolo26n = YoloDetector(weights=str(YOLO26N_CKPT), confidence_threshold=CONF_THRESHOLD)
    rfdetr = RfDetrDetector(confidence_threshold=CONF_THRESHOLD, checkpoint_path=str(RFDETR_CKPT))
    faster_rcnn = FasterRcnnDetector(
        confidence_threshold=CONF_THRESHOLD,
        checkpoint_path=str(FASTER_RCNN_CKPT),
        classes_path=str(FASTER_RCNN_CLASSES),
    )

    size_yolo26n = _weight_size_mb(YOLO26N_CKPT)
    size_rfdetr = _weight_size_mb(RFDETR_CKPT)
    size_faster_rcnn = _weight_size_mb(FASTER_RCNN_CKPT)

    combos = {
        "YOLO26n+RF-DETR": ([yolo26n, rfdetr], size_yolo26n + size_rfdetr),
        "YOLO26n+FasterRCNN": ([yolo26n, faster_rcnn], size_yolo26n + size_faster_rcnn),
        "YOLO26n+RF-DETR+FasterRCNN": (
            [yolo26n, rfdetr, faster_rcnn],
            size_yolo26n + size_rfdetr + size_faster_rcnn,
        ),
    }

    results = {"stage": "post_finetune", "note": "YOLO26s -> YOLO26n substitution", "OR": {}, "AND": {}}
    for combo_name, (members, total_size) in combos.items():
        or_ensemble = EnsembleDetector(members)
        results["OR"][combo_name] = measure_detector(f"{combo_name}(OR)", or_ensemble, total_size)
        and_ensemble = AndEnsembleDetector(members)
        results["AND"][combo_name] = measure_detector(f"{combo_name}(AND)", and_ensemble, total_size)

    out_path = REPO_ROOT / "docs" / "experiments" / "2026-08-10_measurement_ensemble_yolo26n_200img_n40.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_path}", flush=True)


if __name__ == "__main__":
    main()

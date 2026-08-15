"""AND方式（全メンバーが一致した時だけ採用）のアンサンブルをmAP計測する、研究比較専用スクリプト。

cargo_inspection.detector.EnsembleDetector（本番用、OR方式=取りこぼさない）とは別に、
「検査員の負荷を増やさないため、全モデルが一致した危険物だけに絞りたい」という
現場側のニーズを検証するために用意した。本番の検出ロジックには組み込まない
（AND方式はknife.jpgで本物のナイフを見逃す事故を起こした経緯があるため。
docs/model_comparison.md参照）。

学習済みチェックポイントを使う（③④と同じ）。推論のみなので学習(数時間)は不要。

使い方:
    python scripts/run_measurement_and.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # cargo_inspectionをimport可能にする

from coco_eval import compute_map
from measure_utils import PeakMemoryTracker, trimmed_mean
from run_measurement_post import (
    FASTER_RCNN_CKPT,
    FASTER_RCNN_CLASSES,
    RFDETR_CKPT,
    YOLO26S_CKPT,
)

from cargo_inspection.detector import (
    AndEnsembleDetector,
    Detection,
    FasterRcnnDetector,
    RfDetrDetector,
    YoloDetector,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = sorted((REPO_ROOT / "xray_samples").glob("*.png"))
CONF_THRESHOLD = 0.25


def measure_detector(name: str, detector, size_mb: float | None) -> dict:
    print(f"--- measuring: {name} ---", flush=True)
    predictions: dict[str, list[Detection]] = {}
    latencies_ms: list[float] = []
    memory_deltas_mb: list[float] = []

    for img in SAMPLES:
        with PeakMemoryTracker() as mem_tracker:
            import time

            t0 = time.perf_counter()
            dets = detector.detect(img)
            elapsed_ms = (time.perf_counter() - t0) * 1000
        predictions[img.name] = dets
        latencies_ms.append(elapsed_ms)
        memory_deltas_mb.append(mem_tracker.result.delta_mb)

    map_stats = compute_map(predictions)
    return {
        "model_size_mb": size_mb,
        "latency_ms_trimmed_mean": trimmed_mean(latencies_ms),
        "peak_memory_delta_mb_trimmed_mean": trimmed_mean(memory_deltas_mb),
        "map": map_stats,
        "raw_predictions": {
            fname: [{"raw_class": d.raw_class, "confidence": d.confidence, "agreement": d.agreement} for d in dets]
            for fname, dets in predictions.items()
        },
    }


def _weight_size_mb(path: Path) -> float | None:
    return path.stat().st_size / (1024 * 1024) if path.exists() else None


def main() -> None:
    print("loading fine-tuned detectors (post-finetune checkpoints, inference only)...", flush=True)
    yolo26s = YoloDetector(weights=str(YOLO26S_CKPT), confidence_threshold=CONF_THRESHOLD)
    rfdetr = RfDetrDetector(confidence_threshold=CONF_THRESHOLD, checkpoint_path=str(RFDETR_CKPT))
    faster_rcnn = FasterRcnnDetector(
        confidence_threshold=CONF_THRESHOLD,
        checkpoint_path=str(FASTER_RCNN_CKPT),
        classes_path=str(FASTER_RCNN_CLASSES),
    )

    size_yolo26s = _weight_size_mb(YOLO26S_CKPT)
    size_rfdetr = _weight_size_mb(RFDETR_CKPT)
    size_faster_rcnn = _weight_size_mb(FASTER_RCNN_CKPT)

    combos = {
        "YOLO26s+RF-DETR": ([yolo26s, rfdetr], size_yolo26s + size_rfdetr),
        "YOLO26s+FasterRCNN": ([yolo26s, faster_rcnn], size_yolo26s + size_faster_rcnn),
        "RF-DETR+FasterRCNN": ([rfdetr, faster_rcnn], size_rfdetr + size_faster_rcnn),
        "YOLO26s+RF-DETR+FasterRCNN": (
            [yolo26s, rfdetr, faster_rcnn],
            size_yolo26s + size_rfdetr + size_faster_rcnn,
        ),
    }

    results = {"stage": "post_finetune", "mode": "AND(intersection)", "4_ensemble_and": {}}
    for combo_name, (members, total_size) in combos.items():
        ensemble = AndEnsembleDetector(members)
        results["4_ensemble_and"][combo_name] = measure_detector(f"{combo_name}(AND)", ensemble, total_size)

    out_path = REPO_ROOT / "docs" / "experiments" / "2026-08-10_measurement_4_and_post_finetune_200img_n40.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_path}", flush=True)


if __name__ == "__main__":
    main()

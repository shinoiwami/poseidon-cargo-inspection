"""実験設計(docs/experiment_design.md)の①②を実行する。

①学習前の単体4モデル、②学習前のアンサンブル4組み合わせについて、
mAP・レイテンシ(trimmed mean)・ピークメモリ(trimmed mean)・モデルサイズを測定し、
結果をJSONで保存する。

使い方:
    python scripts/run_measurement.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # cargo_inspectionをimport可能にする

from coco_eval import compute_map
from measure_utils import PeakMemoryTracker, trimmed_mean

from cargo_inspection.detector import (
    Detection,
    EnsembleDetector,
    FasterRcnnDetector,
    RfDetrDetector,
    YoloDetector,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = sorted((REPO_ROOT / "xray_samples").glob("*.png"))
CONF_THRESHOLD = 0.25


def _weight_size_mb(path: Path) -> float | None:
    return path.stat().st_size / (1024 * 1024) if path.exists() else None


def measure_detector(name: str, detector, size_mb: float | None) -> dict:
    print(f"--- measuring: {name} ---", flush=True)
    predictions: dict[str, list[Detection]] = {}
    latencies_ms: list[float] = []
    memory_deltas_mb: list[float] = []

    for img in SAMPLES:
        with PeakMemoryTracker() as mem_tracker:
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
        "latency_ms_raw": latencies_ms,
        "peak_memory_delta_mb_trimmed_mean": trimmed_mean(memory_deltas_mb),
        "peak_memory_delta_mb_raw": memory_deltas_mb,
        "map": map_stats,
        "raw_predictions": {
            fname: [
                {"raw_class": d.raw_class, "confidence": d.confidence, "agreement": d.agreement}
                for d in dets
            ]
            for fname, dets in predictions.items()
        },
    }


def main() -> None:
    print(f"target images: {len(SAMPLES)}", flush=True)

    print("loading detectors (this loads all 4 models once)...", flush=True)
    yolo26n = YoloDetector(weights="yolo26n.pt", confidence_threshold=CONF_THRESHOLD)
    yolo26s = YoloDetector(weights="yolo26s.pt", confidence_threshold=CONF_THRESHOLD)
    rfdetr = RfDetrDetector(variant="nano", confidence_threshold=CONF_THRESHOLD)
    faster_rcnn = FasterRcnnDetector(confidence_threshold=CONF_THRESHOLD)

    size_yolo26n = _weight_size_mb(REPO_ROOT / "yolo26n.pt")
    size_yolo26s = _weight_size_mb(REPO_ROOT / "yolo26s.pt")
    size_rfdetr = _weight_size_mb(Path.home() / ".roboflow" / "models" / "rf-detr-nano.pth")
    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    faster_rcnn_files = list(cache_dir.glob("fasterrcnn_resnet50_fpn*")) if cache_dir.exists() else []
    size_faster_rcnn = (
        sum(f.stat().st_size for f in faster_rcnn_files) / (1024 * 1024) if faster_rcnn_files else None
    )

    results = {"stage": "pre_finetune", "1_solo": {}, "2_ensemble": {}}

    # ① 単体4モデル
    results["1_solo"]["YOLO26n"] = measure_detector("YOLO26n", yolo26n, size_yolo26n)
    results["1_solo"]["YOLO26s"] = measure_detector("YOLO26s", yolo26s, size_yolo26s)
    results["1_solo"]["RF-DETR_Nano"] = measure_detector("RF-DETR Nano", rfdetr, size_rfdetr)
    results["1_solo"]["Faster_R-CNN"] = measure_detector("Faster R-CNN", faster_rcnn, size_faster_rcnn)

    # ② アンサンブル4組み合わせ（既にロード済みのインスタンスを使い回す）
    combos = {
        "YOLO26s+RF-DETR": ([yolo26s, rfdetr], size_yolo26s + size_rfdetr),
        "YOLO26s+FasterRCNN": ([yolo26s, faster_rcnn], size_yolo26s + size_faster_rcnn),
        "RF-DETR+FasterRCNN": ([rfdetr, faster_rcnn], size_rfdetr + size_faster_rcnn),
        "YOLO26s+RF-DETR+FasterRCNN": (
            [yolo26s, rfdetr, faster_rcnn],
            size_yolo26s + size_rfdetr + size_faster_rcnn,
        ),
    }
    for combo_name, (members, total_size) in combos.items():
        ensemble = EnsembleDetector(members)
        results["2_ensemble"][combo_name] = measure_detector(combo_name, ensemble, total_size)

    out_path = REPO_ROOT / "docs" / "experiments" / "2026-08-08_measurement_1_2_pre_finetune.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_path}", flush=True)


if __name__ == "__main__":
    main()

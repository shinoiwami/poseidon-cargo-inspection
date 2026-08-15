"""物体検出モデル・アンサンブル構成を、同一環境・同一画像で実測比較する
使い捨てベンチマークスクリプト。

推論速度はモデルロード後のウォームアップを1回挟んでから計測する
（初回はJIT/グラフ構築等のオーバーヘッドが乗るため）。

使い方:
    python scripts/benchmark_detectors.py                       # samples/ を全モデルで計測
    python scripts/benchmark_detectors.py yolo26m                # 特定モデルのみ
    python scripts/benchmark_detectors.py --dir xray_samples all  # X線サンプルで計測
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONF_THRESHOLD = 0.25


def _load_samples(image_dir: Path) -> list[Path]:
    return sorted([*image_dir.glob("*.jpg"), *image_dir.glob("*.png")])


def bench_yolo(samples: list[Path], weights: str = "yolo26n.pt") -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    model.predict(source=str(samples[0]), conf=CONF_THRESHOLD, verbose=False)  # warmup

    weight_path = Path(weights)
    results = {}
    for img in samples:
        t0 = time.perf_counter()
        out = model.predict(source=str(img), conf=CONF_THRESHOLD, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        detections = []
        for box in out[0].boxes:
            cls_id = int(box.cls.item())
            detections.append((out[0].names[cls_id], float(box.conf.item())))
        results[img.name] = {"detections": detections, "latency_ms": elapsed_ms}
    results["_weight_size_mb"] = weight_path.stat().st_size / (1024 * 1024) if weight_path.exists() else None
    return results


def bench_rfdetr_nano(samples: list[Path]) -> dict:
    from rfdetr import RFDETRNano
    from rfdetr.assets.coco_classes import COCO_CLASSES  # gapped COCO id -> name (matches det.class_id)

    model = RFDETRNano()
    model.predict(str(samples[0]), threshold=CONF_THRESHOLD)  # warmup

    weight_path = Path.home() / ".roboflow" / "models" / "rf-detr-nano.pth"
    results = {}
    for img in samples:
        t0 = time.perf_counter()
        det = model.predict(str(img), threshold=CONF_THRESHOLD)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        detections = [
            (COCO_CLASSES.get(cls_id, f"class_{cls_id}"), float(conf))
            for cls_id, conf in zip(det.class_id.tolist(), det.confidence.tolist())
        ]
        results[img.name] = {"detections": detections, "latency_ms": elapsed_ms}
    results["_weight_size_mb"] = weight_path.stat().st_size / (1024 * 1024) if weight_path.exists() else None
    return results


def bench_faster_rcnn(samples: list[Path]) -> dict:
    import torch
    from torchvision.io import read_image
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_Weights,
        fasterrcnn_resnet50_fpn,
    )

    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights, box_score_thresh=CONF_THRESHOLD)
    model.eval()
    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    def run(img_path: Path):
        img = read_image(str(img_path))
        if img.shape[0] == 4:  # RGBA(PNGでアルファチャンネル付きのことがある)はRGBに落とす
            img = img[:3]
        batch = [preprocess(img)]
        with torch.no_grad():
            return model(batch)[0]

    run(samples[0])  # warmup

    results = {}
    for img in samples:
        t0 = time.perf_counter()
        out = run(img)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        detections = [
            (categories[label], float(score))
            for label, score in zip(out["labels"].tolist(), out["scores"].tolist())
        ]
        results[img.name] = {"detections": detections, "latency_ms": elapsed_ms}

    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    weight_files = list(cache_dir.glob("fasterrcnn_resnet50_fpn*")) if cache_dir.exists() else []
    results["_weight_size_mb"] = (
        sum(f.stat().st_size for f in weight_files) / (1024 * 1024) if weight_files else None
    )
    return results


def bench_ensemble(samples: list[Path], backend: str, model: str) -> dict:
    """cargo_inspection パッケージ本体の create_detector() をそのまま使い、
    本番と同じロジックでアンサンブル(ensemble / ensemble-yolo)を計測する。
    """
    sys.path.insert(0, str(REPO_ROOT))
    from cargo_inspection.detector import create_detector

    detector = create_detector(backend=backend, model=model, confidence_threshold=CONF_THRESHOLD)
    detector.detect(samples[0])  # warmup

    results = {}
    for img in samples:
        t0 = time.perf_counter()
        detections = detector.detect(img)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        results[img.name] = {
            "detections": [(d.raw_class, d.confidence, d.agreement) for d in detections],
            "latency_ms": elapsed_ms,
        }
    return results


BENCHMARKS = {
    "yolo26n": lambda s: bench_yolo(s, "yolo26n.pt"),
    "yolo26s": lambda s: bench_yolo(s, "yolo26s.pt"),
    "yolo26m": lambda s: bench_yolo(s, "yolo26m.pt"),
    "yolo26l": lambda s: bench_yolo(s, "yolo26l.pt"),
    "yolo26x": lambda s: bench_yolo(s, "yolo26x.pt"),
    "rfdetr_nano": bench_rfdetr_nano,
    "faster_rcnn": bench_faster_rcnn,
    "ensemble": lambda s: bench_ensemble(s, "ensemble", "nano"),
    "ensemble_yolo": lambda s: bench_ensemble(s, "ensemble-yolo", "yolo26s.pt"),
}


def main() -> None:
    args = sys.argv[1:]
    image_dir = REPO_ROOT / "samples"
    if args and args[0] == "--dir":
        image_dir = REPO_ROOT / args[1]
        args = args[2:]
    only = args[0] if args else None

    samples = _load_samples(image_dir)
    if not samples:
        raise SystemExit(f"no images found in {image_dir}")

    out_path = REPO_ROOT / "outputs" / f"benchmark_results_{image_dir.name}.json"
    all_results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    targets = BENCHMARKS if only in (None, "all") else {only: BENCHMARKS[only]}
    for name, fn in targets.items():
        print(f"=== {name} ===")
        all_results[name] = fn(samples)

    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(all_results, ensure_ascii=False, indent=2))
    print(f"\nwritten to {out_path}")


if __name__ == "__main__":
    main()

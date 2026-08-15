"""保存済みの中間チェックポイントを、拡張後の検証セット(n=30, xray_samples/)で
再評価し、エポックピークを選定し直す（当初の選定はn=10時点だったため）。

RF-DETRは「最良のみ上書き保存」方式で中間チェックポイントが残っていないため、
本スクリプトの対象外（既存のcheckpoint_best_regular.pthをそのまま使う）。

使い方:
    python scripts/reselect_checkpoints_n30.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coco_eval import compute_map

from cargo_inspection.detector import Detection, FasterRcnnDetector, YoloDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = sorted((REPO_ROOT / "xray_samples").glob("*.png"))
CONF_THRESHOLD = 0.25


def eval_yolo(weights_path: Path) -> float:
    model = YoloDetector(weights=str(weights_path), confidence_threshold=CONF_THRESHOLD)
    predictions: dict[str, list[Detection]] = {img.name: model.detect(img) for img in SAMPLES}
    return compute_map(predictions)["AP50"]


def eval_faster_rcnn(weights_path: Path, classes_path: Path) -> float:
    model = FasterRcnnDetector(
        confidence_threshold=CONF_THRESHOLD, checkpoint_path=str(weights_path), classes_path=str(classes_path)
    )
    predictions: dict[str, list[Detection]] = {img.name: model.detect(img) for img in SAMPLES}
    return compute_map(predictions)["AP50"]


def main() -> None:
    results = {}

    print(f"target images: {len(SAMPLES)}", flush=True)

    print("=== YOLO26n ===", flush=True)
    yolo26n_dir = REPO_ROOT / "xray_train_runs" / "final_yolo26n" / "weights"
    yolo26n_history = []
    for ckpt in sorted(yolo26n_dir.glob("epoch*.pt"), key=lambda p: int(p.stem.replace("epoch", ""))):
        epoch = int(ckpt.stem.replace("epoch", ""))
        ap50 = eval_yolo(ckpt)
        yolo26n_history.append({"epoch": epoch, "AP50": ap50, "checkpoint": str(ckpt)})
        print(f"  epoch {epoch}: AP50={ap50:.4f}", flush=True)
    best_yolo26n = max(yolo26n_history, key=lambda r: r["AP50"])
    results["YOLO26n"] = {"history": yolo26n_history, "best": best_yolo26n}
    print(f"  -> best: epoch {best_yolo26n['epoch']} (AP50={best_yolo26n['AP50']:.4f})", flush=True)

    print("=== YOLO26s ===", flush=True)
    yolo26s_dir = REPO_ROOT / "xray_train_runs" / "final_yolo26s_v2" / "weights"
    yolo26s_history = []
    for ckpt in sorted(yolo26s_dir.glob("epoch*.pt"), key=lambda p: int(p.stem.replace("epoch", ""))):
        epoch = int(ckpt.stem.replace("epoch", ""))
        ap50 = eval_yolo(ckpt)
        yolo26s_history.append({"epoch": epoch, "AP50": ap50, "checkpoint": str(ckpt)})
        print(f"  epoch {epoch}: AP50={ap50:.4f}", flush=True)
    best_yolo26s = max(yolo26s_history, key=lambda r: r["AP50"])
    results["YOLO26s"] = {"history": yolo26s_history, "best": best_yolo26s}
    print(f"  -> best: epoch {best_yolo26s['epoch']} (AP50={best_yolo26s['AP50']:.4f})", flush=True)

    print("=== Faster R-CNN ===", flush=True)
    frcnn_dir = REPO_ROOT / "xray_train_runs" / "final_faster_rcnn"
    classes_path = frcnn_dir / "classes.json"
    frcnn_history = []
    for ckpt in sorted(frcnn_dir.glob("weights_epoch*.pt"), key=lambda p: int(p.stem.replace("weights_epoch", ""))):
        epoch = int(ckpt.stem.replace("weights_epoch", ""))
        ap50 = eval_faster_rcnn(ckpt, classes_path)
        frcnn_history.append({"epoch": epoch, "AP50": ap50, "checkpoint": str(ckpt)})
        print(f"  epoch {epoch}: AP50={ap50:.4f}", flush=True)
    best_frcnn = max(frcnn_history, key=lambda r: r["AP50"])
    results["Faster_R-CNN"] = {"history": frcnn_history, "best": best_frcnn}
    print(f"  -> best: epoch {best_frcnn['epoch']} (AP50={best_frcnn['AP50']:.4f})", flush=True)

    out_path = REPO_ROOT / "docs" / "experiments" / "2026-08-08_checkpoint_reselection_n30.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_path}", flush=True)


if __name__ == "__main__":
    main()

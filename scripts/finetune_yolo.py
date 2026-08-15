"""YOLO26系(n/s)をCLCXrayサブセットでファインチューニングする。

Faster R-CNNの実験（学習lossは下がり続けてもmAPは非線形にピークを打つ）を受けて、
YOLOも --checkpoint_interval エポックごとにチェックポイントを保存し、保有val画像
（xray_samples/、学習には一切使っていない保有画像）で真のmAPを測ってピークを探す。
Ultralytics自身が学習中に出すmAPは、今のdata.yamlではval:に学習データを流用して
いるため過学習の指標にしかならず、ここでは使わない。

使い方:
    python scripts/finetune_yolo.py --epochs 2 --name probe   # 実時間計測用の試し打ち
    python scripts/finetune_yolo.py --epochs 30 --checkpoint_interval 5 --name final_yolo26s
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

from coco_eval import compute_map
from ultralytics import YOLO

from cargo_inspection.detector import Detection

REPO_ROOT = Path(__file__).resolve().parent.parent
VAL_SAMPLES = sorted((REPO_ROOT / "xray_samples").glob("*.png"))


def evaluate_checkpoint(weights_path: Path, conf_threshold: float = 0.25) -> dict:
    model = YOLO(str(weights_path))
    predictions: dict[str, list[Detection]] = {}
    for img in VAL_SAMPLES:
        out = model.predict(source=str(img), conf=conf_threshold, verbose=False)
        dets = []
        for box in out[0].boxes:
            cls_id = int(box.cls.item())
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            dets.append(Detection(raw_class=out[0].names[cls_id], confidence=float(box.conf.item()), bbox=(x1, y1, x2, y2)))
        predictions[img.name] = dets
    return compute_map(predictions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--checkpoint_interval", type=int, default=0, help="0なら途中評価なし")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--name", default="probe")
    parser.add_argument(
        "--weights", default="yolo26s.pt", help="開始重み（初回はCOCO事前学習、2回目以降はチェックポイント）"
    )
    args = parser.parse_args()

    model = YOLO(args.weights)
    t0 = time.perf_counter()
    model.train(
        data=str(REPO_ROOT / "xray_train_yolo" / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(REPO_ROOT / "xray_train_runs"),
        name=args.name,
        exist_ok=True,
        verbose=True,
        save_period=args.checkpoint_interval if args.checkpoint_interval else -1,
    )
    elapsed = time.perf_counter() - t0
    print(f"\n=== total {elapsed:.1f}s for {args.epochs} epochs ({elapsed / args.epochs:.1f}s/epoch) ===")

    if args.checkpoint_interval:
        weights_dir = REPO_ROOT / "xray_train_runs" / args.name / "weights"
        history = []
        for ckpt in sorted(weights_dir.glob("epoch*.pt")):
            epoch_num = int(ckpt.stem.replace("epoch", ""))
            map_stats = evaluate_checkpoint(ckpt)
            history.append({"epoch": epoch_num, "map": map_stats, "checkpoint": str(ckpt)})
            print(f"  -> epoch {epoch_num}: AP50={map_stats['AP50']:.4f} AP={map_stats['AP']:.4f}", flush=True)

        if history:
            best = max(history, key=lambda r: r["map"]["AP50"])
            print(f"best epoch by AP50: {best['epoch']} (AP50={best['map']['AP50']:.4f})")
            (weights_dir.parent / "epoch_map_history.json").write_text(
                json.dumps({"history": history, "best_epoch": best["epoch"]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()

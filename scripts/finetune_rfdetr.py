"""RF-DETR(Nano/Small等)をCLCXrayサブセットでファインチューニングする。

RF-DETRはCOCO形式データセットをネイティブにサポートしており（dataset_file="coco"）、
xray_train/ が既に {train2017, val2017}/ + annotations/instances_{train2017,val2017}.json
というCOCOの標準レイアウトになっているため、そのまま dataset_dir として渡せる。

使い方:
    python scripts/finetune_rfdetr.py --epochs 2 --name probe   # 実時間計測用
    python scripts/finetune_rfdetr.py --epochs 30 --name final_rfdetr
    python scripts/finetune_rfdetr.py --epochs 60 --name final200_rfdetr_small --variant small
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from rfdetr import RFDETRNano, RFDETRSmall

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "xray_train"

VARIANTS = {"nano": RFDETRNano, "small": RFDETRSmall}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--name", default="probe")
    parser.add_argument("--variant", default="nano", choices=sorted(VARIANTS))
    args = parser.parse_args()

    out_dir = REPO_ROOT / "xray_train_runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    model = VARIANTS[args.variant]()

    t0 = time.perf_counter()
    model.train(
        dataset_dir=str(DATASET_DIR),
        dataset_file="coco",
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=str(out_dir),
        device="cpu",
    )
    elapsed = time.perf_counter() - t0
    print(f"=== total {elapsed:.1f}s for {args.epochs} epochs ({elapsed / args.epochs:.1f}s/epoch) ===")
    print(f"output_dir: {out_dir}")


if __name__ == "__main__":
    main()

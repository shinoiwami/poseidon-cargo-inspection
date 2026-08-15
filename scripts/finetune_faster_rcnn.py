"""torchvision Faster R-CNN(ResNet50-FPN)をCLCXrayサブセットでファインチューニングする。

torchvisionには Ultralytics/RF-DETR のような高水準 train() API が無いため、
COCO形式データセット読み込み・学習ループを自前で実装する。

エポック数と精度の関係は線形ではない（データが80枚と小さいため、途中から
過学習で悪化しうる）ため、--checkpoint_interval ごとに保有val画像(xray_samples/)
でmAPを測り、ピークのエポックを探す方式にしている。

使い方:
    python scripts/finetune_faster_rcnn.py --epochs 2 --name probe   # 実時間計測用
    python scripts/finetune_faster_rcnn.py --epochs 30 --checkpoint_interval 5 --name final_faster_rcnn
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.datasets import CocoDetection
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as tvf

REPO_ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = REPO_ROOT / "xray_train" / "train2017"
ANN_PATH = REPO_ROOT / "xray_train" / "annotations" / "instances_train2017.json"
VAL_SAMPLES = sorted((REPO_ROOT / "xray_samples").glob("*.png"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))
from coco_eval import compute_map  # noqa: E402

from cargo_inspection.detector import Detection  # noqa: E402


class CocoBoxDataset(CocoDetection):
    """CocoDetectionの出力を、torchvision detectionモデルが要求する
    {"boxes": ..., "labels": ...} 形式に変換する。

    torchvisionの検出モデルはラベル0を背景として予約するため、
    COCOのcategory_id(0始まり)に+1したものをラベルとして使う。
    """

    def __getitem__(self, idx: int):
        img, target = super().__getitem__(idx)
        boxes, labels = [], []
        for obj in target:
            x, y, w, h = obj["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(obj["category_id"] + 1)  # +1: 0は背景
        boxes_t = torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4))
        labels_t = torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        return tvf.to_tensor(img), {"boxes": boxes_t, "labels": labels_t}


def collate_fn(batch):
    return tuple(zip(*batch))


def evaluate_map(model, class_names: list[str], conf_threshold: float = 0.25) -> dict:
    """VAL_SAMPLESに対して現在のモデルでmAPを測る（学習ループの合間に呼ぶ）。"""
    model.eval()
    predictions: dict[str, list[Detection]] = {}
    with torch.no_grad():
        for img_path in VAL_SAMPLES:
            img_tensor = tvf.to_tensor(Image.open(img_path).convert("RGB"))
            output = model([img_tensor])[0]
            dets = []
            for label, score, box in zip(
                output["labels"].tolist(), output["scores"].tolist(), output["boxes"].tolist()
            ):
                if score < conf_threshold or label == 0:
                    continue
                x1, y1, x2, y2 = box
                dets.append(
                    Detection(raw_class=class_names[label - 1], confidence=score, bbox=(x1, y1, x2, y2))
                )
            predictions[img_path.name] = dets
    model.train()
    return compute_map(predictions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--checkpoint_interval", type=int, default=0, help="0なら途中評価なし")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--name", default="probe")
    args = parser.parse_args()

    ann = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    class_names = [c["name"] for c in sorted(ann["categories"], key=lambda c: c["id"])]
    num_classes = len(class_names) + 1  # +1: 背景

    dataset = CocoBoxDataset(str(IMG_DIR), str(ANN_PATH))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch, shuffle=True, collate_fn=collate_fn, num_workers=0
    )

    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)

    out_dir = REPO_ROOT / "xray_train_runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classes.json").write_text(json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8")

    epoch_map_history = []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        n_batches = 0
        for images, targets in loader:
            images = list(images)
            targets = [{k: v for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        print(f"epoch {epoch}/{args.epochs} loss={epoch_loss / max(n_batches, 1):.4f}", flush=True)

        if args.checkpoint_interval and epoch % args.checkpoint_interval == 0:
            ckpt_path = out_dir / f"weights_epoch{epoch}.pt"
            torch.save(model.state_dict(), ckpt_path)
            map_stats = evaluate_map(model, class_names)
            epoch_map_history.append({"epoch": epoch, "map": map_stats, "checkpoint": str(ckpt_path)})
            print(f"  -> epoch {epoch}: AP50={map_stats['AP50']:.4f} AP={map_stats['AP']:.4f}", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"=== total {elapsed:.1f}s for {args.epochs} epochs ({elapsed / args.epochs:.1f}s/epoch) ===")

    weights_path = out_dir / "weights_final.pt"
    torch.save(model.state_dict(), weights_path)
    print(f"saved final: {weights_path}")

    if epoch_map_history:
        best = max(epoch_map_history, key=lambda r: r["map"]["AP50"])
        print(f"best epoch by AP50: {best['epoch']} (AP50={best['map']['AP50']:.4f})")
        (out_dir / "epoch_map_history.json").write_text(
            json.dumps({"history": epoch_map_history, "best_epoch": best["epoch"]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

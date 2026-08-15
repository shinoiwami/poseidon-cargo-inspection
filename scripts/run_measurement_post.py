"""実験設計(docs/experiment_design.md)の③④を実行する。

③学習後の単体4モデル、④学習後のアンサンブル4組み合わせについて、
①②と同じ指標(mAP・レイテンシ・ピークメモリ・モデルサイズ)を測定し、
結果をJSONで保存する。使うチェックポイントは、各モデルのエポック別mAP計測で
ピークだったエポック（docs/experiments/参照）。

使い方:
    python scripts/run_measurement_post.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # cargo_inspectionをimport可能にする

from run_measurement import measure_detector  # noqa: E402
from measure_utils import trimmed_mean  # noqa: E402,F401 (measure_detectorが内部で使用)

from cargo_inspection.detector import (  # noqa: E402
    EnsembleDetector,
    FasterRcnnDetector,
    RfDetrDetector,
    YoloDetector,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# 各モデルのエポック別mAPでピークだったチェックポイント（200枚学習・n=30評価版、
# 学習ログの epoch_map_history.json / "best epoch by AP50" 行を参照。
# YOLO26n/26s/Faster R-CNNは学習中に既にn=30(xray_samples/)で評価済みなので
# 別途reselect_checkpoints_n30.py相当の再選定は不要。RF-DETRは今回中間checkpoint(.ckpt)が
# 残ったが、rfdetr.RFDETR.from_checkpointが読める形式ではなかった(.pth形式のみ対応)ため、
# 従来通りcheckpoint_best_regular.pthを採用する）
YOLO26N_CKPT = REPO_ROOT / "xray_train_runs" / "final200_yolo26n" / "weights" / "epoch35.pt"
YOLO26S_CKPT = REPO_ROOT / "xray_train_runs" / "final200_yolo26s" / "weights" / "epoch25.pt"
FASTER_RCNN_CKPT = REPO_ROOT / "xray_train_runs" / "final200_faster_rcnn" / "weights_epoch20.pt"
FASTER_RCNN_CLASSES = REPO_ROOT / "xray_train_runs" / "final200_faster_rcnn" / "classes.json"
RFDETR_CKPT = REPO_ROOT / "xray_train_runs" / "final200_rfdetr" / "checkpoint_best_regular.pth"

CONF_THRESHOLD = 0.25


def _weight_size_mb(path: Path) -> float | None:
    return path.stat().st_size / (1024 * 1024) if path.exists() else None


def main() -> None:
    for path in (YOLO26N_CKPT, YOLO26S_CKPT, FASTER_RCNN_CKPT, FASTER_RCNN_CLASSES, RFDETR_CKPT):
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

    print("loading fine-tuned detectors...", flush=True)
    yolo26n = YoloDetector(weights=str(YOLO26N_CKPT), confidence_threshold=CONF_THRESHOLD)
    yolo26s = YoloDetector(weights=str(YOLO26S_CKPT), confidence_threshold=CONF_THRESHOLD)
    rfdetr = RfDetrDetector(confidence_threshold=CONF_THRESHOLD, checkpoint_path=str(RFDETR_CKPT))
    faster_rcnn = FasterRcnnDetector(
        confidence_threshold=CONF_THRESHOLD,
        checkpoint_path=str(FASTER_RCNN_CKPT),
        classes_path=str(FASTER_RCNN_CLASSES),
    )

    size_yolo26n = _weight_size_mb(YOLO26N_CKPT)
    size_yolo26s = _weight_size_mb(YOLO26S_CKPT)
    size_rfdetr = _weight_size_mb(RFDETR_CKPT)
    size_faster_rcnn = _weight_size_mb(FASTER_RCNN_CKPT)

    results = {"stage": "post_finetune", "3_solo": {}, "4_ensemble": {}}

    # ③ 単体4モデル（ファインチューニング後）
    results["3_solo"]["YOLO26n"] = measure_detector("YOLO26n(post)", yolo26n, size_yolo26n)
    results["3_solo"]["YOLO26s"] = measure_detector("YOLO26s(post)", yolo26s, size_yolo26s)
    results["3_solo"]["RF-DETR_Nano"] = measure_detector("RF-DETR Nano(post)", rfdetr, size_rfdetr)
    results["3_solo"]["Faster_R-CNN"] = measure_detector("Faster R-CNN(post)", faster_rcnn, size_faster_rcnn)

    # ④ アンサンブル4組み合わせ（ファインチューニング後、既にロード済みのインスタンスを使い回す）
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
        results["4_ensemble"][combo_name] = measure_detector(f"{combo_name}(post)", ensemble, total_size)

    out_path = REPO_ROOT / "docs" / "experiments" / "2026-08-10_measurement_3_4_post_finetune_200img_n40.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_path}", flush=True)


if __name__ == "__main__":
    main()

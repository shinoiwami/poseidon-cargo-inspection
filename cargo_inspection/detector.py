"""物体検出バックエンドの抽象化。

複数の検出モデルを同じ Detection 形式で扱えるようにする。各バックエンドの
ライブラリ（ultralytics, rfdetr）は、そのバックエンドを実際に使う時にだけ
import する（pipeline のロジックは、使わないバックエンドの重い依存が
未インストールでもテストできるようにするため）。

モデル選定の経緯・理由は docs/model_selection.md、実測比較は
docs/model_comparison.md を参照。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Detection:
    raw_class: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    agreement: int = 1  # 何個の検出器がこのクラスを検出したか（アンサンブル以外は常に1）


class Detector(Protocol):
    def detect(self, image_path: Path) -> list[Detection]: ...


class YoloDetector:
    """Ultralytics YOLO（YOLO26系など）による検出。"""

    def __init__(self, weights: str = "yolo26s.pt", confidence_threshold: float = 0.25):
        from ultralytics import YOLO

        self._model = YOLO(weights)
        self._confidence_threshold = confidence_threshold

    def detect(self, image_path: Path) -> list[Detection]:
        results = self._model.predict(
            source=str(image_path), conf=self._confidence_threshold, verbose=False
        )
        detections: list[Detection] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls.item())
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        raw_class=names[class_id],
                        confidence=float(box.conf.item()),
                        bbox=(x1, y1, x2, y2),
                    )
                )
        return detections


_RFDETR_MODEL_CLASSES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "base": "RFDETRBase",
    "large": "RFDETRLarge",
}


class RfDetrDetector:
    """Roboflow RF-DETR による検出。

    COCO事前学習のままの場合、class_id は連番の model.class_names ではなく、
    間の抜けたCOCO公式ID（例: scissors=87）で返ってくるため、ラベル変換には
    rfdetr.assets.coco_classes.COCO_CLASSES を使う必要がある
    （model.class_names を直接インデックスすると別のクラスに化ける）。

    checkpoint_path を指定した場合はファインチューニング済みモデルとして扱う。
    CLCXrayのようにカテゴリIDが0始まり連番のデータで学習した場合、
    class_id はそのまま model.class_names のインデックスと一致する
    （COCO公式IDのような欠番はない）。
    """

    def __init__(
        self,
        variant: str = "nano",
        confidence_threshold: float = 0.25,
        checkpoint_path: str | None = None,
    ):
        import rfdetr

        if checkpoint_path is not None:
            self._model = rfdetr.RFDETR.from_checkpoint(checkpoint_path, trust_checkpoint=True)
            self._class_names: list[str] | None = list(self._model.class_names)
        else:
            try:
                model_cls_name = _RFDETR_MODEL_CLASSES[variant]
            except KeyError:
                choices = ", ".join(sorted(_RFDETR_MODEL_CLASSES))
                raise ValueError(f"unknown RF-DETR variant: {variant!r} (choices: {choices})") from None
            self._model = getattr(rfdetr, model_cls_name)()
            self._class_names = None

        self._confidence_threshold = confidence_threshold

    def detect(self, image_path: Path) -> list[Detection]:
        det = self._model.predict(str(image_path), threshold=self._confidence_threshold)
        detections: list[Detection] = []
        for cls_id, confidence, bbox in zip(
            det.class_id.tolist(), det.confidence.tolist(), det.xyxy.tolist()
        ):
            x1, y1, x2, y2 = (float(v) for v in bbox)
            if self._class_names is not None:
                # モデルが group_detr>1 のクエリ構造で学習されている場合など、
                # デコーダのクエリ数分の生class_idがクラス数を超えて返ってくることがある
                # （rfdetr自身も「unmapped class_id」として空文字にマッピングしている）。
                # そのような検出は実クラスではないため捨てる。
                if not (0 <= int(cls_id) < len(self._class_names)):
                    continue
                raw_class = self._class_names[int(cls_id)]
            else:
                from rfdetr.assets.coco_classes import COCO_CLASSES

                raw_class = COCO_CLASSES.get(int(cls_id), f"class_{cls_id}")
            detections.append(
                Detection(raw_class=raw_class, confidence=float(confidence), bbox=(x1, y1, x2, y2))
            )
        return detections


class FasterRcnnDetector:
    """torchvision Faster R-CNN(ResNet50-FPN) による検出。

    RF-DETR(Transformer)とはアーキテクチャが異なるため、両者の誤検知が
    相関しにくい。ライセンスもBSD-3-Clause(Meta/米国)でクリアなので、
    アンサンブルの相方として採用する（YOLOはAGPL-3.0でソース開示が
    絡むため、防御ロジックの相方には使わない。docs/model_selection.md参照）。

    checkpoint_path + classes_path を指定した場合は、scripts/finetune_faster_rcnn.py
    で出力したファインチューニング済みモデル（独自クラス数のヘッド）を読み込む。
    """

    def __init__(
        self,
        confidence_threshold: float = 0.25,
        checkpoint_path: str | None = None,
        classes_path: str | None = None,
    ):
        import json

        import torch
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_Weights,
            fasterrcnn_resnet50_fpn,
        )
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        self._torch = torch

        if checkpoint_path is not None:
            class_names = json.loads(Path(classes_path).read_text(encoding="utf-8"))
            # weights_backbone=None: ImageNetの事前学習済みバックボーンは、この直後に
            # ファインチューニング済みcheckpointで上書きされるため無駄なダウンロードになる。
            # オフライン動作（ネットワークなし環境でのデモ）のためにも省略する。
            model = fasterrcnn_resnet50_fpn(
                weights=None, weights_backbone=None, box_score_thresh=confidence_threshold
            )
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(class_names) + 1)
            model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
            self._preprocess = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.transforms()
            self._categories = ["__background__", *class_names]
        else:
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            model = fasterrcnn_resnet50_fpn(weights=weights, box_score_thresh=confidence_threshold)
            self._preprocess = weights.transforms()
            self._categories = weights.meta["categories"]

        model.eval()
        self._model = model

    def detect(self, image_path: Path) -> list[Detection]:
        from torchvision.io import read_image

        img = read_image(str(image_path))
        batch = [self._preprocess(img)]
        with self._torch.no_grad():
            output = self._model(batch)[0]

        detections: list[Detection] = []
        for label, score, box in zip(
            output["labels"].tolist(), output["scores"].tolist(), output["boxes"].tolist()
        ):
            x1, y1, x2, y2 = (float(v) for v in box)
            detections.append(
                Detection(
                    raw_class=self._categories[label],
                    confidence=float(score),
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections


class EnsembleDetector:
    """複数の検出器の結果を、どちらか一方だけの検出でも取りこぼさずに統合するアンサンブル。

    単一モデル（特にRF-DETR Nano）は「未知の物体に高信頼度で誤検知する」ことがある
    （docs/model_comparison.md の bokken.jpg / handbag_person.jpg 参照）。当初は
    「両方の検出器が一致した時だけ採用」というAND方式を試したが、これは
    knife.jpgで本物のナイフをまるごと見逃す事故を起こした（Faster R-CNN側が
    このナイフを「chair」と誤認識し、knifeというクラス名を一度も出さなかったため）。
    保安検査では見逃し(False Negative)は誤アラート(False Positive)より
    コストが高いため、検出は一切捨てず、代わりに「何個の検出器が同じクラスを
    検出したか」を agreement として記録する方式に変更した。優先度付けは
    pipeline側で danger_level × confidence として計算し、agreement は
    人間が確認する際の参考情報として別途残す。

    注意: bbox の重なり(IoU)までは見ておらず、画像内で複数の検出器が
    同じクラス名を検出したかどうかというクラスレベルの一致判定に留まる。
    一致した場合の confidence は、検出器間で最も弱い（保守的な）値を採用する。
    """

    def __init__(self, detectors: list[Detector]):
        if len(detectors) < 2:
            raise ValueError("ensemble requires at least 2 detectors")
        self._detectors = detectors

    def detect(self, image_path: Path) -> list[Detection]:
        per_detector_results = [d.detect(image_path) for d in self._detectors]

        # 検出器ごとに、クラスごとの最大confidence検出を代表として選ぶ
        best_per_detector: list[dict[str, Detection]] = []
        for results in per_detector_results:
            best: dict[str, Detection] = {}
            for det in results:
                if det.raw_class not in best or det.confidence > best[det.raw_class].confidence:
                    best[det.raw_class] = det
            best_per_detector.append(best)

        all_classes: set[str] = set()
        for best in best_per_detector:
            all_classes |= best.keys()

        merged: list[Detection] = []
        for raw_class in all_classes:
            matches = [best[raw_class] for best in best_per_detector if raw_class in best]
            weakest = min(matches, key=lambda d: d.confidence)
            merged.append(
                Detection(
                    raw_class=raw_class,
                    confidence=weakest.confidence,
                    bbox=weakest.bbox,
                    agreement=len(matches),
                )
            )
        return merged


class AndEnsembleDetector:
    """複数の検出器が同じクラスで一致した時だけ採用するアンサンブル（研究比較専用）。

    本番の EnsembleDetector（OR方式）とは逆の設計で、警告を絞りたい現場ニーズの
    検証用に用意した。**本番の検出ロジックとしては使わないこと** — AND方式は
    knife.jpgで本物のナイフを見逃す事故を起こした経緯があり(EnsembleDetectorの
    docstring参照)、見逃しリスクをEnsembleDetectorより高める。一致した場合の
    confidenceは、検出器間で最も弱い（保守的な）値を採用する。
    """

    def __init__(self, detectors: list[Detector]):
        if len(detectors) < 2:
            raise ValueError("ensemble requires at least 2 detectors")
        self._detectors = detectors

    def detect(self, image_path: Path) -> list[Detection]:
        per_detector_results = [d.detect(image_path) for d in self._detectors]
        best_per_detector: list[dict[str, Detection]] = []
        for results in per_detector_results:
            best: dict[str, Detection] = {}
            for det in results:
                if det.raw_class not in best or det.confidence > best[det.raw_class].confidence:
                    best[det.raw_class] = det
            best_per_detector.append(best)

        common_classes = set(best_per_detector[0].keys())
        for best in best_per_detector[1:]:
            common_classes &= best.keys()

        merged: list[Detection] = []
        for raw_class in common_classes:
            matches = [best[raw_class] for best in best_per_detector]
            weakest = min(matches, key=lambda d: d.confidence)
            merged.append(
                Detection(
                    raw_class=raw_class,
                    confidence=weakest.confidence,
                    bbox=weakest.bbox,
                    agreement=len(matches),
                )
            )
        return merged


def create_detector(backend: str, model: str, confidence_threshold: float = 0.25) -> Detector:
    if backend == "yolo":
        return YoloDetector(weights=model, confidence_threshold=confidence_threshold)
    if backend == "rfdetr":
        return RfDetrDetector(variant=model, confidence_threshold=confidence_threshold)
    if backend == "ensemble":
        # 商用利用を想定した構成（YOLOのAGPL-3.0開示義務を避ける）。
        # docs/model_selection.md 参照。
        return EnsembleDetector(
            [
                RfDetrDetector(variant="nano", confidence_threshold=confidence_threshold),
                FasterRcnnDetector(confidence_threshold=confidence_threshold),
            ]
        )
    if backend == "ensemble-yolo":
        # 非商用（研究目的等）で、AGPL-3.0のライセンス制約を気にしない場合の構成。
        # model 引数は YOLO の重みファイル名として扱う。
        return EnsembleDetector(
            [
                RfDetrDetector(variant="nano", confidence_threshold=confidence_threshold),
                FasterRcnnDetector(confidence_threshold=confidence_threshold),
                YoloDetector(weights=model, confidence_threshold=confidence_threshold),
            ]
        )
    raise ValueError(
        f"unknown backend: {backend!r} (choices: 'yolo', 'rfdetr', 'ensemble', 'ensemble-yolo')"
    )

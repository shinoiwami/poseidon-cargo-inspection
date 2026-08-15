"""CLI: ローカル画像を検査し、結果をファイルに書き出す。

使い方:
    python -m cargo_inspection samples/test1.jpg
    python -m cargo_inspection samples/test1.jpg --output outputs/test1.json
    python -m cargo_inspection samples/test1.jpg --backend yolo --model yolo26s.pt
    python -m cargo_inspection samples/test1.jpg --backend rfdetr --model nano
    python -m cargo_inspection samples/test1.jpg --backend ensemble
    python -m cargo_inspection samples/test1.jpg --backend ensemble-yolo --model yolo26s.pt

検出バックエンドの選定理由は docs/model_selection.md、
アンサンブル(多重防御)の設計は docs/model_comparison.md を参照。
ensemble は商用利用を想定した構成（YOLO抜き）、ensemble-yolo は非商用/研究目的で
AGPL-3.0を気にしない場合の構成（YOLO込み、--modelはYOLOの重みファイル名）。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .annotations import AnnotationTable
from .detector import create_detector
from .pipeline import InspectionPipeline
from .report import write_result
from .stop_list import StopList

REPO_ROOT = Path(__file__).resolve().parent.parent

_DEFAULT_MODEL = {
    "yolo": "yolo26s.pt",
    "rfdetr": "nano",
    "ensemble": "nano",
    "ensemble-yolo": "yolo26s.pt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ローカル画像を検査し、結果をファイルに書き出す")
    parser.add_argument("image", type=Path, help="検査対象の画像ファイルパス")
    parser.add_argument(
        "--output", type=Path, default=None, help="結果の出力先（省略時は outputs/<画像名>.json）"
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=REPO_ROOT / "config" / "annotations.yaml",
        help="アノテーション定義ファイル",
    )
    parser.add_argument(
        "--stop-list",
        type=Path,
        default=REPO_ROOT / "config" / "stop_list.yaml",
        help="止めるべきものリスト定義ファイル",
    )
    parser.add_argument(
        "--backend",
        choices=["yolo", "rfdetr", "ensemble", "ensemble-yolo"],
        default="rfdetr",
        help="検出バックエンド（既定: rfdetr。docs/model_selection.md参照）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="backend=yoloなら重みファイル名(例: yolo26s.pt)、"
        "backend=rfdetrならモデルサイズ(nano/small/medium/base/large)。省略時はbackendごとの既定値",
    )
    parser.add_argument("--confidence", type=float, default=0.25, help="検出の信頼度しきい値")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or (REPO_ROOT / "outputs" / f"{args.image.stem}.json")
    model = args.model or _DEFAULT_MODEL[args.backend]

    annotations = AnnotationTable(args.annotations)
    stop_list = StopList(args.stop_list)
    detector = create_detector(backend=args.backend, model=model, confidence_threshold=args.confidence)
    pipeline = InspectionPipeline(detector=detector, annotations=annotations, stop_list=stop_list)

    result = pipeline.inspect(args.image)
    write_result(result, output_path)

    status = "要確認" if result.flagged else "問題なし"
    print(f"[{status}] {args.image} -> {output_path}")


if __name__ == "__main__":
    main()

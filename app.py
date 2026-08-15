"""Cargo Inspection AI のGradioデモ。

主判定はRF-DETR Nano単体（200枚学習版、n=40計測でAP50最良）。参考情報として
他の単体モデル・アンサンブル全パターン(OR/AND、YOLO26nを標準として使用。
docs/experiments/2026-08-10_measurement_ensemble_yolo26n_200img_summary.md参照)を
一つの画面にまとめて表示する（トグル切り替えではなく一度に全部見せる方式。
docs/experiment_design.md「その後の計画」参照）。

プライバシー対応: アップロードされた画像は判定処理の間だけ一時ファイルとして
保持し、判定が終わったら削除する。ディスクに永続保存はしない。

使い方:
    python app.py
起動後、表示されるlocalhost URLをブラウザで開く。
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr

from cargo_inspection.annotations import AnnotationTable
from cargo_inspection.detector import (
    AndEnsembleDetector,
    Detector,
    EnsembleDetector,
    FasterRcnnDetector,
    RfDetrDetector,
    YoloDetector,
)
from cargo_inspection.pipeline import InspectionPipeline, InspectionResult
from cargo_inspection.stop_list import StopList

REPO_ROOT = Path(__file__).resolve().parent
CONF_THRESHOLD = 0.25

# 200枚学習版のベストチェックポイント（docs/experiments/2026-08-10_*_200img*.md参照）。
YOLO26N_CKPT = REPO_ROOT / "xray_train_runs" / "final200_yolo26n" / "weights" / "epoch35.pt"
YOLO26S_CKPT = REPO_ROOT / "xray_train_runs" / "final200_yolo26s" / "weights" / "epoch25.pt"
RFDETR_CKPT = REPO_ROOT / "xray_train_runs" / "final200_rfdetr" / "checkpoint_best_regular.pth"
FASTER_RCNN_CKPT = REPO_ROOT / "xray_train_runs" / "final200_faster_rcnn" / "weights_epoch20.pt"
FASTER_RCNN_CLASSES = REPO_ROOT / "xray_train_runs" / "final200_faster_rcnn" / "classes.json"

PRIMARY_MODEL_NAME = "RF-DETR Nano（単体・主判定）"


def _load_detectors() -> dict[str, Detector]:
    print("loading detectors...", flush=True)
    yolo26n = YoloDetector(weights=str(YOLO26N_CKPT), confidence_threshold=CONF_THRESHOLD)
    yolo26s = YoloDetector(weights=str(YOLO26S_CKPT), confidence_threshold=CONF_THRESHOLD)
    rfdetr = RfDetrDetector(confidence_threshold=CONF_THRESHOLD, checkpoint_path=str(RFDETR_CKPT))
    faster_rcnn = FasterRcnnDetector(
        confidence_threshold=CONF_THRESHOLD,
        checkpoint_path=str(FASTER_RCNN_CKPT),
        classes_path=str(FASTER_RCNN_CLASSES),
    )

    detectors: dict[str, Detector] = {
        PRIMARY_MODEL_NAME: rfdetr,
        "YOLO26n（単体）": yolo26n,
        "YOLO26s（単体）": yolo26s,
        "Faster R-CNN（単体）": faster_rcnn,
    }

    ensemble_members = {
        "YOLO26n+RF-DETR": [yolo26n, rfdetr],
        "YOLO26n+FasterRCNN": [yolo26n, faster_rcnn],
        "RF-DETR+FasterRCNN": [rfdetr, faster_rcnn],
        "YOLO26n+RF-DETR+FasterRCNN": [yolo26n, rfdetr, faster_rcnn],
    }
    for combo_name, members in ensemble_members.items():
        detectors[f"{combo_name}（OR）"] = EnsembleDetector(members)
        detectors[f"{combo_name}（AND）"] = AndEnsembleDetector(members)

    print(f"loaded {len(detectors)} detector configurations", flush=True)
    return detectors


_DETECTORS = _load_detectors()
_ANNOTATIONS = AnnotationTable(REPO_ROOT / "config" / "annotations_xray.yaml")
_STOP_LIST = StopList(REPO_ROOT / "config" / "stop_list_xray.yaml")
_PIPELINES = {
    name: InspectionPipeline(detector=det, annotations=_ANNOTATIONS, stop_list=_STOP_LIST)
    for name, det in _DETECTORS.items()
}


def _to_annotated(image_path: Path, result: InspectionResult):
    boxes = [(obj.bbox, f"{obj.label} {obj.confidence:.2f}") for obj in result.objects]
    return (str(image_path), boxes)


def _primary_verdict_markdown(result: InspectionResult) -> str:
    if not result.flagged:
        return "## 判定: 問題なし\n危険物として登録されている物体は検出されませんでした。"

    flagged_objects = [o for o in result.objects if o.flagged]
    top = flagged_objects[0]  # priority降順に既にソート済み(pipeline側)
    lines = [
        "## 判定: 要確認",
        f"**最優先項目**: {top.label}（確信度 {top.confidence:.2f}）",
        "",
        "優先度 = 危険度(danger_level) × 検出確信度(confidence)",
        f"= {top.danger_level:.1f} × {top.confidence:.2f} = **{top.priority:.3f}**",
        "",
        f"画像全体の優先度スコア: **{result.priority:.3f}**",
    ]
    if len(flagged_objects) > 1:
        lines.append("")
        lines.append(f"他に{len(flagged_objects) - 1}件の要確認項目があります（下の一覧参照）。")
    return "\n".join(lines)


def _reference_table(results: dict[str, InspectionResult]) -> list[list]:
    rows = []
    for name, result in results.items():
        if name == PRIMARY_MODEL_NAME:
            continue
        status = "要確認" if result.flagged else "問題なし"
        priority = f"{result.priority:.3f}" if result.priority is not None else "-"
        top_label = result.objects[0].label if result.objects else "-"
        rows.append([name, status, priority, top_label, len(result.objects)])
    # 単体 -> OR -> AND の順、各グループ内は優先度降順
    def sort_key(row):
        name = row[0]
        group = 0 if "（単体）" in name else (1 if "（OR）" in name else 2)
        priority = float(row[2]) if row[2] != "-" else -1.0
        return (group, -priority)

    rows.sort(key=sort_key)
    return rows


def inspect_image(image_path: str):
    if image_path is None:
        return None, "画像をアップロードしてください。", []

    # アップロード画像は判定中だけ一時ファイルとして扱い、終わったら削除する（永続保存しない）。
    with tempfile.TemporaryDirectory(prefix="cargo_inspection_") as tmp_dir:
        tmp_path = Path(tmp_dir) / Path(image_path).name
        tmp_path.write_bytes(Path(image_path).read_bytes())

        results = {name: pipeline.inspect(tmp_path) for name, pipeline in _PIPELINES.items()}
        primary_result = results[PRIMARY_MODEL_NAME]

        annotated = _to_annotated(tmp_path, primary_result)
        verdict_md = _primary_verdict_markdown(primary_result)
        table = _reference_table(results)
        # ここでTemporaryDirectoryを抜けると一時ファイルは自動削除される。

    return annotated, verdict_md, table


with gr.Blocks(title="Cargo Inspection AI デモ") as demo:
    gr.Markdown(
        "# Cargo Inspection AI デモ（研究プロトタイプ）\n"
        "X線画像をアップロードすると、主判定モデル(RF-DETR Nano単体)の結果に加えて、"
        "他モデル・アンサンブル全パターンの参考結果を一度に表示します。"
        "アップロード画像は判定後にサーバから削除されます。"
    )
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="filepath", label="X線画像をアップロード")
            submit_btn = gr.Button("判定する", variant="primary")
        with gr.Column(scale=1):
            annotated_output = gr.AnnotatedImage(label="主判定(RF-DETR Nano)の検出結果")
            verdict_output = gr.Markdown(label="主判定")

    gr.Markdown("## 参考情報: 他モデル・アンサンブル全パターン")
    reference_output = gr.Dataframe(
        headers=["モデル/組み合わせ", "判定", "優先度", "最優先の検出", "検出数"],
        label=None,
    )

    submit_btn.click(
        fn=inspect_image,
        inputs=[image_input],
        outputs=[annotated_output, verdict_output, reference_output],
    )

if __name__ == "__main__":
    demo.launch()

"""Cargo Inspection AI のGradioデモ。

主判定はRF-DETR Nano単体（200枚学習版、n=40計測でAP50最良）。参考情報として
他の単体モデル・アンサンブル全パターン(OR/AND、YOLO26nを標準として使用。
docs/experiments/2026-08-10_measurement_ensemble_yolo26n_200img_summary.md参照)を
一つの画面にまとめて表示する（トグル切り替えではなく一度に全部見せる方式。
docs/experiment_design.md「その後の計画」参照）。

プライバシー対応: アップロードされた画像は判定処理の間だけ一時ファイルとして
保持し、判定が終わったら削除する。ディスクに永続保存はしない。

表示言語: 基本は英語、日本語は小さく併記する（POSEIDONが将来international展開を
見込むため）。RF-DETR/YOLO等の固有名詞や OR/AND のようにもとより英語のみだった
箇所はそのまま英語のみでよい。

配色: POSEIDON(海洋)を意識し、Gradioデフォルトのオレンジではなく海色(teal)を使う。

使い方:
    python app.py
起動後、表示されるlocalhost URLをブラウザで開く。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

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

PRIMARY_MODEL_NAME = "RF-DETR Nano (Solo, Primary)"
_ALERT_RED = "#B71C1C"  # 検査員への警報を意識した濃い赤


def _alert(text: str) -> str:
    return f'<span style="color:{_ALERT_RED}">{text}</span>'

# config/annotations_xray.yaml の日本語labelに対応する英語表示名（デモ表示専用、
# cargo_inspection側のlabel自体は変更しない）。
_EN_LABEL = {
    "刃物(ブレード)": "Blade",
    "はさみ": "Scissors",
    "ナイフ": "Knife",
    "短剣": "Dagger",
    "十徳ナイフ": "Swiss Army Knife",
    "ペットボトル": "Plastic Bottle",
    "缶": "Can",
    "水筒": "Vacuum Cup",
    "ガラス瓶": "Glass Bottle",
    "紙パック飲料": "Carton Drink",
    "缶(ブリキ)": "Tin",
    "スプレー缶": "Spray Can",
}


def _bilingual_label(label_ja: str) -> str:
    en = _EN_LABEL.get(label_ja, label_ja)
    return f"{en}({label_ja})" if en != label_ja else label_ja


def _bl(en: str, ja: str) -> str:
    """Markdown内で使う、英語主・日本語小さく併記のHTML断片。"""
    return f"{en}<br><small>{ja}</small>"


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
        "YOLO26n (Solo)": yolo26n,
        "YOLO26s (Solo)": yolo26s,
        "Faster R-CNN (Solo)": faster_rcnn,
    }

    ensemble_members = {
        "YOLO26n+RF-DETR": [yolo26n, rfdetr],
        "YOLO26n+FasterRCNN": [yolo26n, faster_rcnn],
        "RF-DETR+FasterRCNN": [rfdetr, faster_rcnn],
        "YOLO26n+RF-DETR+FasterRCNN": [yolo26n, rfdetr, faster_rcnn],
    }
    for combo_name, members in ensemble_members.items():
        detectors[f"{combo_name} (OR)"] = EnsembleDetector(members)
        detectors[f"{combo_name} (AND)"] = AndEnsembleDetector(members)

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
    # gr.AnnotatedImage は bbox に整数座標を要求する（numpyのスライスに使うため）。
    # Detection.bbox は検出器の生float座標なので、四捨五入してintにキャストする。
    boxes = [
        (
            tuple(int(round(v)) for v in obj.bbox),
            f"{_bilingual_label(obj.label)} {obj.confidence:.2f}",
        )
        for obj in result.objects
    ]
    # ファイルパスのまま返すと、Gradio側がレスポンス生成時に読みに行った時点で
    # 一時ディレクトリが既に削除済み(判定後即削除のプライバシー対応)というレースコンディションが
    # 起きうる。ここでピクセルデータをメモリに読み込んでから返すことで回避する。
    image = Image.open(image_path)
    image.load()
    return (image, boxes)


def _primary_verdict_markdown(result: InspectionResult) -> str:
    if not result.flagged:
        return f"## {_bl('Verdict: Clear', '判定: 問題なし')}\n\n" + _bl(
            "No registered prohibited item was detected.",
            "危険物として登録されている物体は検出されませんでした。",
        )

    flagged_objects = [o for o in result.objects if o.flagged]
    top = flagged_objects[0]  # priority降順に既にソート済み(pipeline側)
    # 「Verdict:」「判定:」はラベルとして黒のまま、状態部分だけ赤くする。
    # _bl()を2回ネストすると<br>が二重に入って行がずれるので、ここは手組みする。
    heading = (
        f"Verdict: {_alert(f'Needs Review — {result.priority:.3f}')}"
        f"<br><small>判定: {_alert('要確認')}</small>"
    )
    lines = [
        f"## {heading}",
        "",
        f"**{_bl('Top Item', '最優先項目')}**: {_alert(_bilingual_label(top.label))} "
        f"(confidence(確信度) {top.confidence:.2f})",
        "",
        _bl(
            "Priority = danger_level &times; confidence",
            "優先度 = 危険度(danger_level) × 検出確信度(confidence)",
        ),
        f"= {top.danger_level:.1f} &times; {top.confidence:.2f} = {_alert(f'**{top.priority:.3f}**')}",
    ]
    if len(flagged_objects) > 1:
        lines.append("")
        lines.append(
            _bl(
                f"{len(flagged_objects) - 1} more item(s) need review (see table below).",
                f"他に{len(flagged_objects) - 1}件の要確認項目があります（下の一覧参照）。",
            )
        )
    return "\n".join(lines)


def _reference_table(results: dict[str, InspectionResult]) -> list[list]:
    raw_rows = []
    for name, result in results.items():
        if name == PRIMARY_MODEL_NAME:
            continue
        group = 0 if "(Solo)" in name else (1 if "(OR)" in name else 2)
        priority_value = result.priority if result.priority is not None else -1.0
        top_label = _bilingual_label(result.objects[0].label) if result.objects else "-"
        raw_rows.append((group, priority_value, name, result.flagged, result.priority, top_label, len(result.objects)))

    # Solo -> OR -> AND の順、各グループ内は優先度降順。並び替えは色付け前の生値で行う。
    raw_rows.sort(key=lambda r: (r[0], -r[1]))

    rows = []
    for _, _, name, flagged, priority, top_label, n_detections in raw_rows:
        status = "Needs Review" if flagged else "Clear"
        priority_text = f"{priority:.3f}" if priority is not None else "-"
        if flagged:
            status = _alert(status)
            priority_text = _alert(priority_text)
            top_label = _alert(top_label)
        rows.append([name, status, priority_text, top_label, n_detections])
    return rows


def inspect_image(image_path: str):
    if image_path is None:
        return None, _bl("Please upload an image.", "画像をアップロードしてください。"), []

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


# ロイヤルネイビー寄りの紺（Gradio標準の"blue"より暗く、彩度を落とした色調）。
_NAVY = gr.themes.colors.Color(
    name="navy",
    c50="#eef1f8",
    c100="#d3daed",
    c200="#a7b6db",
    c300="#7b91c9",
    c400="#4f6cb7",
    c500="#2c4d8c",
    c600="#20396b",
    c700="#182b52",
    c800="#101d38",
    c900="#0a1326",
    c950="#050a15",
)
_THEME = gr.themes.Default(primary_hue=_NAVY, secondary_hue="sky", neutral_hue="slate")

_CUSTOM_CSS = """
#reference-heading { margin-bottom: -0.75rem !important; padding-bottom: 0 !important; }
#reference-table { margin-top: 0 !important; }
"""

with gr.Blocks(title="Security Screening AI") as demo:
    gr.Markdown(
        f"# {_bl('Security Screening AI <strong>(Research Purpose Only)</strong>', 'セキュリティスクリーニングAI<strong>（研究目的限定）</strong>')}\n\n"
        + _bl(
            "Upload an X-ray image to see the primary verdict (solo RF-DETR Nano) alongside every "
            "solo/ensemble reference result at once. Uploaded images are deleted from the server "
            "after judgment.",
            "X線画像をアップロードすると、主判定モデル(RF-DETR Nano単体)の結果に加えて、"
            "他モデル・アンサンブル全パターンの参考結果を一度に表示します。"
            "アップロード画像は判定後にサーバから削除されます。",
        )
    )
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="filepath", label="Upload X-ray Image (X線画像をアップロード)")
            submit_btn = gr.Button("Inspect (判定する)", variant="primary")
        with gr.Column(scale=1):
            annotated_output = gr.AnnotatedImage(
                label="Primary Verdict Detections / RF-DETR Nano (主判定の検出結果)"
            )
            verdict_output = gr.Markdown(label="Primary Verdict (主判定)")

    gr.Markdown(
        "<hr style='margin-top:1.5em;margin-bottom:1em;'>\n\n"
        f"## {_bl('Reference: All Solo/Ensemble Results', '参考情報: 他モデル・アンサンブル全パターン')}",
        elem_id="reference-heading",
    )
    reference_output = gr.Dataframe(
        headers=["Model/Combo (組み合わせ)", "Verdict (判定)", "Priority (優先度)", "Top Detection (検出)", "# Detections (件数)"],
        datatype=["str", "markdown", "markdown", "markdown", "number"],
        label=None,
        elem_id="reference-table",
    )

    submit_btn.click(
        fn=inspect_image,
        inputs=[image_input],
        outputs=[annotated_output, verdict_output, reference_output],
    )

if __name__ == "__main__":
    # server_name="0.0.0.0" + PORT環境変数の尊重は、コンテナ実行(Cloud Run/Container Apps/
    # Fargate等)がどのクラウドでもポート待受を要求する共通仕様のため。ローカル実行時は
    # PORT未設定なら8080にフォールバックし、挙動は変わらない。
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 8080)),
        theme=_THEME,
        css=_CUSTOM_CSS,
        # Gradio 6ではlaunch(show_api=False)が廃止され、footer_linksに置き換わった。
        # "api"を除外することでAPI機能自体は維持したまま「Use via API」表示のみ隠す。
        footer_links=["gradio", "settings"],
    )

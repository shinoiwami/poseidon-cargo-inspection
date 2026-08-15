"""検出結果をCLCXrayの正解ラベル(instances_val2017.json)に対してmAP評価する。

クラス名の扱いについて: 学習前(COCO語彙)のモデルの予測クラス名は、CLCXrayの
12クラス語彙とほぼ一致しない（例外: knife, scissorsは両方に存在する）。
本モジュールは raw_class の文字列が正解カテゴリ名と完全一致する予測だけを
評価対象にする（一致しない予測は「このカテゴリでは検出なし」として扱われ、
mAPには反映されない）。これは学習前後の差を見るための意図的な設計で、
docs/experiment_design.md に明記している。
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # cargo_inspectionをimport可能にする

from cargo_inspection.detector import Detection
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO_ROOT = Path(__file__).resolve().parent.parent
GT_PATH = REPO_ROOT / "xray_samples" / "instances_val2017.json"


def compute_map(predictions_by_filename: dict[str, list[Detection]]) -> dict:
    """predictions_by_filename: {画像ファイル名: [Detection, ...]}

    戻り値: pycocotoolsの標準12指標(dict化したもの)。
    """
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    name_to_filename_id = {im["file_name"]: im["id"] for im in gt["images"]}
    cat_name_to_id = {c["name"]: c["id"] for c in gt["categories"]}

    # 評価対象は実際にローカルにある画像＋予測を渡された画像の積集合
    eval_image_ids = [name_to_filename_id[f] for f in predictions_by_filename if f in name_to_filename_id]
    gt_filtered = {
        **gt,
        "images": [im for im in gt["images"] if im["id"] in eval_image_ids],
        "annotations": [a for a in gt["annotations"] if a["image_id"] in eval_image_ids],
    }

    results = []
    for fname, detections in predictions_by_filename.items():
        if fname not in name_to_filename_id:
            continue
        image_id = name_to_filename_id[fname]
        for det in detections:
            if det.raw_class not in cat_name_to_id:
                continue  # 語彙が一致しない予測は評価対象外（意図的、モジュールdocstring参照）
            x1, y1, x2, y2 = det.bbox
            results.append(
                {
                    "image_id": image_id,
                    "category_id": cat_name_to_id[det.raw_class],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],  # COCO形式: x,y,w,h
                    "score": det.confidence,
                }
            )

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotoolsの大量ログを抑制
        coco_gt = COCO()
        coco_gt.dataset = gt_filtered
        coco_gt.createIndex()

        if results:
            coco_dt = coco_gt.loadRes(results)
        else:
            # 予測が0件でもCOCOevalが動くように、空のloadResを模倣
            coco_dt = COCO()
            coco_dt.dataset = {"images": gt_filtered["images"], "annotations": [], "categories": gt["categories"]}
            coco_dt.createIndex()

        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    metric_names = [
        "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
        "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large",
    ]
    return dict(zip(metric_names, (float(v) for v in coco_eval.stats)))

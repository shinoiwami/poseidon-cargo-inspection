"""CLCXrayのCOCO形式アノテーションを、ダウンロード済みの画像分だけ
Ultralytics YOLOが読めるYOLO形式データセットに変換する使い捨てスクリプト。

出力: xray_train_yolo/
  images/train/*.png (train2017からコピー)
  labels/train/*.txt  (class_id cx cy w h、正規化座標)
  data.yaml
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_IMG_DIR = REPO_ROOT / "xray_train" / "train2017"
ANN_PATH = REPO_ROOT / "xray_train" / "annotations" / "instances_train2017.json"
OUT_DIR = REPO_ROOT / "xray_train_yolo"


def main() -> None:
    ann = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    cat_id_to_name = {c["id"]: c["name"] for c in ann["categories"]}
    # YOLOはクラスIDが0始まりの連番である必要がある
    sorted_names = [cat_id_to_name[cid] for cid in sorted(cat_id_to_name)]
    name_to_yolo_id = {name: i for i, name in enumerate(sorted_names)}

    downloaded = {p.name for p in TRAIN_IMG_DIR.glob("*.png")}
    print(f"downloaded images available: {len(downloaded)}")

    img_by_id = {im["id"]: im for im in ann["images"] if im["file_name"] in downloaded}
    anns_by_image: dict[int, list] = {}
    for a in ann["annotations"]:
        if a["image_id"] in img_by_id:
            anns_by_image.setdefault(a["image_id"], []).append(a)

    images_out = OUT_DIR / "images" / "train"
    labels_out = OUT_DIR / "labels" / "train"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    written = 0
    for image_id, img in img_by_id.items():
        fname = img["file_name"]
        width, height = img["width"], img["height"]
        src = TRAIN_IMG_DIR / fname
        dst = images_out / fname
        if not dst.exists():
            shutil.copy2(src, dst)

        lines = []
        for a in anns_by_image.get(image_id, []):
            x, y, w, h = a["bbox"]  # COCO: 左上x,y + 幅高さ（絶対px）
            cx = (x + w / 2) / width
            cy = (y + h / 2) / height
            nw = w / width
            nh = h / height
            yolo_id = name_to_yolo_id[cat_id_to_name[a["category_id"]]]
            lines.append(f"{yolo_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        (labels_out / f"{Path(fname).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        written += 1

    data_yaml = OUT_DIR / "data.yaml"
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(sorted_names))
    data_yaml.write_text(
        f"path: {OUT_DIR.resolve()}\n"
        f"train: images/train\n"
        f"val: images/train\n"  # 43枚のパイロットなので暫定でtrainをvalにも流用
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )

    print(f"images written: {written}")
    print(f"classes: {sorted_names}")
    print(f"data.yaml: {data_yaml}")


if __name__ == "__main__":
    main()

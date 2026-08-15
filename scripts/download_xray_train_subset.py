"""xray_train_subset_filelist.json に列挙した画像をGoogle Driveから
xray_train/train2017/ に取得する使い捨てスクリプト。

Google Driveの匿名アクセスはレート制限にすぐ引っかかるため、
1件ごとに待機時間(--interval秒、既定4秒)を挟んで負荷を下げる。
既にダウンロード済みのファイルはスキップするので、失敗分だけの
再実行としてそのまま使える。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gdown

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "xray_train" / "train2017"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=4.0, help="1件ごとの待機秒数")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = json.loads((REPO_ROOT / "xray_train_subset_filelist.json").read_text(encoding="utf-8"))

    ok, failed = 0, []
    for i, (fname, url) in enumerate(files.items(), start=1):
        dest = OUT_DIR / fname
        if dest.exists():
            ok += 1
            continue
        try:
            gdown.download(url, str(dest), quiet=True)
            if dest.exists():
                ok += 1
            else:
                failed.append(fname)
        except Exception as exc:  # noqa: BLE001
            failed.append(fname)
            print(f"[{i}/{len(files)}] FAILED {fname}: {exc}")
            time.sleep(args.interval)
            continue
        if i % 10 == 0:
            print(f"[{i}/{len(files)}] ok={ok} failed={len(failed)}")
        time.sleep(args.interval)

    print(f"done: ok={ok} failed={len(failed)}")
    if failed:
        print("failed files:", failed)


if __name__ == "__main__":
    main()

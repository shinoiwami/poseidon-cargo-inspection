"""xray_val_extra2_filelist.json に列挙した追加val2017画像を
xray_samples/ に取得する使い捨てスクリプト（n=30 -> n=40 拡張用）。

download_train_reserve.py と同じ適応バックオフ方式（失敗のたびに+backoff秒、
以降その秒数を継続）を採用。初期値は前回val拡張時の教訓（6秒は短すぎた）を
踏まえ20秒とする。

使い方:
    python scripts/download_val_extra2.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gdown

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "xray_samples"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=20.0)
    parser.add_argument("--backoff", type=float, default=10.0)
    args = parser.parse_args()

    files = json.loads((REPO_ROOT / "xray_val_extra2_filelist.json").read_text(encoding="utf-8"))
    ok, failed = 0, []
    interval = args.interval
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
                interval += args.backoff
                print(f"[{i}/{len(files)}] FAILED {fname} -> interval now {interval:.0f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed.append(fname)
            interval += args.backoff
            print(f"[{i}/{len(files)}] FAILED {fname}: {exc} -> interval now {interval:.0f}s", flush=True)
        time.sleep(interval)

    print(f"done: ok={ok} failed={len(failed)} final_interval={interval:.0f}s")
    if failed:
        print("failed files:", failed)


if __name__ == "__main__":
    main()

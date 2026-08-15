"""xray_val_extra_filelist.json に列挙した追加val2017画像を
xray_samples/ に取得する使い捨てスクリプト（n=10 -> n=30 拡張用）。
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
    parser.add_argument("--interval", type=float, default=6.0)
    args = parser.parse_args()

    files = json.loads((REPO_ROOT / "xray_val_extra_filelist.json").read_text(encoding="utf-8"))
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

    print(f"done: ok={ok} failed={len(failed)}")
    if failed:
        print("failed files:", failed)


if __name__ == "__main__":
    main()

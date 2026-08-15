"""xray_train_extra_filelist.json に列挙した追加train2017画像を
xray_train/train2017/ に取得する使い捨てスクリプト（80枚 -> 200枚拡張用）。

輻輳制御的な適応バックオフを採用: 失敗するたびに待機秒数へ+backoff秒を加算し、
以降はその増えた秒数を使い続ける（成功しても減らさない、単調増加）。
何秒に収束するかが、Google Drive側が許容する頻度の目安になる。
ネットワーク自体の瞬断も失敗として扱われるため、増加分は必ずしも
純粋なレート制限のシグナルとは限らない点に注意。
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
    parser.add_argument("--interval", type=float, default=20.0, help="初期待機秒数")
    parser.add_argument("--backoff", type=float, default=10.0, help="失敗のたびに待機秒数へ加算する秒数")
    args = parser.parse_args()

    files = json.loads((REPO_ROOT / "xray_train_extra_filelist.json").read_text(encoding="utf-8"))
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
        if i % 10 == 0:
            print(f"[{i}/{len(files)}] ok={ok} failed={len(failed)} interval={interval:.0f}s", flush=True)
        time.sleep(interval)

    print(f"done: ok={ok} failed={len(failed)} final_interval={interval:.0f}s")
    if failed:
        print("failed files:", failed)


if __name__ == "__main__":
    main()

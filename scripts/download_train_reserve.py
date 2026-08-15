"""結果が悪かった場合に備えた「予備」追加train2017画像の取得スクリプト。

xray_train_staging_2026-08-09_filelist.json に列挙した100枚を、
本番の学習セット(xray_train/train2017/)とは別の一時フォルダ
xray_train_staging_2026-08-09/ に取得する。まだ学習セットへ合流させるとは
決めていないため、意図的に分離している（合流させる場合は後で
手動でxray_train/train2017/へコピーし、instances_train2017.jsonの
再フィルタも忘れずに行うこと）。

前回(80->200枚拡張時)の輻輳制御的な適応バックオフを踏襲: 失敗するたびに
待機秒数へ+backoff秒を加算し、以降はその増えた秒数を使い続ける
（成功しても減らさない、単調増加）。今回はユーザー指示により初期値を
20秒ではなく120秒（2分）とし、より保守的に開始する。

使い方:
    python scripts/download_train_reserve.py
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import gdown

REPO_ROOT = Path(__file__).resolve().parent.parent
FILELIST = REPO_ROOT / "xray_train_staging_2026-08-09_filelist.json"
OUT_DIR = REPO_ROOT / "xray_train_staging_2026-08-09"
RECORD_PATH = OUT_DIR / "provenance.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=120.0, help="初期待機秒数")
    parser.add_argument("--backoff", type=float, default=10.0, help="失敗のたびに待機秒数へ加算する秒数")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = json.loads(FILELIST.read_text(encoding="utf-8"))
    ok, failed = 0, []
    interval = args.interval
    records = []
    for i, (fname, url) in enumerate(files.items(), start=1):
        dest = OUT_DIR / fname
        status = "already_present"
        if not dest.exists():
            try:
                gdown.download(url, str(dest), quiet=True)
                status = "ok" if dest.exists() else "failed"
            except Exception as exc:  # noqa: BLE001
                status = f"failed: {exc}"

            if dest.exists():
                ok += 1
            else:
                failed.append(fname)
                interval += args.backoff
                print(f"[{i}/{len(files)}] FAILED {fname} -> interval now {interval:.0f}s", flush=True)
        else:
            ok += 1

        records.append(
            {
                "file_name": fname,
                "source_url": url,
                "status": status,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
            }
        )

        if i % 10 == 0:
            print(f"[{i}/{len(files)}] ok={ok} failed={len(failed)} interval={interval:.0f}s", flush=True)
            RECORD_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

        time.sleep(interval)

    RECORD_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done: ok={ok} failed={len(failed)} final_interval={interval:.0f}s")
    print(f"provenance written to {RECORD_PATH}")
    if failed:
        print("failed files:", failed)


if __name__ == "__main__":
    main()

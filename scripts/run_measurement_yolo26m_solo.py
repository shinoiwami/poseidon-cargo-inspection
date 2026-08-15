"""YOLO26m単体（200枚学習版、ベストエポック85）のn=40測定（研究比較専用、使い捨て）。

n/sとの比較用にレイテンシ・AP50・AR100だけを測る。学習は不要（推論のみ）。

使い方:
    python scripts/run_measurement_yolo26m_solo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_measurement import measure_detector  # noqa: E402

from cargo_inspection.detector import YoloDetector  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
YOLO26M_CKPT = REPO_ROOT / "xray_train_runs" / "final200_yolo26m" / "weights" / "epoch85.pt"
CONF_THRESHOLD = 0.25


def main() -> None:
    size_mb = YOLO26M_CKPT.stat().st_size / (1024 * 1024)
    yolo26m = YoloDetector(weights=str(YOLO26M_CKPT), confidence_threshold=CONF_THRESHOLD)
    result = measure_detector("YOLO26m(post, n=40)", yolo26m, size_mb)

    out_path = REPO_ROOT / "docs" / "experiments" / "2026-08-10_measurement_yolo26m_solo_200img_n40.json"
    out_path.write_text(json.dumps({"YOLO26m": result}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_path}", flush=True)


if __name__ == "__main__":
    main()

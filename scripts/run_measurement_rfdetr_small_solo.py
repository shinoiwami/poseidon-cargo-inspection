"""RF-DETR Small単体（200枚学習版、best_regular）のn=40測定（研究比較専用、使い捨て）。

RF-DETR Nanoとの比較用にレイテンシ・AP50・AR100だけを測る。学習は不要（推論のみ）。

使い方:
    python scripts/run_measurement_rfdetr_small_solo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_measurement import measure_detector  # noqa: E402

from cargo_inspection.detector import RfDetrDetector  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RFDETR_SMALL_CKPT = REPO_ROOT / "xray_train_runs" / "final200_rfdetr_small" / "checkpoint_best_regular.pth"
CONF_THRESHOLD = 0.25


def main() -> None:
    size_mb = RFDETR_SMALL_CKPT.stat().st_size / (1024 * 1024)
    rfdetr_small = RfDetrDetector(confidence_threshold=CONF_THRESHOLD, checkpoint_path=str(RFDETR_SMALL_CKPT))
    result = measure_detector("RF-DETR Small(post, n=40)", rfdetr_small, size_mb)

    out_path = REPO_ROOT / "docs" / "experiments" / "2026-08-11_measurement_rfdetr_small_solo_200img_n40.json"
    out_path.write_text(json.dumps({"RF-DETR_Small": result}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten to {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""検査結果をファイルに書き出す。"""
from __future__ import annotations

import json
from pathlib import Path

from .pipeline import InspectionResult


def write_result(result: InspectionResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

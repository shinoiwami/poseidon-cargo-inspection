"""「止めるべきもの」リストと危険度。

config/stop_list.yaml を編集するだけで、コード変更なしに
対象ラベル・カテゴリ・危険度の追加/変更ができる（現場メンテナンス対象）。
label は annotations.yaml の label 値、category は同 category 値と一致させる。
"""
from __future__ import annotations

from pathlib import Path

import yaml


class StopList:
    def __init__(self, path: Path):
        self.path = path
        self._label_danger: dict[str, float] = {}
        self._category_danger: dict[str, float] = {}
        self.reload()

    def reload(self) -> None:
        data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        self._label_danger = {k: float(v) for k, v in (data.get("stop_labels") or {}).items()}
        self._category_danger = {k: float(v) for k, v in (data.get("stop_categories") or {}).items()}

    def danger_level(self, label: str, category: str) -> float | None:
        """label/category が止めるべきものリストに該当するなら危険度を返す。非該当なら None。"""
        if label in self._label_danger:
            return self._label_danger[label]
        if category in self._category_danger:
            return self._category_danger[category]
        return None

    def matches(self, label: str, category: str) -> bool:
        return self.danger_level(label, category) is not None

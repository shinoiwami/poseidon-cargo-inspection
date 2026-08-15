"""検出クラス名 -> 表示ラベル/カテゴリのマッピング。

config/annotations.yaml を編集するだけで、コード変更なしに
ラベルやカテゴリの追加・変更ができる（現場メンテナンス対象）。
定義のないクラスは、生クラス名をそのままラベルとし
category: unclassified として扱う。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

UNCLASSIFIED = "unclassified"


@dataclass(frozen=True)
class Annotation:
    label: str
    category: str


class AnnotationTable:
    def __init__(self, path: Path):
        self.path = path
        self._table: dict[str, Annotation] = {}
        self.reload()

    def reload(self) -> None:
        data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        entries = data.get("annotations", {}) or {}
        self._table = {
            raw_class: Annotation(
                label=entry.get("label", raw_class),
                category=entry.get("category", UNCLASSIFIED),
            )
            for raw_class, entry in entries.items()
        }

    def lookup(self, raw_class: str) -> Annotation:
        return self._table.get(raw_class, Annotation(label=raw_class, category=UNCLASSIFIED))

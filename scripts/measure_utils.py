"""①②③④の計測（mAP・レイテンシ・ピークメモリ・モデルサイズ）で共通して使う
計測ユーティリティ。

- PeakMemoryTracker: バックグラウンドスレッドでプロセスのRSSメモリを
  ポーリングし、区間中の最大値を追跡する（Windowsでは`resource`モジュールが
  使えないため、psutilでのポーリング方式を採用）。
- trimmed_mean: 外れ値（上下N%）を除いた平均。レイテンシ・メモリの
  「外れ値を除外した平均」に使う。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import psutil


@dataclass
class MemorySample:
    baseline_mb: float
    peak_mb: float

    @property
    def delta_mb(self) -> float:
        """計測区間中に増えたメモリ量（ベースライン差分）。"""
        return self.peak_mb - self.baseline_mb


class PeakMemoryTracker:
    """withブロック中のプロセスRSSメモリのピークを計測する。

    使い方:
        with PeakMemoryTracker() as tracker:
            model.predict(image)
        print(tracker.result.peak_mb, tracker.result.delta_mb)
    """

    def __init__(self, poll_interval: float = 0.05):
        self._poll_interval = poll_interval
        self._process = psutil.Process()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline_mb = 0.0
        self._peak_mb = 0.0
        self.result: MemorySample | None = None

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            rss_mb = self._process.memory_info().rss / (1024 * 1024)
            if rss_mb > self._peak_mb:
                self._peak_mb = rss_mb
            time.sleep(self._poll_interval)

    def __enter__(self) -> "PeakMemoryTracker":
        self._baseline_mb = self._process.memory_info().rss / (1024 * 1024)
        self._peak_mb = self._baseline_mb
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # 計測区間の直後の値も一応拾ってから止める
        rss_mb = self._process.memory_info().rss / (1024 * 1024)
        if rss_mb > self._peak_mb:
            self._peak_mb = rss_mb
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.result = MemorySample(baseline_mb=self._baseline_mb, peak_mb=self._peak_mb)


def trimmed_mean(values: list[float], trim_fraction: float = 0.1) -> float:
    """上下trim_fraction分の外れ値を除いた平均。

    サンプル数が少なく（例: n=10）上下1件ずつ除くと母数が減りすぎる場合は、
    trim_fractionを自動的に「上下1件ずつ」に丸める。
    """
    if not values:
        raise ValueError("values is empty")
    n = len(values)
    k = int(n * trim_fraction)
    if k == 0 and n >= 3:
        k = 1  # n=3以上ならせめて上下1件は外す
    sorted_values = sorted(values)
    trimmed = sorted_values[k : n - k] if k > 0 and n - 2 * k > 0 else sorted_values
    return sum(trimmed) / len(trimmed)

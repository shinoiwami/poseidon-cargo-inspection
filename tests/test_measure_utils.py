import time

import pytest

from scripts.measure_utils import PeakMemoryTracker, trimmed_mean


def test_trimmed_mean_excludes_outlier():
    assert trimmed_mean([1, 2, 3, 4, 100]) == pytest.approx(3.0)


def test_trimmed_mean_no_trim_when_too_few_samples():
    # n<3では上下を削ると空になるため、削らずそのまま平均する
    assert trimmed_mean([1, 2]) == pytest.approx(1.5)


def test_trimmed_mean_empty_raises():
    with pytest.raises(ValueError):
        trimmed_mean([])


def test_peak_memory_tracker_detects_allocation():
    with PeakMemoryTracker(poll_interval=0.01) as tracker:
        # 意図的に大きめのメモリを確保してピークを作る
        block = bytearray(50 * 1024 * 1024)  # 50MB
        time.sleep(0.05)  # ポーリングスレッドが値を拾う猶予
        del block

    assert tracker.result is not None
    assert tracker.result.delta_mb > 10  # 50MB確保したので、10MBよりは十分増えているはず

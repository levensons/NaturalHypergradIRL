import threading
from types import SimpleNamespace

import pytest

from src.utils.resources import ResourceMonitor


def test_stop_includes_in_flight_rss_peak(monkeypatch):
    monitor = ResourceMonitor()
    caller = threading.current_thread()
    sampling = threading.Event()
    release = threading.Event()

    def memory_info():
        if threading.current_thread() is caller:
            return SimpleNamespace(rss=10 * monitor.MIB)
        sampling.set()
        assert release.wait(timeout=5)
        return SimpleNamespace(rss=100 * monitor.MIB)

    monkeypatch.setattr(monitor.process, "memory_info", memory_info)
    with monitor:
        join = monitor._thread.join

        # Keep the last sample pending until stop() waits for the worker.
        def release_and_join():
            release.set()
            join()

        monkeypatch.setattr(monitor._thread, "join", release_and_join)
        assert sampling.wait(timeout=5)

    assert monitor.metrics["peak_rss_mb"] == 100
    assert monitor.metrics["released_from_peak_mb"] == 90


def test_resource_monitor_records_elapsed_time():
    with ResourceMonitor() as monitor:
        snapshot = monitor.snapshot()

    assert monitor.elapsed == monitor.metrics["elapsed_seconds"]
    assert monitor.elapsed >= snapshot["elapsed_seconds"] >= 0.0


def test_resource_monitor_records_on_exception():
    monitor = ResourceMonitor()

    with pytest.raises(RuntimeError, match="test"):
        with monitor:
            raise RuntimeError("test")

    assert monitor.elapsed == monitor.metrics["elapsed_seconds"]
    assert monitor.elapsed >= 0.0

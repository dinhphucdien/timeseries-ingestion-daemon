"""The fetch cache on disk, and the logging sink shared by every worker thread."""
import os
import subprocess
import sys

import numpy as np
import orjson
import picologging

from ingestion.api_fetch import DataFetcher, _QueueSink
from ingestion.config_fetch_data import PROJECT_ROOT, build_array_path

HOUR_MS = 3_600_000
START_MS = 1735689600000


def test_cache_file_is_one_ordered_block_per_timeframe(tmp_path):
    """It gets read by humans: one entry per block, timeframes in numeric order
    (alphabetically tf1440 would sort before tf15)."""
    manager = DataFetcher().cache_manager
    manager.cache_file = str(tmp_path / "cache.json")
    entry = {"timestamp_min": 1, "timestamp_max": 2}
    keys = ["ETHUSD_tf60", "BTCUSD_tf1440", "BTCUSD_tf15", "BTCUSD_tf1", "BTCUSD_tf240"]

    manager._save_cache({k: entry for k in keys})

    text = (tmp_path / "cache.json").read_bytes()
    assert list(orjson.loads(text)) == ["BTCUSD_tf1", "BTCUSD_tf15", "BTCUSD_tf240", "BTCUSD_tf1440", "ETHUSD_tf60"]
    assert text.count(b"\n") > len(keys)
    assert os.listdir(tmp_path) == ["cache.json"], "the temporary file must not be left behind"


def test_an_up_to_date_timeframe_has_nothing_to_fetch():
    """The interval after the newest candle is inverted when everything is stored. Returned
    as is, it sent the caller through every ticker variant and ended in a bogus error."""
    fetcher = DataFetcher()
    candles = np.ones((10, 6))
    candles[:, 0] = START_MS + np.arange(10) * HOUR_MS
    fetcher.db_manager.batch_insert_data("Cryptocurrency", "BTC", "UPTODATE", "1h", candles)
    path, newest = build_array_path("Cryptocurrency", "BTC", "UPTODATE"), START_MS + 9 * HOUR_MS

    assert len(fetcher.cache_manager.get_fetch_timestamps_by_cache(path, "1h", newest, START_MS)) == 0
    np.testing.assert_array_equal(
        fetcher.cache_manager.get_fetch_timestamps_by_cache(path, "1h", newest + HOUR_MS, START_MS),
        [[newest + 1, newest + HOUR_MS]],
    )


def test_the_shared_sink_is_not_a_picologging_handler():
    """picologging locks a C++ mutex around every Handler subclass without releasing the GIL."""
    assert not issubclass(_QueueSink, picologging.Handler)


def test_many_threads_can_log_at_once_without_freezing():
    """Regression test for a deadlock that froze the daemon silently. It runs in a child
    process because a frozen interpreter cannot time itself out."""
    script = """
import sys, threading
sys.setswitchinterval(1e-5)
import picologging
from ingestion.api_fetch import _LOG_NAMES, _setup_nonblocking_logging
listener = _setup_nonblocking_logging()
loggers = [picologging.getLogger(n) for n in _LOG_NAMES]
def work(i):
    for k in range(1500):
        loggers[(i + k) % len(loggers)].info(f"line {i} {k}")
threads = [threading.Thread(target=work, args=(i,)) for i in range(12)]
[t.start() for t in threads]; [t.join() for t in threads]
listener.stop()
"""
    out = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)
    lines = [l for l in out.stdout.splitlines() if " - INFO - line " in l]
    assert len(set(l.split(" - INFO - ")[1] for l in lines)) == 12 * 1500

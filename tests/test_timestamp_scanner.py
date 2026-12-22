"""Scan mode compares what is stored with what should be, straight from the dimension.

Whatever it reports as missing is fetched or aggregated again on every pass, so a false
positive is an endless loop and a false negative is a candle that arrives late.
"""
import numpy as np
import pytest

import ingestion.calculate_tf_and_custom_tf as ctf
import ingestion.timestamp_scanner as scanner_module
from ingestion.calculate_tf_and_custom_tf import Calculate_Tf_And_CustomTF
from ingestion.database import DatabaseManager
from ingestion.timestamp_scanner import TimestampScanner

HOUR, DAY = 3_600_000, 86_400_000
NEW_YEAR_2025 = 1735689600000

CUSTOM = {"enable": True, "custom_intervals": {
    "3h": {"active": True, "active_featured": True, "minutes": 180, "hours": 3, "source": "1h"},
    "2d": {"active": True, "active_featured": True, "minutes": 2880, "hours": 48, "source": "1d"},
}}


@pytest.fixture
def scan(monkeypatch, tmp_path):
    """scan(timeframe, stored open times, start, end) -> missing intervals."""
    monkeypatch.setattr(ctf, "CUSTOM_TIMEFRAMES", CUSTOM)
    monkeypatch.setattr(scanner_module, "CUSTOM_TIMEFRAMES", CUSTOM)
    manager, path = DatabaseManager(Calculate_Tf_And_CustomTF()), str(tmp_path / "BTCUSD")
    manager.create_symbol_array(path)

    def run(timeframe, stored, start, end):
        minutes = manager.calc_tf._get_timeframe_minutes(timeframe)
        if len(stored):
            candles = np.ones((len(stored), 6))
            candles[:, 0] = stored
            manager._write_single(path, minutes, candles, "BTCUSD", timeframe, candles[:, 0].astype(np.int64))
        return TimestampScanner().get_missing_timestamps_by_scan(path, timeframe, end, start).tolist()
    return run


def test_newest_slot_is_not_hidden_when_the_name_is_also_a_regular_timeframe(scan):
    """Some exchanges have no 3h candles, so 3h is built from 1h. The upper bound the pipeline passes
    for such a name is the OPEN time of the last closed candle, and that candle itself was skipped."""
    newest = NEW_YEAR_2025 + 21 * HOUR
    stored = np.arange(NEW_YEAR_2025, newest, 3 * HOUR)
    assert scan("3h", stored, NEW_YEAR_2025, newest) == [[newest, newest]]


def test_slots_before_the_start_date_are_not_missing(scan):
    """Intervals above a day are counted from 1 January. With a start date in March, the
    slots of January and February have no source candles and can never be built."""
    start = NEW_YEAR_2025 + 60 * DAY
    stored = np.arange(start, start + 20 * DAY, 2 * DAY)
    assert scan("2d", stored, start, start + 20 * DAY - 1) == []


def test_a_real_gap_is_still_reported(scan):
    start = NEW_YEAR_2025 + 60 * DAY
    stored = np.delete(np.arange(start, start + 40 * DAY, 2 * DAY), [4, 5, 11])
    assert scan("2d", stored, start, start + 40 * DAY - 1) == [
        [start + 8 * DAY, start + 10 * DAY], [start + 22 * DAY, start + 22 * DAY],
    ]

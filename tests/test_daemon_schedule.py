"""The daemon sleeps until a candle closes instead of polling.

Everything here is decided from the clock and the in-memory cache, so the tests pin both
and never touch the network, the database or the shipped config.
"""
import sys
from types import SimpleNamespace

import pytest

import ingestion.calculate_tf_and_custom_tf as ctf
import ingestion.continuous_fetch as daemon
from ingestion.calculate_tf_and_custom_tf import Calculate_Tf_And_CustomTF
from ingestion.continuous_fetch import ContinuousDataFetcher

MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000
MIDNIGHT = 1767225600000 - 10 * DAY            # 2025-12-22T00:00:00Z
SETTLE = 5_000


@pytest.fixture
def clock(monkeypatch):
    """A clock the test moves by hand; time.sleep advances it."""
    state = SimpleNamespace(ms=MIDNIGHT, slept=[])

    def sleep(seconds):
        state.slept.append(seconds)
        state.ms += max(1, round(seconds * 1000))     # never stand still on a sub-millisecond remainder
    monkeypatch.setattr(daemon, "time", SimpleNamespace(time=lambda: state.ms / 1000, sleep=sleep))
    return state


@pytest.fixture
def make(clock):
    """Build a daemon without its constructor: only the scheduling state, no TileDB, no executor."""
    def build(stored, custom=()):
        d = ContinuousDataFetcher.__new__(ContinuousDataFetcher)
        d.running, d._parked = True, {}
        d.data_fetcher = SimpleNamespace(
            cache_manager=SimpleNamespace(_cache={k: {"timestamp_min": 1, "timestamp_max": v} for k, v in stored.items()}),
            timestamp_scanner=SimpleNamespace(calc_tf=Calculate_Tf_And_CustomTF()),
            rejected=set(),
        )
        d._watch = [("BTCUSD", tf, "path", f"BTCUSD_tf{m}", m * MIN, SETTLE)
                    for tf, m in (("15m", 15), ("1h", 60), ("1d", 1440)) if f"BTCUSD_tf{m}" in stored]
        d._watch_custom = list(custom)
        return d
    return build


def up_to_date(now):
    """Cache of a database that holds every candle closed before `now`."""
    return {f"BTCUSD_tf{m}": now // (m * MIN) * (m * MIN) - m * MIN for m in (15, 60, 1440)}


def test_nothing_is_due_between_two_closes(make, clock):
    clock.ms = MIDNIGHT + 7 * MIN
    assert make(up_to_date(clock.ms))._due() == {}


def test_only_the_timeframes_that_closed_are_due(make, clock):
    d = make(up_to_date(MIDNIGHT + 10 * HOUR + 44 * MIN))
    clock.ms = MIDNIGHT + 10 * HOUR + 45 * MIN + SETTLE
    assert d._due() == {"BTCUSD": ["15m"]}
    clock.ms = MIDNIGHT + 11 * HOUR + SETTLE
    assert d._due() == {"BTCUSD": ["15m", "1h"]}
    clock.ms = MIDNIGHT + DAY + SETTLE
    assert d._due() == {"BTCUSD": ["15m", "1h", "1d"]}


def test_a_candle_is_not_due_before_the_exchange_had_time_to_settle(make, clock):
    """Bitstamp drops a candle for a few seconds after it closes. Asking then is a wasted call."""
    d = make(up_to_date(MIDNIGHT + 10 * MIN))
    clock.ms = MIDNIGHT + 15 * MIN + SETTLE - 1
    assert d._due() == {}
    clock.ms += 1
    assert d._due() == {"BTCUSD": ["15m"]}


def test_downtime_is_noticed_after_waking_up(make, clock):
    d = make(up_to_date(MIDNIGHT))
    clock.ms = MIDNIGHT + 3 * DAY + 10 * MIN
    assert d._due() == {"BTCUSD": ["15m", "1h", "1d"]}


def test_it_wakes_at_the_next_close_plus_the_settle_time(make, clock):
    d = make(up_to_date(MIDNIGHT))
    clock.ms = MIDNIGHT + 47 * MIN
    wake, timeframes = d._next_wake()
    assert wake * 1000 == MIDNIGHT + HOUR + SETTLE
    assert timeframes == ["15m", "1h"]


def test_long_sleeps_are_sliced_so_a_suspended_machine_catches_up(make, clock):
    """time.sleep stands still while the machine is suspended; one long sleep would finish
    its remaining minutes after the resume."""
    d = make(up_to_date(MIDNIGHT))
    d._wait_until((MIDNIGHT + 15 * MIN) / 1000)
    assert clock.ms == MIDNIGHT + 15 * MIN
    assert max(clock.slept) <= daemon._SLEEP_SLICE_S


def test_a_timeframe_the_exchange_lacks_is_asked_once_per_candle(make, clock):
    d = make(up_to_date(MIDNIGHT))
    clock.ms = MIDNIGHT + HOUR + SETTLE
    d.data_fetcher.rejected = {("BTCUSD", "1h")}
    d._park_rejected()
    assert d._due() == {"BTCUSD": ["15m"]}
    clock.ms = MIDNIGHT + 2 * HOUR + SETTLE - 1
    assert "1h" not in d._due()["BTCUSD"]
    clock.ms += 1
    assert "1h" in d._due()["BTCUSD"]


SLOT = MIDNIGHT - DAY                          # 2d slots count from 1 January: 21 December 2025 opens one


@pytest.mark.parametrize("newest_stored_day,due", [
    (SLOT - DAY, False),               # the slot has not started
    (SLOT, False),                     # half of it is stored
    (SLOT + DAY, True),                # both days are stored: it can be built
])
def test_a_custom_timeframe_is_built_once_its_source_covers_the_slot(monkeypatch, make, clock, newest_stored_day, due):
    """The clock alone is not enough: on a late exchange the slot has closed but its last
    source candle is not stored yet, and aggregating then would be wasted work."""
    monkeypatch.setattr(ctf, "CUSTOM_TIMEFRAMES", {"enable": True, "custom_intervals": {
        "2d": {"active": True, "active_featured": True, "minutes": 2880, "hours": 48, "source": "1d"}}})
    clock.ms = MIDNIGHT + 10 * DAY
    d = make({"BTCUSD_tf1440": newest_stored_day, "BTCUSD_tf2880": SLOT - 2 * DAY},
             custom=[("BTCUSD", "2d", "path", "BTCUSD_tf2880", "BTCUSD_tf1440", DAY)])
    assert d._custom_due() is due


def test_self_restart_repeats_the_original_command_line(monkeypatch, make):
    """Launched with ``-m``, sys.argv holds a file path. Re-running that path breaks the package
    imports, or worse, picks up another installed copy of the package and its database."""
    launched = ["python", "-m", "ingestion.continuous_fetch"]
    executed = []
    monkeypatch.setattr(sys, "orig_argv", launched)
    monkeypatch.setattr(daemon, "_rss_bytes", lambda: 10)
    monkeypatch.setattr(daemon, "os", SimpleNamespace(execv=lambda exe, argv: executed.append((exe, argv))))
    d = make({})
    d.rss_limit_bytes, d._loop, d.log_listener = 1, None, None
    d.logger = daemon.logger
    d.data_fetcher.cache_manager.flush = lambda: None

    d._maybe_restart()

    assert executed == [(sys.executable, [sys.executable, "-m", "ingestion.continuous_fetch"])]

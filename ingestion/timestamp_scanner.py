from __future__ import annotations
from datetime import datetime, timezone
import tiledb
import numpy as np
import picologging as logging
import sys

from ingestion.config_fetch_data import TIMEFRAMES, CUSTOM_TIMEFRAMES
from ingestion.calculate_tf_and_custom_tf import Calculate_Tf_And_CustomTF

logger = logging.getLogger("timestamp_scanner")
logger.setLevel(logging.INFO)
if not logger.handlers:
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

# ── Sentinels module level ─────────────────────────────────────────────────────
_EMPTY_INTERVALS: np.ndarray = np.empty((0, 2), dtype=np.int64)
_ZERO = np.int64(0)
_MS_PER_MIN = np.int64(60_000)


class TimestampScanner:
    """
    Scan the TileDB dimension to find missing timestamps.

    Principles:
        - Query DIMENSIONS only; do not query attributes.
        - end_ts is passed by the caller; do not call _get_current_closed_candle_time
            (avoids an off-by-one when the caller has already calculated it).
        - Output: np.ndarray (N,2) int64, consistent with CacheManager.
    """

    def __init__(self):
        """
        Args:
            calc_tf: Calculate_Tf_And_CustomTF instance used for
                     _get_timeframe_minutes and _generate_expected_slot_starts
        """
        self.calc_tf = Calculate_Tf_And_CustomTF()
        self.logger  = logger

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_missing_timestamps_by_scan(
        self,
        array_path:     str,
        timeframe_name: str,
        end_ts:         int,
        start_ts:       int,
    ) -> np.ndarray:
        """
        Main method — scan the dimension for missing timestamps.

        Args:
            array_path:     path to the TileDB array
            timeframe_name: timeframe name
            end_ts:         end timestamp (ms) — the last closed candle,
                            calculated once by the caller; do not recalculate here
            start_ts:       start timestamp (ms), already calculated by api_fetch;
                            do not fall back or recalculate it

        Returns:
            np.ndarray (N,2) int64 — missing intervals [(start,end), ...]
        """
        if tiledb.object_type(array_path) != "array":
            self.logger.warning(f"Array {array_path} does not exist")
            return _EMPTY_INTERVALS

        timeframe_minutes = self.calc_tf._get_timeframe_minutes(timeframe_name)
        if timeframe_minutes == 0:
            self.logger.error(f"No minutes found for timeframe {timeframe_name}")
            return _EMPTY_INTERVALS

        config_start_ts = np.int64(start_ts)

        # Branch between regular and custom timeframes.
        is_custom = (
            CUSTOM_TIMEFRAMES.get("enable", False) and
            timeframe_name in CUSTOM_TIMEFRAMES.get("custom_intervals", {})
        )

        if is_custom:
            return self._scan_custom_timeframe(
                array_path, timeframe_name, timeframe_minutes,
                config_start_ts, np.int64(end_ts)
            )
        else:
            return self._scan_regular_timeframe(
                array_path, timeframe_minutes,
                config_start_ts, np.int64(end_ts)
            )

    # ── Regular timeframe ──────────────────────────────────────────────────────

    def _scan_regular_timeframe(
        self,
        array_path:        str,
        timeframe_minutes: int,
        start_ts:          np.int64,
        end_ts:            np.int64,
    ) -> np.ndarray:
        """
        Scan a regular timeframe:
        1. Query all timestamps from the TileDB dimension (attrs=[]).
        2. Generate expected timestamps with np.arange — vectorized.
        3. Compare with np.isin — C-level.
        4. Merge gaps into intervals.

        Check only fully closed candles (timestamp <= end_ts).
        """
        interval_ms = np.int64(timeframe_minutes) * _MS_PER_MIN

        # ── 1. Query the dimension only; do not pull attributes ───────────────
        with tiledb.open(array_path, mode='r') as array:
            existing = array.query(
                dims=['timeframe_minutes', 'timestamp'], attrs=[]
            )[timeframe_minutes, :]['timestamp']   # np.ndarray int64

        # ── 2. Generate expected timestamps — vectorized, no Python loop ──────
        # Align start_ts to the timeframe boundary: binary search returns an arbitrary timestamp,
        # while TileDB stores aligned timestamps (as returned by the exchange), so they must match.
        aligned_start = (start_ts // interval_ms) * interval_ms
        expected = np.arange(aligned_start, end_ts + interval_ms, interval_ms, dtype=np.int64)
        # Keep only timestamps <= end_ts (closed candles).
        expected = expected[expected <= end_ts]

        if len(expected) == 0:
            return _EMPTY_INTERVALS

        if len(existing) == 0:
            # All expected timestamps are missing.
            return self._merge_missing_intervals(expected, interval_ms)

        # ── 3. Find missing timestamps — np.isin is C-level; no Python loop ──
        # assume_unique=True because TileDB allows_duplicates=False; this is faster.
        missing = expected[~np.isin(expected, existing, assume_unique=True)]

        if len(missing) == 0:
            self.logger.debug(f"No missing timestamps for tf={timeframe_minutes}")
            return _EMPTY_INTERVALS

        self.logger.info(f"Found {len(missing)} missing timestamps for tf={timeframe_minutes}")
        return self._merge_missing_intervals(missing, interval_ms)

    # ── Custom timeframe ───────────────────────────────────────────────────────

    def _scan_custom_timeframe(
        self,
        array_path:        str,
        timeframe_name:    str,
        timeframe_minutes: int,
        start_ts:          np.int64,
        end_ts:            np.int64,
    ) -> np.ndarray:
        """
          Scan a custom timeframe:
          1. Query existing timestamps from TileDB.
          2. Generate expected slot_starts with _generate_expected_slot_starts
              (reuse the existing logic to avoid duplication).
          3. Compare, find missing timestamps, and merge them into intervals.
        """
        interval_ms = np.int64(timeframe_minutes) * _MS_PER_MIN

        # ── 1. Query dimension only ───────────────────────────────────────────
        with tiledb.open(array_path, mode='r') as array:
            existing = array.query(
                dims=['timeframe_minutes', 'timestamp'], attrs=[]
            )[timeframe_minutes, :]['timestamp']   # np.ndarray int64

        # ── 2. Generate expected values using Calculate_Tf_And_CustomTF's existing logic.
        #       filter_intervals=None => include all slots in [start_ts, end_ts].
        # Let the generator decide which slots have closed by NOW, then keep those starting in [start_ts, end_ts].
        # Passing end_ts to it instead would drop the newest slot whenever end_ts is a candle's OPEN time, which it
        # is for a custom TF sharing its name with a regular one (3h, 8h). The lower bound matters above 1d: that
        # grid counts from 1 January, and slots older than start_ts have no source and would look missing forever.
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        expected = self.calc_tf._generate_expected_slot_starts(
            target_timeframe = timeframe_name,
            start_ts         = int(start_ts),
            end_ts           = now_ms,
            filter_intervals = None,
        )   # np.ndarray (N,) int64
        expected = expected[(expected >= start_ts) & (expected <= end_ts)]

        if len(expected) == 0:
            return _EMPTY_INTERVALS

        if len(existing) == 0:
            return self._merge_missing_intervals(expected, interval_ms)

        # ── 3. Missing — np.isin C-level ─────────────────────────────────────
        missing = expected[~np.isin(expected, existing, assume_unique=True)]

        if len(missing) == 0:
            self.logger.debug(f"No missing timestamps for {timeframe_name}")
            return _EMPTY_INTERVALS

        self.logger.info(f"Found {len(missing)} missing timestamps for {timeframe_name}")
        return self._merge_missing_intervals(missing, interval_ms)

    # ── Interval helpers ───────────────────────────────────────────────────────

    def _merge_missing_intervals(
        self,
        missing_ts:  np.ndarray,
        interval_ms: np.int64,
    ) -> np.ndarray:
        """
        Merge consecutive missing timestamps into intervals (start, end).

        Vectorized algorithm:
        - Timestamps are consecutive when diff == interval_ms.
        - Find breaks (diff != interval_ms) to locate interval boundaries.
        - Stack starts and ends into an (N,2) int64 array.

        Args:
            missing_ts:  np.ndarray (N,) int64 — sorted in ascending order
            interval_ms: np.int64 — timeframe step in milliseconds

        Returns:
            np.ndarray (K,2) int64 — [(start1,end1), (start2,end2), ...]
        """
        if len(missing_ts) == 0:
            return _EMPTY_INTERVALS

        if len(missing_ts) == 1:
            # One timestamp forms one interval [ts, ts].
            return np.array([[missing_ts[0], missing_ts[0]]], dtype=np.int64)

        # ── Vectorized boundary detection ─────────────────────────────────────
        # Differences between consecutive timestamps.
        diffs = np.diff(missing_ts)   # (N-1,) — view, no data copy.

        # Break positions: diff > interval_ms (a real gap).
        breaks = np.flatnonzero(diffs > interval_ms)   # C-level

        # starts: index 0 plus the position after each break.
        start_indices = np.empty(len(breaks) + 1, dtype=np.intp)
        start_indices[0]  = 0
        start_indices[1:] = breaks + 1

        # ends: each break plus the final index.
        end_indices = np.empty(len(breaks) + 1, dtype=np.intp)
        end_indices[:-1] = breaks
        end_indices[-1]  = len(missing_ts) - 1

        # Build (K,2) — pre-allocate and assign directly.
        k = len(start_indices)
        result = np.empty((k, 2), dtype=np.int64)
        result[:, 0] = missing_ts[start_indices]   # start of each interval
        result[:, 1] = missing_ts[end_indices]      # end of each interval

        return result
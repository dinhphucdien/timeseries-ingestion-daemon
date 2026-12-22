from typing import Dict
import threading
import orjson
import os
import tiledb
import numpy as np
import picologging as logging
import sys

from ingestion.config_fetch_data import HISTORICAL_DATA_CONFIG
from ingestion.timestamp_scanner import TimestampScanner

logger = logging.getLogger("cache_timestamp")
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

# ── Module-level sentinels — computed once and reused throughout ──────────────
# Tuple (np.int64, np.int64) — no dict allocation or string-key unpacking.
_EMPTY_RANGE:     tuple[np.int64, np.int64] = (np.int64(0), np.int64(0))
# np.ndarray (0,2) int64 — returned when there are no intervals.
_EMPTY_INTERVALS: np.ndarray = np.empty((0, 2), dtype=np.int64)
# Fixed upper-bound timestamp.
_TS_MAX: np.int64 = np.int64(np.iinfo(np.int64).max - 10000)
_ZERO:   np.int64 = np.int64(0)
# np.ndarray (0,) int64 — returned when the probe finds no timestamps.
_EMPTY_TS: np.ndarray = np.empty(0, dtype=np.int64)

# ── Read the scan-mode flag once — avoid a .get() chain on every call ────────
_SCAN_MODE_ACTIVE: bool = (
    HISTORICAL_DATA_CONFIG
    .get("scan_missing_timestamps", {})
    .get("active", {})
    .get("value", False)
)


def _cache_order(key: str) -> tuple[str, int]:
    """"BTCUSD_tf240" -> ("BTCUSD", 240): order by symbol, then timeframe NUMERICALLY (not alphabetically)."""
    symbol, _, minutes = key.rpartition("_tf")
    return symbol, int(minutes) if minutes.isdigit() else 0


class CacheManager:
    def __init__(self, cache_file: str, calc_tf, logger: logging.Logger):
        self.cache_file        = cache_file
        self.calc_tf           = calc_tf
        self.timestamp_scanner = TimestampScanner()
        self.logger            = logger
        self._cache_lock       = threading.Lock()   # Protect read-modify-write operations on the in-memory cache.
        # A3: load the cache into RAM once; update in RAM and write the file once at the end (flush()).
        self._cache: Dict[str, Dict[str, int]] = self._load_cache()
        self._dirty            = False

    # ── I/O helpers ────────────────────────────────────────────────────────────

    def _load_cache(self) -> Dict[str, Dict[str, int]]:
        """Read the cache file in binary mode without unnecessary decoding."""
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, 'rb') as f:
                    return orjson.loads(f.read())
            return {}
        except Exception as e:
            self.logger.warning(f"Failed to read cache {self.cache_file}: {str(e)}; returning an empty cache")
            return {}

    def _save_cache(self, cache: Dict[str, Dict[str, int]]) -> None:
        """Save the cache, one entry per block, ordered by symbol then ascending timeframe.

        np.int64 must be cast to int() before orjson; this is the ONLY required conversion.
        Written to a temp file, then os.replace (atomic): a kill mid-write leaves the previous file intact.
        """
        try:
            ordered = {k: cache[k] for k in sorted(cache, key=_cache_order)}
            tmp = f"{self.cache_file}.tmp"
            with open(tmp, 'wb') as f:
                f.write(orjson.dumps(ordered, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE))
            os.replace(tmp, self.cache_file)
            self.logger.debug(f"Updated cache {self.cache_file}")
        except Exception as e:
            self.logger.warning(f"Failed to save cache {self.cache_file}: {str(e)}")

    def flush(self) -> None:
        """A3: write the in-memory cache to disk (called after each symbol and at run end); write only when dirty."""
        with self._cache_lock:
            if self._dirty:
                self._save_cache(self._cache)
                self._dirty = False

    def last_timestamp(self, symbol: str, timeframe_name: str) -> int:
        """Open time of the newest stored candle per the in-memory cache (0 = none yet); no database query."""
        key = f"{symbol}_tf{self.calc_tf._get_timeframe_minutes(timeframe_name)}"
        return self._cache.get(key, {}).get('timestamp_max', 0)

    # ── TileDB query helpers ────────────────────────────────────────────────────

    def _get_timestamp_range(self, array_path: str, timeframe_minutes: int) -> tuple[np.int64, np.int64]:
        """
        Get (timestamp_min, timestamp_max) from the database for timeframe_minutes.
        Return a tuple (np.int64, np.int64) — no dict allocation or key unpacking.
        Query DIMENSIONS only; do not query attributes.
        """
        try:
            if tiledb.object_type(array_path) != "array":
                return _EMPTY_RANGE

            with tiledb.open(array_path, mode='r') as array:
                timestamps = array.query(
                    dims=['timeframe_minutes', 'timestamp'], attrs=[]
                )[timeframe_minutes, :]['timestamp']

                if len(timestamps) == 0:
                    return _EMPTY_RANGE

                # np.min/max return np.int64 directly; avoid an unnecessary int() cast.
                return (np.min(timestamps), np.max(timestamps))

        except Exception as e:
            self.logger.warning(
                f"Failed to query timestamp range from {array_path} "
                f"(tf={timeframe_minutes}): {str(e)}; returning 0"
            )
            return _EMPTY_RANGE

    def _check_timestamp_exists(self, array_path: str, timestamp: np.int64, timeframe_minutes: int) -> bool:
        """
        Check whether a timestamp exists; query DIMENSIONS only, not attributes.
        """
        try:
            if tiledb.object_type(array_path) != "array":
                return False

            with tiledb.open(array_path, mode='r') as array:
                try:
                    data = array.query(
                        dims=['timeframe_minutes', 'timestamp'], attrs=[]
                    ).multi_index[timeframe_minutes, timestamp]
                    return len(data['timestamp']) > 0
                except IndexError:
                    return False
        except Exception as e:
            self.logger.warning(
                f"Failed to check timestamp {timestamp}, tf={timeframe_minutes}: {str(e)}"
            )
            return False

    def _probe_cache_state(
        self, array_path: str, timeframe_minutes: int,
        timestamp_min: np.int64, timestamp_max: np.int64,
    ) -> tuple[bool, bool, np.ndarray]:
        """
        COMBINE the 3 reads in the "cache has data" branch into **one query**:
        _check_timestamp_exists(min) + _check_timestamp_exists(max) + range (max+1 -> _TS_MAX).

        Why: libtiledb 0.36.1 LEAKS ~15KB per sparse read (measured with mallinfo2:
        uordblks grows linearly while fordblks stays flat, indicating allocations are not freed,
        NOT fragmentation; `del ctx` does not recover them). Query count is the ONLY controllable
        factor in the leak rate: reduce 3 opens + 3 queries per TF per cycle to 1 open + 1 query.

        multi_index reads 2 ranges: [min,min] (point) and [max,_TS_MAX] (max + all newer candles),
        from which all THREE previous values are derived. RESULTS ARE UNCHANGED.

        Returns: (min_exists, max_exists, timestamps_greater_than_max)
        """
        try:
            if tiledb.object_type(array_path) != "array":
                return False, False, _EMPTY_TS

            # When min >= max (single-point cache or degenerate min>max), [max, _TS_MAX] covers
            # BOTH min and max, avoiding overlapping ranges (TileDB rejects duplicate ranges).
            if timestamp_min < timestamp_max:
                ranges = [slice(timestamp_min, timestamp_min), slice(timestamp_max, _TS_MAX)]
            else:
                ranges = [slice(timestamp_max, _TS_MAX)]

            with tiledb.open(array_path, mode='r') as array:
                found = array.query(
                    dims=['timestamp'], attrs=[]
                ).multi_index[timeframe_minutes, ranges]['timestamp']

            if len(found) == 0:
                return False, False, _EMPTY_TS

            min_exists = bool((found == timestamp_min).any())   # C-level, only a few array elements.
            max_exists = bool((found == timestamp_max).any())
            return min_exists, max_exists, found[found > timestamp_max]

        except Exception as e:
            self.logger.warning(
                f"Failed to probe cache state {array_path} (tf={timeframe_minutes}): {str(e)}"
            )
            return False, False, _EMPTY_TS

    # ── Interval builder helpers ────────────────────────────────────────────────

    @staticmethod
    def _build_intervals(*pairs: tuple[int, int]) -> np.ndarray:
        """
        Build an np.ndarray (N,2) int64 from (start, end) pairs.
        Avoid creating a list and converting it; stack directly.
        """
        return np.array(pairs, dtype=np.int64)

    # ── Main logic ──────────────────────────────────────────────────────────────

    def get_fetch_timestamps(
        self, array_path: str, timeframe_name: str,
        end_ts: int, start_ts: int
    ) -> np.ndarray:
        """
        Main method — choose cache mode or scan mode.
        start_ts: already calculated by api_fetch; do not fall back or recalculate it.
        Returns: np.ndarray (N,2) int64 — intervals to fetch.
        """
        if _SCAN_MODE_ACTIVE:
            self.logger.info(f"SCAN MODE: Scanning the dimension for missing timestamps for {timeframe_name}")
            return self.get_fetch_timestamps_by_scan(array_path, timeframe_name, end_ts, start_ts)
        else:
            self.logger.debug(f"CACHE MODE: Using the cache to determine intervals for {timeframe_name}")
            return self.get_fetch_timestamps_by_cache(array_path, timeframe_name, end_ts, start_ts)

    def get_fetch_timestamps_by_cache(
        self, array_path: str, timeframe_name: str,
        end_ts: int, starts_ts: int
    ) -> np.ndarray:
        """
        Determine intervals to fetch based on the cache and database.
        Returns: np.ndarray (N,2) int64

        - _load_cache() is called once.
        - _get_timestamp_range() returns a tuple (np.int64, np.int64), not a dict.
        - Output is np.ndarray (N,2) int64, not List[Tuple].
        - _save_cache() casts to int() when assigning to the dict; this is the only required conversion.
        - _cache_lock protects the full read-modify-write operation to avoid race conditions.
        """
        array_name        = os.path.basename(array_path)
        timeframe_minutes = self.calc_tf._get_timeframe_minutes(timeframe_name)

        if timeframe_minutes == 0:
            self.logger.error(f"No minutes found for timeframe {timeframe_name}")
            return _EMPTY_INTERVALS

        cache_key = f"{array_name}_tf{timeframe_minutes}"

        with self._cache_lock:
            # A3: use the in-memory cache (loaded once in __init__); do not read the file on every call.
            cache           = self._cache
            config_start_ts = starts_ts
            array_cache     = cache.get(cache_key, {'timestamp_min': 0, 'timestamp_max': 0})
            timestamp_min   = np.int64(array_cache['timestamp_min'])
            timestamp_max   = np.int64(array_cache['timestamp_max'])

            # ── Branch 1: empty cache ────────────────────────────────────────────
            if timestamp_min == _ZERO and timestamp_max == _ZERO:
                db_min, db_max = self._get_timestamp_range(array_path, timeframe_minutes)

                if db_min == _ZERO and db_max == _ZERO:
                    self.logger.info(f"Cache and database are empty for {cache_key}; fetching from config")
                    cache[cache_key] = {'timestamp_min': 0, 'timestamp_max': 0}
                    self._dirty = True   # A3: defer writing to disk until flush().
                    return self._build_intervals((config_start_ts, end_ts))

                self.logger.info(f"Cache is empty but the database has data for {cache_key}; updating cache")
                # int() is required here because orjson cannot serialize np.int64.
                cache[cache_key] = {'timestamp_min': int(db_min), 'timestamp_max': int(db_max)}
                self._dirty = True   # A3: defer writing to disk until flush().
                timestamp_min = db_min
                timestamp_max = db_max

            # ── Branch 2: cache contains data — validate ─────────────────────────
            else:
                # 1 open + 1 query instead of 3+3 — see _probe_cache_state (libtiledb leak).
                min_exists, max_exists, timestamps = self._probe_cache_state(
                    array_path, timeframe_minutes, timestamp_min, timestamp_max
                )

                if min_exists and max_exists:
                    self.logger.debug(f"Cache is valid for {cache_key}")
                    if len(timestamps) > 0:
                        real_max = np.max(timestamps)
                        self.logger.info(f"Found a newer timestamp_max: {real_max}; updating cache")
                        cache[cache_key]['timestamp_max'] = int(real_max)
                        self._dirty = True   # A3: defer writing to disk until flush().
                        timestamp_max = real_max
                else:
                    self.logger.info(f"Cache is invalid for {cache_key}; querying the database")
                    db_min, db_max = self._get_timestamp_range(array_path, timeframe_minutes)

                    if db_min == _ZERO and db_max == _ZERO:
                        self.logger.info(f"Database is empty for {cache_key}")
                        cache[cache_key] = {'timestamp_min': 0, 'timestamp_max': 0}
                        self._dirty = True   # A3: defer writing to disk until flush().
                        return self._build_intervals((config_start_ts, end_ts))

                    self.logger.info(f"Updating cache from the database for {cache_key}")
                    cache[cache_key] = {'timestamp_min': int(db_min), 'timestamp_max': int(db_max)}
                    self._dirty = True   # A3: defer writing to disk until flush().
                    timestamp_min = db_min
                    timestamp_max = db_max

            # ── Build intervals — np.ndarray (N,2) int64 ─────────────────────────
            if config_start_ts is not None and config_start_ts < timestamp_min:
                with tiledb.open(array_path, mode='r') as array:
                    timestamps = array.query(
                        dims=['timeframe_minutes', 'timestamp'], attrs=[]
                    )[timeframe_minutes, config_start_ts:timestamp_min]['timestamp']

                    if len(timestamps) == 0:
                        result = self._build_intervals(
                            (config_start_ts, int(timestamp_min) - 1),
                            (int(timestamp_max) + 1, end_ts)
                        )
                    else:
                        actual_min = np.min(timestamps)
                        if actual_min < timestamp_min:
                            cache[cache_key]['timestamp_min'] = int(actual_min)
                            self._dirty = True   # A3: defer writing to disk until flush().
                            timestamp_min = actual_min
                        result = self._build_intervals((int(timestamp_max) + 1, end_ts))
            else:
                # timestamp_min <= config_start_ts: fetch from after max onward.
                result = self._build_intervals((int(timestamp_max) + 1, end_ts))

            # max already reached end_ts => (max+1, end_ts) is INVERTED = nothing to fetch. Unfiltered, the
            # caller would try every variant with zero requests and log a spurious "all variants failed" error.
            result = result[result[:, 0] <= result[:, 1]]

            if len(result) == 0:
                self.logger.info(f"No intervals to fetch for {cache_key}")
                return _EMPTY_INTERVALS

            self.logger.info(f"Fetch intervals for {cache_key}: {result}")
            return result

    def get_fetch_timestamps_by_scan(
        self, array_path: str, timeframe_name: str,
        end_ts: int, start_ts: int
    ) -> np.ndarray:
        """
        Delegate directly to TimestampScanner.
        start_ts and end_ts were calculated by api_fetch; do not recalculate them.
        Returns: np.ndarray (N,2) int64
        """
        return self.timestamp_scanner.get_missing_timestamps_by_scan(
            array_path, timeframe_name, end_ts, start_ts
        )

    # ── Cache update helpers ────────────────────────────────────────────────────

    def update_cache(self, array_path: str, timeframe_name: str, timestamps: np.ndarray) -> None:
        """
        Update the cache after fetching and writing data.
        timestamps: np.ndarray int64 — do not copy if the dtype is already correct.
        int() is required only when assigning to the dict for orjson serialization.
        _cache_lock protects the full read-modify-write operation to avoid race conditions.
        """
        if len(timestamps) == 0:
            self.logger.debug("No new timestamps to update in the cache")
            return

        array_name        = os.path.basename(array_path)
        timeframe_minutes = self.calc_tf._get_timeframe_minutes(timeframe_name)
        cache_key         = f"{array_name}_tf{timeframe_minutes}"

        # Do not copy if this is already an np.ndarray with int64 dtype.
        ts_arr = timestamps if (isinstance(timestamps, np.ndarray) and timestamps.dtype == np.int64) \
                 else np.asarray(timestamps, dtype=np.int64)
        new_min = np.min(ts_arr)
        new_max = np.max(ts_arr)

        with self._cache_lock:
            cache       = self._cache   # A3: cache RAM
            array_cache = cache.get(cache_key, {'timestamp_min': 0, 'timestamp_max': 0})

            cur_min = array_cache['timestamp_min']
            cur_max = array_cache['timestamp_max']
            if cur_min != 0:
                new_min = np.minimum(np.int64(cur_min), new_min)
            if cur_max != 0:
                new_max = np.maximum(np.int64(cur_max), new_max)

            # int() is required because orjson cannot serialize np.int64.
            cache[cache_key] = {'timestamp_min': int(new_min), 'timestamp_max': int(new_max)}
            self._dirty = True   # A3: defer writing to disk until flush().

        self.logger.info(f"Updated cache for {cache_key}: min={new_min}, max={new_max}")

    def update_cache_after_write(self, array_path: str, timeframe_name: str) -> None:
        """
        Update the cache after writing completes (scan mode).
        Query the database first; do not load the cache file if the database is empty.
        _cache_lock protects the read-modify-write operation to avoid race conditions.
        """
        array_name        = os.path.basename(array_path)
        timeframe_minutes = self.calc_tf._get_timeframe_minutes(timeframe_name)

        if timeframe_minutes == 0:
            return

        cache_key      = f"{array_name}_tf{timeframe_minutes}"
        db_min, db_max = self._get_timestamp_range(array_path, timeframe_minutes)

        if db_min == _ZERO and db_max == _ZERO:
            self.logger.debug(f"Database is empty for {cache_key}; cache was not updated")
            return

        with self._cache_lock:
            cache = self._cache   # A3: cache RAM
            # int() is required because orjson cannot serialize np.int64.
            cache[cache_key] = {'timestamp_min': int(db_min), 'timestamp_max': int(db_max)}
            self._dirty = True   # A3: defer writing to disk until flush().

        self.logger.info(
            f"Updated cache after writing {cache_key}: "
            f"min={db_min}, max={db_max}"
        )

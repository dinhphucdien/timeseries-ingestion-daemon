import os
import sys
import time
import threading
import tiledb
import numpy as np
import picologging as logging
from concurrent.futures import ThreadPoolExecutor, as_completed, wait as futures_wait

from ingestion.config_fetch_data import (
    HISTORICAL_DATA_CONFIG, SYMBOLS_CONFIG, DATABASE_STRUCTURE,
    DATABASE_ROOT_PATH, DB_GROUP_NAME, DB_GROUP_ROOT, build_array_path,
)
from ingestion.rwlock import write_lock   # flock EX: block get_data readers during consolidate+vacuum (cross-process race)

logger = logging.getLogger("database")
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

# ── Read write-rate config once at module level ──────────────────────────────
_WR                = HISTORICAL_DATA_CONFIG["write_rate"]
_WR_UNLIMITED      = _WR["unlimited"]["value"]
_WR_DEFAULT        = _WR["default"]["value"]      # candles/s when using start_date
_WR_FETCH_ALL      = _WR["fetch_all"]["value"]     # candles/s when fetch_all is enabled

_MW                = HISTORICAL_DATA_CONFIG["multi_write"]
_MW_ACTIVE         = _MW["active"]["value"]
_MW_UNLIMITED      = _MW["unlimited"]["value"]
_MW_MAX_WORKERS    = _MW["max_workers"]["value"]

_FETCH_ALL_ACTIVE  = HISTORICAL_DATA_CONFIG["fetch_all"]["active"]["value"]

# Pre-compute once to avoid repeating the ternary in _apply_write_rate and _log_write_mode.
_WRITE_RATE        = _WR_FETCH_ALL if _FETCH_ALL_ACTIVE else _WR_DEFAULT

_OHLCV_ATTRS = ('open', 'high', 'low', 'close', 'volume')   # Same order as columns 1..5 of a candle array.

# TIERED consolidation (the LSM-tree idea): merge only fragments of SIMILAR size. TileDB's default merges
# ALL of them into one, so storing a single new candle rewrites the whole array. Tiered, the bulk of the
# history stays untouched and only the small new pieces are merged with each other.
# Never skip consolidation instead: the per-read leak of libtiledb grows with the fragment count.
_CONSOLIDATE_TIERED = {
    "sm.consolidation.steps":           "20",
    "sm.consolidation.step_min_frags":  "2",
    "sm.consolidation.step_max_frags":  "16",
    "sm.consolidation.step_size_ratio": "0.1",       # A small fragment joins a big one once it is >= 1/10 of it.
    "sm.consolidation.buffer_size":     "1000000",   # The 50MB default spends ~1s on allocation alone.
}


class DatabaseManager:
    """Writer layer: creates the TileDB group/array tree and batch-writes OHLCV.

    One sparse 2D array per symbol, dimensions ``(timeframe_minutes, timestamp)``,
    five float64 attributes ``open/high/low/close/volume``. Writes are serialised
    per array path and parallel across symbols.
    """

    def __init__(self, calc_tf):
        self.calc_tf = calc_tf
        self.root_path = DATABASE_ROOT_PATH
        self._write_rate_logged = False
        self._write_rate_lock   = threading.Lock()   # Protect _write_rate_logged from races.

        # E2: cache arrays confirmed to exist; avoid tiledb.object_type() on every write.
        self._existing_arrays: set[str] = set()
        # P3.15: per-array-path lock — serialize writes to the same array (no fragment conflicts),
        # while writes to other arrays (other symbols) remain parallel. _locks_guard protects the dict.
        self._array_locks: dict[str, threading.Lock] = {}
        self._locks_guard  = threading.Lock()
        # REUSE the write pool — continuous mode flushes every TF each cycle; creating a pool each time
        # causes thread churn, glibc arena churn, and RSS ratcheting. Pool size is the same CONSTANT as
        # the previous `ThreadPoolExecutor(max_workers=None|_MW_MAX_WORKERS)`, so concurrency is unchanged.
        self._write_executor: ThreadPoolExecutor | None = None
        self._write_exec_guard = threading.Lock()

        config = tiledb.Config({
            "sm.compute_concurrency_level": "8",
            "sm.io_concurrency_level": "8"
        })
        self.ctx = tiledb.Ctx(config)
        self._tiered_config = self.ctx.config()
        self._tiered_config.update(_CONSOLIDATE_TIERED)

    def _get_array_lock(self, array_path: str) -> threading.Lock:
        """Get or create a lock for one array_path (P3.15) to prevent concurrent writes to the same array."""
        lock = self._array_locks.get(array_path)
        if lock is None:
            with self._locks_guard:
                lock = self._array_locks.get(array_path)
                if lock is None:
                    lock = threading.Lock()
                    self._array_locks[array_path] = lock
        return lock

    # ── Database structure ─────────────────────────────────────────────────────

    def create_database_structure(self):
        """Create the TileDB group tree, then every symbol array in parallel.

        Groups are created parent→child sequentially (TileDB requires the parent
        group to exist first); the leaf arrays are independent so they go through
        a thread pool.
        """
        try:
            root_path  = DB_GROUP_ROOT
            market_cats = DATABASE_STRUCTURE[DB_GROUP_NAME]["market_categories"]

            group_paths = sorted({
                path
                for mk, md in market_cats.items() if md.get("active")
                for path in (
                    f"{root_path}/{mk}",
                    *(
                        f"{root_path}/{mk}/{sk}"
                        for sk, sd in md["symbol_categories"].items() if sd.get("active")
                    )
                )
            })

            if tiledb.object_type(root_path, ctx=self.ctx) != "group":
                tiledb.group_create(root_path, ctx=self.ctx)
                logger.info(f"Created root group: {root_path}")

            for gp in group_paths:
                if tiledb.object_type(gp, ctx=self.ctx) != "group":
                    tiledb.group_create(gp, ctx=self.ctx)
                    logger.info(f"Created group: {gp}")

            array_paths = [
                f"{root_path}/{mk}/{sk}/{ak}"
                for mk, md in market_cats.items() if md.get("active")
                for sk, sd in md["symbol_categories"].items() if sd.get("active")
                for ak, ad in sd["arrays"].items() if ad.get("active")
            ]

            def _check_and_create(path: str):
                if tiledb.object_type(path, ctx=self.ctx) != "array":
                    self.create_symbol_array(path)
                self._existing_arrays.add(path)   # E2: cache the existing array.

            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {pool.submit(_check_and_create, p): p for p in array_paths}
                for fut in as_completed(futures):
                    exc = fut.exception()
                    if exc:
                        logger.error(f"Failed to create array {futures[fut]}: {exc}")
                        raise exc

        except Exception as e:
            logger.error(f"Failed to create database: {str(e)}")
            raise

    def create_symbol_array(self, array_path: str) -> None:
        """Create the sparse 2D array for one symbol.

        Dimensions ``timeframe_minutes`` (int32) and ``timestamp`` (int64 ms epoch)
        let every timeframe of a symbol live in a single array, so one open handle
        serves all of them on the read path.
        """
        try:
            data_filters = tiledb.FilterList([tiledb.ZstdFilter(level=7)])
            dim_filters  = tiledb.FilterList([tiledb.DoubleDeltaFilter(), tiledb.ZstdFilter(level=7)])

            max_timestamp         = np.iinfo(np.int64).max - 10000
            max_timeframe_minutes = 5270400

            domain = tiledb.Domain(
                tiledb.Dim(name="timeframe_minutes", domain=(0, max_timeframe_minutes),
                           tile=100, dtype=np.int32, filters=dim_filters),
                tiledb.Dim(name="timestamp", domain=(0, max_timestamp),
                           tile=10000, dtype=np.int64, filters=dim_filters)
            )

            schema = tiledb.ArraySchema(
                domain=domain,
                sparse=True,
                cell_order='row-major',
                tile_order='row-major',
                capacity=10000,
                allows_duplicates=False,
                attrs=[
                    tiledb.Attr(name="open",     dtype=np.float64, filters=data_filters),
                    tiledb.Attr(name="high",     dtype=np.float64, filters=data_filters),
                    tiledb.Attr(name="low",      dtype=np.float64, filters=data_filters),
                    tiledb.Attr(name="close",    dtype=np.float64, filters=data_filters),
                    tiledb.Attr(name="volume",   dtype=np.float64, filters=data_filters),
                ],
                coords_filters=dim_filters,
                offsets_filters=dim_filters
            )

            tiledb.Array.create(array_path, schema, ctx=self.ctx)
            logger.info(f"Created 2D array {array_path}")

        except Exception as e:
            logger.error(f"Failed to create array {array_path}: {str(e)}")
            raise

    # ── Write helpers ──────────────────────────────────────────────────────────

    def _apply_write_rate(self, n_candles: int, write_duration: float,
                          symbol: str, timeframe_name: str) -> None:
        """
        Log and sleep if needed to comply with write_rate.
        Called only when _WR_UNLIMITED = False.
        """
        write_speed = n_candles / write_duration if write_duration > 0 else 0

        required_duration = n_candles / _WRITE_RATE
        if write_duration < required_duration:
            time.sleep(required_duration - write_duration)
            total_duration = required_duration
        else:
            total_duration = write_duration

        actual_rate = n_candles / total_duration
        logger.info(
            f"BATCH WRITE: {n_candles} candles for {symbol} ({timeframe_name}) "
            f"in {total_duration:.3f}s "
            f"(TileDB: {write_speed:.0f} c/s, limited to: {actual_rate:.0f} c/s)"
        )

    def _log_write_mode(self) -> None:
        """Log the write mode once — thread-safe, double-checked locking."""
        if self._write_rate_logged:          # Fast path — no lock after the first call.
            return
        with self._write_rate_lock:
            if self._write_rate_logged:      # Re-check under the lock to avoid a race.
                return
            if _WR_UNLIMITED:
                logger.info("Write mode: unlimited (no write-rate limit)")
            else:
                logger.info(f"Write mode: limited — {_WRITE_RATE} candles/s")
            self._write_rate_logged = True

    def _write_single(self, array_path: str, timeframe_minutes: int,
                      candle_array: np.ndarray, symbol: str, timeframe_name: str,
                      timestamps_ms: np.ndarray) -> int:
        """
        Write one array to TileDB using contiguous column views, without extra copies.
        candle_array: (N, 6) float64 [timestamp, open, high, low, close, volume]
        timestamps_ms: (N,) int64 — passed from batch_insert_data; do not recompute.

        TileDB accepts buffers BY COLUMN and requires each column to be contiguous. candle_array arrives
        in C-order (np.array/np.concatenate in the fetch layer both return C-order), so arr[:, k] is strided
        and TileDB would make a separate copy for EACH COLUMN. Convert once to F-order and include only the
        5 columns actually written (omit column 0 = timestamp, already provided separately as int64 for the
        dimension): one (N,5) allocation instead of five separate copies, after which every column is a view.
        """
        cols = np.asfortranarray(candle_array[:, 1:6])
        timeframe_array = np.full(len(candle_array), timeframe_minutes, dtype=np.int32)

        array_data = {
            'open':   cols[:, 0],
            'high':   cols[:, 1],
            'low':    cols[:, 2],
            'close':  cols[:, 3],
            'volume': cols[:, 4],
        }

        # P3.15: serialize writes to the SAME array (no fragment conflicts); other arrays remain parallel.
        start_time = time.perf_counter()
        with self._get_array_lock(array_path):
            with tiledb.open(array_path, mode='w', ctx=self.ctx) as array:
                array[timeframe_array, timestamps_ms] = array_data
        write_duration = time.perf_counter() - start_time

        n = len(candle_array)
        if _WR_UNLIMITED:
            write_speed = n / write_duration if write_duration > 0 else 0
            logger.info(
                f"Batch write: {n} candles for {symbol} ({timeframe_name}) "
                f"in {write_duration:.3f}s ({write_speed:.0f} candles/s)"
            )
        else:
            self._apply_write_rate(n, write_duration, symbol, timeframe_name)

        return n

    def _drop_unchanged(
        self, array_path: str, timeframe_minutes: int, candle_array: np.ndarray, timestamps_ms: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Keep only the candles worth writing: new ones, or ones whose values DIFFER from what is stored.

        TileDB keeps an overwritten cell forever (consolidation does not reclaim it), so rewriting an identical
        candle is permanent garbage on disk. Filtering here covers EVERY caller (daemon, one-shot, scan,
        aggregation) and EVERY exchange, including those that always return more than was asked for.
        One query over the batch's own range; nothing stored there (plain append) => no copy.
        """
        first, last = int(timestamps_ms.min()), int(timestamps_ms.max())
        with tiledb.open(array_path, mode='r', ctx=self.ctx) as array:
            stored = array.query(dims=['timestamp'], attrs=list(_OHLCV_ATTRS))[timeframe_minutes, first:last + 1]
        stored_ts = stored['timestamp']
        if len(stored_ts) == 0:
            return candle_array, timestamps_ms

        at = np.searchsorted(stored_ts, timestamps_ms).clip(max=len(stored_ts) - 1)
        same = stored_ts[at] == timestamps_ms
        for col, attr in enumerate(_OHLCV_ATTRS, 1):
            same &= candle_array[:, col] == stored[attr][at]
        return (candle_array[~same], timestamps_ms[~same]) if same.any() else (candle_array, timestamps_ms)

    # ── Public API ─────────────────────────────────────────────────────────────

    def batch_insert_data(self, market_category: str, symbol_category: str, symbol: str,
                          timeframe_name: str, candle_array: np.ndarray) -> int:
        """Write one symbol/timeframe batch into TileDB.

        Args:
            candle_array: ``(N, 6)`` float64 ``[timestamp, open, high, low, close, volume]``.

        Returns:
            Number of candles WRITTEN: 0 for an empty batch, and candles already stored with the same
            values are not written again (see ``_drop_unchanged``).
        """
        try:
            if len(candle_array) == 0:
                return 0

            array_path = build_array_path(market_category, symbol_category, symbol)

            # E2: call object_type() once per array, then cache the result; avoid a syscall on every write.
            # Re-check under the array lock: two TFs of a new symbol may arrive at the same time, and only
            # one of them may create the array.
            if array_path not in self._existing_arrays:
                with self._get_array_lock(array_path):
                    if array_path not in self._existing_arrays:
                        if tiledb.object_type(array_path, ctx=self.ctx) != "array":
                            logger.warning(f"Array {array_path} does not exist; creating it...")
                            self.create_symbol_array(array_path)
                        self._existing_arrays.add(array_path)

            timeframe_minutes = self.calc_tf._get_timeframe_minutes(timeframe_name)
            if timeframe_minutes == 0:
                logger.error(f"No minutes found for timeframe {timeframe_name}")
                return 0

            # Deduplicate by timestamp — calculate once and reuse for both deduplication and writing.
            timestamps_ms = candle_array[:, 0].astype(np.int64)
            _, unique_indices = np.unique(timestamps_ms, return_index=True)
            if len(unique_indices) < len(candle_array):
                logger.warning(
                    f"Found {len(candle_array) - len(unique_indices)} "
                    f"duplicate timestamps; removing them..."
                )
                candle_array  = candle_array[unique_indices]
                timestamps_ms = timestamps_ms[unique_indices]   # Slice; do not recompute.

            candle_array, timestamps_ms = self._drop_unchanged(
                array_path, timeframe_minutes, candle_array, timestamps_ms
            )
            if len(candle_array) == 0:
                logger.info(f"{symbol} ({timeframe_name}): identical to the stored candles; nothing written")
                return 0

            self._log_write_mode()
            return self._write_single(
                array_path, timeframe_minutes, candle_array,
                symbol, timeframe_name, timestamps_ms
            )

        except Exception as e:
            logger.error(f"Batch insert failed: {str(e)}")
            raise

    def batch_insert_multi(self, tasks: list[tuple]) -> dict[str, int]:
        """
        Write multiple symbols concurrently according to the multi_write config.

        tasks: list of (market_category, symbol_category, symbol, timeframe_name, candle_array)
        Returns: dict {symbol: n_candles_written}

        multi_write.active = false  => write sequentially
        multi_write.active = true:  => REUSE the pool (_get_write_executor), with pool size:
            unlimited = true        => ThreadPoolExecutor default: min(32, cpu_count + 4)
            unlimited = false       → multi_write.max_workers
        """
        results: dict[str, int] = {}

        if not _MW_ACTIVE:
            # Sequential.
            for market_cat, sym_cat, symbol, tf_name, arr in tasks:
                n = self.batch_insert_data(market_cat, sym_cat, symbol, tf_name, arr)
                results[symbol] = results.get(symbol, 0) + n
            return results

        # Parallel — REUSE the pool (see _get_write_executor).
        def _task(args):
            market_cat, sym_cat, symbol, tf_name, arr = args
            return symbol, self.batch_insert_data(market_cat, sym_cat, symbol, tf_name, arr)

        pool    = self._get_write_executor()
        futures = {pool.submit(_task, t): t[2] for t in tasks}
        failure = None
        try:
            for fut in as_completed(futures):
                exc = fut.exception()
                if exc:
                    # Cancel all futures that have not started; release them early instead of waiting for all.
                    for f in futures:
                        f.cancel()
                    logger.error(f"Failed to write symbol {futures[fut]}: {exc}")
                    failure = exc
                    break
                symbol, n = fut.result()
                results[symbol] = results.get(symbol, 0) + n   # One symbol may flush several TFs at once.
        finally:
            # The pool stays alive, so explicitly join to preserve the previous behavior: no write task
            # continues running in the background after this method returns or raises.
            futures_wait(futures)

        if failure is not None:
            raise failure

        return results

    def _get_write_executor(self) -> ThreadPoolExecutor:
        """
        Write pool shared across the entire run, replacing a new pool per flush.
        Pool size is CONSTANT and matches the previous pool size:
          - unlimited => ThreadPoolExecutor default: min(32, cpu_count + 4)
          - limited   → _MW_MAX_WORKERS
        so the number of concurrent workers is unchanged.
        """
        pool = self._write_executor
        if pool is not None:
            return pool
        with self._write_exec_guard:
            if self._write_executor is None:
                max_workers = (
                    min(32, (os.cpu_count() or 1) + 4) if _MW_UNLIMITED else _MW_MAX_WORKERS
                )
                self._write_executor = ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="tiledb_write"
                )
                logger.info(f"Reusing TileDB write pool: {max_workers} workers")
            return self._write_executor

    def query_candles(
        self,
        array_path:        str,
        timeframe_minutes: int,
        start_ts:          int,
        end_ts:            int,
    ) -> np.ndarray:
        """Read OHLCV of one timeframe back out of TileDB.

        Used as the ``source_array`` for ``_aggregate_candles_batch_numpy()`` when
        building custom timeframes out of an already-stored base timeframe.

        Returns:
            ``(N, 6)`` float64 ``[timestamp, open, high, low, close, volume]``, or
            ``(0, 6)`` when the array does not exist or the range holds no candle.
        """
        _EMPTY = np.empty((0, 6), dtype=np.float64)

        try:
            if tiledb.object_type(array_path, ctx=self.ctx) != "array":
                logger.warning(f"Array {array_path} does not exist; skipping query")
                return _EMPTY

            with tiledb.open(array_path, mode='r', ctx=self.ctx) as array:
                res = array.query(
                    dims  = ['timestamp'],
                    attrs = ['open', 'high', 'low', 'close', 'volume'],
                )[timeframe_minutes, start_ts:end_ts]

            timestamps = res['timestamp']   # (N,) int64
            n = len(timestamps)
            if n == 0:
                return _EMPTY

            # Pre-allocate (N, 6) and assign each column directly, without extra copies.
            out = np.empty((n, 6), dtype=np.float64)
            out[:, 0] = timestamps          # int64 -> float64: consistent with the pipeline.
            out[:, 1] = res['open']
            out[:, 2] = res['high']
            out[:, 3] = res['low']
            out[:, 4] = res['close']
            out[:, 5] = res['volume']

            logger.info(
                f"Query {n} candles from {array_path} "
                f"(tf={timeframe_minutes}, {start_ts}→{end_ts})"
            )
            return out

        except Exception as e:
            logger.error(f"Failed to query candles from {array_path}: {str(e)}")
            return _EMPTY

    def consolidate_array(self, array_path: str) -> None:
        """Consolidate (TIERED, see _CONSOLIDATE_TIERED) and vacuum a TileDB array to merge fragments."""
        try:
            # tiledb.object_type instead of os.path.exists.
            if tiledb.object_type(array_path, ctx=self.ctx) != "array":
                logger.warning(f"Array {array_path} does not exist; skipping consolidation")
                return

            logger.info(f"Starting consolidation of {array_path}...")
            start_time = time.perf_counter()

            # write_lock (flock EX): vacuum DELETES physical fragments, so block readers (get_data or other
            # processes) while it runs. Existing readers finish first; new readers wait, preventing the
            # cross-process vacuum/read race.
            with write_lock(array_path):
                tiledb.consolidate(array_path, config=self._tiered_config, ctx=self.ctx)
                tiledb.vacuum(array_path, ctx=self.ctx)

            logger.info(
                f"Consolidation completed in "
                f"{time.perf_counter() - start_time:.2f}s for {array_path}"
            )

        except Exception as e:
            logger.error(f"Consolidation failed for {array_path}: {str(e)}")

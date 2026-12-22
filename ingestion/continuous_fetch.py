import asyncio
import ctypes
import gc
import picologging as logging
import time
import os
import sys
import signal
from datetime import datetime

import numpy as np

from ingestion.config_fetch_data import (
    CUSTOM_TIMEFRAMES, FETCH_MODE_CONFIG, SYMBOLS_CONFIG, TIMEFRAMES, build_array_path,
)
from ingestion.api_fetch import DataFetcher, _setup_nonblocking_logging
from ingestion.exchange_utils import _EXCHANGE_SETTLE_MS

# Initialize logger.
logger = logging.getLogger('continuous_fetch')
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


# ══════════════════════════════════════════════════════════════════════════════
# Prevent RSS ratcheting — tune glibc and return memory to the OS after each fetch pass.
# ══════════════════════════════════════════════════════════════════════════════
#
# RSS growth in a long-running process is NOT caused by a Python leak (all state dicts are
# bounded by symbol × TF), but by two glibc mechanisms:
#   1. Dynamic mmap threshold — numpy/TileDB frees a few-MB mmap block, so glibc raises
#      mmap_threshold itself (up to 32MB). Later large allocations come from the sbrk heap
#      and are NEVER returned to the OS, so RSS only grows.
#   2. Thread-scaled arenas — on 16 cores, up to 8×16 = 128 arenas can retain up to 64MB
#      each after free() without returning it to the OS.
# Lock both thresholds, cap the arena count, and call malloc_trim(0) after each fetch pass (while
# idle). This fixes the issue at the allocator layer without changing logic or copying arrays.

# mallopt constants from glibc malloc.h.
_M_TRIM_THRESHOLD = -1
_M_MMAP_THRESHOLD = -3
_M_ARENA_MAX      = -8

_MALLOC_THRESHOLD_BYTES = 128 * 1024   # 128KB — glibc default floor, pinned here.
_MALLOC_ARENA_MAX       = 4            # Enough for two executors + TileDB, instead of 128.

_PAGE_SIZE = os.sysconf('SC_PAGE_SIZE') if hasattr(os, 'sysconf') else 4096


def _load_libc():
    """Load libc ONCE at module level; non-glibc systems return None and continue running."""
    try:
        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None


_LIBC = _load_libc()


def _tune_malloc() -> None:
    """
        Pin allocator behavior BEFORE creating any threads (executor/TileDB):
            - Fixed M_MMAP_THRESHOLD prevents threshold escalation (cause #1).
            - Low M_TRIM_THRESHOLD trims the heap early instead of retaining large tails.
            - Capped M_ARENA_MAX prevents per-thread arena growth (cause #2).
    """
    if _LIBC is None or not hasattr(_LIBC, "mallopt"):
        logger.warning("glibc mallopt is unavailable; skipping allocator tuning")
        return
    try:
        _LIBC.mallopt(_M_MMAP_THRESHOLD, _MALLOC_THRESHOLD_BYTES)
        _LIBC.mallopt(_M_TRIM_THRESHOLD, _MALLOC_THRESHOLD_BYTES)
        _LIBC.mallopt(_M_ARENA_MAX, _MALLOC_ARENA_MAX)
        logger.info(
            f"Pinned allocator: mmap_threshold=trim_threshold="
            f"{_MALLOC_THRESHOLD_BYTES // 1024}KB, arena_max={_MALLOC_ARENA_MAX}"
        )
    except Exception as e:
        logger.warning(f"mallopt failed (ignored): {e}")


def _malloc_trim() -> None:
    """Return freed heap memory to the OS — the ONLY operation that actually lowers RSS."""
    if _LIBC is None or not hasattr(_LIBC, "malloc_trim"):
        return
    try:
        _LIBC.malloc_trim(0)
    except Exception as e:
        logger.warning(f"malloc_trim failed (ignored): {e}")


def _rss_bytes() -> int:
    """Current RSS — one read and split of /proc/self/statm (C core, no loop)."""
    try:
        with open('/proc/self/statm', 'rb') as f:
            return int(f.read().split()[1]) * _PAGE_SIZE
    except Exception:
        return 0


# ══════════════════════════════════════════════════════════════════════════════
# Candle-close scheduling
# ══════════════════════════════════════════════════════════════════════════════

_RETRY_BASE_S = 2      # First back-off when an exchange is late: 2, 4, 8... up to retry_max_seconds.
# time.sleep counts CLOCK_MONOTONIC, which STANDS STILL while the machine is suspended: one long sleep would
# finish its remaining minutes after a resume. Sleeping in slices notices closed candles within 30s instead.
_SLEEP_SLICE_S = 30
_NO_DATA = {'timestamp_min': 0, 'timestamp_max': 0}


class ContinuousDataFetcher:
    """
    Sleep until a candle closes -> fetch EXACTLY the timeframes that closed -> sleep again.

    Candles close on a fixed UTC grid, so the next one is known in advance and nothing has to be polled.
    Between two closes: zero requests to the exchange, zero TileDB queries (each one leaks a little, see
    _maybe_restart).
    """

    def __init__(self):
        self.retry_max_s = max(_RETRY_BASE_S, FETCH_MODE_CONFIG["retry_max_seconds"])   # Floor: never hammer an API.
        self.rss_limit_bytes = int(FETCH_MODE_CONFIG["rss_restart_mb"]) * 1024 * 1024

        self.logger = logging.getLogger('continuous_fetch')
        self.running = True
        self.is_paused = False
        self.log_listener = None      # Set by main(); must stop before re-exec.
        self.data_fetcher = DataFetcher()

        # One PERSISTENT EVENT LOOP for the entire run — cold-start (executor/session/DNS) happens ONCE;
        # each pass only fetches and flushes. Do not rebuild it per pass (one shared loop).
        self._loop: asyncio.AbstractEventLoop | None = None

        # RSS baseline for MEASURING growth over time (set at cold-start; see _reclaim_memory).
        self._rss_base: int = 0
        self._rss_prev: int = 0

        self.data_fetcher.db_manager.create_database_structure()
        self._watch, self._watch_custom = self._build_watch()
        self._parked: dict[str, int] = {}     # cache_key -> ms: TF the exchange lacks; do not ask again before this.

    # ── What to watch, and what is due (in-memory cache + clock: no query, no request) ─────

    def _build_watch(self) -> tuple[list[tuple], list[tuple]]:
        """
        Every active symbol × TF (config is immutable for the run, so build the lists once):
          - regular: (symbol, tf, array_path, cache_key, interval_ms, settle_ms) — fetched from the exchange;
            settle = ms this exchange needs after a close to serve the final candle (settle_seconds).
          - custom : (symbol, tf, array_path, cache_key, source_key, source_ms)  — built from a source TF.
        """
        regular = [(tf, td["minutes"]) for tf, td in TIMEFRAMES.items() if td["active"]]
        minutes_of = self.data_fetcher.timestamp_scanner.calc_tf._get_timeframe_minutes
        custom = [
            (tf, cd["minutes"], minutes_of(cd["source"]))
            for tf, cd in CUSTOM_TIMEFRAMES["custom_intervals"].items() if cd["active"]
        ] if CUSTOM_TIMEFRAMES["enable"] else []

        symbols = [
            (symbol, build_array_path(market, category, symbol))
            for market, md in SYMBOLS_CONFIG["market"].items() if md["active"]
            for category, cd in md["symbols_config"].items() if cd["active"]
            for symbol, sd in cd["symbols"].items() if sd["active"]
        ]
        watch = []
        for symbol, path in symbols:
            exchange = self.data_fetcher._find_suitable_exchange(symbol)
            if exchange is None:
                self.logger.warning(f"No active exchange for {symbol}; not watching it")
                continue
            watch += [(symbol, tf, path, f"{symbol}_tf{m}", m * 60_000, _EXCHANGE_SETTLE_MS[exchange]) for tf, m in regular]
        return watch, [
            (s, tf, path, f"{s}_tf{m}", f"{s}_tf{src}", src * 60_000)
            for s, path in symbols for tf, m, src in custom
        ]

    def _due(self) -> dict[str, list[str]]:
        """{symbol: [TFs with a CLOSED candle the database lacks]}; empty means up to date, go to sleep."""
        now, cache = int(time.time() * 1000), self.data_fetcher.cache_manager._cache
        due: dict[str, list[str]] = {}
        for symbol, tf, _, key, iv, settle in self._watch:
            closed = (now - settle) // iv * iv - iv      # Last closed candle, same grid as _get_current_closed_candle_time.
            if cache.get(key, _NO_DATA)['timestamp_max'] < closed and self._parked.get(key, 0) <= now:
                due.setdefault(symbol, []).append(tf)
        return due

    def _park_rejected(self) -> None:
        """A TF the exchange rejected (it does not serve it) is asked again only at that TF's next close."""
        now = int(time.time() * 1000)
        for symbol, tf, _, key, iv, settle in self._watch:
            if (symbol, tf) in self.data_fetcher.rejected:
                self._parked[key] = ((now - settle) // iv + 1) * iv + settle

    def _custom_due(self) -> bool:
        """
        Is there a custom slot that CAN BE BUILT but is not stored yet? That is: the slot has closed AND the
        stored source candles cover it entirely. Uses the aggregation's own slot generator, so slots
        truncated at the end of a day or year are handled too.
        """
        cache = self.data_fetcher.cache_manager._cache
        slots = self.data_fetcher.timestamp_scanner.calc_tf._generate_expected_slot_starts
        for _, tf, _, key, source_key, source_ms in self._watch_custom:
            since = cache.get(key, _NO_DATA)['timestamp_max'] + 1
            covered = cache.get(source_key, _NO_DATA)['timestamp_max'] + source_ms
            if covered > since and len(slots(tf, since, covered, np.array([[since, covered]], dtype=np.int64))) > 0:
                return True
        return False

    def _sync_cache(self) -> None:
        """
        Make the in-memory cache match the DATABASE for every watched TF (once, at start-up) so _due() can trust it.
        Required for scan mode: a complete TF never flushes, so its cache entry would stay stale and look due forever.
        """
        for _, tf, path, *_ in self._watch + self._watch_custom:
            self.data_fetcher.cache_manager.update_cache_after_write(path, tf)
        self.data_fetcher.cache_manager.flush()

    # ── Sleeping ───────────────────────────────────────────────────────────────

    def _next_wake(self) -> tuple[float, list[str]]:
        """(next wake-up time in seconds, TFs closing then) = min(close + settle of that exchange)."""
        now = int(time.time() * 1000)
        wakes = [(((now - settle) // iv + 1) * iv + settle, tf) for _, tf, _, _, iv, settle in self._watch]
        wake = min(wakes)[0]
        return wake / 1000, list(dict.fromkeys(tf for at, tf in wakes if at == wake))

    def _wait_until(self, deadline_s: float) -> None:
        while self.running and (remain := deadline_s - time.time()) > 0:
            time.sleep(min(remain, _SLEEP_SLICE_S))

    def _sleep_until_next_close(self) -> None:
        wake, tfs = self._next_wake()
        minutes, seconds = divmod(max(0, round(wake - time.time())), 60)
        self.logger.info(
            f"Next candle close: {', '.join(tfs)} — waking at "
            f"{datetime.fromtimestamp(wake):%Y-%m-%d %H:%M:%S} (sleeping {minutes}m{seconds:02d}s)"
        )
        self._wait_until(wake)

    def setup_signal_handlers(self):
        """Set up signal handlers."""
        signal.signal(signal.SIGINT, self._handle_exit)
        signal.signal(signal.SIGTERM, self._handle_exit)

        # Handle signals differently depending on the operating system.
        if os.name == 'nt':  # Windows
            signal.signal(signal.SIGBREAK, self._handle_pause)
        else:  # Linux/Unix
            signal.signal(signal.SIGUSR1, self._handle_pause)
            signal.signal(signal.SIGUSR2, self._handle_resume)

    def _handle_pause(self, signum, frame):
        """Handle the pause signal."""
        self.is_paused = True
        self.logger.info("Pause signal received")
        while self.is_paused and self.running:
            time.sleep(1)

    def _handle_resume(self, signum, frame):
        """Handle the resume signal."""
        self.is_paused = False
        self.logger.info("Resume signal received")

    def _handle_exit(self, signum, frame):
        """Handle the exit signal."""
        self.logger.info("Stop signal received; exiting...")
        self.running = False
        sys.exit(0)

    def _reclaim_memory(self) -> None:
        """
        After each fetch pass, during the IDLE WINDOW (outside the fetch hot path):
        gc.collect() collects reference cycles, then malloc_trim(0) RETURNS the heap to the OS.
        Log RSS and its delta to MEASURE growth instead of guessing.
        """
        gc.collect()
        _malloc_trim()

        rss = _rss_bytes()
        if rss == 0:
            return
        if self._rss_base == 0:
            self._rss_base = rss
        mb = 1024.0 * 1024.0
        d_cycle = (rss - self._rss_prev) / mb if self._rss_prev else 0.0
        d_total = (rss - self._rss_base) / mb
        self._rss_prev = rss
        self.logger.info(
            f"RSS {rss / mb:.1f}MB (Δpass {d_cycle:+.1f}MB, Δsince cold-start {d_total:+.1f}MB)"
        )

    def _maybe_restart(self) -> None:
        """
        HARD RSS CEILING. libtiledb 0.36.1 leaks ~15KB per sparse read — measured with
        mallinfo2: uordblks grows linearly across 6000 queries while fordblks stays flat,
        indicating allocations are NOT freed (not fragmentation). `del ctx` does not recover
        them, and 0.36.1 is the latest release, so there is NO patch. The process cannot reclaim it.

        Therefore, when the limit is exceeded, `os.execv` replaces the process RIGHT AFTER A FETCH
        PASS — once fetch/flush/consolidate/drain finish, with no open arrays or held flocks.
        The PID stays the same (the GUI keeps tracking it), RAM returns to baseline, and work resumes.
        Cold-start costs about 5 seconds. rss_restart_mb = 0 disables this behavior.
        """
        if self.rss_limit_bytes <= 0:
            return
        rss = _rss_bytes()
        if rss <= 0 or rss < self.rss_limit_bytes:
            return

        mb = 1024.0 * 1024.0
        self.logger.warning(
            f"RSS {rss / mb:.0f}MB ≥ limit {self.rss_limit_bytes / mb:.0f}MB "
            f"(libtiledb leak cannot be reclaimed); restarting the process"
        )

        # Clean teardown — same as start()'s finally branch; leave no work unfinished.
        try:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.run_until_complete(self.data_fetcher._teardown_phase1())
        except Exception as e:
            self.logger.warning(f"Teardown before re-exec failed (ignored): {e}")
        try:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.close()
        except Exception:
            pass
        try:
            self.data_fetcher.cache_manager.flush()   # In-memory cache -> file; preserve progress.
        except Exception as e:
            self.logger.warning(f"Cache flush before re-exec failed (ignored): {e}")
        if self.log_listener is not None:
            try:
                self.log_listener.stop()             # Drain the remaining queued log messages.
            except Exception:
                pass
        sys.stdout.flush()
        sys.stderr.flush()

        # orig_argv keeps `-m ingestion.continuous_fetch`. sys.argv would re-run the file by path, which breaks the
        # package imports, or silently picks up another installed copy of the package.
        os.execv(sys.executable, [sys.executable] + sys.orig_argv[1:])   # Replace the process image.

    def start(self):
        """Cold-start once -> one full pass -> sleep/fetch loop driven by candle closes."""
        self.setup_signal_handlers()
        if not self._watch:
            self.logger.error("No active symbol/timeframe; nothing to watch, exiting")
            return
        self.logger.info(
            f"Watching {len(self._watch)} symbol × TF pairs (+{len(self._watch_custom)} custom): "
            f"fetching only when a candle closes, no polling"
        )

        # Cold-start ONCE on the persistent loop: precompute (no-op when fetch_all is off), prime the executor, and prewarm DNS.
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self.data_fetcher.precompute_earliest()                          # Once (only runs when fetch_all is enabled).
            self._loop.run_until_complete(self.data_fetcher._setup_phase1())  # Prime 16 workers and prewarm DNS once.

            # All initialized objects (config, TileDB ctx, session, executor) remain IMMUTABLE
            # for the run, so freeze them into the permanent generation. GC will not rescan them
            # during later gc.collect() calls (less overhead and fewer page touches).
            gc.collect()
            gc.freeze()
            self._rss_base = self._rss_prev = _rss_bytes()
            self.logger.info(
                f"Cold-start complete (executor/session/DNS are reused from here on), "
                f"baseline RSS {self._rss_base / (1024.0 * 1024.0):.1f}MB"
            )

            # One full pass: catch up on downtime, backfill to start_date, fill gaps (scan mode).
            self.fetch_all_new_data()
            self._park_rejected()
            self._sync_cache()
            self._reclaim_memory()
            self._maybe_restart()

            retry_s = 0
            while self.running:
                if self.is_paused:
                    time.sleep(1)
                    continue

                due = self._due()
                if not due:
                    retry_s = 0
                    self._sleep_until_next_close()
                    continue

                start_time = time.time()
                self.fetch_all_new_data(due)
                self._park_rejected()
                self.logger.info(f"Fetch pass completed in {time.time() - start_time:.2f} seconds")
                self._reclaim_memory()   # Return RAM to the OS BEFORE sleeping (idle window).
                self._maybe_restart()    # Hard limit — re-exec if exceeded (does not return).

                late = self._due()
                if late:                 # Exchange late or unreachable: back off, but never sleep past the next close.
                    retry_s = min(max(retry_s * 2, _RETRY_BASE_S), self.retry_max_s)
                    self.logger.warning(f"No new candle yet for {late}; retrying in {retry_s}s")
                    self._wait_until(min(time.time() + retry_s, self._next_wake()[0]))
        except Exception as e:
            self.logger.critical(f"Critical error in the daemon loop: {str(e)}")
            raise
        finally:
            # Tear down once at run end: close the session and shut down the executor (best-effort; do not mask the original error).
            try:
                if self._loop is not None and not self._loop.is_closed():
                    self._loop.run_until_complete(self.data_fetcher._teardown_phase1())
            except Exception as e:
                self.logger.warning(f"Phase 1 teardown failed (ignored): {e}")
            finally:
                if self._loop is not None and not self._loop.is_closed():
                    self._loop.close()
            self.logger.info("Daemon loop has ended")

    def fetch_all_new_data(self, due: dict[str, list[str]] | None = None):
        """
        One pass on the persistent loop: fetch new candles -> flush -> aggregate custom TFs -> consolidate.
        due=None => every active TF (start-up); due={symbol: [tf]} => only the TFs whose candle just closed.
        The executor/session/DNS are never rebuilt. Aggregation runs only when a custom slot can be built;
        consolidation runs ONLY if this pass wrote new candles.
        """
        scope = "every active TF" if due is None else \
            ", ".join(f"{symbol} [{' '.join(tfs)}]" for symbol, tfs in due.items())
        self.logger.info(f"Fetching new candles: {scope}")
        self._loop.run_until_complete(self.data_fetcher._fetch_pass(due))   # Phase 1 — reuse loop/executor/session.
        if due is None or self._custom_due():
            self.data_fetcher.aggregate_custom_timeframes()                  # Phase 2.
        if self.data_fetcher.consume_consolidate_flag():                     # Consolidate only after writing new candles.
            self.data_fetcher.consolidate_all_arrays()
        else:
            self.logger.info("No new candles written; skipping consolidation")
        self._drain_tensor_buffer()                                          # Do not carry leftover candles into the next pass.
        self.data_fetcher.cache_manager.flush()                              # The next pass may be hours away.

    def _drain_tensor_buffer(self) -> None:
        """
        Final guard of a pass: TensorBuffer.add_candles APPENDS (np.concatenate) to an existing key,
        while _fetch_pass SWALLOWS per-symbol exceptions. If a pass fails between add_candles and
        _flush_keys, leftover candles remain in the buffer and the next pass appends to them,
        allowing unbounded growth. Flush the leftovers (as _flush_to_db already does during
        aggregation) so the buffer is always EMPTY when the next pass starts.
        """
        leftover = self.data_fetcher.tensor_buffer.get_all_keys()
        if not leftover:
            return
        self.logger.warning(f"{len(leftover)} keys remain in the buffer; flushing them to prevent accumulation")
        try:
            self.data_fetcher._flush_to_db()
        except Exception as e:
            self.logger.error(f"Failed to flush leftovers: {e}")

def main():
    """Main entry point: fetch new candles as they close."""
    _tune_malloc()                                # BEFORE creating any threads (executor/TileDB); see allocator notes.
    log_listener = _setup_nonblocking_logging()   # Prevent multithreaded picologging deadlocks (as in api_fetch.main).
    logger.info("Starting the candle daemon")
    try:
        fetcher = ContinuousDataFetcher()
        fetcher.log_listener = log_listener   # Let _maybe_restart drain logs before execv.
        fetcher.start()
    finally:
        log_listener.stop()   # Flush and stop the listener thread.
        logger.info("Candle daemon has ended")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"Critical error while running the program: {str(e)}")
        raise e

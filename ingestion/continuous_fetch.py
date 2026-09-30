import asyncio
import ctypes
import gc
import picologging as logging
import time
import os
import sys
import signal
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from ingestion.config_fetch_data import FETCH_MODE_CONFIG
from ingestion.api_fetch import DataFetcher, _setup_nonblocking_logging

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
# Prevent RSS ratcheting — tune glibc and return memory to the OS each cycle.
# ══════════════════════════════════════════════════════════════════════════════
#
# RSS growth in a long-running process is NOT caused by a Python leak (all state dicts are
# bounded by symbol × TF), but by two glibc mechanisms:
#   1. Dynamic mmap threshold — numpy/TileDB frees a few-MB mmap block, so glibc raises
#      mmap_threshold itself (up to 32MB). Later large allocations come from the sbrk heap
#      and are NEVER returned to the OS, so RSS only grows.
#   2. Thread-scaled arenas — on 16 cores, up to 8×16 = 128 arenas can retain up to 64MB
#      each after free() without returning it to the OS.
# Lock both thresholds, cap the arena count, and call malloc_trim(0) at the end of each
# idle cycle. This fixes the issue at the allocator layer without changing logic or copying arrays.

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

class ContinuousDataFetcher:
    def __init__(self):
        self.continuous_mode = FETCH_MODE_CONFIG["continuous"]
        self.fetch_cycle_seconds = FETCH_MODE_CONFIG["fetch_interval"]
        self.sleep_time = FETCH_MODE_CONFIG["sleep_interval"]
        self.continuous_sleep_time = FETCH_MODE_CONFIG["continuous_sleep_interval"]

        self.rss_limit_bytes = int(FETCH_MODE_CONFIG.get("rss_restart_mb", 0)) * 1024 * 1024

        self.logger = logging.getLogger('continuous_fetch')
        self.running = True
        self.is_paused = False
        self.log_listener = None      # Set by main(); must stop before re-exec.
        self.data_fetcher = DataFetcher()

        # One PERSISTENT EVENT LOOP for the entire run — cold-start (executor/session/DNS) happens ONCE;
        # each cycle only scans, fetches, and flushes. Do not rebuild it each cycle (one shared loop).
        self._loop: asyncio.AbstractEventLoop | None = None

        # RSS baseline for MEASURING growth over time (set at cold-start; see _reclaim_memory).
        self._rss_base: int = 0
        self._rss_prev: int = 0

        self.data_fetcher.db_manager.create_database_structure()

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
        At the end of each cycle, during the IDLE WINDOW (outside the fetch hot path):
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
            f"RSS {rss / mb:.1f}MB (Δcycle {d_cycle:+.1f}MB, Δsince cold-start {d_total:+.1f}MB)"
        )

    def _maybe_restart(self) -> None:
        """
        HARD RSS CEILING. libtiledb 0.36.1 leaks ~15KB per sparse read — measured with
        mallinfo2: uordblks grows linearly across 6000 queries while fordblks stays flat,
        indicating allocations are NOT freed (not fragmentation). `del ctx` does not recover
        them, and 0.36.1 is the latest release, so there is NO patch. The process cannot reclaim it.

        Therefore, when the limit is exceeded, `os.execv` replaces the process AT THE CYCLE
        BOUNDARY — after fetch/flush/consolidate/drain finish, with no open arrays or held flocks.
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

        os.execv(sys.executable, [sys.executable] + sys.argv)   # Replace the process image.

    def start(self):
        """Start the continuous data-scanning loop."""
        self.setup_signal_handlers()
        self.logger.info(f"Starting data scan {'continuously in real time' if self.continuous_mode else 'at intervals'}")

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
                f"Cold-start complete — entering the real-time scan loop (reusing executor/session/DNS), "
                f"baseline RSS {self._rss_base / (1024.0 * 1024.0):.1f}MB"
            )

            while self.running:
                if self.is_paused:
                    time.sleep(1)
                    continue
                start_time = time.time()
                self.logger.info(f"Starting a new data scan cycle at {datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Ho_Chi_Minh'))}")
                self.fetch_all_new_data()
                elapsed_time = time.time() - start_time
                self._reclaim_memory()   # Return RAM to the OS BEFORE sleeping (idle window).
                self._maybe_restart()    # Hard limit — re-exec if exceeded (does not return).
                if self.continuous_mode:
                    self.logger.debug(f"Scan cycle completed in {elapsed_time:.2f} seconds; sleeping {self.continuous_sleep_time} seconds")
                    time.sleep(self.continuous_sleep_time)
                else:
                    self.logger.info(f"Scan cycle completed in {elapsed_time:.2f} seconds")
                    self.logger.info(f"Sleeping {self.sleep_time} seconds before the next scan")
                    time.sleep(self.sleep_time)
        except Exception as e:
            self.logger.critical(f"Critical error during scanning: {str(e)}")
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
            self.logger.info("Data scanning has ended")

    def fetch_all_new_data(self):
        """
        One LIGHT cycle on the persistent loop: scan the dimension -> fetch new candles -> flush.
        Do NOT rebuild the executor/session/DNS (already set up once). Aggregation skips itself when
        custom timeframes are disabled or there are no new slots; consolidate runs ONLY if candles were written.
        """
        self.logger.info("Starting a new data scan for all active configurations...")
        self._loop.run_until_complete(self.data_fetcher._fetch_pass())   # Phase 1 — reuse loop/executor/session.
        self.data_fetcher.aggregate_custom_timeframes()                  # Phase 2 — skip automatically when there is nothing to build.
        if self.data_fetcher.consume_consolidate_flag():                 # Consolidate only after writing new candles.
            self.data_fetcher.consolidate_all_arrays()
        else:
            self.logger.info("No new candles written; skipping consolidation")
        self._drain_tensor_buffer()                                      # Do not carry leftover candles across cycle boundaries.
        self.logger.info("Data scan completed for all active configurations")

    def _drain_tensor_buffer(self) -> None:
        """
        Final cycle guard: TensorBuffer.add_candles APPENDS (np.concatenate) to an existing key,
        while _fetch_pass SWALLOWS per-symbol exceptions. If a cycle fails between add_candles and
        _flush_keys, leftover candles remain in the buffer and the next cycle appends to them,
        allowing unbounded growth. Flush the leftovers (as _flush_to_db already does during
        aggregation) so the buffer is always EMPTY when the next cycle starts.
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
    """Main entry point for continuous data fetching."""
    _tune_malloc()                                # BEFORE creating any threads (executor/TileDB); see allocator notes.
    log_listener = _setup_nonblocking_logging()   # Prevent multithreaded picologging deadlocks (as in api_fetch.main).
    logger.info("Starting continuous data scanning")
    try:
        fetcher = ContinuousDataFetcher()
        fetcher.log_listener = log_listener   # Let _maybe_restart drain logs before execv.
        fetcher.start()
    finally:
        log_listener.stop()   # Flush and stop the listener thread.
        logger.info("Continuous data scanning has ended")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"Critical error while running the program: {str(e)}")
        raise e

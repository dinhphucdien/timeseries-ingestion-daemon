from __future__ import annotations
import os
import sys
import time
import asyncio
import threading
from datetime import datetime, timezone
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import takewhile
from typing import Dict, List, Tuple, Optional

import socket
import queue
import gc

import aiohttp
import numpy as np
import tiledb
import picologging as logging
from picologging.handlers import QueueListener

from ingestion.config_fetch_data import (
    CUSTOM_TIMEFRAMES, HISTORICAL_DATA_CONFIG, SYMBOLS_CONFIG,
    TIMEFRAMES, EXCHANGE_CONFIGS, build_array_path,
)
from ingestion.database import DatabaseManager
from ingestion.cache_timestamp import CacheManager
from ingestion.timestamp_scanner import TimestampScanner
from ingestion.exchange_utils import (
    ExchangeURLBuilder, ExchangeFormatter, RateLimiter, _VARIANT_LOOKUP,
    _EXCHANGE_TS_FORMAT, _EXCHANGE_WINDOW_KEYS, _EXCHANGE_MAX_LIMIT,
)

logger = logging.getLogger('api_fetch')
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

# ── Read multi-fetch config once at module level ─────────────────────────────
_MF             = HISTORICAL_DATA_CONFIG["multi_fetch"]
_MF_ACTIVE      = _MF["active"]["value"]
_MF_UNLIMITED   = _MF["unlimited"]["value"]
_MF_MAX_WORKERS = _MF["max_workers"]["value"]

# fetch_all=True => ask the API for the first candle it has (see _first_candle_async).
# fetch_all=False => start_date is configured; use _calculate_start_ts() directly.
_FETCH_ALL_ACTIVE: bool = (
    HISTORICAL_DATA_CONFIG
    .get("fetch_all", {})
    .get("active", {})
    .get("value", False)
)

# Scan mode => Phase 1 repeatedly scans the dimension and fetches until no candles are missing.
_SCAN_MODE_ACTIVE: bool = (
    HISTORICAL_DATA_CONFIG
    .get("scan_missing_timestamps", {})
    .get("active", {})
    .get("value", False)
)

_EMPTY_CANDLES: np.ndarray = np.empty((0, 6), dtype=np.float64)

# Outcome of asking the exchange for one ticker variant: new candles · right ticker but nothing new yet ·
# nothing usable · rejected.
_GOT_NEW, _NO_NEW, _NOTHING, _REJECTED = range(4)


class RequestRejected(Exception):
    """The exchange answered 400/422: a parameter is wrong (unsupported timeframe or ticker), so retrying is useless."""


# ── Per-exchange concurrency "lanes", rate, and backoff — read once ──────────
# Each "lane" is one concurrent semaphore slot with its own rate_limit.
# Total throughput ≈ lanes / rate_limit (req/s), automatically kept within safe limits by 429 backoff.
def _pick_rate(cfg: dict) -> float:
    """Per-lane rate_limit (seconds). fetch_all uses rate_limit_fetch_all when available."""
    if _FETCH_ALL_ACTIVE:
        return cfg.get("rate_limit_fetch_all", cfg.get("rate_limit", 0.2))
    return cfg.get("rate_limit", 0.2)

_EXCHANGE_RATE: Dict[str, float] = {
    name: _pick_rate(cfg) for name, cfg in EXCHANGE_CONFIGS.items()
}
_EXCHANGE_MAX_CONCURRENCY: Dict[str, int] = {
    name: int(cfg.get("max_concurrency", 10)) for name, cfg in EXCHANGE_CONFIGS.items()
}
_EXCHANGE_BACKOFF_BASE: Dict[str, float] = {
    name: float(cfg.get("backoff_429_base", 2.0)) for name, cfg in EXCHANGE_CONFIGS.items()
}
_EXCHANGE_MAX_BACKOFF: Dict[str, float] = {
    name: float(cfg.get("max_backoff", 30.0)) for name, cfg in EXCHANGE_CONFIGS.items()
}
# Hard cap on concurrent sockets when multi_fetch.unlimited; prevents opening 7400 sockets at once.
_HARD_CONCURRENCY_CAP: int = 80

# P3.14 — DYNAMIC RAM guard (based on the machine's actual RAM percentage; no hard-coded capacity).
_RAM_MIN_FREE_RATIO: float = 0.15   # Keep at least 15% of machine RAM free.
_RAM_WAIT_MAX:       int   = 10     # Wait at most 10 × 0.5s = 5s, then continue (never block indefinitely).


# ══════════════════════════════════════════════════════════════════════════════
# TensorBuffer — in-memory ndarray accumulator, thread-safe
# ══════════════════════════════════════════════════════════════════════════════

class TensorBuffer:
    """
    Buffer ndarray(N,6) per queue_key.
    queue_key = (market_category, symbol_category, symbol, timeframe)
    Thread-safe — uses threading.Lock for read-modify-write.
    """

    def __init__(self):
        self._data: Dict[tuple, np.ndarray] = {}
        self._lock = threading.Lock()

    def add_candles(self, queue_key: tuple, candles: np.ndarray) -> None:
        """np.concatenate — C-level, no Python loop."""
        if candles is None or len(candles) == 0:
            return
        with self._lock:
            if queue_key in self._data:
                self._data[queue_key] = np.concatenate([self._data[queue_key], candles])
            else:
                self._data[queue_key] = candles

    def pop(self, queue_key: tuple) -> Optional[np.ndarray]:
        with self._lock:
            return self._data.pop(queue_key, None)

    def get_all_keys(self) -> List[tuple]:
        with self._lock:
            return list(self._data.keys())

    @property
    def buffer_sizes(self) -> Dict[tuple, int]:
        with self._lock:
            return {k: len(v) for k, v in self._data.items()}


# ══════════════════════════════════════════════════════════════════════════════
# SlidingWindowRateLimiter — leaky-bucket pacer: evenly spaced requests over time + self-governing 429 response.
# ══════════════════════════════════════════════════════════════════════════════

class SlidingWindowRateLimiter:
    """
    Leaky-bucket pacer — NEVER allows an instantaneous request burst: each request
    gets a slot spaced 1/rate seconds apart instead of 80 requests arriving at once.
    Like traffic control across 80 lanes: all 80 lanes remain available, but arrivals are evenly spaced.

    rate_per_second = request/second ceiling = lane count / rate_limit_per_lane.
    429 => throttle() widens slot spacing (halves the rate); success => recover() gradually restores the base rate.

    SHARED globally per exchange for the entire run — reserve a slot, then sleep OUTSIDE the lock
    so coroutines can reserve concurrently and each receives its own evenly spaced timestamp.
    """

    def __init__(self, rate_per_second: float):
        self._base_rate: float = max(1.0, rate_per_second)
        self._rate: float = self._base_rate
        self._next: float = 0.0          # Earliest monotonic time when the next request may be sent.
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        # Reserve one evenly spaced slot under the lock (cheap; no sleeping under lock), then sleep outside.
        async with self._lock:
            now      = time.monotonic()
            interval = 1.0 / self._rate
            start    = self._next if self._next > now else now
            self._next = start + interval
            delay = start - now
        if delay > 0:
            await asyncio.sleep(delay)

    def throttle(self) -> None:
        """Widen slot spacing on 429 — halve the rate, with a floor of 1 req/s."""
        self._rate = max(1.0, self._rate / 2.0)

    def recover(self) -> None:
        """Gradually recover toward the base rate after each successful request."""
        if self._rate < self._base_rate:
            self._rate = min(self._base_rate, self._rate + 1.0)


# ══════════════════════════════════════════════════════════════════════════════
# AsyncRequestBatcher — "lane" semaphore + sliding-window + 429/Retry-After backoff.
# ══════════════════════════════════════════════════════════════════════════════

class AsyncRequestBatcher:
    """
    Async batch fetch with aiohttp.
    "Multiple lanes" model: Semaphore limits concurrent requests (lane count),
    while SlidingWindowRateLimiter paces parallel requests within the rate ceiling.
    parse_response(bytes, exchange) returns ndarray(N,6) directly — zero-copy, no dicts.
    """
    MAX_RETRIES = 3

    @staticmethod
    def _parse_retry_after(resp: aiohttp.ClientResponse) -> Optional[float]:
        """Read the Retry-After header (seconds), if present."""
        val = resp.headers.get("Retry-After")
        if not val:
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None

    async def fetch_single(
        self,
        session: aiohttp.ClientSession,
        semaphore: asyncio.Semaphore,
        rate_limiter: SlidingWindowRateLimiter,
        url: str,
        params: dict,
        exchange: str,
        strict: bool = False,
    ) -> np.ndarray:
        """
        Make one request with retry and 429/Retry-After backoff. Return ndarray(N,6) float64.
        Once retries are exhausted: strict=False => empty array; strict=True => raise (for callers that must
        tell "the request failed" apart from "there are no candles").
        """
        backoff_base = _EXCHANGE_BACKOFF_BASE.get(exchange, 2.0)
        max_backoff = _EXCHANGE_MAX_BACKOFF.get(exchange, 30.0)
        async with semaphore:
            for attempt in range(self.MAX_RETRIES):
                await rate_limiter.wait()
                try:
                    async with session.get(url, params=params) as resp:
                        if resp.status in (429, 418):
                            # The exchange pushed back => tighten the rate and wait for Retry-After/exponential backoff.
                            rate_limiter.throttle()
                            retry_after = self._parse_retry_after(resp)
                            delay = retry_after if retry_after is not None else min(
                                backoff_base * (2 ** attempt), max_backoff
                            )
                            logger.warning(
                                f"HTTP {resp.status} from {exchange} => throttling, "
                                f"waiting {delay:.1f}s (retry {attempt+1}/{self.MAX_RETRIES})"
                            )
                            await asyncio.sleep(delay)
                            continue
                        if resp.status in (400, 422):
                            raise RequestRejected(f"HTTP {resp.status}: {(await resp.text())[:160]}")
                        if resp.status != 200:
                            logger.warning(
                                f"HTTP {resp.status} from {exchange}, retry {attempt+1}/{self.MAX_RETRIES}"
                            )
                            await asyncio.sleep(min(backoff_base * (2 ** attempt), max_backoff))
                            continue
                        raw = await resp.read()
                        rate_limiter.recover()
                        return ExchangeFormatter.parse_response(raw, exchange)
                except RequestRejected:
                    raise
                except Exception as e:
                    logger.warning(f"Fetch failed for {exchange}, attempt {attempt+1}: {e}")
                    await asyncio.sleep(min(backoff_base * (2 ** attempt), max_backoff))
            if strict:
                raise ConnectionError(f"{exchange}: gave up after {self.MAX_RETRIES} attempts")
            return _EMPTY_CANDLES

    async def fetch_batch(
        self,
        request_batch: List[Tuple[str, dict, dict]],
        session: aiohttp.ClientSession,
        semaphore: asyncio.Semaphore,
        rate_limiter: "SlidingWindowRateLimiter",
    ) -> List[Optional[np.ndarray]]:
        """
        Fetch pages concurrently through a GLOBAL per-exchange semaphore and pacer (passed in and shared).
        request_batch: [(url, params, info), ...]; info = {'exchange': name, 'open': open time of its first candle}.
        Return one entry per page, in the same order: ndarray (N, 6) float64, possibly empty, or None if the page
        could not be fetched. The first page to fail for good stops the batch: an exchange that is down or has
        blocked us must not receive the hundreds of requests still queued.

        session/semaphore/rate_limiter are SHARED for the entire run (one event loop):
        prevents DNS storms and reuses connections; the cap of 80 is GLOBAL and the pacer spaces requests evenly.
        """
        pages: List[Optional[np.ndarray]] = [None] * len(request_batch)

        async def fetch_page(i: int) -> None:
            url, params, info = request_batch[i]
            pages[i] = await self.fetch_single(
                session, semaphore, rate_limiter, url, params, info['exchange'], strict=True,
            )

        # The NEWEST page goes alone as a probe: if even that one is rejected (RequestRejected), the exchange does
        # not serve this ticker or timeframe. An old page proves nothing, some exchanges reject windows that are
        # too far back. A normal pass has a single request anyway.
        probe = max(range(len(request_batch)), key=lambda i: request_batch[i][2]['open'])
        await fetch_page(probe)

        todo = iter([i for i in range(len(request_batch)) if i != probe])
        refused: List[int] = []

        async def lane() -> None:
            for i in todo:                             # All lanes draw from the same iterator, so pages go in order.
                try:
                    await fetch_page(i)
                except RequestRejected:
                    pages[i] = _EMPTY_CANDLES          # Not served by the exchange: an answer, not a failure.
                    refused.append(i)
                except ConnectionError as e:
                    skipped = sum(1 for _ in todo)     # Exhausts the iterator: every lane stops after its current page.
                    if skipped:
                        logger.warning(f"{e}; not sending the {skipped} requests still queued")

        await asyncio.gather(*[lane() for _ in range(min(len(request_batch) - 1, _HARD_CONCURRENCY_CAP))])
        if refused:
            logger.warning(f"{request_batch[0][2]['exchange']} does not serve {len(refused)} of the {len(pages)} windows asked for")
        return pages


# ══════════════════════════════════════════════════════════════════════════════
# DataFetcher — main orchestrator.
# ══════════════════════════════════════════════════════════════════════════════

class DataFetcher:
    """Fetch data from exchanges, aggregate custom timeframes, and write to TileDB."""

    def __init__(self):
        # Share the calc_tf instance from TimestampScanner — single source of truth.
        self.timestamp_scanner = TimestampScanner()
        calc_tf = self.timestamp_scanner.calc_tf

        self.db_manager = DatabaseManager(calc_tf=calc_tf)
        self.cache_manager = CacheManager(
            cache_file=os.path.join(self.db_manager.root_path, "cache.json"),
            calc_tf=calc_tf,
            logger=logger,
        )
        self.exchange_url_builder = ExchangeURLBuilder()
        self.exchange_formatter = ExchangeFormatter()
        self.rate_limiter = RateLimiter()              # Synchronous limiter.
        self.async_batcher = AsyncRequestBatcher()

        # State
        self.fetch_results: Dict[tuple, bool] = {}
        self.symbol_data_start_cache: Dict[str, int] = {}
        self.tensor_buffer = TensorBuffer()

        # HTTP resources are SHARED globally per exchange, created in the run_phase1 event loop.
        # {exchange: (ClientSession, asyncio.Semaphore(80), SlidingWindowRateLimiter)}
        self._http: Dict[str, tuple] = {}

        # Dedicated executor for blocking TileDB operations (scan/flush), SEPARATE from the default executor
        # aiohttp uses for DNS getaddrinfo, so cold-start does not starve DNS.
        self._io_executor: Optional[ThreadPoolExecutor] = None
        # Dedicated executor for aiohttp DNS getaddrinfo (set as the loop's default executor).
        self._dns_executor: Optional[ThreadPoolExecutor] = None
        # REUSED executor for Phase 2 aggregation — continuous mode aggregates every cycle.
        # Creating a pool per layer/cycle causes thread churn; each new thread may occupy another
        # glibc arena (RSS ratcheting). Keep one pool and rebuild only when MORE workers are needed.
        self._agg_executor: Optional[ThreadPoolExecutor] = None
        self._agg_workers: int = 0

        # Active TFs are computed once in _setup_phase1 and reused for every _fetch_pass (continuous mode).
        self._active_tfs: List[str] = []
        # "New candles written" flag — consolidate only when True (continuous and one-shot modes).
        self._consolidate_dirty: bool = False
        # (symbol, TF) whose latest request was rejected with 400/422 for EVERY variant (exchange lacks that TF).
        self.rejected: set[Tuple[str, str]] = set()


    # ── Shared HTTP per-exchange (1 session + semaphore + pacer GLOBAL) ──────────

    async def _get_http(self, exchange: str) -> tuple:
        """
        Get the shared (session, semaphore, pacer) for an exchange — create once per run.
        One ClientSession => one connector => one DNS resolution (prevents DNS storms).
        Semaphore = GLOBAL concurrency ceiling (80 when unlimited); pacer spaces requests evenly.
        """
        res = self._http.get(exchange)
        if res is None:
            cap = _HARD_CONCURRENCY_CAP if _MF_UNLIMITED else _EXCHANGE_MAX_CONCURRENCY.get(exchange, 10)
            lanes = max(1, int(cap))
            rate_per_lane   = _EXCHANGE_RATE.get(exchange, 0.2)
            rate_per_second = lanes / rate_per_lane if rate_per_lane > 0 else float(lanes)
            connector = aiohttp.TCPConnector(
                family=socket.AF_INET,
                limit=lanes,
                limit_per_host=lanes,
                ttl_dns_cache=300,
                enable_cleanup_closed=True,
            )
            session   = aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=30))
            semaphore = asyncio.Semaphore(lanes)
            pacer     = SlidingWindowRateLimiter(rate_per_second)
            logger.info(
                f"{exchange}: GLOBAL ceiling of {lanes} lanes with evenly spaced pacing "
                f"~{rate_per_second:.0f} req/s (rate/lane={rate_per_lane}s)"
            )
            res = (session, semaphore, pacer)
            self._http[exchange] = res
        return res

    async def _close_http(self) -> None:
        """Close all shared sessions at the end of run_phase1."""
        for session, _, _ in self._http.values():
            await session.close()
        self._http.clear()

    async def _to_io(self, fn, *args):
        """
        Run blocking TileDB functions (scan/flush) on the dedicated _io_executor,
        SEPARATE from the default executor aiohttp uses for DNS getaddrinfo, so cold-start
        does not starve DNS. _io_executor is set at the start of run_phase1.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._io_executor, fn, *args)

    @staticmethod
    def _prime_executor(ex: ThreadPoolExecutor, n: int) -> None:
        """
        Warm-up: force all n workers to start IMMEDIATELY (before log contention), then leave them idle.
        After priming, every submit reuses an existing worker; thread.start() is NEVER needed inside
        the event loop (hang cause: thread.start() waits for bootstrap while another worker holds the
        GIL during picologging emit). Use a Barrier to ensure exactly n threads start.
        """
        barrier = threading.Barrier(n + 1)
        for _ in range(n):
            ex.submit(barrier.wait)
        barrier.wait()   # Wait until all n workers have started and reached the barrier.

    @staticmethod
    def _ram_available_ratio() -> float:
        """P3.14: free RAM ratio = MemAvailable/MemTotal from /proc/meminfo (OS-level;
        read the file and parse two lines, no data loop). On error return 1.0 (skip the guard)."""
        try:
            with open('/proc/meminfo', 'rb') as f:
                data = f.read()

            def _kb(key: bytes) -> float:
                i = data.find(key)
                if i < 0:
                    return 0.0
                return float(data[i + len(key): data.find(b'\n', i)].split()[0])

            total = _kb(b'MemTotal:')
            avail = _kb(b'MemAvailable:')
            return avail / total if total else 1.0
        except Exception:
            return 1.0

    async def _ram_guard(self, stage: str = "") -> None:
        """
        P3.14: dynamically monitor RAM before heavy tasks. If free RAM < the machine's percentage threshold,
        call gc.collect() and wait briefly (with a timeout; NEVER block indefinitely) for RAM to recover.
        Adapts to machines of any size.
        """
        ratio = self._ram_available_ratio()
        if ratio >= _RAM_MIN_FREE_RATIO:
            return
        logger.warning(
            f"Free RAM {ratio*100:.0f}% < {_RAM_MIN_FREE_RATIO*100:.0f}% ({stage}); "
            f"running gc.collect() and waiting for recovery"
        )
        gc.collect()
        for _ in range(_RAM_WAIT_MAX):
            await asyncio.sleep(0.5)
            if self._ram_available_ratio() >= _RAM_MIN_FREE_RATIO:
                logger.info(f"RAM recovered ({stage})")
                return
        logger.warning(f"RAM remains low after waiting ({stage}); continuing cautiously")

    def _prewarm_dns(self) -> None:
        """
        Synchronously pre-resolve every active exchange host once to warm the OS DNS cache;
        aiohttp's first resolution then hits the cache immediately without contending for the executor at cold-start.
        """
        from urllib.parse import urlparse
        seen: set = set()
        for name, cfg in EXCHANGE_CONFIGS.items():
            if not cfg.get("active", False):
                continue
            host = urlparse(cfg.get("api_url", "")).hostname
            if not host or host in seen:
                continue
            seen.add(host)
            try:
                socket.getaddrinfo(host, 443, family=socket.AF_INET, type=socket.SOCK_STREAM)
                logger.info(f"Pre-resolved DNS {host}")
            except Exception as e:
                logger.warning(f"DNS pre-resolution failed for {host}: {e}")

    # ── Flush buffer → TileDB ──────────────────────────────────────────────────

    def _flush_keys(self, keys: List[tuple]) -> None:
        """
        Write the specified queue_keys to TileDB through batch_insert_multi (multi_write).
        Each TF flushes its own key, avoiding races between coroutines for the same symbol.
        Run through _to_io (dedicated executor) so the event loop is not blocked and DNS is not starved.
        """
        tasks: List[tuple] = []
        for queue_key in keys:
            candles = self.tensor_buffer.pop(queue_key)
            if candles is None or len(candles) == 0:
                continue
            market_category, symbol_category, symbol, timeframe = queue_key
            tasks.append((market_category, symbol_category, symbol, timeframe, candles))

        if not tasks:
            return

        results = self.db_manager.batch_insert_multi(tasks)

        # Update the cache after writing (preserve update_cache_after_write behavior).
        for market_category, symbol_category, symbol, timeframe, _ in tasks:
            array_path = build_array_path(market_category, symbol_category, symbol)
            self.cache_manager.update_cache_after_write(array_path, timeframe)

        total = sum(results.values())
        if total > 0:
            self._consolidate_dirty = True   # New candles were written; consolidate fragments.
        logger.info(f"Flushed {len(tasks)} arrays, {total} candles total to TileDB")

    def _flush_to_db(self) -> None:
        """Flush the entire buffer — wrapper around _flush_keys (preserves Phase 2 compatibility)."""
        self._flush_keys(self.tensor_buffer.get_all_keys())

    # ── Conflict resolution helpers ────────────────────────────────────────────

    def _record_fetch_result(self, symbol: str, timeframe: str, has_data: bool) -> None:
        key = (symbol, timeframe)
        self.fetch_results[key] = has_data
        status = "HAS DATA" if has_data else "NO DATA"
        logger.debug(f"Recorded fetch: {symbol} ({timeframe}) → {status}")

    def _check_regular_timeframe_has_data(self, symbol: str, timeframe: str) -> bool:
        return self.fetch_results.get((symbol, timeframe), False)

    def _should_skip_custom_timeframe(self, symbol: str, timeframe_name: str) -> bool:
        """Skip aggregation if this timeframe was fetched as a regular timeframe and has data."""
        if timeframe_name not in TIMEFRAMES:
            return False
        if not TIMEFRAMES[timeframe_name].get("active", False):
            return False
        has_data = self._check_regular_timeframe_has_data(symbol, timeframe_name)
        if has_data:
            logger.info(f"{symbol} ({timeframe_name}): TIMEFRAMES already has data; skipping aggregation")
            return True
        logger.info(f"{symbol} ({timeframe_name}): TIMEFRAMES has no data; aggregating anyway")
        return False

    def _get_active_custom_timeframes(self, symbol: str) -> Dict[str, dict]:
        """Return {tf_name: tf_data} for active custom TFs that are not skipped due to conflicts."""
        if not CUSTOM_TIMEFRAMES.get("enable", False):
            return {}
        custom_intervals = CUSTOM_TIMEFRAMES.get("custom_intervals", {})
        return {
            tf_name: tf_data
            for tf_name, tf_data in custom_intervals.items()
            if tf_data.get("active", False)
            and not self._should_skip_custom_timeframe(symbol, tf_name)
        }

    # ── Exchange selection ─────────────────────────────────────────────────────

    def _find_suitable_exchange(self, symbol_pair: str) -> Optional[str]:
        """Find the first active exchange. _VARIANT_LOOKUP has already confirmed that the symbol has variants."""
        variants = _VARIANT_LOOKUP.get(symbol_pair.upper(), [])
        if not variants:
            logger.warning(f"No variants found for {symbol_pair}")
            return None
        for exchange_name, exchange_data in EXCHANGE_CONFIGS.items():
            if exchange_data.get('active', False):
                return exchange_name
        return None

    def _variants_for(self, exchange: str, symbol: str, timeframe: str) -> List[str]:
        """
        Ticker variants in the order to try: the one that already worked comes first. A variant that builds the
        SAME request as an earlier one is dropped (some exchanges normalise case, e.g. BTCUSD and btcusd).
        """
        variants = list(_VARIANT_LOOKUP.get(symbol.upper(), []))
        cached = ExchangeURLBuilder._successful_symbols.get(f"{exchange}_{symbol}")
        if cached:
            variants = [cached] + [v for v in variants if v != cached]
        unique: Dict[str, str] = {}
        for v in variants:
            request = ExchangeURLBuilder.get_request_params(exchange, v, timeframe, start_ts=0, end_ts=1, limit=1)
            unique.setdefault(repr(request), v)
        return list(unique.values())

    # ── Time range ─────────────────────────────────────────────────────────────

    def _calculate_time_range(self, timeframe: str) -> int:
        """Return end_ts, the most recent closed-candle boundary for the timeframe."""
        return self.timestamp_scanner.calc_tf._get_current_closed_candle_time(timeframe)

    # ── First candle the exchange has ──────────────────────────────────────────

    def _find_earliest_data_start_for_symbol(
        self, market_category: str, symbol_category: str,
        symbol: str, exchange: str,
    ) -> Optional[int]:
        """Find the earliest data start available from the API for a symbol; cache in memory per run."""
        cache_key = f"{exchange}_{symbol}"

        # In-memory cache — avoid repeating the search for the same symbol in one run.
        if cache_key in self.symbol_data_start_cache:
            cached_ts = self.symbol_data_start_cache[cache_key]
            logger.info(f"Cached start {cache_key}: {cached_ts}")
            return cached_ts

        logger.info(f"Finding earliest data start for {symbol} (exchange={exchange})...")

        active_timeframes = {
            tf_name: tf_data for tf_name, tf_data in TIMEFRAMES.items()
            if tf_data.get("active", False)
        }
        if not active_timeframes:
            logger.error("No active timeframes")
            return None

        # Sort by descending minutes — search larger TFs first (fewer candles, therefore faster).
        sorted_tfs = sorted(
            active_timeframes.items(),
            key=lambda x: x[1].get("minutes", x[1].get("hours", 0) * 60),
            reverse=True,
        )

        config_start_ts = self.timestamp_scanner.calc_tf._calculate_start_ts()

        for tf_name, tf_data in sorted_tfs:
            tf_minutes = tf_data.get("minutes", tf_data.get("hours", 0) * 60)
            interval_ms = tf_minutes * 60_000   # Step size = one candle.
            logger.info(f"Trying timeframe {tf_name} ({tf_minutes} minutes)")
            end_ts = self._calculate_time_range(tf_name)

            for variant in self._variants_for(exchange, symbol, tf_name):
                logger.info(f"  Trying variant {variant}...")
                earliest_ts = self._find_data_start_with_binary_search(
                    exchange=exchange, variant=variant, timeframe=tf_name,
                    config_start_ts=config_start_ts, end_ts=end_ts,
                    interval_ms=interval_ms,
                )
                if earliest_ts is not None:
                    logger.info(f"Earliest timestamp for {symbol} ({tf_name}, {variant}): {earliest_ts}")
                    ExchangeURLBuilder.update_successful_symbol(exchange, symbol, variant)
                    self.symbol_data_start_cache[cache_key] = earliest_ts
                    return earliest_ts

            logger.warning(f"No data found for {tf_name}; trying a smaller TF")

        logger.error(f"Could not find an earliest data start for {symbol}")
        return None

    def _find_data_start_with_binary_search(
        self, exchange: str, variant: str, timeframe: str,
        config_start_ts: int, end_ts: int,
        interval_ms: int,
    ) -> Optional[int]:
        """Open time of the FIRST candle the exchange has in [config_start_ts, end_ts]; None if there is none."""
        logger.info(f"Locating the first candle of {variant} ({timeframe}): {config_start_ts} -> {end_ts}")
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(self._first_candle_async(
                exchange, variant, timeframe, config_start_ts, end_ts, interval_ms,
            ))
        except RequestRejected as e:
            logger.info(f"{exchange} rejected {variant} ({timeframe}): {e}")
            return None
        except Exception as e:
            logger.error(f"Could not locate the first candle of {variant} ({timeframe}): {e}")
            return None
        finally:
            loop.close()
            asyncio.set_event_loop(None)

    async def _first_candle_async(
        self, exchange: str, variant: str, timeframe: str,
        left: int, right: int, candle_ms: int,
    ) -> Optional[int]:
        """
        Works for any exchange, without assuming which end of the requested window it answers from:
          - anchored on start: the first answer already holds the first candle; a second request confirms
            nothing precedes it.
          - anchored on end: binary search. "Is there any candle at or before this point" is monotonic, so the
            result is exact even when the history has holes.
        """
        max_limit = _EXCHANGE_MAX_LIMIT[exchange]
        url, base_params = ExchangeURLBuilder.get_request_params(
            exchange=exchange, symbol=variant, timeframe=timeframe, start_ts=left, end_ts=right, limit=max_limit,
        )
        if not url:
            return None
        rate_per_lane = _EXCHANGE_RATE.get(exchange, 0.2)
        pacer = SlidingWindowRateLimiter(1.0 / rate_per_lane if rate_per_lane > 0 else 5.0)
        lane = asyncio.Semaphore(1)                                    # Sequential search: one lane.
        connector = aiohttp.TCPConnector(family=socket.AF_INET)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30), connector=connector) as session:

            async def ask(lo: int, hi: int) -> np.ndarray:
                """Ordinals (open time // candle_ms) of the returned candles that lie in [lo, hi], ascending."""
                params = self._window_params(exchange, base_params, lo * candle_ms, hi * candle_ms, candle_ms)
                candles = await self.async_batcher.fetch_single(
                    session, lane, pacer, url, params, exchange, strict=True,
                )
                idx = np.unique(candles[:, 0].astype(np.int64) // candle_ms)
                return idx[(idx >= lo) & (idx <= hi)]

            lo = left // candle_ms                                     # Invariant: no candle exists before `lo`.
            found = await ask(lo, right // candle_ms)
            if len(found) == 0:
                return None
            first, probe = int(found[0]), int(found[0]) - 1            # Invariant: `first` is a real candle.
            while lo < first:
                older = await ask(lo, probe)
                if len(older) == 0:
                    lo = probe + 1
                    probe = (lo + first) // 2
                else:
                    first = int(older[0])
                    # Fewer candles than requested => most likely the start of history: probe right before it.
                    probe = first - 1 if len(older) < max_limit else (lo + first) // 2

        logger.info(f"First candle of {variant} ({timeframe}): {datetime.fromtimestamp(first * candle_ms / 1000, tz=timezone.utc)}")
        return first * candle_ms

    @staticmethod
    def _window_params(exchange: str, base_params: dict, first_ms: int, last_ms: int, candle_ms: int) -> dict:
        """
        Params requesting the candles whose OPEN time lies in [first_ms, last_ms].
          - Start is moved 1ms earlier and end to the candle's last ms, which is correct whether the exchange
            treats its bounds as inclusive or exclusive.
          - The count is TIGHT (some exchanges always return `limit` candles whatever the start), +1 in case
            the still-open candle is included.
        """
        start_key, end_key, limit_key = _EXCHANGE_WINDOW_KEYS[exchange]
        unit = 1000 if _EXCHANGE_TS_FORMAT.get(exchange) == "seconds" else 1
        params = dict(base_params)
        if start_key: params[start_key] = str(max(0, first_ms - 1) // unit)
        if end_key:   params[end_key]   = str((last_ms + candle_ms - 1) // unit)
        if limit_key: params[limit_key] = min(_EXCHANGE_MAX_LIMIT[exchange], (last_ms - first_ms) // candle_ms + 2)
        return params

    # ── Fetch + queue ──────────────────────────────────────────────────────────

    async def fetch_symbol_data(
        self, market_category: str, symbol_category: str,
        symbol: str, timeframe: str, exchange: str,
        start_ts: Optional[int] = None, tail_only: bool = False,
    ) -> bool:
        """
        Orchestrate fetch + flush + record for one (symbol, timeframe) — async, one shared loop.
        tail_only (daemon passes): fetch only the TAIL (newest stored candle, end] from the in-memory cache,
        with no probing query, and without asking again on every pass for early history the exchange does not
        have (start_date before the listing date). The full pass at start-up covers the head and any gaps.
        A TF with no stored candle yet takes the full path.
        """
        end_ts = self._calculate_time_range(timeframe)
        queue_key = (market_category, symbol_category, symbol, timeframe)
        last_ts = self.cache_manager.last_timestamp(symbol, timeframe) if tail_only else 0

        if last_ts > 0:
            if last_ts >= end_ts:
                return True
            success = await self._fetch_and_queue_data(
                market_category, symbol_category, symbol,
                timeframe, exchange, start_ts, end_ts,
                fetch_intervals=np.array([[last_ts + 1, end_ts]], dtype=np.int64),
            )
            await self._to_io(self._flush_keys, [queue_key])
        elif start_ts is None:
            logger.warning(f"{symbol} ({timeframe}): start of history is still unknown; cannot fetch yet")
            return False
        elif _SCAN_MODE_ACTIVE:
            # Phase 1 loop: scan the dimension -> fetch missing candles -> flush until complete.
            success = await self._fetch_until_complete(
                market_category, symbol_category, symbol,
                timeframe, exchange, start_ts, end_ts,
            )
        else:
            # Cache mode: fetch once -> flush this entire key (blocking TileDB call through to_thread).
            success = await self._fetch_and_queue_data(
                market_category, symbol_category, symbol,
                timeframe, exchange, start_ts, end_ts,
            )
            await self._to_io(self._flush_keys, [queue_key])

        self._record_fetch_result(symbol, timeframe, success)
        return success

    def _count_missing_candles(self, intervals: np.ndarray, timeframe: str) -> int:
        """Count missing candles across (N,2) intervals — measure loop convergence."""
        iv = self.timestamp_scanner.calc_tf._get_timeframe_minutes(timeframe) * 60_000
        if iv <= 0 or intervals is None or len(intervals) == 0:
            return 0
        spans = intervals[:, 1].astype(np.int64) - intervals[:, 0].astype(np.int64)
        return int((spans // iv + 1).clip(min=0).sum())

    async def _fetch_until_complete(
        self, market_category: str, symbol_category: str,
        symbol: str, timeframe: str, exchange: str,
        start_ts: Optional[int], end_ts: Optional[int],
    ) -> bool:
        """
        Scan mode: loop without an iteration limit, scanning the dimension -> fetching -> flushing until
        there is "nothing left to fetch": (1) the scan returns no missing candles, or (2) after a fetch,
        the missing count does not decrease (the API provides no more data -> a source gap).
        Async: scan and flush (blocking TileDB calls) run through _to_io (dedicated executor).
        """
        array_path = build_array_path(market_category, symbol_category, symbol)
        queue_key = (market_category, symbol_category, symbol, timeframe)
        prev_missing: Optional[int] = None
        any_ok = False
        attempt = 0

        while True:
            attempt += 1
            intervals = await self._to_io(
                self.cache_manager.get_fetch_timestamps,
                array_path, timeframe, end_ts, start_ts,
            )
            if intervals is None or len(intervals) == 0:
                logger.info(f"{symbol} ({timeframe}): complete, no missing candles (after {attempt-1} fetches)")
                return True

            n_missing = self._count_missing_candles(intervals, timeframe)
            if n_missing <= 0:
                return True

            if prev_missing is not None and n_missing >= prev_missing:
                logger.warning(
                    f"{symbol} ({timeframe}): {n_missing} candles still missing, but the API "
                    f"provided no more data; nothing left to fetch, stopping"
                )
                return any_ok

            if attempt > 1:
                logger.info(f"{symbol} ({timeframe}) attempt {attempt}: {n_missing} candles still missing; fetching more")
            prev_missing = n_missing

            ok = await self._fetch_and_queue_data(
                market_category, symbol_category, symbol,
                timeframe, exchange, start_ts, end_ts,
                fetch_intervals=intervals,
            )
            await self._to_io(self._flush_keys, [queue_key])
            any_ok = any_ok or ok

    async def _fetch_and_queue_data(
        self, market_category: str, symbol_category: str,
        symbol: str, timeframe: str, exchange: str,
        start_ts: Optional[int], end_ts: Optional[int],
        fetch_intervals: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Get intervals to fetch and try each variant through an async batch.
        fetch_intervals: if None, scan automatically (one cache pass); if supplied,
        use it directly (scan mode already scanned, so avoid scanning twice).
        Async: scan TileDB through to_thread; fetch through the shared session.
        """
        array_path = build_array_path(market_category, symbol_category, symbol)

        if fetch_intervals is None:
            fetch_intervals = await self._to_io(
                self.cache_manager.get_fetch_timestamps,
                array_path, timeframe, end_ts, start_ts,
            )
        if fetch_intervals is None or len(fetch_intervals) == 0:
            logger.info(f"No fetch needed for {symbol} ({timeframe}); already up to date")
            return True

        queue_key = (market_category, symbol_category, symbol, timeframe)
        config_start_ts = self.timestamp_scanner.calc_tf._calculate_start_ts()

        # Adjust the first interval if start_ts (first available candle) is earlier.
        # fetch_intervals is an ndarray (N,2) int64.
        adjusted_intervals = fetch_intervals
        if start_ts is not None and len(adjusted_intervals) > 0:
            first_start = int(adjusted_intervals[0][0])
            first_end = int(adjusted_intervals[0][1])
            if (first_start <= config_start_ts or first_start == 0) and start_ts < first_start:
                logger.info(f"Adjusting the first interval: {start_ts} -> {first_end}")
                adjusted_intervals = adjusted_intervals.copy()
                adjusted_intervals[0, 0] = start_ts

        # Move on to another variant only when this one is NOT the right ticker. If a confirmed ticker is merely
        # late or unreachable, stop: trying the next one could store candles of a DIFFERENT market.
        self.rejected.discard((symbol, timeframe))
        confirmed = ExchangeURLBuilder._successful_symbols.get(f"{exchange}_{symbol}")
        outcomes: List[int] = []
        for variant in self._variants_for(exchange, symbol, timeframe):
            logger.info(f"Trying variant {variant} for {symbol} on {exchange}")
            outcome = await self._fetch_intervals_async(
                exchange, variant, timeframe, adjusted_intervals, queue_key, symbol,
            )
            if outcome == _GOT_NEW:
                ExchangeURLBuilder.update_successful_symbol(exchange, symbol, variant)
                size = self.tensor_buffer.buffer_sizes.get(queue_key, 0)
                logger.info(f"Fetched {size} candles for {symbol} ({timeframe}); waiting to flush")
                return True
            if outcome == _NO_NEW:                    # Right ticker, the new candle is just not final yet: no error.
                logger.info(f"{symbol} ({timeframe}): {exchange} has no new candle yet; nothing written")
                return True
            outcomes.append(outcome)
            if variant == confirmed and outcome != _REJECTED:
                break

        if outcomes and all(o == _REJECTED for o in outcomes):
            self.rejected.add((symbol, timeframe))
            logger.warning(f"{exchange} does not serve {symbol} ({timeframe}); enable the custom {timeframe} to build it instead")
            return False
        logger.error(f"All {len(outcomes)} variants failed for {symbol} ({timeframe})")
        return False

    async def _fetch_intervals_async(
        self, exchange: str, variant: str, timeframe: str,
        fetch_intervals: np.ndarray, queue_key: tuple, symbol: str,
    ) -> int:
        """
        Request the missing candles, then FILTER the answer here. Exchanges read start/end/limit differently
        (ignore start, ignore end, inclusive or exclusive bounds, newest first, open candle included...), so
        nothing relies on them doing it right: ask for a tight count, keep only CLOSED candles inside the
        needed range. Returns _GOT_NEW / _NO_NEW / _NOTHING / _REJECTED.
        """
        try:
            if not EXCHANGE_CONFIGS.get(exchange):
                logger.error(f"No config found for exchange {exchange}")
                return _NOTHING

            candle_ms = TIMEFRAMES.get(timeframe, {}).get("minutes", 60) * 60_000
            max_limit = _EXCHANGE_MAX_LIMIT[exchange]

            # Snap each interval to candle OPEN times: (max+1, end) -> [max, end]. The already stored `max` is
            # fetched again on purpose: if the exchange revised it, it heals; if identical, the writer skips it.
            firsts = fetch_intervals[:, 0] // candle_ms * candle_ms
            lasts  = fetch_intervals[:, 1] // candle_ms * candle_ms

            # Build the URL and base params once; only start/end/limit change per chunk.
            url, base_params = ExchangeURLBuilder.get_request_params(
                exchange=exchange, symbol=variant, timeframe=timeframe,
                start_ts=int(firsts[0]), end_ts=int(lasts[0]), limit=max_limit,
            )
            if not url:
                logger.warning(f"Could not build a URL for variant {variant}")
                return _NOTHING

            # Split into pages, NEWEST interval first: old history that fails must not hold back new candles.
            page_ms = max_limit * candle_ms
            runs = [
                (range(first, last + 1, page_ms), last)
                for first, last in zip(firsts.tolist()[::-1], lasts.tolist()[::-1])
            ]
            request_batch: List[Tuple[str, dict, dict]] = [
                (url, self._window_params(exchange, base_params, page, min(page + page_ms - candle_ms, last), candle_ms),
                 {'exchange': exchange, 'open': page})
                for pages, last in runs for page in pages
            ]
            if not request_batch:
                return _NOTHING

            logger.info(f"Prepared {len(request_batch)} requests for {symbol}")

            # Session + semaphore + pacer are GLOBAL per exchange on the one shared event loop.
            # Do NOT create a separate loop/session (prevents DNS storms and reuses connections).
            session, semaphore, pacer = await self._get_http(exchange)
            fetched = iter(await self.async_batcher.fetch_batch(request_batch, session, semaphore, pacer))

            # Never store past a page that failed. The daemon resumes after the newest stored candle and cache mode
            # only looks at both ends of the series, so a hole in between would stay forever, without any error:
            #   - NEWER than the stored candles: keep the part that connects to them, the next pass continues there.
            #   - OLDER (an earlier start_date, a gap): store the interval only once it is complete. Cut short, the
            #     source would begin inside a slot, and the custom candle there would be built from part of its
            #     source and never be rebuilt.
            newest = self.cache_manager.last_timestamp(symbol, timeframe)
            kept: List[np.ndarray] = []
            for pages, _ in runs:
                got = list(takewhile(lambda page: page is not None, [next(fetched) for _ in pages]))
                if len(got) == len(pages) or pages.start >= newest:
                    kept += got
            if len(kept) < len(request_batch):
                logger.warning(
                    f"{symbol} ({timeframe}): some pages failed, storing {len(kept)} of {len(request_batch)}; new candles "
                    f"continue with the next pass, older history or gaps are fetched again at the next start"
                )
            candles = np.concatenate(kept) if kept else _EMPTY_CANDLES

            if len(candles) == 0:
                logger.warning(f"No candles received from {len(request_batch)} requests for {symbol}")
                return _NOTHING

            in_intervals = self.timestamp_scanner.calc_tf._in_intervals
            ts = candles[:, 0].astype(np.int64)
            wanted = in_intervals(ts, firsts, lasts)
            if not wanted.any():                      # Only candles outside the range (delisted or wrong ticker...).
                logger.warning(f"{exchange} {variant} ({timeframe}): none of the {len(candles)} candles returned is in range")
                return _NOTHING
            if not in_intervals(ts, fetch_intervals[:, 0], fetch_intervals[:, 1]).any():
                return _NO_NEW                        # Only the overlapping candle that is already stored.
            if not wanted.all():
                candles = candles[wanted]

            logger.info(f"Received {len(candles)} candles from {len(request_batch)} requests")
            self.tensor_buffer.add_candles(queue_key, candles)
            return _GOT_NEW

        except RequestRejected as e:
            logger.info(f"{exchange} rejected {variant} ({timeframe}): {e}")
            return _REJECTED
        except ConnectionError as e:                  # Not even the probe got through; already logged per attempt.
            logger.warning(f"{variant} ({timeframe}): {e}")
            return _NOTHING
        except Exception as e:
            logger.error(f"_fetch_intervals_async failed: {e}")
            return _NOTHING

    # ── Phase 1 orchestrators — one shared event loop, fetch by symbol ─────────

    def precompute_earliest(self) -> None:
        """
        Synchronous pre-pass to find the earliest data start for every active symbol — only when fetch_all is enabled.
        Runs BEFORE asyncio.run(), sequentially per symbol on its own loop (no deadlock);
        results are stored in symbol_data_start_cache for run_phase1.
        """
        if not _FETCH_ALL_ACTIVE:
            return
        for market_category, market_data in SYMBOLS_CONFIG["market"].items():
            if not market_data.get("active", False):
                continue
            for symbol_category, symbol_data in market_data["symbols_config"].items():
                if not symbol_data.get("active", False):
                    continue
                for symbol_pair, symbol_info in symbol_data["symbols"].items():
                    if not symbol_info.get("active", False):
                        continue
                    exchange = self._find_suitable_exchange(symbol_pair)
                    if not exchange:
                        continue
                    self._find_earliest_data_start_for_symbol(
                        market_category, symbol_category, symbol_pair, exchange,
                    )

    async def _setup_phase1(self) -> None:
        """
        Phase 1 cold-start — run ONCE: compute active_tfs, create and prime two executors,
        set the default executor (DNS), and prewarm DNS. Continuous mode calls this once at run start
        and reuses resources throughout; one-shot run_phase1 tears them down after one fetch pass.
        """
        self._active_tfs = [tf for tf, td in TIMEFRAMES.items() if td.get("active", False)]
        if not self._active_tfs:
            logger.info("No active timeframes")
            return

        loop = asyncio.get_running_loop()

        # Dedicated executor for blocking TileDB operations (scan/flush) — do NOT use the default executor.
        n_io = max(8, len(self._active_tfs) * 2)
        self._io_executor = ThreadPoolExecutor(max_workers=n_io, thread_name_prefix="tiledb_io")

        # Dedicated executor for aiohttp DNS getaddrinfo (set as the loop's default executor).
        n_dns = 8
        self._dns_executor = ThreadPoolExecutor(max_workers=n_dns, thread_name_prefix="aiohttp_dns")
        loop.set_default_executor(self._dns_executor)

        # PRIME both: start all workers BEFORE fetching (before log contention).
        # During fetch, submissions then reuse workers; thread.start() never blocks the loop.
        self._prime_executor(self._io_executor, n_io)
        self._prime_executor(self._dns_executor, n_dns)
        logger.info(f"Primed executors: io={n_io} workers, dns={n_dns} workers")

        self._prewarm_dns()   # Warm the OS DNS cache before fetching.

    def consume_consolidate_flag(self) -> bool:
        """Return and reset the 'new candles written' flag. True means consolidate fragments; False means skip."""
        if self._consolidate_dirty:
            self._consolidate_dirty = False
            return True
        return False

    async def _teardown_phase1(self) -> None:
        """Close the session and shut down executors (continuous: on exit; one-shot: after one fetch pass)."""
        await self._close_http()
        if self._io_executor is not None:
            self._io_executor.shutdown(wait=False)
            self._io_executor = None
        if self._dns_executor is not None:
            self._dns_executor.shutdown(wait=False)
            self._dns_executor = None
        if self._agg_executor is not None:
            self._agg_executor.shutdown(wait=False)
            self._agg_executor = None
            self._agg_workers = 0

    async def run_phase1(self) -> None:
        """
        One-shot Phase 1 (api_fetch.main): setup -> one fetch pass -> teardown, within one shared event loop.
        Continuous mode does NOT use this method; it drives _setup_phase1/_fetch_pass/_teardown_phase1
        on one PERSISTENT loop (reusing executor/session/DNS throughout instead of rebuilding each cycle).
        """
        await self._setup_phase1()
        try:
            await self._fetch_pass()
        finally:
            await self._teardown_phase1()

    async def _fetch_pass(self, due: Optional[Dict[str, List[str]]] = None) -> None:
        """
        One fetch pass over symbol × TF pairs on the shared loop (_setup_phase1 is already complete).
        Iterate by SYMBOL; for each symbol, asyncio.gather runs its TFs IN PARALLEL
        (session/semaphore/pacer GLOBAL per exchange). Each TF flushes its own key.

        due=None => every active TF (one-shot run_phase1, daemon start-up).
        due={symbol: [tf, ...]} => ONLY the TFs whose candle just closed, tail only (see continuous_fetch).
        """
        if not self._active_tfs:
            return

        for market_category, market_data in SYMBOLS_CONFIG["market"].items():
            if not market_data.get("active", False):
                continue
            for symbol_category, symbol_data in market_data["symbols_config"].items():
                if not symbol_data.get("active", False):
                    continue
                for symbol_pair, symbol_info in symbol_data["symbols"].items():
                    if not symbol_info.get("active", False):
                        continue

                    active_tfs = self._active_tfs if due is None else due.get(symbol_pair)
                    if not active_tfs:
                        continue

                    # P3.13: isolate failures — one symbol error must NOT crash the entire run.
                    try:
                        exchange = self._find_suitable_exchange(symbol_pair)
                        if not exchange:
                            logger.warning(f"No exchange found for {symbol_pair}; skipping")
                            continue

                        if _FETCH_ALL_ACTIVE:
                            start_ts = self.symbol_data_start_cache.get(f"{exchange}_{symbol_pair}")
                            if start_ts is None and due is None:
                                logger.warning(f"No earliest timestamp found for {symbol_pair}; skipping")
                                continue
                        else:
                            start_ts = self.timestamp_scanner.calc_tf._calculate_start_ts()

                        await self._ram_guard(f"before symbol {symbol_pair}")   # P3.14

                        logger.info(
                            f"Symbol {symbol_pair}: fetching {len(active_tfs)} TFs in parallel "
                            f"(one shared loop) — {', '.join(active_tfs)}"
                        )
                        results = await asyncio.gather(
                            *[
                                self.fetch_symbol_data(
                                    market_category, symbol_category, symbol_pair,
                                    tf_name, exchange, start_ts, tail_only=due is not None,
                                )
                                for tf_name in active_tfs
                            ],
                            return_exceptions=True,
                        )
                        for tf_name, res in zip(active_tfs, results):
                            if isinstance(res, Exception):
                                logger.error(f"{symbol_pair} ({tf_name}): {res}")
                            else:
                                logger.info(f"{symbol_pair} ({tf_name})")
                        logger.info(f"Completed symbol {symbol_pair}")
                    except Exception as e:
                        logger.error(f"Symbol {symbol_pair} failed; skipping without crashing the run: {e}")
                    finally:
                        # A3: write the in-memory cache to disk after each symbol (safe if a crash occurs later).
                        await self._to_io(self.cache_manager.flush)

    def fetch_data_by_intervals(self) -> None:
        """Phase 1 entry — precompute earliest synchronously, then run one shared event loop."""
        logger.info("PHASE 1 — ONE SHARED EVENT LOOP, fetch by symbol")
        self.precompute_earliest()
        asyncio.run(self.run_phase1())

    # ══════════════════════════════════════════════════════════════════════════
    # Phase 2 — Aggregate custom timeframes (runs only after Phase 1 completes).
    # ══════════════════════════════════════════════════════════════════════════

    def aggregate_custom_timeframes(self) -> None:
        logger.info("Starting custom-timeframe aggregation...")
        if not CUSTOM_TIMEFRAMES.get("enable", False):
            logger.info("Custom timeframes are disabled; skipping")
            return

        if _MF_ACTIVE:
            logger.info("MULTI AGGREGATION MODE")
            self._aggregate_custom_timeframes_multi_threaded()
        else:
            logger.info("SEQUENTIAL AGGREGATION MODE")
            self._aggregate_custom_timeframes_sequential()

        logger.info("Custom-timeframe aggregation completed")

    def _build_source_to_tasks(self) -> Dict[Tuple, List[Tuple[str, np.ndarray]]]:
        """
        Build {source_key: [(custom_tf, intervals), ...]} with conflict resolution.
        source_key = (market_category, symbol_category, symbol, source_timeframe)
        """
        source_to_tasks: Dict[Tuple, List[Tuple[str, np.ndarray]]] = defaultdict(list)
        current_time = self._calculate_time_range  # Method reference, called per TF.

        for market_category, market_data in SYMBOLS_CONFIG["market"].items():
            if not market_data.get("active", False):
                continue
            for symbol_category, symbol_data in market_data["symbols_config"].items():
                if not symbol_data.get("active", False):
                    continue
                for symbol_pair, symbol_info in symbol_data["symbols"].items():
                    if not symbol_info.get("active", False):
                        continue

                    active_custom_tfs = self._get_active_custom_timeframes(symbol_pair)
                    if not active_custom_tfs:
                        continue

                    exchange = self._find_suitable_exchange(symbol_pair)
                    if not exchange:
                        continue

                    if _FETCH_ALL_ACTIVE:
                        symbol_earliest_ts = self._find_earliest_data_start_for_symbol(
                            market_category, symbol_category, symbol_pair, exchange,
                        )
                        if symbol_earliest_ts is None:
                            continue
                    else:
                        symbol_earliest_ts = self.timestamp_scanner.calc_tf._calculate_start_ts()

                    array_path = build_array_path(market_category, symbol_category, symbol_pair)

                    for custom_tf, custom_tf_data in active_custom_tfs.items():
                        source_timeframe = custom_tf_data.get("source")
                        if not source_timeframe:
                            logger.error(f"Custom timeframe {custom_tf} has no source")
                            continue

                        end_ts = current_time(custom_tf)
                        aggregation_intervals = self.cache_manager.get_fetch_timestamps(
                            array_path, custom_tf, end_ts, start_ts=symbol_earliest_ts,
                        )
                        if aggregation_intervals is None or len(aggregation_intervals) == 0:
                            logger.debug(f"{symbol_pair} ({custom_tf}): complete; skipping")
                            continue

                        logger.info(
                            f"{symbol_pair} ({custom_tf}): "
                            f"{len(aggregation_intervals)} intervals to aggregate"
                        )
                        source_key = (market_category, symbol_category, symbol_pair, source_timeframe)
                        source_to_tasks[source_key].append((custom_tf, aggregation_intervals))

        return source_to_tasks

    def _aggregate_custom_timeframes_sequential(self) -> None:
        """Sequential: group by source and sort by ascending TF."""
        source_to_tasks = self._build_source_to_tasks()
        logger.info(f"{len(source_to_tasks)} sources to query")

        def get_source_priority(source_key: Tuple) -> int:
            _, _, _, source_timeframe = source_key
            return self.timestamp_scanner.calc_tf._get_timeframe_minutes(source_timeframe)

        sorted_sources = sorted(source_to_tasks.items(), key=lambda x: get_source_priority(x[0]))

        for idx, (source_key, tasks) in enumerate(sorted_sources):
            logger.info(f"\n{'='*80}")
            logger.info(f"[{idx+1}/{len(sorted_sources)}] Source: {source_key[2]} ({source_key[3]})")
            logger.info(f"{'='*80}")
            self._aggregate_source_task(source_key, tasks)

            # Flush after each source — update the cache and free the buffer.
            if self.tensor_buffer.get_all_keys():
                logger.info(f"Flush source {source_key[3]}")
                self._flush_to_db()

        logger.info(f"SEQUENTIAL AGGREGATION COMPLETE: {len(sorted_sources)} sources")

    def _get_agg_executor(self, workers: int) -> ThreadPoolExecutor:
        """
        REUSED aggregation pool — replaces creating a new `ThreadPoolExecutor` for every layer
        and cycle (thread churn -> arena churn -> RSS ratcheting during long runs).

        Concurrency semantics are UNCHANGED: submitting N tasks to a pool with max_workers >= N
        runs them in parallel just as a dedicated N-sized pool did. Rebuild only when a layer needs
        MORE workers than the current pool; after a few cycles the pool converges to the largest layer
        and churn stops. In limited mode, the caller caps workers with `min(_MF_MAX_WORKERS, layer_size)`,
        so the pool never exceeds the configured limit.
        """
        need = max(1, workers)
        ex = self._agg_executor
        if ex is not None and self._agg_workers >= need:
            return ex
        if ex is not None:
            ex.shutdown(wait=True)   # The previous layer is complete (as_completed exhausted); safe to shut down.
        self._agg_executor = ThreadPoolExecutor(max_workers=need, thread_name_prefix="agg")
        self._agg_workers = need
        return self._agg_executor

    def _aggregate_custom_timeframes_multi_threaded(self) -> None:
        """Multi: dependency layers, parallel within each layer, sequential between layers."""
        source_to_tasks = self._build_source_to_tasks()
        if not source_to_tasks:
            logger.info("No sources need aggregation")
            return

        total_sources = len(source_to_tasks)
        execution_layers = self._build_dependency_layers(source_to_tasks)

        if _MF_UNLIMITED:
            logger.info(f"UNLIMITED AGGREGATE — {total_sources} sources, {len(execution_layers)} layers")
        else:
            logger.info(f"LIMITED AGGREGATE — max {_MF_MAX_WORKERS} workers")

        total_completed = 0
        for layer_idx, layer_sources in enumerate(execution_layers):
            layer_size = len(layer_sources)
            workers = layer_size if _MF_UNLIMITED else min(_MF_MAX_WORKERS, layer_size)
            logger.info(f"Layer {layer_idx}/{len(execution_layers)-1}: {layer_size} sources, {workers} workers")

            layer_completed = 0
            executor = self._get_agg_executor(workers)
            future_to_source = {
                executor.submit(self._aggregate_source_task, sk, source_to_tasks[sk]): sk
                for sk in layer_sources
            }
            # Exhausting as_completed still provides the same barrier between layers as leaving
            # `with ThreadPoolExecutor(...)`; the only difference is that the pool is retained.
            for fut in as_completed(future_to_source):
                source_key = future_to_source[fut]
                layer_completed += 1
                total_completed += 1
                try:
                    result = fut.result()
                    status = "" if result else ""
                    logger.info(
                        f"{status} [L{layer_idx} {layer_completed}/{layer_size}] "
                        f"[{total_completed}/{total_sources}] {source_key[2]} ({source_key[3]})"
                    )
                except Exception as e:
                    logger.error(
                        f"[L{layer_idx} {layer_completed}/{layer_size}] "
                        f"{source_key[2]} ({source_key[3]}): {e}"
                    )

            # Flush after each layer.
            if self.tensor_buffer.get_all_keys():
                logger.info(f"Flush Layer {layer_idx}")
                self._flush_to_db()

        logger.info(
            f"MULTI AGGREGATION COMPLETE: {total_completed}/{total_sources} sources, "
            f"{len(execution_layers)} layers"
        )

    def _aggregate_source_task(
        self, source_key: Tuple, tasks: List[Tuple[str, np.ndarray]],
    ) -> bool:
        """Worker — query a source once and reuse it for all custom TFs derived from that source."""
        try:
            market_category, symbol_category, symbol_pair, source_timeframe = source_key
            custom_tf_names = [tf for tf, _ in tasks]
            logger.info(
                f"Source {symbol_pair} ({source_timeframe}) → "
                f"{len(tasks)} custom: {', '.join(custom_tf_names)}"
            )

            # P5: PRECOMPUTE buildable custom slots (cheap, NO database query) to narrow the source query range.
            # Phantom intervals (ranges with no slots, e.g. a gap before the first custom candle) or unclosed
            # slots are empty; do NOT pull merged_start all the way back to config_start.
            calc   = self.timestamp_scanner.calc_tf
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)   # Upper bound: slots already closed.

            slot_min = slot_max = None
            max_target_ms = 0
            for custom_tf, ivs in tasks:
                tmin_ms = calc._get_timeframe_minutes(custom_tf) * 60_000
                if tmin_ms > max_target_ms:
                    max_target_ms = tmin_ms
                slots = calc._generate_expected_slot_starts(
                    custom_tf, int(ivs[:, 0].min()), now_ms, filter_intervals=ivs,
                )
                if len(slots) == 0:
                    continue
                lo = int(slots.min()); hi = int(slots.max())
                slot_min = lo if slot_min is None else min(slot_min, lo)
                slot_max = hi if slot_max is None else max(slot_max, hi)

            # No custom slots can be built; skip the source query (avoid querying hundreds of candles for nothing).
            if slot_min is None:
                logger.info(
                    f"{symbol_pair} ({source_timeframe}): no new custom slots to build; "
                    f"skipping the source query"
                )
                return False

            # Query the source within [slot_min, slot_max + target], which covers every slot to build.
            # _aggregate_candles_batch_numpy still filters by the original filter_intervals, so OUTPUT is identical.
            merged_start   = slot_min
            merged_end_src = slot_max + max_target_ms

            array_path = build_array_path(market_category, symbol_category, symbol_pair)
            source_minutes = calc._get_timeframe_minutes(source_timeframe)
            source_array = self.db_manager.query_candles(
                array_path, source_minutes, merged_start, merged_end_src,
            )
            if len(source_array) == 0:
                logger.warning(f"No source data for {symbol_pair} ({source_timeframe})")
                return False

            logger.info(f"Queried {len(source_array)} source candles (narrowly scoped for {len(tasks)} custom TFs)")

            aggregated_count = 0
            for custom_tf, aggregation_intervals in tasks:
                aggregated_data = self.timestamp_scanner.calc_tf._aggregate_candles_batch_numpy(
                    source_array=source_array,
                    source_timeframe=source_timeframe,
                    target_timeframe=custom_tf,
                    aggregation_intervals=aggregation_intervals,
                )
                if len(aggregated_data) == 0:
                    logger.debug(f"  - {custom_tf}: no new candles")
                    continue

                queue_key = (market_category, symbol_category, symbol_pair, custom_tf)
                self.tensor_buffer.add_candles(queue_key, aggregated_data)
                aggregated_count += 1
                logger.info(f"  {custom_tf}: {len(aggregated_data)} new candles")

            logger.info(f"Aggregated {aggregated_count}/{len(tasks)} custom TFs from the source")
            return aggregated_count > 0

        except Exception as e:
            logger.error(f"_aggregate_source_task failed: {e}")
            return False

    def _build_dependency_layers(
        self, source_to_tasks: Dict[Tuple, List],
    ) -> List[List[Tuple]]:
        """
        Build dependency layers — regular TF = level 0, custom TF = level(source) + 1.
        Iterative DAG resolution.
        """
        active_custom_tfs = {
            k: v for k, v in CUSTOM_TIMEFRAMES.get("custom_intervals", {}).items()
            if v.get("active", False)
        }

        timeframe_levels: Dict[str, int] = {}

        # Regular TFs active = level 0
        for tf_name, tf_data in TIMEFRAMES.items():
            if tf_data.get("active", False):
                timeframe_levels[tf_name] = 0

        # Custom TFs — iterative resolution
        max_iterations = 20
        changed = True
        iteration = 0
        while changed and iteration < max_iterations:
            changed = False
            iteration += 1
            for custom_tf, custom_tf_data in active_custom_tfs.items():
                source_tf = custom_tf_data.get("source")
                if not source_tf or source_tf not in timeframe_levels:
                    continue
                new_level = timeframe_levels[source_tf] + 1
                if custom_tf not in timeframe_levels:
                    timeframe_levels[custom_tf] = new_level
                    changed = True
                elif timeframe_levels[custom_tf] != new_level:
                    timeframe_levels[custom_tf] = new_level
                    changed = True

        # Group sources by level
        level_to_sources: Dict[int, List[Tuple]] = defaultdict(list)
        for source_key in source_to_tasks.keys():
            _, _, _, source_timeframe = source_key
            level = timeframe_levels.get(source_timeframe, 0)
            level_to_sources[level].append(source_key)

        # Sort sources within each level by TF minutes.
        def get_source_minutes(source_key: Tuple) -> int:
            _, _, _, source_timeframe = source_key
            return self.timestamp_scanner.calc_tf._get_timeframe_minutes(source_timeframe)

        for level in level_to_sources:
            level_to_sources[level].sort(key=get_source_minutes)

        max_level = max(level_to_sources.keys()) if level_to_sources else 0
        execution_layers: List[List[Tuple]] = []
        for level in range(max_level + 1):
            if level in level_to_sources:
                execution_layers.append(level_to_sources[level])

        return execution_layers

    # ══════════════════════════════════════════════════════════════════════════
    # Consolidate
    # ══════════════════════════════════════════════════════════════════════════

    def consolidate_all_arrays(self) -> None:
        """Consolidate all arrays once at the end to merge fragments."""
        logger.info("Consolidating all arrays...")
        arrays_to_consolidate: set[str] = set()

        for market_category, market_data in SYMBOLS_CONFIG["market"].items():
            if not market_data.get("active", False):
                continue
            for symbol_category, symbol_data in market_data["symbols_config"].items():
                if not symbol_data.get("active", False):
                    continue
                for symbol_pair, symbol_info in symbol_data["symbols"].items():
                    if not symbol_info.get("active", False):
                        continue
                    array_path = build_array_path(market_category, symbol_category, symbol_pair)
                    if tiledb.object_type(array_path) == "array":
                        arrays_to_consolidate.add(array_path)

        for array_path in arrays_to_consolidate:
            self.db_manager.consolidate_array(array_path)

        logger.info(f"Consolidated {len(arrays_to_consolidate)} arrays")


# ══════════════════════════════════════════════════════════════════════════════
# Logging non-blocking — _QueueSink → 1 QueueListener thread (C-core picologging)
# ══════════════════════════════════════════════════════════════════════════════

# Route every module logger through a queue (thread-safe, immediate) to one listener
# thread that writes to the terminal. Multiple threads no longer emit picologging directly (prevents deadlocks).
_LOG_NAMES = (
    'api_fetch', 'database', 'cache_timestamp', 'exchange_utils',
    'timestamp_scanner', 'Calculate_Tf_And_CustomTF',
)


class _QueueSink:
    """
    Minimal handler that DELIBERATELY does not inherit picologging.Handler. picologging's C++ core takes a
    mutex around EVERY Handler subclass (QueueHandler included, even with handle() overridden) and does not
    release the GIL while waiting for it, so two threads logging at the same time can freeze the whole
    process: no output, no error, SIGTERM ignored. SimpleQueue.put is already thread-safe; no lock is needed.
    """
    level = 0

    def __init__(self, log_queue: queue.SimpleQueue):
        self._put = log_queue.put

    def handle(self, record) -> None:
        record.message = record.getMessage()
        self._put(record)


def _setup_nonblocking_logging() -> QueueListener:
    """
    Route all module loggers through _QueueSink to one QueueListener thread.
    queue.SimpleQueue uses the C `_queue` implementation, is thread-safe, and avoids Python-level locks;
    it carries only log records (text) and NEVER touches candle arrays or zero-copy data. Prevents
    multithreaded picologging deadlocks (workers only put; one listener writes to stdout). Terminal only, no file.
    """
    log_queue: queue.SimpleQueue = queue.SimpleQueue()

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    ))

    listener = QueueListener(log_queue, stream, respect_handler_level=True)

    qh = _QueueSink(log_queue)
    for name in _LOG_NAMES:
        lg = logging.getLogger(name)
        for h in list(lg.handlers):      # Remove old StreamHandlers (direct multi-threaded emission).
            lg.removeHandler(h)
        lg.addHandler(qh)
        lg.setLevel(logging.INFO)
        lg.propagate = False

    listener.start()
    return listener


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """
    Two-phase pipeline:
    Phase 1: fetch all symbols × regular TFs and wait for completion.
    Phase 2: aggregate custom TFs (runs only after Phase 1 fully completes).
    Finally: consolidate.
    """
    log_listener = _setup_nonblocking_logging()   # Enable non-blocking logging BEFORE doing any work.
    logger.info("Starting data-fetch pipeline")
    fetcher = DataFetcher()

    fetcher.db_manager.create_database_structure()

    try:
        logger.info("=== Phase 1: FETCH ===")
        fetcher.fetch_data_by_intervals()

        logger.info("=== Phase 2: AGGREGATE CUSTOM TF ===")
        fetcher.aggregate_custom_timeframes()
    finally:
        fetcher.cache_manager.flush()   # A3: write the in-memory cache to disk one final time (safe).
        if fetcher.consume_consolidate_flag():   # Consolidate only if this run wrote new candles.
            fetcher.consolidate_all_arrays()
        else:
            logger.info("No new candles written; skipping consolidation")
        logger.info("Pipeline completed")
        log_listener.stop()   # Flush and stop the listener thread.


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"Critical error: {e}")
        raise

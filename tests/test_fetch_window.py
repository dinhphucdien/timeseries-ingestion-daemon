"""The fetch layer must not care how an exchange interprets start / end / limit.

Exchanges document the same three parameters and honour them differently: some ignore
start, some ignore end, some treat the bounds as exclusive, answer newest-first, or
include the candle that is still open. Adding an exchange is a config change, so the
fetcher cannot special-case any of that; it asks for a tight window and filters the
answer itself. Each style below is a fake server; no network is involved.
"""
import asyncio

import numpy as np
import pytest

import ingestion.api_fetch as api_fetch
import ingestion.exchange_utils as exchange_utils
from ingestion.api_fetch import (
    AsyncRequestBatcher, DataFetcher, RequestRejected, _GOT_NEW, _NO_NEW, _NOTHING, _REJECTED,
)
from ingestion.exchange_utils import ExchangeURLBuilder

HOUR_MS = 3_600_000
LISTED = 1735689600000                    # 2025-01-01T00:00:00Z, the exchange's first candle
STILL_OPEN = LISTED + 4000 * HOUR_MS      # open time of the candle that has not closed yet
LAST_CLOSED = STILL_OPEN - HOUR_MS
KEY = ("Cryptocurrency", "BTC", "BTCUSD", "1h")

ALL = np.arange(LISTED, STILL_OPEN + 1, HOUR_MS, dtype=np.int64)


def candles(ts):
    out = np.repeat(np.asarray(ts, dtype=np.float64)[:, None], 6, axis=1)
    out[:, 1:] = (out[:, :1] // HOUR_MS) % 997 + np.arange(5)
    return out


# How each kind of exchange picks the candles it returns: (all candles it has, start, end, limit) -> candles.
STYLES = {
    "honours_everything": lambda ts, s, e, n: ts[(ts >= s) & (ts <= e)][:n],
    "ignores_start": lambda ts, s, e, n: ts[ts <= e][-n:],
    "ignores_end": lambda ts, s, e, n: ts[ts >= s][:n],
    "exclusive_and_newest_first": lambda ts, s, e, n: ts[(ts > s) & (ts < e)][-n:][::-1],
    "latest_only": lambda ts, s, e, n: ts[-n:],
}


@pytest.fixture
def fetcher(monkeypatch):
    """A DataFetcher bound to one pinned exchange config, independent of the shipped JSON's active flags."""
    monkeypatch.setitem(exchange_utils.EXCHANGE_CONFIGS, "binance",
                        dict(exchange_utils.EXCHANGE_CONFIGS["binance"], active=True))
    monkeypatch.setattr(api_fetch, "_VARIANT_LOOKUP", {"BTCUSD": ["BTCUSD", "BTCUSDT"]})
    monkeypatch.setattr(ExchangeURLBuilder, "_successful_symbols", {})

    async def shared_http(self, exchange):
        return None, None, None
    monkeypatch.setattr(DataFetcher, "_get_http", shared_http)
    return DataFetcher()


def serve(monkeypatch, style, available=ALL):
    """Replace the HTTP call with a fake exchange; returns the list of requests it received."""
    requests = []

    async def fetch_single(self, session, semaphore, limiter, url, params, exchange, strict=False):
        requests.append(params)
        pick = STYLES[style](available, int(params["startTime"]), int(params["endTime"]), int(params["limit"]))
        return candles(pick)
    monkeypatch.setattr(AsyncRequestBatcher, "fetch_single", fetch_single)
    return requests


def request(fetcher, newest_stored, variant="BTCUSD", intervals=None):
    """What a fetch pass does once `newest_stored` is known: ask for everything after it (or for `intervals`)."""
    fetcher.cache_manager._cache["BTCUSD_tf60"] = {"timestamp_min": newest_stored, "timestamp_max": newest_stored}
    intervals = np.array(intervals or [(newest_stored + 1, LAST_CLOSED)], dtype=np.int64)
    outcome = asyncio.run(fetcher._fetch_intervals_async("binance", variant, "1h", intervals, KEY, "BTCUSD"))
    return outcome, fetcher.tensor_buffer.pop(KEY)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("missing", [1, 3, 250])
def test_exactly_the_missing_candles_arrive(monkeypatch, fetcher, style, missing):
    requests = serve(monkeypatch, style)
    newest_stored = LAST_CLOSED - missing * HOUR_MS

    outcome, got = request(fetcher, newest_stored)

    assert outcome == _GOT_NEW
    # The newest stored candle is fetched again on purpose (a revision heals); nothing else comes along,
    # and in particular never the candle that is still open.
    expected = np.arange(newest_stored, LAST_CLOSED + 1, HOUR_MS)
    np.testing.assert_array_equal(np.sort(got[:, 0]), expected)
    np.testing.assert_array_equal(got[np.argsort(got[:, 0])], candles(expected))
    assert len(requests) == 1
    assert requests[0]["limit"] == missing + 2, "asking for a full page to get one candle wastes it all"


@pytest.mark.parametrize("style", [s for s in STYLES if s != "latest_only"])
def test_a_long_gap_is_covered_by_consecutive_pages(monkeypatch, fetcher, style):
    requests = serve(monkeypatch, style)
    newest_stored = LAST_CLOSED - 2500 * HOUR_MS

    _, got = request(fetcher, newest_stored)

    np.testing.assert_array_equal(np.unique(got[:, 0]), np.arange(newest_stored, LAST_CLOSED + 1, HOUR_MS))
    assert len(requests) == 3


@pytest.mark.parametrize("style", STYLES)
def test_an_exchange_that_is_late_queues_nothing(monkeypatch, fetcher, style):
    """Right after a close some exchanges have not published the candle yet. Whatever
    older candles they send instead must not be written, and it is not an error."""
    serve(monkeypatch, style, available=ALL[ALL < LAST_CLOSED])
    outcome, got = request(fetcher, LAST_CLOSED - HOUR_MS)
    assert outcome == _NO_NEW
    assert got is None


def test_a_delisted_ticker_is_not_mistaken_for_a_late_one(monkeypatch, fetcher):
    """It answers with valid but ancient candles. That says nothing about the range we
    need, so the next variant has to be tried."""
    serve(monkeypatch, "ignores_start", available=ALL[:100])
    assert request(fetcher, LAST_CLOSED - HOUR_MS) == (_NOTHING, None)


@pytest.mark.parametrize("style,most_requests", [
    ("honours_everything", 2), ("ignores_end", 2), ("ignores_start", 14), ("exclusive_and_newest_first", 14),
])
def test_first_candle_is_found_exactly(monkeypatch, fetcher, style, most_requests):
    """fetch_all starts here: one candle too late and the start of history is lost for good."""
    requests = serve(monkeypatch, style)
    found = fetcher._find_data_start_with_binary_search("binance", "BTCUSD", "1h", 0, LAST_CLOSED, HOUR_MS)
    assert found == LISTED
    assert len(requests) <= most_requests


def test_first_candle_is_exact_even_with_holes_in_the_history(monkeypatch, fetcher):
    holes = np.delete(ALL, np.r_[1:40, 500:1700, 2100:2101])
    serve(monkeypatch, "ignores_start", available=holes)
    assert fetcher._find_data_start_with_binary_search("binance", "BTCUSD", "1h", 0, LAST_CLOSED, HOUR_MS) == LISTED


# ── Pages that fail ───────────────────────────────────────────────────────────

def disturb(monkeypatch, error, hits):
    """Make every page whose window satisfies hits(start, end) end in `error`, the way fetch_single reports it:
    a rejection always raises, exhausted retries raise only for a strict caller."""
    healthy = AsyncRequestBatcher.fetch_single

    async def fetch_single(self, session, semaphore, limiter, url, params, exchange, strict=False):
        if not hits(int(params["startTime"]), int(params["endTime"])):
            return await healthy(self, session, semaphore, limiter, url, params, exchange, strict)
        if strict or isinstance(error, RequestRejected):
            raise error
        return np.empty((0, 6))
    monkeypatch.setattr(AsyncRequestBatcher, "fetch_single", fetch_single)


@pytest.mark.parametrize("style", [s for s in STYLES if s != "latest_only"])
def test_a_failed_page_never_leaves_a_hole(monkeypatch, fetcher, style):
    """The daemon resumes after the newest stored candle. If the pages behind a failed one were
    stored, that candle would sit past the hole and nobody would ever look at it again."""
    serve(monkeypatch, style)
    newest_stored = LAST_CLOSED - 3500 * HOUR_MS
    lost = newest_stored + 1500 * HOUR_MS                              # inside the second of four pages
    disturb(monkeypatch, ConnectionError("down"), lambda start, end: start <= lost <= end)

    outcome, got = request(fetcher, newest_stored)

    assert outcome == _GOT_NEW
    np.testing.assert_array_equal(np.sort(got[:, 0]), newest_stored + np.arange(1000) * HOUR_MS)


def test_older_history_is_stored_only_when_complete(monkeypatch, fetcher):
    """start_date was moved earlier. A range cut short would begin inside a slot, and the custom
    candle at that edge would be built from part of its source and never be rebuilt."""
    serve(monkeypatch, "honours_everything")
    stored, lost = LISTED + 3500 * HOUR_MS, LISTED + 1500 * HOUR_MS
    with monkeypatch.context() as broken:
        disturb(broken, ConnectionError("down"), lambda start, end: start <= lost <= end)
        assert request(fetcher, stored, intervals=[(LISTED, stored - 1)]) == (_NOTHING, None)

    outcome, got = request(fetcher, stored, intervals=[(LISTED, stored - 1)])

    assert outcome == _GOT_NEW
    np.testing.assert_array_equal(np.sort(got[:, 0]), np.arange(LISTED, stored, HOUR_MS))


def test_old_history_that_fails_does_not_hold_back_new_candles(monkeypatch, fetcher):
    """Cache mode asks for both ends of the series at once; one failing must not cost the other."""
    serve(monkeypatch, "honours_everything")
    stored = LAST_CLOSED - 1500 * HOUR_MS
    disturb(monkeypatch, ConnectionError("down"), lambda start, end: start < LISTED + 900 * HOUR_MS)

    outcome, got = request(fetcher, stored, intervals=[
        (LISTED, LISTED + 1500 * HOUR_MS), (stored + 1, LAST_CLOSED),
    ])

    assert outcome == _GOT_NEW
    np.testing.assert_array_equal(np.sort(got[:, 0]), np.arange(stored, LAST_CLOSED + 1, HOUR_MS))


def test_windows_too_old_for_the_exchange_do_not_hide_recent_candles(monkeypatch, fetcher):
    """Some exchanges answer 400 to a window that is too far back. That is a limit on history,
    not an unsupported timeframe, so whatever they do serve must still arrive."""
    serve(monkeypatch, "honours_everything")
    disturb(monkeypatch, RequestRejected("too long ago"), lambda start, end: start < LISTED + 1999 * HOUR_MS)

    outcome, got = request(fetcher, 0, intervals=[(LISTED, LAST_CLOSED)])

    assert outcome == _GOT_NEW
    np.testing.assert_array_equal(np.sort(got[:, 0]), np.arange(LISTED + 2000 * HOUR_MS, LAST_CLOSED + 1, HOUR_MS))


def test_an_exchange_that_blocks_us_does_not_receive_the_rest_of_the_queue(monkeypatch):
    """Bitstamp blocks an address for 15 minutes after about 10,000 requests. Working through
    thousands of queued pages, three attempts each, would keep the pass busy for hours."""
    asked = []

    async def fetch_single(self, session, semaphore, limiter, url, params, exchange, strict=False):
        asked.append(params["page"])
        blocked = len(asked) > 200
        await asyncio.sleep(0)
        if blocked:
            raise ConnectionError("blocked")
        return candles(ALL[:1])
    monkeypatch.setattr(AsyncRequestBatcher, "fetch_single", fetch_single)
    batch = [("https://example.invalid", {"page": i}, {"exchange": "binance", "open": i}) for i in range(5000)]

    pages = asyncio.run(AsyncRequestBatcher().fetch_batch(batch, None, None, None))

    assert len(asked) <= 200 + api_fetch._HARD_CONCURRENCY_CAP
    assert [page is not None for page in pages[:150]] == [True] * 150, "pages must be requested in order"
    assert pages[1000] is None


# ── Rejections and ticker variants ────────────────────────────────────────────

class FakeResponse:
    headers = {}

    def __init__(self, status):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def text(self):
        return "Not a valid choice."


@pytest.mark.parametrize("status", [400, 422])
def test_a_rejected_request_is_not_retried(status):
    """The exchange does not know this timeframe or ticker. The same request cannot
    succeed a second later, so back-off and retries only waste calls."""
    calls = []

    class Session:
        def get(self, url, params=None):
            calls.append(params)
            return FakeResponse(status)

    async def run():
        limiter = api_fetch.SlidingWindowRateLimiter(1000)
        page = ("https://example.invalid", {"limit": 1}, {"exchange": "binance", "open": 0})
        await AsyncRequestBatcher().fetch_batch([page] * 300, Session(), asyncio.Semaphore(80), limiter)

    with pytest.raises(RequestRejected):
        asyncio.run(run())
    assert len(calls) == 1, "one probe is enough to learn that all 300 pages would be refused"


def outcomes(monkeypatch, fetcher, answers):
    """Run the variant loop with scripted outcomes; returns (result, variants actually asked)."""
    asked = []

    async def scripted(self, exchange, variant, *rest):
        asked.append(variant)
        return answers[variant]
    monkeypatch.setattr(DataFetcher, "_fetch_intervals_async", scripted)
    interval = np.array([[LAST_CLOSED - HOUR_MS + 1, LAST_CLOSED]], dtype=np.int64)
    result = asyncio.run(fetcher._fetch_and_queue_data(
        *KEY, "binance", LISTED, LAST_CLOSED, fetch_intervals=interval))
    return result, asked


def test_a_late_ticker_never_falls_through_to_another_market(monkeypatch, fetcher):
    """BTCUSD and BTCUSDT are different markets. If the right one is merely late, storing
    the other one's candle would corrupt the series without any error."""
    assert outcomes(monkeypatch, fetcher, {"BTCUSD": _NO_NEW, "BTCUSDT": _GOT_NEW}) == (True, ["BTCUSD"])


def test_an_unreachable_confirmed_ticker_does_not_fall_through_either(monkeypatch, fetcher):
    ExchangeURLBuilder.update_successful_symbol("binance", "BTCUSD", "BTCUSD")
    assert outcomes(monkeypatch, fetcher, {"BTCUSD": _NOTHING, "BTCUSDT": _GOT_NEW}) == (False, ["BTCUSD"])


def test_a_rejected_ticker_does_move_on_to_the_next_variant(monkeypatch, fetcher):
    result, asked = outcomes(monkeypatch, fetcher, {"BTCUSD": _REJECTED, "BTCUSDT": _GOT_NEW})
    assert (result, asked) == (True, ["BTCUSD", "BTCUSDT"])
    assert ("BTCUSD", "1h") not in fetcher.rejected


def test_a_timeframe_every_variant_rejects_is_remembered(monkeypatch, fetcher):
    result, _ = outcomes(monkeypatch, fetcher, {"BTCUSD": _REJECTED, "BTCUSDT": _REJECTED})
    assert result is False
    assert ("BTCUSD", "1h") in fetcher.rejected

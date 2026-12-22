from __future__ import annotations
from datetime import datetime, timezone, timedelta
import numpy as np
import picologging as logging

from ingestion.config_fetch_data import CUSTOM_TIMEFRAMES, DAILY_OPEN, HISTORICAL_DATA_CONFIG, TIMEFRAMES

# ── Constants module level ─────────────────────────────────────────────────────
_UTC             = timezone.utc
_MS_PER_DAY      = np.int64(86_400_000)
_MS_PER_MIN      = np.int64(60_000)
_MS_PER_SEC      = np.int64(1_000)
_SEC_PER_DAY     = np.int64(86_400)

_DAILY_OPEN_H, _DAILY_OPEN_M = map(int, DAILY_OPEN.split(':'))
_DAILY_OPEN_SECONDS = np.int64(_DAILY_OPEN_H * 3600 + _DAILY_OPEN_M * 60)

# Empty sentinels with consistent dtypes
_EMPTY_SLOTS:   np.ndarray = np.empty((0,), dtype=np.int64)
_EMPTY_CANDLES: np.ndarray = np.empty((0, 6), dtype=np.float64)

logger = logging.getLogger('Calculate_Tf_And_CustomTF')


# ── Leap year — pure math ────────────────────────────────────────────────────
def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)

def _days_in_year(year: int) -> int:
    return 366 if _is_leap(year) else 365


class Calculate_Tf_And_CustomTF:
    def __init__(self):
        pass

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _get_timeframe_minutes(self, timeframe_name: str) -> int:
        """Get the number of minutes from a timeframe name."""
        if timeframe_name in TIMEFRAMES:
            return TIMEFRAMES[timeframe_name].get("minutes", 0)
        if CUSTOM_TIMEFRAMES.get("enable", False):
            custom_intervals = CUSTOM_TIMEFRAMES.get("custom_intervals", {})
            if timeframe_name in custom_intervals:
                return custom_intervals[timeframe_name].get("minutes", 0)
        logger.warning(f"No minutes found for timeframe {timeframe_name}")
        return 0

    def _calculate_start_ts(self) -> int:
        """Calculate the start timestamp from config."""
        fetch_all = HISTORICAL_DATA_CONFIG["fetch_all"]["active"]["value"]
        if fetch_all:
            return 0
        sd = HISTORICAL_DATA_CONFIG["start_date"]
        config_start = datetime(
            sd["year"]["value"],
            sd["month"]["value"],
            sd["day"]["value"],
            tzinfo=_UTC
        )
        return int(config_start.timestamp() * 1000)

    def _get_current_closed_candle_time(self, timeframe: str) -> int:
        """Get the timestamp of the most recently closed candle."""
        now = datetime.now(_UTC).replace(second=0, microsecond=0)

        # Custom TF (aggregate): return only the upper bound = now. Determining the last closed candle
        # (including a final-day remainder, e.g. 10 minutes) is handled by _generate_expected_slot_starts,
        # which clamps upper=min(end_ts, now) and accepts only slots with slot_end <= upper.
        # Do not calculate start+interval here: that can mishandle remainder boundaries and misalign
        # the epoch grid with daily-open for TFs that do not divide evenly into a day (11m, 22m, etc.).
        if (timeframe not in TIMEFRAMES
                and CUSTOM_TIMEFRAMES.get("enable", False)
                and timeframe in CUSTOM_TIMEFRAMES.get("custom_intervals", {})):
            return int(now.timestamp() * 1000)

        timeframe_config = TIMEFRAMES.get(timeframe)
        if not timeframe_config and CUSTOM_TIMEFRAMES.get("enable", False):
            timeframe_config = CUSTOM_TIMEFRAMES["custom_intervals"].get(timeframe)

        if not timeframe_config:
            raise ValueError(f"Timeframe {timeframe} is not defined in config")

        if timeframe_config.get('minutes', 0) > 0:
            interval_minutes = timeframe_config['minutes']
        elif timeframe_config.get('hours', 0) > 0:
            interval_minutes = timeframe_config['hours'] * 60
        elif timeframe_config.get('days', 0) > 0:
            closed = (now - timedelta(days=timeframe_config['days'])).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            return int(closed.timestamp() * 1000)
        else:
            raise ValueError(f"Timeframe {timeframe} has no valid time configuration")

        interval_seconds      = interval_minutes * 60
        now_seconds           = int(now.timestamp())
        closed_candle_seconds = (now_seconds // interval_seconds) * interval_seconds - interval_seconds
        if closed_candle_seconds < 0:
            closed_candle_seconds = 0

        candle_time = datetime.fromtimestamp(closed_candle_seconds, tz=_UTC)
        logger.info(f"Closed candle time for {timeframe}: {candle_time}")
        return int(candle_time.timestamp() * 1000)

    # ── Time-slot generation — shared by aggregation and the scanner ──────────

    @staticmethod
    def _in_intervals(values: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """
        D2: test whether each value belongs to any [start, end] interval using searchsorted
        instead of broadcasting (N×K). C-level and avoids RAM growth with many intervals.
        Also handles overlapping intervals: sort by start, cummax(end), then a value is valid iff
        an interval starts <= value and the maximum end among those intervals is >= value.
        Includes both boundaries (>=start, <=end), matching the previous broadcast behavior.
        """
        if len(values) == 0 or len(starts) == 0:
            return np.zeros(len(values), dtype=bool)
        order = np.argsort(starts, kind='stable')
        s = starts[order]
        cmax = np.maximum.accumulate(ends[order])          # Maximum end among intervals with start <= value.
        idx  = np.searchsorted(s, values, side='right') - 1  # interval with the greatest start <= value
        out  = idx >= 0
        ii   = idx[out]
        out[out] = values[out] <= cmax[ii]
        return out

    @staticmethod
    def _slot_ends(slot_starts: np.ndarray, target_minutes: int) -> np.ndarray:
        """
        Real close time of each custom slot. The grid restarts at 00:00 UTC every day (TF <= 1d) and at
        00:00 on 1 January (TF > 1d), so the last slot of a period is truncated BY DESIGN and closes at that
        boundary, earlier than start + interval. Using start + interval would let a live run hold the
        truncated candle back and then absorb candles of the next period into it (a full rebuild hides
        this, because the next period's slot already exists to claim them).
        """
        if target_minutes <= 1440:
            open_ms = _DAILY_OPEN_SECONDS * _MS_PER_SEC
            period_end = ((slot_starts - open_ms) // _MS_PER_DAY + 1) * _MS_PER_DAY + open_ms
        else:
            year = slot_starts.astype('datetime64[ms]').astype('datetime64[Y]')
            period_end = (year + 1).astype('datetime64[ms]').astype(np.int64)
        return np.minimum(slot_starts + np.int64(target_minutes) * _MS_PER_MIN, period_end)

    def _generate_expected_slot_starts(
        self,
        target_timeframe: str,
        start_ts: int,
        end_ts: int,
        filter_intervals: np.ndarray | None = None,   # (K,2) int64 or None
    ) -> np.ndarray:
        """
        Generate all expected slot_starts for a custom timeframe
        in the [start_ts, end_ts] range.

        Shared by:
        - _aggregate_candles_batch_numpy  (aggregate OHLCV)
        - TimestampScanner._scan_custom_timeframe (find missing timestamps)

        Args:
            target_timeframe: custom timeframe name
            start_ts:         start timestamp (ms)
            end_ts:           end timestamp — the last closed candle (ms)
            filter_intervals: np.ndarray (K,2) int64 — keep only slots within
                              these intervals. None = keep all.

        Returns:
            np.ndarray (N,) int64 — filtered slot_starts, sorted in ascending order.
            _EMPTY_SLOTS if there are no valid slots.
        """
        target_config = CUSTOM_TIMEFRAMES.get("custom_intervals", {}).get(target_timeframe)
        if not target_config or not target_config.get("active", False):
            return _EMPTY_SLOTS

        target_minutes = target_config.get("minutes", 0) or target_config.get("hours", 0) * 60
        if target_minutes <= 0:
            return _EMPTY_SLOTS

        interval_ms = np.int64(target_minutes) * _MS_PER_MIN
        now_ms      = np.int64(int(datetime.now(_UTC).timestamp() * 1000))
        upper_ms    = min(np.int64(end_ts), now_ms)   # Do not exceed the last closed candle.

        # ── filter_intervals (D2: use _in_intervals instead of broadcasting) ──
        fi_starts = fi_ends = None
        if filter_intervals is not None and len(filter_intervals) > 0:
            fi_starts = filter_intervals[:, 0]   # (K,) int64 view
            fi_ends   = filter_intervals[:, 1]   # (K,) int64 view

        end_ts_i64 = np.int64(end_ts)
        min_ts     = np.int64(start_ts)

        # ════════ DAY-CASE (target_minutes <= 1440) — VECTORIZED (D1) ═════════
        # Replace the previous per-day loop (thousands of iterations) with a full-range 2D arange
        # and vectorized validity filtering; output is unchanged (parity).
        if target_minutes <= 1440:
            # cs0 = daily-open boundary of the first period (preserve the previous alignment logic)
            min_ts_s   = min_ts // _MS_PER_SEC
            day_base_s = (min_ts_s // _SEC_PER_DAY) * _SEC_PER_DAY
            open_s     = day_base_s + _DAILY_OPEN_SECONDS
            if min_ts_s < open_s:
                open_s -= _SEC_PER_DAY
            cs0 = np.int64(open_s) * _MS_PER_SEC
            if cs0 > end_ts_i64:
                return _EMPTY_SLOTS

            fpp           = 1440 // target_minutes
            remainder_min = 1440 % target_minutes

            # day_starts: every daily period with start <= end_ts (same condition as the previous loop)
            n_days     = int((end_ts_i64 - cs0) // _MS_PER_DAY) + 1
            day_starts = cs0 + np.arange(n_days, dtype=np.int64) * _MS_PER_DAY   # (D,)

            # Regular slots: day_start + j*im, j=0..fpp-1; valid iff slot+im <= upper_ms.
            # This matches the previous 'slot <= min(period_end,upper)-im'; for regular slots,
            # slot <= period_end-im always holds, so the condition reduces to upper_ms.
            reg_off = np.arange(fpp, dtype=np.int64) * interval_ms               # (fpp,)
            reg     = (day_starts[:, None] + reg_off[None, :]).ravel()           # (D*fpp,)
            reg     = reg[reg + interval_ms <= upper_ms]

            if remainder_min > 0:
                # Remainder slot at offset fpp*im is valid only when the day has fully closed
                # (r_end = period_end <= upper_ms iff day_start + one day <= upper_ms).
                rem = day_starts + np.int64(fpp) * interval_ms                   # (D,)
                rem = rem[day_starts + _MS_PER_DAY <= upper_ms]
                slots = np.concatenate((reg, rem))
                slots.sort(kind='stable')   # reg + rem return to ascending order (as in the previous append order).
            else:
                slots = reg   # Already sorted ascending (day_starts↑, reg_off↑).

            if fi_starts is not None and len(slots) > 0:
                slots = slots[self._in_intervals(slots, fi_starts, fi_ends)]
            return slots if len(slots) > 0 else _EMPTY_SLOTS

        # ════════ YEAR-CASE (target_minutes > 1440) — keep the YEAR loop (~15 iterations) ══
        start_year         = datetime.fromtimestamp(int(min_ts) / 1000, tz=_UTC).year
        start_period       = datetime(start_year, 1, 1, tzinfo=_UTC)
        current_start_ts   = np.int64(int(start_period.timestamp() * 1000))
        minutes_per_period = _days_in_year(start_year) * 1440
        full_per_period    = minutes_per_period // target_minutes
        remainder_min      = minutes_per_period % target_minutes

        all_slot_starts: list[np.ndarray] = []
        while current_start_ts <= end_ts_i64:
            period_start_ts = current_start_ts
            cur_year      = datetime.fromtimestamp(int(period_start_ts) / 1000, tz=_UTC).year
            next_yr       = datetime(cur_year + 1, 1, 1, tzinfo=_UTC)
            period_end_ts = np.int64(int(next_yr.timestamp() * 1000))

            slot_starts = np.arange(
                period_start_ts,
                period_start_ts + np.int64(full_per_period) * interval_ms,
                interval_ms, dtype=np.int64,
            )
            local_upper = min(period_end_ts, upper_ms)
            slot_starts = slot_starts[slot_starts <= (local_upper - interval_ms)]

            if len(slot_starts) > 0:
                if fi_starts is not None:
                    slot_starts = slot_starts[self._in_intervals(slot_starts, fi_starts, fi_ends)]
                if len(slot_starts) > 0:
                    all_slot_starts.append(slot_starts)

            if remainder_min > 0:
                r_start = period_start_ts + np.int64(full_per_period) * interval_ms
                r_end   = r_start + np.int64(remainder_min) * _MS_PER_MIN
                if r_end <= local_upper:
                    if fi_starts is None or bool(((r_start >= fi_starts) & (r_start <= fi_ends)).any()):
                        all_slot_starts.append(np.array([r_start], dtype=np.int64))

            current_start_ts   = period_end_ts
            ny                 = datetime.fromtimestamp(int(current_start_ts) / 1000, tz=_UTC).year
            minutes_per_period = _days_in_year(ny) * 1440
            full_per_period    = minutes_per_period // target_minutes
            remainder_min      = minutes_per_period % target_minutes

        if not all_slot_starts:
            return _EMPTY_SLOTS
        return np.concatenate(all_slot_starts)

    # ── Core aggregation ───────────────────────────────────────────────────────

    def _aggregate_candles_batch_numpy(
        self,
        source_array:          np.ndarray,
        source_timeframe:      str,
        target_timeframe:      str,
        aggregation_intervals: np.ndarray | None = None,   # (K,2) int64
    ) -> np.ndarray:
        """
        Aggregate OHLCV for a custom timeframe.

        Args:
            source_array:          (N, 6+) float64
            source_timeframe:      source timeframe name
            target_timeframe:      target custom timeframe name
            aggregation_intervals: np.ndarray (K,2) int64 — aggregate only these
                                   intervals. None = aggregate everything.

        Returns:
            np.ndarray (M, 6) float64 — [ts, o, h, l, c, v]
            _EMPTY_CANDLES if there is no data.
        """
        if not CUSTOM_TIMEFRAMES.get("enable", False):
            return _EMPTY_CANDLES

        target_config = CUSTOM_TIMEFRAMES.get("custom_intervals", {}).get(target_timeframe)
        if not target_config or not target_config.get("active", False):
            return _EMPTY_CANDLES

        if len(source_array) == 0:
            return _EMPTY_CANDLES

        target_minutes = target_config.get("minutes", 0) or target_config.get("hours", 0) * 60
        if target_minutes <= 0:
            return _EMPTY_CANDLES

        source_minutes = self._get_timeframe_minutes(source_timeframe)
        if source_minutes == 0:
            return _EMPTY_CANDLES

        # View columns 0-5 — no copy.
        source_ohlcv     = source_array[:, :6]
        interval_ms      = np.int64(target_minutes)  * _MS_PER_MIN
        source_interval_ms = np.int64(source_minutes) * _MS_PER_MIN

        # ── Filter and deduplicate the source by aggregation_intervals (D2: searchsorted) ─
        if aggregation_intervals is not None and len(aggregation_intervals) > 0:
            buffer_ms = interval_ms * np.int64(2)
            ts_col    = source_ohlcv[:, 0].astype(np.int64)
            # Expand bounds by ±buffer_ms, then test membership with _in_intervals (replaces N×K broadcasting).
            agg_s     = aggregation_intervals[:, 0] - buffer_ms
            agg_e     = aggregation_intervals[:, 1] + buffer_ms
            mask = self._in_intervals(ts_col, agg_s, agg_e)
            source_ohlcv = source_ohlcv[mask]
            if len(source_ohlcv) == 0:
                return _EMPTY_CANDLES
            # unique_idx from np.unique is sorted by timestamp (no np.sort).
            _, unique_idx = np.unique(source_ohlcv[:, 0], return_index=True)
            source_ohlcv  = source_ohlcv[unique_idx]

        min_ts        = int(source_ohlcv[0, 0])
        max_ts        = int(source_ohlcv[-1, 0])
        last_close_ms = np.int64(max_ts) + source_interval_ms

        # ── Generate expected slot_starts using the dedicated method ─────────
        slot_starts = self._generate_expected_slot_starts(
            target_timeframe   = target_timeframe,
            start_ts           = min_ts,
            end_ts             = int(last_close_ms),
            filter_intervals   = aggregation_intervals,
        )

        if len(slot_starts) == 0:
            return _EMPTY_CANDLES

        slot_ends = self._slot_ends(slot_starts, target_minutes)

        # ── Filter slots: s_end <= last_close_ms — vectorized ─────────────────
        valid_slot_mask = slot_ends <= last_close_ms
        slot_starts = slot_starts[valid_slot_mask]
        slot_ends   = slot_ends[valid_slot_mask]

        if len(slot_starts) == 0:
            return _EMPTY_CANDLES

        ts_col = source_ohlcv[:, 0]   # view, sorted ascending

        # ── Assign each source candle to a slot — np.searchsorted O(N log S) ─
        # side='right': ts == slot_start assigns it to that slot.
        slot_ids      = np.searchsorted(slot_starts, ts_col, side='right') - 1
        slot_ids_safe = slot_ids.clip(0, len(slot_starts) - 1)

        # Filter candles within the slot range.
        in_range = (slot_ids >= 0) & (ts_col < slot_ends[slot_ids_safe])
        if not in_range.any():
            return _EMPTY_CANDLES

        valid_idx      = np.where(in_range)[0]
        slot_ids_valid = slot_ids[valid_idx]      # (M,) slot index per valid candle, sorted
        valid_src      = source_ohlcv[valid_idx]  # (M, 6) valid candles, ts-sorted

        # ── Group boundaries — np.unique O(M) ────────────────────────────────
        unique_slot_ids, group_starts, counts = np.unique(
            slot_ids_valid, return_index=True, return_counts=True
        )
        # group_starts[i] = index in valid_src where group i starts.

        # ── Aggregate — all C-level, O(M) ─────────────────────────────────────
        timestamps = slot_starts[unique_slot_ids]               # (S_ne,)
        opens      = valid_src[group_starts, 1]                 # (S_ne,) first candle open
        closes     = valid_src[group_starts + counts - 1, 4]   # (S_ne,) last candle close
        highs      = np.maximum.reduceat(valid_src[:, 2], group_starts)  # (S_ne,) C-level
        lows       = np.minimum.reduceat(valid_src[:, 3], group_starts)  # (S_ne,) C-level
        vols       = np.add.reduceat(valid_src[:, 5], group_starts)      # (S_ne,) C-level

        # ── Pre-allocate output (S_ne, 6) float64 — write each column directly ─
        S_ne         = len(group_starts)
        candle_array = np.empty((S_ne, 6), dtype=np.float64)
        candle_array[:, 0] = timestamps
        candle_array[:, 1] = opens
        candle_array[:, 2] = highs
        candle_array[:, 3] = lows
        candle_array[:, 4] = closes
        candle_array[:, 5] = vols

        return candle_array

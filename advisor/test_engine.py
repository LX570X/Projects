#!/usr/bin/env python3
"""Unit tests for engine.py (stdlib unittest).

    python advisor/test_engine.py            # or: python -m unittest advisor/test_engine.py

Synthetic fixtures cover the rules; the 'snapshot' tests also run against
data/snapshot.json when it is present (read-only) and skip otherwise.
"""
import json
import math
import os
import random
import sys
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine  # noqa: E402

SNAPSHOT = HERE / "data" / "snapshot.json"
DAY = 86400


def utc(y, m, d, hh=0, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=timezone.utc)


def walk(n, start=100.0, drift=0.001, vol=0.02, seed=1):
    rnd = random.Random(seed)
    out, px = [], start
    for _ in range(n):
        px *= math.exp(drift + vol * rnd.gauss(0, 1))
        out.append(px)
    return out


def crypto_bars(closes, last_day):
    """Daily bars at 00:00 UTC ending on `last_day` (a date)."""
    t0 = int(datetime(last_day.year, last_day.month, last_day.day, tzinfo=timezone.utc).timestamp())
    n = len(closes)
    bars = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i else c
        bars.append({"t": t0 - (n - 1 - i) * DAY, "o": o, "h": max(o, c) * 1.01,
                     "l": min(o, c) * 0.99, "c": c, "v": 1000.0})
    return bars


def uae_bars(closes, last_day):
    """Weekday bars stamped 06:00 UTC (10:00 Dubai) ending on `last_day`."""
    days, d = [], last_day
    while len(days) < len(closes):
        if d.weekday() <= 4:
            days.append(d)
        d -= timedelta(days=1)
    days.reverse()
    bars = []
    for i, (c, dd) in enumerate(zip(closes, days)):
        o = closes[i - 1] if i else c
        t = int(datetime(dd.year, dd.month, dd.day, 6, tzinfo=timezone.utc).timestamp())
        bars.append({"t": t, "o": o, "h": max(o, c) * 1.01, "l": min(o, c) * 0.99, "c": c, "v": 5e5})
    return bars


def precomputed(last=10.0, s20=9.8, s50=9.5, macd=None, macd_signal=None, rsi=55.0, atr=0.2,
                tvr=None, hi20=10.5, lo20=9.4, hi52=11.0, lo52=7.0):
    return {"last": last, "kind": "stock", "market": "ADX", "currency": "AED", "name": "Fixture",
            "change24h_pct": 0.5,
            "precomputed": {"sma20": s20, "sma50": s50, "rsi": rsi, "macd": macd,
                            "macd_signal": macd_signal, "atr": atr, "bb_upper": last * 1.05,
                            "bb_lower": last * 0.95, "hi20": hi20, "lo20": lo20, "hi52": hi52,
                            "lo52": lo52, "tv_recommend": tvr}}


class Recorder:
    """Wraps engine.core_terms to record the length of every series scored."""

    def __enter__(self):
        self.orig = engine.core_terms
        self.lengths = []

        def rec(closes):
            self.lengths.append(len(closes))
            return self.orig(closes)
        engine.core_terms = rec
        return self

    def __exit__(self, *exc):
        engine.core_terms = self.orig
        return False


# Sunday 2026-12-06 12:00 UTC: UAE closed, crypto day in progress.
SUNDAY = utc(2026, 12, 6, 12)
# Monday 2026-12-07 07:48 UTC = 11:48 Dubai: UAE session live.
MONDAY_LIVE = utc(2026, 12, 7, 7, 48)


class TestCompletedBars(unittest.TestCase):
    def test_no_duplicate_bar_append_crypto(self):
        closes = walk(120, seed=3)
        ref = utc(2026, 12, 7, 7, 48)
        bars = crypto_bars(closes, ref.date())           # last bar = today, unfinished
        last = closes[-1] * 1.0003                       # tick != bar close (old code appended it)
        a = {"bars": bars, "last": last, "kind": "crypto", "market": "BINANCE", "currency": "USD"}
        with Recorder() as r:
            s = engine.analyze("ETHUSDT", a, ref=ref)
        # Scored on completed bars, live series replaces (not extends) the unfinished bar.
        self.assertEqual(max(r.lengths), len(closes))
        self.assertIn(len(closes) - 1, r.lengths)
        self.assertNotIn(len(closes) + 1, r.lengths)
        self.assertEqual(s["bar_date"], (ref.date() - timedelta(days=1)).isoformat())
        self.assertAlmostEqual(s["bar_close"], closes[-2])
        self.assertAlmostEqual(s["sma20"], sum(closes[-21:-1]) / 20)
        live = engine.core_terms(closes[:-1] + [last])
        self.assertEqual(s["score_live"], live["score"])
        self.assertEqual(s["score"], engine.core_terms(closes[:-1])["score"])
        self.assertEqual(s["score"], s["core_score"])

    def test_no_tolerance_append_when_no_session_in_progress(self):
        closes = walk(120, seed=4)
        # Friday 2026-12-04 bar, run on Sunday: the bar is complete, nothing is live.
        bars = uae_bars(closes, SUNDAY.date() - timedelta(days=2))
        a = {"bars": bars, "last": closes[-1] * 1.001, "kind": "stock", "market": "DFM", "currency": "AED"}
        with Recorder() as r:
            s = engine.analyze("EMAAR", a, ref=SUNDAY)
        self.assertEqual(set(r.lengths), {len(closes)})
        self.assertEqual(s["score_live"], s["score"])
        self.assertEqual(s["signal_live"], s["signal"])
        self.assertEqual(s["bar_date"], "2026-12-04")

    def test_uae_bar_settles_after_1515_dubai(self):
        closes = walk(80, seed=5)
        today = utc(2026, 12, 7).date()
        bars = uae_bars(closes, today)
        a = {"bars": bars, "last": closes[-1], "kind": "stock", "market": "DFM"}
        s_open = engine.analyze("X", a, ref=utc(2026, 12, 7, 8))          # 12:00 Dubai
        s_closed = engine.analyze("X", a, ref=utc(2026, 12, 7, 11, 30))   # 15:30 Dubai
        self.assertEqual(s_open["bar_date"], "2026-12-04")
        self.assertEqual(s_closed["bar_date"], "2026-12-07")
        # An explicit settled flag from the fetcher wins.
        bars[-1]["settled"] = True
        self.assertEqual(engine.analyze("X", a, ref=utc(2026, 12, 7, 8))["bar_date"], "2026-12-07")

    def test_placeholder_bars_dropped(self):
        closes = walk(80, seed=6)
        bars = uae_bars(closes, utc(2026, 12, 4).date())
        c = bars[-1]["c"]
        ph = {"t": bars[-1]["t"] + 3 * DAY, "o": c, "h": c, "l": c, "c": c, "v": 0}  # Monday filler
        cleaned = engine.clean_bars(bars + [ph], "stock")
        self.assertEqual(len(cleaned), len(bars))
        self.assertEqual(len(engine.clean_bars(bars + [ph], "crypto")), len(bars) + 1)

    def test_insufficient_history(self):
        closes = walk(40, seed=7)
        a = {"bars": crypto_bars(closes, SUNDAY.date()), "last": closes[-1], "kind": "crypto"}
        s = engine.analyze("NEWUSDT", a, ref=SUNDAY)
        self.assertEqual(s["signal"], "INSUFFICIENT DATA")
        self.assertEqual(s["status"], "INSUFFICIENT DATA")
        self.assertIsNone(s["stop_suggest"])
        self.assertFalse(s["buy_allowed"])
        p = engine.analyze("X", precomputed(s50=None), ref=SUNDAY)
        self.assertEqual(p["status"], "INSUFFICIENT DATA")


class TestLevels(unittest.TestCase):
    def check(self, last, atr, lo20, s50, hi20, hi52):
        stop, t1, t2, rr = engine.trade_levels(last, atr, lo20, s50, hi20, hi52)
        eps = 1e-9 * last
        self.assertGreaterEqual(stop, max(last - 3 * atr, 0) - eps)
        self.assertLessEqual(stop, last - atr + eps)
        self.assertGreater(t1, last)
        self.assertLessEqual(t1, last + 3 * atr + eps)
        self.assertGreater(t2, t1)
        self.assertLessEqual(t2, last + 5 * atr + eps)
        self.assertAlmostEqual(rr, round((t1 - last) / (last - stop), 2))
        return stop, t1, t2, rr

    def test_stop_bounded_1_to_3_atr(self):
        rnd = random.Random(11)
        for _ in range(500):
            last = rnd.uniform(1, 1000)
            atr = last * rnd.uniform(0.005, 0.08)
            lv = [last * rnd.uniform(0.7, 1.3) for _ in range(4)]
            self.check(last, atr, *lv)

    def test_tighter_swing_stop_and_real_targets(self):
        # swing low 1 ATR below -> stop at lo20 - 0.25 ATR = 1.25 ATR below (tighter than 2 ATR)
        stop, t1, t2, rr = self.check(100.0, 2.0, 98.0, None, None, None)
        self.assertAlmostEqual(stop, 97.5)
        self.assertAlmostEqual(t1, 106.0)       # no overhead level -> 3 ATR
        self.assertAlmostEqual(t2, 110.0)       # 5 ATR
        self.assertAlmostEqual(rr, 2.4)
        # overhead 50-day at +2% caps target 1; next level becomes target 2
        stop, t1, t2, rr = self.check(100.0, 2.0, 90.0, 102.0, 104.0, 120.0)
        self.assertAlmostEqual(stop, 96.0)      # swing far away -> 2 ATR
        self.assertAlmostEqual(t1, 102.0)
        self.assertAlmostEqual(t2, 104.0)
        self.assertAlmostEqual(rr, 0.5)
        # swing low 5 ATR away -> bounded at 3 ATR? no: 2 ATR is tighter; swing just under -> 1 ATR floor
        stop, *_ = self.check(100.0, 2.0, 99.9, None, None, None)
        self.assertAlmostEqual(stop, 98.0)      # 99.4 is < 1 ATR away -> pushed to last - 1 ATR

    def test_buy_allowed_needs_rr(self):
        for seed in range(30):
            closes = walk(150, drift=0.004, vol=0.015, seed=seed)
            a = {"bars": crypto_bars(closes, SUNDAY.date()), "last": closes[-1], "kind": "crypto"}
            s = engine.analyze("X", a, ref=SUNDAY)
            if s["buy_allowed"]:
                self.assertIn(s["signal"], ("BUY", "STRONG BUY"))
                self.assertGreaterEqual(s["rr"], engine.RR_MIN)
            if s["stop_suggest"] is not None:
                self.assertGreaterEqual(s["stop_suggest"], s["last"] - 3 * s["atr14"] - 1e-9)
                self.assertLessEqual(s["stop_suggest"], s["last"] - s["atr14"] + 1e-9)

    def test_block_new_buys_gate(self):
        a = precomputed(last=10.0, s20=9.8, s50=9.5, macd=0.1, macd_signal=0.0, atr=0.2,
                        hi20=None, hi52=None, lo20=None)
        s = engine.analyze("X", a, ref=SUNDAY)
        self.assertEqual(s["signal"], "STRONG BUY")
        self.assertTrue(s["buy_allowed"])
        g = [{"id": "fomc", "gate": "block_new_buys", "title": "FOMC"}]
        s = engine.analyze("X", a, ref=SUNDAY, gates=g)
        self.assertEqual(s["status"], "RATED")
        self.assertFalse(s["buy_allowed"])
        self.assertEqual(s["gates"], g)


class TestHysteresis(unittest.TestCase):
    def test_band_with_hysteresis(self):
        h = engine.band_with_hysteresis
        self.assertEqual(h(40, "STRONG BUY"), "STRONG BUY")   # 5 below the 45 cliff: held
        self.assertEqual(h(35, "STRONG BUY"), "STRONG BUY")
        self.assertEqual(h(34, "STRONG BUY"), "BUY")
        self.assertEqual(h(40, "BUY"), "BUY")
        self.assertEqual(h(40, None), "BUY")
        self.assertEqual(h(50, "BUY"), "BUY")                 # 5 above the cliff: held
        self.assertEqual(h(55, "BUY"), "STRONG BUY")
        self.assertEqual(h(15, "BUY"), "BUY")
        self.assertEqual(h(5, "BUY"), "HOLD")
        self.assertEqual(h(-50, "SELL"), "SELL")
        self.assertEqual(h(-55, "SELL"), "SELL")              # [lo - m, hi + m): -55 is inside
        self.assertEqual(h(-60, "SELL"), "STRONG SELL")
        self.assertEqual(h(-40, "STRONG SELL"), "STRONG SELL")
        self.assertEqual(h(-60, "BUY"), "STRONG SELL")        # big jumps are not held
        self.assertEqual(h(40, "STALE DATA"), "BUY")
        self.assertEqual(h(40, "EVENT-PINNED"), "BUY")

    def test_hysteresis_in_analyze(self):
        a = precomputed(s20=9.8, s50=9.5)                     # +25 trend +15 structure = 40
        self.assertEqual(engine.analyze("X", a, ref=SUNDAY)["score"], 40)
        self.assertEqual(engine.analyze("X", a, ref=SUNDAY)["signal"], "BUY")
        s = engine.analyze("X", a, ref=SUNDAY, prev={"signal": "STRONG BUY", "score": 50})
        self.assertEqual(s["signal"], "STRONG BUY")
        self.assertEqual(s["band_raw"], "BUY")


class TestEventPinned(unittest.TestCase):
    def test_offer_price_pins(self):
        a = precomputed(last=6.2, s20=6.146, s50=6.16, macd=0.0124, macd_signal=0.007, atr=0.047,
                        tvr=0.56, hi20=6.22, lo20=6.06, hi52=6.24, lo52=3.73)
        s = engine.analyze("ADPORTS", a, ref=MONDAY_LIVE, entry={"ticker": "ADPORTS", "offer_price": 6.25})
        self.assertEqual(s["status"], "EVENT-PINNED")
        self.assertEqual(s["signal"], "EVENT-PINNED")
        self.assertEqual(s["signal_live"], "EVENT-PINNED")
        self.assertIsNone(s["stop_suggest"])
        self.assertIsNone(s["target1"])
        self.assertIsNone(s["target2"])
        self.assertIsNone(s["rr"])
        self.assertFalse(s["buy_allowed"])
        self.assertEqual(s["pinned_price"], 6.25)
        self.assertIsInstance(s["score"], int)

    def test_not_rated_gate_pins(self):
        g = [{"id": "emaardev-offer", "gate": "not_rated", "title": "EMAARDEV offer"}]
        s = engine.analyze("EMAARDEV", precomputed(), ref=SUNDAY, gates=g, pinned=15.0)
        self.assertEqual(s["status"], "EVENT-PINNED")
        self.assertEqual(s["pinned_price"], 15.0)
        s = engine.analyze("EMAARDEV", precomputed(), ref=SUNDAY, gates=g)
        self.assertEqual(s["status"], "EVENT-PINNED")
        self.assertIsNone(s["pinned_price"])

    def test_pinned_never_goes_stale(self):
        s = engine.analyze("ADPORTS", precomputed(), ref=SUNDAY, entry={"offer_price": 6.25})
        p = dict(s, stale_runs=50, bar_date="2026-12-03", session_date="2026-12-03")
        engine.resolve_states([p], [s])
        self.assertEqual(s["signal"], "EVENT-PINNED")


class TestCrossed(unittest.TestCase):
    def test_newest_cross_wins(self):
        zero = [0.0] * 6
        # bearish at index 4 then bullish at index 5: newest is bullish
        self.assertEqual(engine.crossed([5, 4, 3, 1, -1, 1], zero), "bullish")
        self.assertEqual(engine.crossed([-5, -4, -3, -1, 1, -1], zero), "bearish")
        self.assertEqual(engine.crossed([5, 4, 3, 2, 1, 1], zero), None)
        self.assertEqual(engine.crossed([1, 2, -1, -2, -3, -4], zero), None)  # outside the window


class TestSessions(unittest.TestCase):
    def test_precomputed_rating_held_intraday(self):
        a = precomputed(s20=9.8, s50=9.5)                          # computed 40 -> BUY
        bar_date = engine.last_session_date("stock", MONDAY_LIVE).isoformat()
        self.assertEqual(bar_date, "2026-12-04")
        prev = {"signal": "SELL", "score": -30, "bar_date": bar_date, "stretch_points": 0}
        s = engine.analyze("ALDAR", a, ref=MONDAY_LIVE, prev=prev)
        self.assertEqual((s["signal"], s["score"]), ("SELL", -30))
        self.assertEqual((s["signal_live"], s["score_live"]), ("BUY", 40))
        prev["bar_date"] = "2026-12-03"                            # a new session completed since
        s = engine.analyze("ALDAR", a, ref=MONDAY_LIVE, prev=prev)
        self.assertEqual((s["signal"], s["score"]), ("BUY", 40))
        s = engine.analyze("ALDAR", a, ref=SUNDAY, prev=dict(prev, bar_date="2026-12-04"))
        self.assertEqual(s["signal"], "BUY")                       # market closed: settled reading

    def test_precomputed_prev_close_from_store_bars(self):
        # integration: fetch_data serves uae_bars.json on scanner names too; the
        # settled bar of the last completed session is the stop-trigger close
        a = precomputed(last=10.0)
        a["bars"] = [dict(b, settled=True, src="tradingview")
                     for b in uae_bars([9.6, 9.7, 9.8], date(2026, 12, 4))]
        a["bars"].append({"t": int(utc(2026, 12, 7, 6).timestamp()), "o": 9.9, "h": 10.1,
                          "l": 9.85, "c": 10.0, "v": 1e5, "settled": False, "src": "tradingview"})
        s = engine.analyze("ALDAR", a, ref=MONDAY_LIVE)
        self.assertEqual(s["bar_date"], "2026-12-04")
        self.assertEqual(s["prev_close"], 9.8)
        a["bars"] = a["bars"][:2] + a["bars"][3:]                 # store gap on the 4th
        self.assertIsNone(engine.analyze("ALDAR", a, ref=MONDAY_LIVE)["prev_close"])
        self.assertIsNone(engine.analyze("ALDAR", precomputed(), ref=MONDAY_LIVE)["prev_close"])

    def test_stale_counts_sessions_not_runs(self):
        a = precomputed()
        s1 = engine.analyze("ALDAR", a, ref=MONDAY_LIVE)
        p = dict(s1, stale_runs=4)
        s2 = engine.analyze("ALDAR", a, ref=MONDAY_LIVE + timedelta(hours=1))   # same session
        engine.resolve_states([p], [s2])
        self.assertEqual(s2["stale_runs"], 4)
        s3 = engine.analyze("ALDAR", a, ref=MONDAY_LIVE + timedelta(days=1))    # next session
        engine.resolve_states([p], [s3])
        self.assertEqual(s3["stale_runs"], 5)
        s4 = engine.analyze("ALDAR", a, ref=MONDAY_LIVE + timedelta(days=1))
        engine.resolve_states([dict(p, stale_runs=9)], [s4])
        self.assertEqual(s4["signal"], "STALE DATA")
        self.assertFalse(s4["buy_allowed"])
        self.assertEqual(s4["status"], "INSUFFICIENT DATA")

    def test_band_sessions_and_prev_band(self):
        a = precomputed(s20=9.8, s50=9.5)
        s1 = engine.analyze("X", a, ref=SUNDAY)
        engine.resolve_states([], [s1])
        self.assertEqual(s1["band_sessions"], 1)
        s2 = engine.analyze("X", a, ref=SUNDAY + timedelta(hours=2), prev=s1)  # same session
        engine.resolve_states([s1], [s2])
        self.assertEqual(s2["band_sessions"], 1)
        s3 = engine.analyze("X", a, ref=SUNDAY + timedelta(days=2), prev=s2)   # Tuesday: Monday done
        engine.resolve_states([s2], [s3])
        self.assertEqual(s3["band_sessions"], 2)
        self.assertEqual(s3["prev_band"], "BUY")


class TestAlerts(unittest.TestCase):
    def test_hairline_band_change_is_info(self):
        p = {"ticker": "BNB", "kind": "crypto", "currency": "USD", "signal": "BUY", "score": 35,
             "core_score": 35, "last": 100.2, "bar_close": 100.2, "sma50": 100.0, "rsi": 50,
             "change24h_pct": 0.1, "stretch_points": 0, "prev_band": "BUY"}
        s = dict(p, signal="HOLD", score=-15, core_score=-15, last=99.86, bar_close=99.86)
        al = [x for x in engine.diff_alerts([p], [s]) if x["type"] == "signal_change"]
        self.assertEqual(len(al), 1)
        self.assertEqual(al[0]["severity"], "info")
        self.assertIn("HAIRLINE", al[0]["msg"])
        s = dict(s, last=95.0, bar_close=95.0, signal="SELL", score=-25, core_score=-25)
        al = [x for x in engine.diff_alerts([p], [s]) if x["type"] == "signal_change"]
        self.assertEqual(al[0]["severity"], "actionable")

    def test_legacy_prev_is_info(self):
        p = {"ticker": "T", "kind": "crypto", "currency": "USD", "signal": "SELL", "score": -45,
             "core_score": -65, "last": 1.0, "sma50": 2.0, "rsi": 25, "change24h_pct": 0.1}
        s = dict(p, signal="STRONG SELL", score=-75, core_score=-75, stretch_points=20)
        al = [x for x in engine.diff_alerts([p], [s]) if x["type"] == "signal_change"]
        self.assertEqual(al[0]["severity"], "info")

    def test_gate_and_data_health_alerts(self):
        g = {"id": "fomc", "gate": "block_new_buys", "title": "FOMC"}
        sigs = [{"ticker": "A", "gates": [g]}, {"ticker": "B", "gates": [g]}]
        al = engine.gate_alerts([{"ticker": "A", "gates": []}], sigs)
        self.assertEqual(len(al), 1)
        self.assertEqual(al[0]["type"], "event_gate")
        self.assertEqual(al[0]["severity"], "info")
        self.assertEqual(engine.gate_alerts(sigs, sigs), [])
        dh = {"EAND": {"consecutive_failures": 57, "last_ok_utc": "2026-10-14T07:10:00+00:00",
                       "last_error": "not found"}, "FAB": {"consecutive_failures": 1}}
        al = engine.data_health_alerts(dh)
        self.assertEqual([(a["ticker"], a["type"], a["severity"]) for a in al],
                         [("EAND", "data_health", "info")])


@unittest.skipUnless(SNAPSHOT.exists(), "no data/snapshot.json")
class TestRealSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(SNAPSHOT) as f:
            cls.snap = json.load(f)
        cls.ref = engine.snapshot_ref_time(cls.snap)

    def asset(self, t):
        a = self.snap["assets"].get(t)
        if not a:
            self.skipTest(f"{t} not in snapshot")
        return a

    def test_eth_scores_from_completed_bars(self):
        a = self.asset("ETHUSDT")
        with Recorder() as r:
            s = engine.analyze("ETHUSDT", a, ref=self.ref)
        n = len(engine.clean_bars(a["bars"], "crypto"))
        self.assertLessEqual(max(r.lengths), n)                    # never n + 1 (duplicate)
        last_day = engine.bar_day(a["bars"][-1], timezone.utc)
        if last_day == self.ref.date():
            self.assertLess(s["bar_date"], self.ref.date().isoformat())
            self.assertEqual(min(r.lengths), n - 1)

    def test_dib_stop_within_3_atr(self):
        s = engine.analyze("DIB", self.asset("DIB"), ref=self.ref)
        if s["stop_suggest"] is None:
            self.skipTest("DIB not rated")
        self.assertGreaterEqual(s["stop_suggest"], s["last"] - 3 * s["atr14"] - 1e-9)
        self.assertLessEqual(s["stop_suggest"], s["last"] - s["atr14"] + 1e-9)
        self.assertAlmostEqual(s["rr"], round((s["target1"] - s["last"]) / (s["last"] - s["stop_suggest"]), 2))

    def test_adports_event_pinned(self):
        s = engine.analyze("ADPORTS", self.asset("ADPORTS"), ref=self.ref,
                           entry={"ticker": "ADPORTS", "offer_price": 6.25})
        self.assertEqual(s["status"], "EVENT-PINNED")
        self.assertIsNone(s["stop_suggest"])

    def test_every_asset_has_contract_keys(self):
        keys = ("bar_date", "signal_live", "score_live", "status", "entry_hint", "rr", "buy_allowed",
                "gates", "score_ctx", "ctx_items", "stretch_points", "band_sessions",
                "score", "core_score", "stop_suggest", "target1", "target2", "prev_close")
        for t, a in self.snap["assets"].items():
            s = engine.analyze(t, a, ref=self.ref)
            for k in keys:
                self.assertIn(k, s, f"{t} lacks {k}")
            self.assertIn(s["status"], ("RATED", "EVENT-PINNED", "INSUFFICIENT DATA"))
            self.assertIn(s["entry_hint"], ("pullback in uptrend", "extended - wait",
                                            "oversold - downtrend", "neutral"))
            self.assertEqual(s["score"], s["core_score"])
            self.assertIsInstance(s["score"], int)


if __name__ == "__main__":
    unittest.main(verbosity=2)

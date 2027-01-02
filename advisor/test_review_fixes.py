#!/usr/bin/env python3
"""Regression tests for the fixes made after the 2026-12-07 code review:
draft bars never act as a daily close, venue alerts veto crypto buys, nominal
reward/risk is labelled, the eval verdict only judges the current engine and
needs selection (not just market timing), forecast lines survive a conflicted
rebase, homepage 'sources' cannot mark a context item verified, and the
sentinel's all-clear needs two checks like its alert.

    python3 -m unittest advisor/test_review_fixes.py
"""
import json
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine  # noqa: E402
import evaluate  # noqa: E402
import ledger  # noqa: E402
import overlays  # noqa: E402
import sentinel  # noqa: E402
import uae_store  # noqa: E402
import news  # noqa: E402

DUBAI = timezone(timedelta(hours=4))


def _ts(d, hour=0):
    return int(datetime(d.year, d.month, d.day, hour, tzinfo=timezone.utc).timestamp())


class DraftBars(unittest.TestCase):
    def test_last_completed_close_skips_draft(self):
        now = datetime(2026, 12, 8, 7, 0, tzinfo=timezone.utc)
        bars = [{"t": _ts(date(2026, 12, 3)), "c": 9.0},
                {"t": _ts(date(2026, 12, 4)), "c": 10.5, "draft": True},
                {"t": _ts(date(2026, 12, 8)), "c": 9.2}]
        self.assertEqual(engine.last_completed_close(bars, now), 9.0)

    def test_session_stats_ignores_draft_prev(self):
        bars = [{"t": _ts(date(2026, 12, 3), 8), "c": 10.0, "settled": True},
                {"t": _ts(date(2026, 12, 4), 8), "c": 10.5, "settled": True, "draft": True},
                {"t": _ts(date(2026, 12, 7), 8), "c": 9.0, "settled": False}]
        st = uae_store.session_stats(bars, 9.0, session_date="2026-12-07")
        self.assertIsNone(st["change_pct"])
        # with TradingView's change column the change is measured honestly
        st = uae_store.session_stats(bars, 9.0, tv_change=-2.0, session_date="2026-12-07")
        self.assertEqual(st["basis"], "tradingview_change")
        self.assertAlmostEqual(st["change_pct"], -2.0, places=3)


class VenueVeto(unittest.TestCase):
    def sig(self, kind="crypto"):
        s = {"ticker": "SOLUSDT", "kind": kind, "status": "RATED", "signal": "BUY", "rr": 2.0,
             "gates": [], "reasons": []}
        s["buy_allowed"] = engine.buy_allowed(s)
        return s

    def test_alert_blocks_crypto_only(self):
        c, u = self.sig(), self.sig("uae_stock")
        self.assertTrue(c["buy_allowed"])
        engine.apply_venue_veto([c, u], {"status": "alert"})
        self.assertFalse(c["buy_allowed"])
        self.assertEqual(c["gates"][-1]["gate"], "block_new_buys")
        self.assertTrue(u["buy_allowed"])
        engine.apply_venue_veto([c], {"status": "alert"})          # idempotent
        self.assertEqual(sum(g["id"] == "venue-alert" for g in c["gates"]), 1)

    def test_warn_does_not_block(self):
        c = self.sig()
        engine.apply_venue_veto([c], {"status": "warn"})
        self.assertTrue(c["buy_allowed"])


class RRBasis(unittest.TestCase):
    def test_atr_cap_vs_level(self):
        stop, t1, _t2, rr = engine.trade_levels(100.0, 2.0, lo20=90.0, s50=95.0, hi20=99.0, hi52=99.5)
        self.assertEqual(engine.rr_basis({"target1": t1, "last": 100.0, "atr14": 2.0}), "atr_cap")
        self.assertAlmostEqual(rr, 1.5)
        stop, t1, _t2, rr = engine.trade_levels(100.0, 2.0, lo20=90.0, s50=95.0, hi20=104.0, hi52=110)
        self.assertEqual(engine.rr_basis({"target1": t1, "last": 100.0, "atr14": 2.0}), "level")


def _hist(ticker, d, band, last, run, kind="crypto", source="binance", score=50):
    return {"run_utc": run, "bar_date": d.isoformat(), "ticker": ticker, "kind": kind,
            "source": source, "last": str(last), "score": str(score), "signal": band, "status": "RATED"}


class EvalVerdict(unittest.TestCase):
    def test_dedupe_keeps_first_publication_after_bar(self):
        d = date(2026, 12, 4)  # Friday
        rows = [_hist("EMAAR", d, "BUY", 10.0, "2026-12-05T07:08:00Z", "uae_stock", "yahoo:EMAAR.AE"),
                _hist("EMAAR", d, "BUY", 10.0, "2026-12-06T07:08:00Z", "uae_stock", "yahoo:EMAAR.AE"),
                _hist("EMAAR", d, "BUY", 10.6, "2026-12-07T07:08:00Z", "uae_stock", "yahoo:EMAAR.AE")]
        kept = evaluate.dedupe(rows)
        self.assertEqual(kept[("EMAAR", d)]["run_utc"], "2026-12-05T07:08:00Z")
        # old-style rows (dated by run day) still keep the last run of the day
        rows = [_hist("BTC", d, "BUY", 1, "2026-12-04T01:00:00Z"),
                _hist("BTC", d, "SELL", 2, "2026-12-04T09:00:00Z")]
        self.assertEqual(evaluate.dedupe(rows)[("BTC", d)]["signal"], "SELL")

    def _rows(self, start, n_days, buy_edge, market_drift, run_offset_days=1):
        """Rated rows with fwd7 attached, as build_rows would return them."""
        out = []
        for i in range(n_days):
            d = start + timedelta(days=i)
            run = datetime(d.year, d.month, d.day, 7, tzinfo=timezone.utc) + timedelta(days=run_offset_days)
            for j, band in enumerate(("BUY", "BUY", "HOLD", "SELL", "SELL")):
                f = market_drift + (buy_edge if band == "BUY" else -buy_edge if band == "SELL" else 0)
                f += ((i * 7 + j * 3) % 5 - 2) * 0.01
                out.append({"ticker": f"T{j}", "date": d, "market": "crypto", "band": band,
                            "fwd7": f, "score": 0, "run": run})
        return out

    def test_old_engine_rows_never_validate(self):
        rows = self._rows(date(2026, 6, 1), 120, buy_edge=3.0, market_drift=0.0)
        v, basis = evaluate._verdict(rows, n_boot=200)
        self.assertEqual(v, "insufficient data")
        self.assertEqual(basis["rows"], 0)

    def test_selection_required(self):
        rows = self._rows(date(2026, 12, 8), 60, buy_edge=2.0, market_drift=0.0)
        v, basis = evaluate._verdict(rows, n_boot=200)
        self.assertEqual(v, "positive spread")
        self.assertGreater(basis["selection_ci90"][0], 0)
        # market timing only: BUY rows on up days, SELL rows on down days, no
        # difference between names on the same date
        timing = []
        for i in range(60):
            d = date(2026, 12, 8) + timedelta(days=i)
            run = datetime(d.year, d.month, d.day, 7, tzinfo=timezone.utc) + timedelta(days=1)
            up = i % 2 == 0
            for j in range(5):
                timing.append({"ticker": f"T{j}", "date": d, "market": "crypto",
                               "band": "BUY" if up else "SELL",
                               "fwd7": (3.0 if up else -3.0) + ((i + j) % 3 - 1) * 0.01,
                               "score": 0, "run": run})
        v, _ = evaluate._verdict(timing, n_boot=200)
        self.assertEqual(v, "timing only")


class ForecastMerge(unittest.TestCase):
    def test_merge_restores_missing_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            loc, rem = Path(tmp) / "local.jsonl", Path(tmp) / "remote.jsonl"
            loc.write_text(json.dumps({"id": "old1", "status": "resolved"}) + "\n"
                           + json.dumps({"id": "bl-1"}) + "\n")
            rem.write_text(json.dumps({"id": "old1", "status": "open"}) + "\n"
                           + json.dumps({"id": "ses-BTC-7d"}) + "\n")
            self.assertEqual(ledger.merge_missing_forecasts(str(loc), str(rem)), 1)
            ids = [o["id"] for o in ledger.load_forecasts(str(loc))]
            self.assertEqual(ids, ["old1", "bl-1", "ses-BTC-7d"])
            self.assertEqual(ledger.load_forecasts(str(loc))[0]["status"], "resolved")
            self.assertEqual(ledger.merge_missing_forecasts(str(loc), str(rem)), 0)


class ContextSources(unittest.TestCase):
    def item(self, sources):
        now = datetime(2026, 12, 7, 9, tzinfo=timezone.utc)
        return now, {"id": "x", "type": "corporate_action", "targets": ["FAB"], "direction": -1,
                     "magnitude": 2, "confidence": 0.8, "verified": True, "source_tier": "primary",
                     "sources": sources, "observed_at": "2026-12-07T08:00:00Z",
                     "expires_at": "2026-12-14T08:00:00Z", "half_life_days": 7}

    def test_homepages_downgrade_verified(self):
        now, it = self.item(["https://www.adx.ae", "https://www.anthropic.com/news"])
        ok, _ = overlays.validate_context_item(it, now)
        self.assertTrue(ok)
        self.assertFalse(it["verified"])

    def test_article_url_keeps_verified(self):
        now, it = self.item(["https://www.adx.ae", "https://www.thenationalnews.com/business/markets/"
                                                   "2026/12/07/fab-rights-issue/"])
        ok, _ = overlays.validate_context_item(it, now)
        self.assertTrue(ok)
        self.assertTrue(it["verified"])


class SentinelClear(unittest.TestCase):
    def test_all_clear_needs_two_checks(self):
        alerts = [{"type": "venue_health", "ticker": "BINANCE", "severity": "info", "msg": "back"}]
        prev = [{"utc": "x", "status": "alert"}, {"utc": "y", "status": "alert"}]
        self.assertEqual(sentinel.alerts_to_push(alerts, "ok", 0, prev_checks=prev), ([], "alert"))
        prev.append({"utc": "z", "status": "ok"})
        out, st = sentinel.alerts_to_push(alerts, "ok", 0, prev_checks=prev)
        self.assertEqual(st, "ok")
        self.assertEqual(out, alerts)


class NewsFalseFriends(unittest.TestCase):
    WL = {"uae_stocks": [{"ticker": "FAB", "name": "First Abu Dhabi Bank"}], "crypto": []}

    def test_noise_not_tagged(self):
        for t in ("Russia hits a school with a FAB-3000 aerial bomb", "Farnborough (FAB) (EGLF) statistics",
                  "2026 Acura ADX: Our Favorite Features", "What Does a 23% Production Rise Mean for ADX Energy (ASX:ADX)?",
                  "Dash forecast: bearish momentum with MACD and ADX"):
            tags, tickers = news.tag_item(t, self.WL)
            self.assertNotIn("uae_market", tags, t)
            self.assertEqual(tickers, [], t)

    def test_real_items_tagged(self):
        for t in ("FAB shareholders approve AED 15 bn rights issue", "First Abu Dhabi Bank opens new branch",
                  "ADX plans 24 hour trading in selected securities from '27"):
            self.assertIn("uae_market", news.tag_item(t, self.WL)[0], t)


class VenueGapSameMoment(unittest.TestCase):
    def test_prefers_synchronous_binance_quote(self):
        snap = {"assets": {"BTCUSDT": {"last": 47974.14, "source": "binance"}}}
        ext = {"feeds": {"usdt_usd_kraken": {"value": 0.99921, "ok": True},
                         "btc_usd_kraken": {"value": 48295.4, "ok": True},
                         "btc_usd_coinbase": {"value": 48336.58, "ok": True},
                         "btc_usdt_binance": {"value": 48330.0, "ok": True}}}
        v, _ = overlays.venue_health(snap, ext, {})
        self.assertEqual(v["btc_gap_basis"], "same-moment quotes")
        self.assertLess(abs(v["btc_gap_pct"]), 0.2)
        ext["feeds"]["btc_usdt_binance"]["ok"] = False      # falls back to the snapshot
        v, _ = overlays.venue_health(snap, ext, {})
        self.assertIn("timing", v["btc_gap_basis"])
        self.assertLess(v["btc_gap_pct"], -0.6)

    def test_parse_binance_price(self):
        import fetch_external
        self.assertEqual(fetch_external.parse_binance_price({"symbol": "BTCUSDT", "price": "47974.14"})["value"],
                         47974.14)
        with self.assertRaises(ValueError):
            fetch_external.parse_binance_price({"code": -1121})


class KnownIncidentFollowUps(unittest.TestCase):
    WL = {"uae_stocks": [], "crypto": [{"symbol": "BNBUSDT", "name": "BNB"}]}

    def test_follow_ups_are_not_incidents(self):
        for t in ("Binance locks down staff devices following $6.3B October hack",
                  "Binance Hacker Sells 17,321 Ethereum (ETH) Worth $24.8M in 24 Hours"):
            self.assertNotIn("venue", news.tag_item(t, self.WL)[0], t)

    def test_new_incidents_still_count(self):
        for t in ("Binance halts withdrawals again weeks after $6.3B hack",
                  "Binance suffers new hack, suspends withdrawals",
                  "Binance hacked: $200M drained from hot wallet",
                  "Binance patches notification leak that exposed users' live trades"):
            self.assertIn("venue", news.tag_item(t, self.WL)[0], t)


class RetrospectivesAndTokenNotices(unittest.TestCase):
    WL = {"uae_stocks": [], "crypto": []}

    def test_not_incidents(self):
        for t in ("Binance 2019 Hack: Former Employee Details Security Gaps",
                  "Binance Will Suspend MUUB Deposits, Withdrawals and Some Conversions"):
            self.assertNotIn("venue", news.tag_item(t, self.WL)[0], t)

    def test_still_incidents(self):
        for t in ("Binance will suspend USDT deposits and withdrawals on TRC20",
                  "Binance halts all withdrawals after new hack",
                  "Binance suspends withdrawals amid security incident"):
            self.assertIn("venue", news.tag_item(t, self.WL)[0], t)


class PostHackAndHackerMoves(unittest.TestCase):
    WL = {"uae_stocks": [], "crypto": []}

    def test_not_incidents(self):
        for t in ("Binance USDC Balance Reaches Post-Hack High as Flows Turn Positive",
                  "Wallet Linked to Binance Hack Sells Another $38 Million in Ether"):
            self.assertNotIn("venue", news.tag_item(t, self.WL)[0], t)

    def test_new_incident_wording_still_counts(self):
        for t in ("Binance suffers another hack, pauses withdrawals",
                  "Binance halts withdrawals again weeks after $6.3B hack"):
            self.assertIn("venue", news.tag_item(t, self.WL)[0], t)


class RecoveryStories(unittest.TestCase):
    """2026-12-22: two 'Arbitrum returns frozen hack funds to Binance' headlines
    in 6 h set venue_health to 'warn'."""
    WL = {"uae_stocks": [], "crypto": []}

    def test_recoveries_are_not_incidents(self):
        for t in ("Binance Recovers $20.51M in ETH and ARB Frozen by Arbitrum Following October Hack",
                  "Arbitrum Breaks Crypto\u2019s Core Rule Again to Recover Stolen Binance Funds",
                  "Arbitrum returns $20.51 million in frozen ETH and ARB to Binance after October hack",
                  "Binance Asks Optimism to Return 44.2M OP Frozen After Hack",
                  "Binance Recovers $20.51 Million Assets Frozen After October Hack",
                  "US moves to seize crypto stolen in Binance heist"):
            self.assertNotIn("venue", news.tag_item(t, self.WL)[0], t)

    def test_new_incident_or_halt_still_counts(self):
        for t in ("Binance hacked again, recovers part of the stolen funds",
                  "Binance suspends withdrawals while it works to recover stolen funds",
                  "Binance hit by new breach, vows to refund users",
                  "Binance freezes withdrawals again as it seeks to return funds",
                  "Binance halts withdrawals after exploit",
                  "Binance hot wallet drained in fresh exploit"):
            self.assertIn("venue", news.tag_item(t, self.WL)[0], t)


class WsjIntrusionCoverage(unittest.TestCase):
    """2026-12-27: two headlines on the WSJ report of old North Korean access to
    Binance staff computers set venue_health to 'warn'."""
    WL = {"uae_stocks": [], "crypto": []}

    def test_coverage_is_not_an_incident(self):
        for t in ("WSJ: North Korean Hackers Breached Binance Staff Computers",
                  "New Binance Hack Details: What the Exchange Didn\u2019t Say",
                  "Binance Employees Hacked Before the Big Heist, But by Which Team?",
                  "North Korean hackers accessed Binance employees' computers for a year, WSJ says"):
            self.assertNotIn("venue", news.tag_item(t, self.WL)[0], t)

    def test_real_new_incidents_still_count(self):
        for t in ("Binance hit by new hack, withdrawals paused",
                  "Binance halts withdrawals after hackers breach staff computers",
                  "Binance suffers fresh exploit as hot wallet is drained",
                  "Binance hacked again"):
            self.assertIn("venue", news.tag_item(t, self.WL)[0], t)


class WalletThirdPartyAndDeviceAdvisory(unittest.TestCase):
    """2027-01-02: the Relay exploit inside the self-custody Binance Wallet and
    Binance's iOS-update warning set venue_health to 'warn' for an exchange user."""
    WL = {"uae_stocks": [], "crypto": []}

    def test_adjacent_headlines_are_not_exchange_incidents(self):
        for t in ("Binance Wallet suspends crypto relay services after security incident",
                  "Binance Wallet suspends Relay after security incident",
                  "Binance Wallet suspends crucial service after third-party security incident",
                  "Binance Wallet and Relay Disagree on What Users Should Do After $10.9M Hack",
                  "Binance Warns iPhone, iPad Users to Update Over d0wnp0ur iOS Exploit",
                  "350 Million iPhones at Risk from Vulnerability: Binance Urges iOS Users to Update "
                  "as Hacker Attack Tool \"d0wnp0ur\" Takes Shape"):
            self.assertNotIn("venue", news.tag_item(t, self.WL)[0], t)

    def test_real_incidents_still_count(self):
        for t in ("Binance Wallet hacked, users' funds drained",
                  "Binance halts withdrawals after bridge partner exploit",
                  "Binance Wallet suffers new exploit as relay partner is drained",
                  "Binance hacked: exchange urges users to update passwords",
                  "Binance suspends withdrawals after security incident"):
            self.assertIn("venue", news.tag_item(t, self.WL)[0], t)


class PrevSessionByLocalDate(unittest.TestCase):
    def test_monday_bar_not_merged_away(self):
        import fetch_external as fe
        ts = lambda y, m, d, h, mi=0: int(datetime(y, m, d, h, mi, tzinfo=timezone.utc).timestamp())
        ser = [(ts(2026, 12, 11, 14, 30), 7066.17), (ts(2026, 12, 14, 21, 0), 6984.58),
               (ts(2026, 12, 15, 5, 0), 6893.46)]
        asof = ts(2026, 12, 15, 21, 34)
        self.assertAlmostEqual(fe.change_prev_session(ser, 6893.46, asof, gmtoffset=-18000), -1.305, places=2)
        dfm = [(ts(2026, 12, 14, 6), 7000.0), (ts(2026, 12, 15, 6), 6940.0), (ts(2026, 12, 16, 6), 6858.0)]
        self.assertAlmostEqual(fe.change_prev_session(dfm, 6858.0, ts(2026, 12, 16, 6, 54), gmtoffset=14400),
                               -1.182, places=2)


class BrentSettledBarsOnly(unittest.TestCase):
    """2026-12-22: BZ=F's live quote (88.53) sat on another contract than the
    settled bars (90.02 Dec 18, 90.61 Dec 21), so d1 read -2.3% on an up day."""

    def _payload(self, price, ptime, bars):
        return {"chart": {"result": [{"meta": {"regularMarketPrice": price, "regularMarketTime": ptime,
                                                "symbol": "BZ=F", "gmtoffset": -18000},
                                       "timestamp": [t for t, _ in bars],
                                       "indicators": {"quote": [{"close": [v for _, v in bars]}]}}]}}

    def test_brent_uses_last_settlement(self):
        import fetch_external as fe
        ts = lambda y, m, d, h, mi=0: int(datetime(y, m, d, h, mi, tzinfo=timezone.utc).timestamp())
        bars = [(ts(2026, 12, 17, 5), 89.66), (ts(2026, 12, 18, 5), 90.02), (ts(2026, 12, 21, 5), 90.61),
                (ts(2026, 12, 22, 5), 88.53)]
        orig = fe.get_json
        fe.get_json = lambda url: self._payload(88.53, ts(2026, 12, 22, 7, 11), bars)
        try:
            b = fe.fetch_yahoo("brent")["brent"]
            s = fe.fetch_yahoo("spx")["spx"]
        finally:
            fe.get_json = orig
        self.assertEqual(b["value"], 90.61)
        self.assertAlmostEqual(b["d1"], 0.655, places=2)
        self.assertEqual(b["asof"], "2026-12-21T05:00:00+00:00")
        self.assertIn("settlement", b["basis"])
        self.assertEqual(len(b["bars_tail"]), 3)
        # other Yahoo feeds keep the live quote
        self.assertEqual(s["value"], 88.53)
        self.assertNotIn("basis", s)

    def test_no_prior_bar_leaves_quote(self):
        import fetch_external as fe
        p = {"value": 88.5, "asof_ts": 1000, "series": [(990, 88.5)], "gmtoffset": 0}
        self.assertIs(fe.settled_view(p), p)


class DfmChangesFromTradingView(unittest.TestCase):
    """2026-12-18/20: Yahoo's short DFMGI.AE series left d1 empty, so it was filled
    from our own daily snapshots (intraday vs yesterday's run; 0.0 on weekends)."""

    def _run(self, yahoo_rec, tv):
        import fetch_external as fe
        orig_y, orig_tv = fe.fetch_yahoo, fe.fetch_tv_indices
        fe.fetch_yahoo = lambda name: {name: dict(yahoo_rec)}
        fe.fetch_tv_indices = lambda: tv
        try:
            return fe.fetch_uae_indices(0)
        finally:
            fe.fetch_yahoo, fe.fetch_tv_indices = orig_y, orig_tv

    def test_missing_yahoo_changes_come_from_tv_and_beat_history(self):
        import fetch_external as fe
        tv = {"DFM:DFMGI": {"value": 6863.3, "d1": -0.04, "d7": -0.5, "d30": 2.1},
              "ADX:FADGI": {"value": 10160.01, "d1": -0.676, "d7": -0.11, "d30": 3.98}}
        y = fe.record("dfmgi", 6863.3, source="yahoo", asof="2026-12-18T11:00:21+00:00", d1=None, d7=-0.24, d30=None)
        out = self._run(y, tv)
        d = out["dfmgi"]
        self.assertEqual((d["d1"], d["d7"], d["d30"]), (-0.04, -0.24, 2.1))
        self.assertEqual(d["d_from_tv"], ["d1", "d30"])
        # finalize() must not overwrite the TV-filled d1 with a weekend 0.0 from history
        hist = {"dfmgi": {"2026-12-19": 6863.3}}
        fe.finalize(out, hist, "2026-12-20")
        self.assertEqual(out["dfmgi"]["d1"], -0.04)
        self.assertNotIn("d1", out["dfmgi"].get("d_from_history", []))

    def test_yahoo_changes_kept_when_present(self):
        import fetch_external as fe
        tv = {"DFM:DFMGI": {"value": 6863.3, "d1": -0.04, "d7": -0.5, "d30": 2.1},
              "ADX:FADGI": ValueError("x")}
        y = fe.record("dfmgi", 6863.3, source="yahoo", asof="x", d1=0.3, d7=-0.24, d30=1.0)
        d = self._run(y, tv)["dfmgi"]
        self.assertEqual((d["d1"], d["d30"]), (0.3, 1.0))
        self.assertNotIn("d_from_tv", d)


if __name__ == "__main__":
    unittest.main(verbosity=1)

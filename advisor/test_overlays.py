#!/usr/bin/env python3
"""Unit tests for overlays.py and ledger.py (stdlib unittest).

    python advisor/test_overlays.py          # or: python -m unittest advisor/test_overlays.py

All fixtures are synthetic and written to temporary directories; the real
advisor/data files are only READ (the smoke tests skip when they are absent).
"""
import csv
import json
import math
import os
import random
import shutil
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402
import overlays  # noqa: E402

DAY = 86400
DUBAI = timezone(timedelta(hours=4))
NOW = datetime(2026, 12, 7, 8, 0, tzinfo=timezone.utc)   # Monday 12:00 Dubai


def utc(y, m, d, hh=0, mm=0, ss=0):
    return datetime(y, m, d, hh, mm, ss, tzinfo=timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def walk(n, start=100.0, drift=0.0005, vol=0.02, seed=1):
    rnd = random.Random(seed)
    out, px = [], start
    for _ in range(n):
        px *= math.exp(drift + vol * rnd.gauss(0, 1))
        out.append(round(px, 6))
    return out


def crypto_bars(closes, last_day):
    """Daily bars at 00:00 UTC, the last one dated `last_day`."""
    first = last_day - timedelta(days=len(closes) - 1)
    out = []
    for i, c in enumerate(closes):
        d = first + timedelta(days=i)
        t = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
        out.append({"t": t, "o": c, "h": c * 1.01, "l": c * 0.99, "c": c, "v": 1000.0})
    return out


def weekdays_back(last_day, n):
    """n Mon-Fri dates ending on (or before) last_day, ascending."""
    out, d = [], last_day
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def stock_bars(closes, last_day, settled=None):
    """Daily bars stamped 10:00 Dubai (06:00 UTC) on weekdays ending last_day."""
    days = weekdays_back(last_day, len(closes))
    out = []
    for d, c in zip(days, closes):
        t = int(datetime(d.year, d.month, d.day, 6, tzinfo=timezone.utc).timestamp())
        b = {"t": t, "o": c, "h": c * 1.01, "l": c * 0.99, "c": c, "v": 5000.0}
        if settled is not None:
            b["settled"] = settled
        out.append(b)
    return out


def crypto_asset(ticker, closes, last_day, source="binance"):
    return {"bars": crypto_bars(closes, last_day), "last": closes[-1], "kind": "crypto",
            "market": "BINANCE", "ticker": ticker, "currency": "USD", "source": source}


def stock_asset(ticker, closes, last_day, market="DFM"):
    return {"bars": stock_bars(closes, last_day), "last": closes[-1], "kind": "stock",
            "market": market, "ticker": ticker, "currency": "AED", "source": "yahoo:x"}


def feed(value=None, d1=None, d7=None, d30=None, ok=True):
    return {"value": value, "d1": d1, "d7": d7, "d30": d30, "unit": "", "label": None,
            "asof": None, "source": "test", "ok": ok, "error": None if ok else "boom"}


CRYPTO = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT",
          "AVAXUSDT", "ADAUSDT", "GRAMUSDT", "LTCUSDT"]
DFM = ["EMAAR", "EMIRATESNBD", "DIB", "SALIK", "DEWA", "TALABAT", "AIRARABIA", "EMAARDEV",
       "DU", "TECOM"]


def crypto_sigs(n_above, total=11):
    return [{"ticker": t, "kind": "crypto", "market": "BINANCE",
             "trend_state": "above" if i < n_above else "below"}
            for i, t in enumerate(CRYPTO[:total])]


def uae_sigs(n_above, total=10):
    return [{"ticker": t, "kind": "stock", "market": "DFM",
             "trend_state": "above" if i < n_above else "below"}
            for i, t in enumerate(DFM[:total])]


class TmpDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="test_overlays_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def write(self, name, obj):
        p = self.path(name)
        with open(p, "w", encoding="utf-8") as f:
            if isinstance(obj, str):
                f.write(obj)
            else:
                json.dump(obj, f, indent=1)
        return p


# =========================================================================== overlays

class LoadJsonTest(TmpDir):
    def test_defaults_and_valid(self):
        self.assertEqual(overlays.load_json(self.path("missing.json"), {"d": 1}), {"d": 1})
        self.assertEqual(overlays.load_json(self.write("empty.json", "  \n"), []), [])
        self.assertEqual(overlays.load_json(self.write("bad.json", "{not json"), None), None)
        self.assertEqual(overlays.load_json(self.write("ok.json", {"a": [1, 2]}), {}), {"a": [1, 2]})
        self.assertEqual(overlays.load_json(None, "x"), "x")


CALENDAR = {"schema": 1, "updated_utc": "2026-12-07T07:00:00Z", "events": [
    {"id": "fomc-2026-12-09", "type": "macro", "title": "FOMC decision", "targets": ["*"],
     "start_utc": "2026-12-09T19:00:00Z", "end_utc": None, "window_before_h": 60,
     "window_after_h": 24, "gate": "block_new_buys", "pinned_price": None, "source": "fed"},
    {"id": "deribit-expiry", "type": "options_expiry", "title": "Deribit quarterly expiry",
     "targets": ["crypto"], "start_utc": "2026-12-07T08:00:00Z", "end_utc": None,
     "window_before_h": 12, "window_after_h": 12, "gate": "info", "pinned_price": None,
     "source": "deribit"},
    {"id": "emaardev-offer", "type": "offer", "title": "EMAARDEV offer", "targets": ["EMAARDEV"],
     "start_utc": "2026-11-20T00:00:00Z", "end_utc": "2026-12-10T11:00:00Z",
     "window_before_h": 0, "window_after_h": 0, "gate": "not_rated", "pinned_price": 15.0,
     "source": "dfm"},
    {"id": "uae-geo", "type": "geopolitical", "title": "Gulf tanker incidents", "targets": ["uae"],
     "start_utc": "2026-12-05T00:00:00Z", "end_utc": "2026-12-08T00:00:00Z",
     "window_before_h": 0, "window_after_h": 24, "gate": "block_new_buys",
     "pinned_price": None, "source": "news"},
    {"id": "old-cpi", "type": "macro", "title": "CPI (past)", "targets": ["*"],
     "start_utc": "2026-11-12T13:30:00Z", "end_utc": None, "window_before_h": 24,
     "window_after_h": 6, "gate": "block_new_buys", "pinned_price": None, "source": "bls"},
    {"title": "no id", "start_utc": "2026-12-07T00:00:00Z", "targets": ["*"]},
    {"id": "bad-start", "start_utc": "next tuesday", "targets": ["*"]},
    "not an object",
]}

BTC_SIG = {"ticker": "BTCUSDT", "kind": "crypto", "market": "BINANCE"}
EMAARDEV_SIG = {"ticker": "EMAARDEV", "kind": "stock", "market": "DFM"}
FAB_SIG = {"ticker": "FAB", "kind": "stock", "market": "ADX"}


class CalendarTest(TmpDir):
    def test_load_calendar_filters_invalid(self):
        cal = overlays.load_calendar(self.write("calendar.json", CALENDAR))
        self.assertEqual([e["id"] for e in cal],
                         ["fomc-2026-12-09", "deribit-expiry", "emaardev-offer", "uae-geo", "old-cpi"])
        self.assertEqual(cal[2]["pinned_price"], 15.0)
        # bare list form, missing and broken files
        self.assertEqual(len(overlays.load_calendar(self.write("list.json", CALENDAR["events"]))), 5)
        self.assertEqual(overlays.load_calendar(self.path("nope.json")), [])
        self.assertEqual(overlays.load_calendar(self.write("bad.json", "[")), [])
        self.assertEqual(overlays.load_calendar(self.write("str.json", {"events": "x"})), [])

    def test_active_events_windows(self):
        cal = CALENDAR["events"]
        ids = lambda now: sorted(e["id"] for e in overlays.active_events(cal, now))  # noqa: E731
        # FOMC window opens 60h before 2026-12-09T19:00Z = 2026-12-07T07:00Z
        self.assertIn("fomc-2026-12-09", ids(NOW))
        self.assertNotIn("fomc-2026-12-09", ids(utc(2026, 12, 7, 6, 59)))
        self.assertIn("fomc-2026-12-09", ids(utc(2026, 12, 7, 7, 0)))           # inclusive
        self.assertIn("fomc-2026-12-09", ids(utc(2026, 12, 10, 19, 0)))         # start + 24h
        self.assertNotIn("fomc-2026-12-09", ids(utc(2026, 12, 10, 19, 1)))
        # end_utc + window_after_h
        self.assertIn("uae-geo", ids(utc(2026, 12, 8, 23, 59)))
        self.assertNotIn("uae-geo", ids(utc(2026, 12, 9, 0, 1)))
        self.assertNotIn("old-cpi", ids(NOW))
        self.assertEqual(ids(NOW), ["deribit-expiry", "emaardev-offer", "fomc-2026-12-09", "uae-geo"])
        # dict form and ISO-string now accepted; garbage tolerated
        self.assertEqual(len(overlays.active_events(CALENDAR, "2026-12-07T08:00:00Z")), 4)
        self.assertEqual(overlays.active_events(None, NOW), [])
        self.assertEqual(overlays.active_events([None, 3, {"id": "x"}], NOW), [])

    def test_event_gates_targets(self):
        cal = overlays.load_calendar(self.write("calendar.json", CALENDAR))
        g = overlays.event_gates(BTC_SIG, cal, NOW)
        self.assertEqual(sorted(x["id"] for x in g), ["deribit-expiry", "fomc-2026-12-09"])
        for x in g:
            self.assertEqual(set(x), {"id", "gate", "title"})
        g = overlays.event_gates(EMAARDEV_SIG, cal, NOW)
        self.assertEqual(sorted(x["id"] for x in g), ["emaardev-offer", "fomc-2026-12-09", "uae-geo"])
        self.assertEqual({x["id"]: x["gate"] for x in g}["emaardev-offer"], "not_rated")
        g = overlays.event_gates(FAB_SIG, cal, NOW)
        self.assertEqual(sorted(x["id"] for x in g), ["fomc-2026-12-09", "uae-geo"])
        # ticker match is case-insensitive; no match -> []
        ev = [{"id": "x", "start_utc": "2026-12-07T00:00:00Z", "window_after_h": 24,
               "targets": ["btcusdt"], "gate": "block_new_buys"}]
        self.assertEqual(len(overlays.event_gates(BTC_SIG, ev, NOW)), 1)
        self.assertEqual(overlays.event_gates(FAB_SIG, ev, NOW), [])
        self.assertEqual(overlays.event_gates(None, ev, NOW), [])
        self.assertEqual(overlays.event_gates(BTC_SIG, None, NOW), [])

    def test_gate_normalisation(self):
        ev = lambda g: {"id": "x", "start_utc": "2026-12-07T00:00:00Z",  # noqa: E731
                        "window_after_h": 24, "targets": ["*"], "gate": g}
        cases = {"block_new_buys": "block_new_buys", "Not-Rated": "not_rated", None: "info",
                 "": "info", "info": "info", "venue_freeze": "block_new_buys",
                 "typo_gate": "block_new_buys"}
        for raw, want in cases.items():
            self.assertEqual(overlays.event_gates(BTC_SIG, [ev(raw)], NOW)[0]["gate"], want, raw)
        self.assertEqual(overlays.load_calendar(self.write("c.json", [ev("typo_gate")]))[0]["gate_raw"],
                         "typo_gate")

    def test_pinned_price(self):
        cal = overlays.load_calendar(self.write("calendar.json", CALENDAR))
        self.assertEqual(overlays.pinned_price(EMAARDEV_SIG, cal, NOW), 15.0)
        self.assertIsNone(overlays.pinned_price(BTC_SIG, cal, NOW))
        self.assertIsNone(overlays.pinned_price(EMAARDEV_SIG, cal, utc(2026, 12, 11)))


def ctx_item(**kw):
    it = {"id": "fab-rights", "scope": "asset", "targets": ["FAB"], "type": "corporate_action",
          "direction": -1, "magnitude": 2, "confidence": 0.7, "verified": True,
          "source_tier": "primary", "sources": ["https://www.adx.ae/x"],
          "observed_at": "2026-12-06T00:00:00Z", "expires_at": "2026-12-15T00:00:00Z",
          "half_life_days": 5, "mechanism": "rights issue dilution not yet priced"}
    it.update(kw)
    return it


class ContextTest(TmpDir):
    def doc(self, items, generated="2026-12-07T06:00:00Z"):
        return {"schema": 1, "generated_at_utc": generated, "items": items}

    def test_load_context_validation(self):
        items = [
            ctx_item(),
            ctx_item(id="pa", type="price_action"),
            ctx_item(id="nosrc", sources=[]),
            ctx_item(id="nosrc2", sources=None),
            ctx_item(id="advdata", sources=["advisor data"]),
            ctx_item(id="noexp", expires_at=None),
            ctx_item(id="toolong", expires_at="2026-12-20T00:00:01Z"),   # > observed + 14d
            ctx_item(id="expired", observed_at="2026-11-30T00:00:00Z",
                     expires_at="2026-12-07T07:59:00Z"),
            ctx_item(id="badtype", type="vibes"),
            ctx_item(id="badmag", magnitude=4),
            ctx_item(id="badconf", confidence=1.5),
            ctx_item(id="ok2", type="venue_incident", targets=["crypto"], scope="class",
                     sources="https://example.com/a", source_tier="tertiary", verified=False),
            "garbage",
        ]
        path = self.write("context_signals.json", self.doc(items))
        got, stale, gen = overlays.load_context(path, NOW)
        self.assertFalse(stale)
        self.assertEqual(gen, "2026-12-07T06:00:00Z")
        self.assertEqual([i["id"] for i in got], ["fab-rights", "ok2"])
        ok, why = overlays.validate_context_item(ctx_item(type="price_action"), NOW)
        self.assertFalse(ok)
        self.assertIn("price_action", why)

    def test_load_context_stale_and_missing(self):
        path = self.write("context_signals.json", self.doc([ctx_item()], "2026-12-05T19:59:00Z"))
        self.assertEqual(overlays.load_context(path, NOW), ([], True, "2026-12-05T19:59:00Z"))
        got, stale, _ = overlays.load_context(path, NOW, max_age_h=48)
        self.assertFalse(stale)
        self.assertEqual(len(got), 1)
        self.assertEqual(overlays.load_context(self.path("missing.json"), NOW), ([], True, None))
        nogen = self.write("nogen.json", {"items": [ctx_item()]})
        self.assertEqual(overlays.load_context(nogen, NOW)[:2], ([], True))
        self.assertEqual(overlays.load_context(self.write("bad.json", "{"), NOW), ([], True, None))

    @staticmethod
    def expected(it, now=NOW):
        obs = datetime.fromisoformat(it["observed_at"].replace("Z", "+00:00"))
        age = (now - obs).total_seconds() / DAY
        return (it["direction"] * {1: 5, 2: 10, 3: 15}[it["magnitude"]] * it["confidence"]
                * 0.5 ** (age / it["half_life_days"]) * (1.0 if it["verified"] else 0.5)
                * {"primary": 1.0, "secondary": 0.8, "tertiary": 0.4}[it["source_tier"]])

    def test_context_score_formula(self):
        it = ctx_item()
        sc, ids = overlays.context_score(FAB_SIG, [it], NOW)
        self.assertEqual(ids, ["fab-rights"])
        self.assertEqual(sc, round(self.expected(it)))
        self.assertEqual(sc, -6)          # -10 * 0.7 * 0.5 ** (1.333 / 5) = -5.82
        # unverified tertiary positive item on a class target
        it2 = ctx_item(id="c", targets=["uae"], direction=1, magnitude=3, confidence=1.0,
                       verified=False, source_tier="tertiary", observed_at=iso(NOW))
        sc, ids = overlays.context_score(FAB_SIG, [it, it2], NOW)
        self.assertEqual(ids, ["fab-rights", "c"])
        self.assertEqual(sc, round(self.expected(it) + self.expected(it2)))   # -5.82 + 3 = -2.82
        self.assertEqual(sc, -3)
        # not matching
        self.assertEqual(overlays.context_score(BTC_SIG, [it], NOW), (0, []))
        # direction 0 matches but adds nothing
        self.assertEqual(overlays.context_score(FAB_SIG, [ctx_item(direction=0)], NOW),
                         (0, ["fab-rights"]))

    def test_context_score_cap_and_garbage(self):
        big = [ctx_item(id=f"b{i}", direction=1, magnitude=3, confidence=1.0,
                        observed_at=iso(NOW)) for i in range(4)]
        self.assertEqual(overlays.context_score(FAB_SIG, big, NOW)[0], 15)
        neg = [dict(b, direction=-1) for b in big]
        self.assertEqual(overlays.context_score(FAB_SIG, neg, NOW)[0], -15)
        self.assertEqual(overlays.context_score(FAB_SIG, neg, NOW, cap=20)[0], -20)
        self.assertEqual(overlays.context_score(FAB_SIG, None, NOW), (0, []))
        self.assertEqual(overlays.context_score(FAB_SIG, ["x", {"targets": ["FAB"]}], NOW), (0, []))


class RegimeTest(unittest.TestCase):
    def ext(self, **feeds):
        return {"generated_at_utc": iso(NOW), "feeds": feeds}

    def ids(self, block):
        return [f["id"] for f in block["flags"]]

    def test_risk_off_by_breadth(self):
        r = overlays.regime_state(crypto_sigs(2) + uae_sigs(6), {}, self.ext(fng=feed(40)), {}, [], NOW)
        self.assertEqual(r["crypto"]["state"], "risk_off")
        self.assertIn("downtrend_breadth", self.ids(r["crypto"]))
        r = overlays.regime_state(crypto_sigs(3), {}, self.ext(fng=feed(40)), {}, [], NOW)
        self.assertNotIn("downtrend_breadth", self.ids(r["crypto"]))
        self.assertEqual(r["crypto"]["state"], "neutral")
        for f in r["crypto"]["flags"]:
            self.assertTrue({"id", "label", "detail"} <= set(f))

    def test_risk_on_and_neutral(self):
        calm = self.ext(fng=feed(55), btc_funding_okx=feed(0.0001), btc_oi_okx=feed(1e5, d7=3),
                        stablecoin_supply_usd=feed(3e11, d30=1.2), dxy=feed(99, d30=0.5), vix=feed(15))
        r = overlays.regime_state({"signals": crypto_sigs(8)}, {}, calm, {}, [], NOW)
        self.assertEqual(r["crypto"]["state"], "risk_on")
        self.assertEqual(r["crypto"]["flags"], [])
        self.assertEqual(r["crypto"]["breadth"], {"above_50d": 8, "total": 11})
        r = overlays.regime_state(crypto_sigs(7), {}, calm, {}, [], NOW)
        self.assertEqual(r["crypto"]["state"], "neutral")
        calm["feeds"]["vix"] = feed(26)
        r = overlays.regime_state(crypto_sigs(9), {}, calm, {}, [], NOW)
        self.assertEqual(self.ids(r["crypto"]), ["macro_risk_off"])
        self.assertEqual(r["crypto"]["state"], "neutral")

    def test_two_risk_flags_and_each_rule(self):
        e = self.ext(fng=feed(8), btc_funding_okx=feed(-0.0001), stablecoin_supply_usd=feed(1, d30=-0.4),
                     dxy=feed(104, d30=2.5))
        r = overlays.regime_state(crypto_sigs(5), {}, e, {}, [], NOW)
        ids = self.ids(r["crypto"])
        for fid in ("extreme_fear", "capitulation", "liquidity_drain", "macro_risk_off"):
            self.assertIn(fid, ids)
        self.assertEqual(r["crypto"]["state"], "risk_off")
        e = self.ext(fng=feed(85), btc_funding_okx=feed(0.0006), btc_oi_okx=feed(1, d7=25))
        ids = self.ids(overlays.regime_state(crypto_sigs(9), {}, e, {}, [], NOW)["crypto"])
        self.assertEqual(sorted(ids), ["euphoria", "leverage_buildup"])
        # funding hot but OI not -> no leverage flag; boundaries are strict
        e = self.ext(fng=feed(10), btc_funding_okx=feed(0.0005), btc_oi_okx=feed(1, d7=30))
        ids = self.ids(overlays.regime_state(crypto_sigs(9), {}, e, {}, [], NOW)["crypto"])
        self.assertEqual(ids, ["extreme_fear"])
        # feeds with ok=False are ignored
        e = self.ext(fng=feed(5, ok=False), vix=feed(40, ok=False))
        self.assertEqual(overlays.regime_state(crypto_sigs(9), {}, e, {}, [], NOW)["crypto"]["flags"], [])

    def test_event_window(self):
        cal = CALENDAR["events"]
        r = overlays.regime_state(crypto_sigs(9) + uae_sigs(9), {}, self.ext(), {}, cal, NOW)
        cf = {f["id"]: f for f in r["crypto"]["flags"]}
        self.assertIn("event_window", cf)
        self.assertIn("FOMC", cf["event_window"]["detail"])
        self.assertEqual(r["crypto"]["state"], "risk_on")    # event_window is context, not risk
        uf = {f["id"]: f for f in r["uae"]["flags"]}
        self.assertIn("event_window", uf)
        self.assertIn("Gulf tanker", uf["event_window"]["detail"])

    def test_uae_flags(self):
        news = {"items": [
            {"id": "a", "title": "Drone strike near Fujairah", "source": "google_news",
             "tags": ["gulf_security"], "published_utc": iso(NOW - timedelta(hours=3))},
            {"id": "b", "title": "Tanker attacked off Hormuz", "source": "google_news",
             "tags": ["gulf_security", "macro_event"], "published_utc": iso(NOW - timedelta(hours=40))},
            {"id": "c", "title": "Old", "source": "x", "tags": ["gulf_security"],
             "published_utc": iso(NOW - timedelta(hours=60))},
        ]}
        e = self.ext(brent=feed(80, d1=-6.2), dfmgi=feed(5000, d30=-6), fadgi=feed(9000, d30=-1))
        r = overlays.regime_state(uae_sigs(7), {}, e, news, [], NOW)
        ids = self.ids(r["uae"])
        self.assertEqual(sorted(ids), ["gulf_security", "index_downtrend", "oil_shock"])
        self.assertEqual(r["uae"]["state"], "risk_off")
        self.assertIn("DFM index", {f["id"]: f for f in r["uae"]["flags"]}["index_downtrend"]["detail"])
        # one recent headline is not enough; brent +4.9% is not a shock
        news["items"] = news["items"][:1]
        e = self.ext(brent=feed(80, d1=4.9))
        r = overlays.regime_state(uae_sigs(9), {}, e, news, [], NOW)
        self.assertEqual(r["uae"]["flags"], [])
        self.assertEqual(r["uae"]["state"], "risk_on")

    def test_garbage_inputs(self):
        r = overlays.regime_state(None, None, None, None, None, NOW)
        self.assertEqual(r["crypto"]["state"], "neutral")
        self.assertEqual(r["uae"]["state"], "neutral")
        r = overlays.regime_state([1, "x", {"kind": "crypto"}], "snap", {"feeds": "x"}, {"items": 5},
                                  {"events": None}, "not a date")
        self.assertIn(r["crypto"]["state"], ("risk_on", "neutral", "risk_off"))


def venue_snapshot(btc=50000.0, usdc=1.0001, fdusd=0.9999, source="binance", fails=0):
    return {"fetched_at_utc": iso(NOW),
            "assets": {"BTCUSDT": {"last": btc, "kind": "crypto", "source": source, "bars": []}},
            "pegs": {"USDCUSDT": usdc, "FDUSDUSDT": fdusd},
            "data_health": {"BTCUSDT": {"consecutive_failures": fails, "last_ok_utc": None,
                                        "last_error": None}}}


def venue_ext(usdt=1.0002, kraken=50020.0, coinbase=50010.0, cex_d1=-1.0):
    return {"feeds": {"usdt_usd_kraken": feed(usdt), "btc_usd_kraken": feed(kraken),
                      "btc_usd_coinbase": feed(coinbase),
                      "binance_cex_assets_usd": feed(1.2e11, d1=cex_d1, d7=-2)}}


class VenueHealthTest(TmpDir):
    KEYS = {"status", "usdt_usd_kraken", "usdc_usdt_binance", "btc_gap_pct",
            "binance_cex_assets_d1", "notes", "prev_status", "btc_gap_basis"}

    def vh(self, snap=None, ext=None, prev=None, news=None):
        return overlays.venue_health(snap if snap is not None else venue_snapshot(),
                                     ext if ext is not None else venue_ext(), prev, news=news, now=NOW)

    def test_ok(self):
        v, alerts = self.vh()
        self.assertEqual(set(v), self.KEYS)
        self.assertEqual(v["status"], "ok")
        self.assertEqual(alerts, [])
        self.assertEqual(v["usdt_usd_kraken"], 1.0002)
        self.assertEqual(v["usdc_usdt_binance"], 1.0001)
        self.assertEqual(v["binance_cex_assets_d1"], -1.0)
        # 50000 USDT * 1.0002 = 50010 USD vs Coinbase 50010 -> closest gap 0
        self.assertAlmostEqual(v["btc_gap_pct"], 0.0, places=3)

    def assert_alert(self, v, alerts, text):
        self.assertEqual(v["status"], "alert")
        self.assertEqual(len(alerts), 1)
        a = alerts[0]
        self.assertEqual((a["ticker"], a["severity"], a["type"]), ("BINANCE", "actionable", "venue_health"))
        self.assertIn(text, a["msg"])

    def test_alerts(self):
        self.assert_alert(*self.vh(ext=venue_ext(usdt=0.985)), "USDT/USD")
        self.assert_alert(*self.vh(snap=venue_snapshot(usdc=1.012)), "USDC/USDT")
        self.assert_alert(*self.vh(ext=venue_ext(kraken=49000, coinbase=49100)), "Binance BTC")
        self.assert_alert(*self.vh(ext=venue_ext(cex_d1=-12.5)), "CEX assets")
        v, _ = self.vh(ext=venue_ext(kraken=49000, coinbase=49100))
        self.assertGreater(v["btc_gap_pct"], 1.5)

    def test_warn(self):
        for kw in ({"usdt": 0.994}, {"cex_d1": -6.0}, {"kraken": 49500, "coinbase": 49550}):
            v, alerts = self.vh(ext=venue_ext(**kw))
            self.assertEqual(v["status"], "warn", kw)
            self.assertEqual([a["severity"] for a in alerts], ["info"])
        v, _ = self.vh(snap=venue_snapshot(usdc=0.9945))
        self.assertEqual(v["status"], "warn")

    def test_news_warn(self):
        items = [{"title": "Binance halts withdrawals", "source": "cointelegraph", "tags": ["venue"],
                  "published_utc": iso(NOW - timedelta(hours=1))},
                 {"title": "Binance outage", "source": "theblock", "tags": ["venue"],
                  "published_utc": iso(NOW - timedelta(hours=5))}]
        v, _ = self.vh(news={"items": items})
        self.assertEqual(v["status"], "warn")
        same = [dict(i, source="cointelegraph") for i in items]
        self.assertEqual(self.vh(news={"items": same})[0]["status"], "ok")
        old = [items[0], dict(items[1], published_utc=iso(NOW - timedelta(hours=7)))]
        self.assertEqual(self.vh(news={"items": old})[0]["status"], "ok")

    def test_unknown_and_sources(self):
        v, alerts = overlays.venue_health({"pegs": {"USDCUSDT": None}}, {}, None, news=None, now=NOW)
        self.assertEqual(v["status"], "unknown")
        self.assertEqual(alerts, [])
        v, _ = overlays.venue_health(None, None, None, news=None, now=NOW)
        self.assertEqual(v["status"], "unknown")
        self.assertEqual(set(v), self.KEYS)
        # a non-Binance fallback price must not produce a venue gap
        for src in ("kraken:XBTUSDT", "binance_us", "coingecko"):
            v, _ = self.vh(snap=venue_snapshot(btc=45000, source=src))
            self.assertIsNone(v["btc_gap_pct"], src)
            self.assertEqual(v["status"], "ok", src)
        v, _ = self.vh(snap=venue_snapshot(fails=3))
        self.assertTrue(any("failed 3 runs" in n for n in v["notes"]))

    def test_all_clear_and_contract_signature(self):
        v, alerts = self.vh(prev={"venue_health": {"status": "alert"}})
        self.assertEqual(v["status"], "ok")
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["severity"], "info")
        self.assertIn("back to normal", alerts[0]["msg"])
        # 3-argument contract call: news read from DATA_DIR/news.json
        old = overlays.DATA_DIR
        try:
            overlays.DATA_DIR = self.tmp
            self.write("news.json", {"items": [
                {"source": "a", "tags": ["venue"], "published_utc": iso(datetime.now(timezone.utc))},
                {"source": "b", "tags": ["venue"], "published_utc": iso(datetime.now(timezone.utc))}]})
            v, alerts = overlays.venue_health(venue_snapshot(), venue_ext(), None)
            self.assertEqual(v["status"], "warn")
        finally:
            overlays.DATA_DIR = old


# =========================================================================== ledger

SIG_ROWS = [
    {"ticker": "BTCUSDT", "bar_date": "2026-12-06", "kind": "crypto", "source": "binance",
     "last": 47807.59, "score": -25, "core_score": -25, "score_ctx": 0, "signal": "SELL",
     "signal_live": "SELL", "status": "RATED", "stale_runs": 0, "reasons": ["x"]},
    {"ticker": "EMAAR", "bar_date": "2026-12-05", "kind": "stock", "source": "yahoo:EMAAR.AE",
     "last": 14.04, "score": 10, "core_score": 10, "score_ctx": -3, "signal": "HOLD",
     "signal_live": "HOLD", "status": "RATED", "stale_runs": None, "buy_allowed": True},
]


class SignalsHistoryTest(TmpDir):
    def read(self, p):
        with open(p, encoding="utf-8", newline="") as f:
            return list(csv.reader(f))

    def test_create_and_append(self):
        p = self.path("sub/signals_history.csv")
        self.assertEqual(ledger.append_signals_history(SIG_ROWS, "2026-12-07T08:00:00+00:00", p), 2)
        self.assertEqual(ledger.append_signals_history({"signals": SIG_ROWS}, NOW + timedelta(hours=1), p), 2)
        rows = self.read(p)
        self.assertEqual(rows[0], ledger.HISTORY_HEADER)
        self.assertEqual(rows[0], ["run_utc", "bar_date", "ticker", "kind", "source", "last", "score",
                                   "core_score", "score_ctx", "signal", "signal_live", "status",
                                   "stale_runs"])
        self.assertEqual(len(rows), 5)
        d = dict(zip(rows[0], rows[1]))
        self.assertEqual(d["run_utc"], "2026-12-07T08:00:00+00:00")
        self.assertEqual(d["last"], "47807.59")
        self.assertEqual(d["score_ctx"], "0")
        self.assertEqual(dict(zip(rows[0], rows[2]))["stale_runs"], "")
        self.assertEqual(rows[3][0], "2026-12-07T09:00:00+00:00")

    def test_missing_newline_and_old_header(self):
        p = self.write("h.csv", ",".join(ledger.HISTORY_HEADER) + "\nX,2026-12-01,BTCUSDT")
        ledger.append_signals_history(SIG_ROWS[:1], NOW, p)
        rows = self.read(p)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[2][2], "BTCUSDT")
        old_hdr = ["run_utc", "ticker", "kind", "source", "last", "score", "core_score", "signal",
                   "stale_runs", "regime_crypto"]
        p = self.write("old.csv", ",".join(old_hdr) + "\n2026-11-01T00:00:00+00:00,BTCUSDT,crypto,"
                                                      "binance,1,2,2,HOLD,0,neutral\n")
        ledger.append_signals_history(SIG_ROWS, NOW, p)
        with open(p, encoding="utf-8", newline="") as f:
            got = list(csv.DictReader(f))
        self.assertEqual(len(got), 3)
        self.assertEqual(got[0]["regime_crypto"], "neutral")       # old column kept
        self.assertEqual(got[0]["bar_date"], "")
        self.assertEqual(got[2]["ticker"], "EMAAR")
        self.assertEqual(got[2]["score_ctx"], "-3")

    def test_empty_and_errors(self):
        p = self.path("e.csv")
        self.assertEqual(ledger.append_signals_history([], NOW, p), 0)
        self.assertFalse(os.path.exists(p))
        self.assertEqual(ledger.append_signals_history(None, NOW, p), 0)
        self.assertEqual(ledger.append_signals_history(SIG_ROWS, NOW, self.tmp), 0)  # a directory


def fc(**kw):
    base = {"id": "f1", "made_at": "2026-11-29T07:00:00+00:00", "target": "BTCUSDT",
            "horizon_days": 7, "event": "close_up", "level": None, "p": 0.6, "price_at": 100.0,
            "resolve_at": "2026-12-06T23:59:59+00:00", "source": "session", "drivers": [],
            "status": "open", "outcome": None, "resolved_at": None, "price_at_resolve": None}
    base.update(kw)
    return base


def write_jsonl(path, rows, extra_lines=()):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        for line in extra_lines:
            f.write(line + "\n")


class ResolveForecastsTest(TmpDir):
    def snapshot(self):
        # BTC closes: 2026-11-28 .. 2026-12-06 = 101..109; the 2026-12-07 bar is partial.
        closes = [100.0 + i for i in range(1, 10)] + [150.0]
        btc = crypto_asset("BTCUSDT", closes, date(2026, 12, 7))
        names = {}
        for k, t in enumerate(DFM[:4]):
            px = [10.0 * (k + 1)] * 30
            px[-1] = px[-2] * 1.1           # Friday 2026-12-04: every name +10%
            names[t] = stock_asset(t, px, date(2026, 12, 4))
        return {"fetched_at_utc": iso(NOW), "assets": dict(BTCUSDT=btc, **names)}

    def resolve(self, rows, now=NOW, extra_lines=(), snap=None):
        p = self.path("forecasts.jsonl")
        write_jsonl(p, rows, extra_lines)
        self.assertIsNone(ledger.resolve_forecasts(snap or self.snapshot(), p, now))
        with open(p, encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f if l.strip()]
        return lines, [json.loads(l) if l.startswith("{") and l.endswith("}") else None for l in lines]

    def test_close_events(self):
        rows = [fc(id="up"), fc(id="down", price_at=120.0),
                fc(id="above", event="close_above", level=108.5, p=0.3),
                fc(id="below", event="close_below", level=108.5, p=0.3),
                fc(id="future", resolve_at="2026-12-08T23:59:59+00:00"),
                fc(id="partial", resolve_at="2026-12-07T06:00:00+00:00"),   # 12-07 bar not completed
                fc(id="done", status="resolved", outcome=1, p=0.9)]
        lines, objs = self.resolve(rows, extra_lines=["not json at all"])
        by = {o["id"]: o for o in objs if o}
        self.assertEqual(by["up"]["status"], "resolved")
        self.assertEqual(by["up"]["outcome"], 1)
        self.assertEqual(by["up"]["price_at_resolve"], 109.0)
        self.assertEqual(by["up"]["resolved_at"], iso(NOW))
        self.assertEqual(by["down"]["outcome"], 0)
        self.assertEqual(by["above"]["outcome"], 1)
        self.assertEqual(by["below"]["outcome"], 0)
        for k in ("future", "partial"):
            self.assertEqual(by[k]["status"], "open", k)
            self.assertIsNone(by[k]["outcome"])
        self.assertEqual(by["done"], fc(id="done", status="resolved", outcome=1, p=0.9))
        self.assertEqual(lines[-1], "not json at all")       # kept verbatim
        self.assertEqual(len(lines), len(rows) + 1)

    def test_resolve_uses_close_on_or_before(self):
        # resolve date 2026-12-05 for a forecast whose horizon lands mid-history
        _, objs = self.resolve([fc(resolve_at="2026-12-05T12:00:00Z", price_at=108.0)])
        self.assertEqual(objs[0]["price_at_resolve"], 108.0)
        self.assertEqual(objs[0]["outcome"], 0)                  # 108 > 108 is False

    def test_bad_and_give_up(self):
        rows = [fc(id="bad", event="close_above", level=None),
                fc(id="nores", resolve_at=None, horizon_days=None),
                fc(id="gone", target="NOPEUSDT", resolve_at="2026-11-01T00:00:00Z"),
                fc(id="gone-recent", target="NOPEUSDT", resolve_at="2026-11-20T00:00:00Z")]
        _, objs = self.resolve(rows)
        by = {o["id"]: o for o in objs}
        for k in ("bad", "nores", "gone"):
            self.assertEqual(by[k]["status"], "resolved", k)
            self.assertIsNone(by[k]["outcome"], k)
            self.assertIn("unresolvable", by[k]["error"], k)
        self.assertEqual(by["gone-recent"]["status"], "open")
        # resolve_at derived from made_at + horizon when missing
        _, objs = self.resolve([fc(resolve_at=None, made_at="2026-11-28T12:00:00Z", horizon_days=7)])
        self.assertEqual(objs[0]["status"], "resolved")
        self.assertEqual(objs[0]["price_at_resolve"], 108.0)     # 2026-12-05 close

    def test_dfm_basket(self):
        rows = [fc(id="b-up", target="DFM_BASKET", price_at=50.0, made_at="2026-11-27T10:00:00Z",
                   resolve_at="2026-12-04T19:59:59Z", drivers=["asof_bar=2026-12-03"]),
                fc(id="b-above", target="DFM_BASKET", price_at=50.0, event="close_above", level=56.0,
                   made_at="2026-12-03T12:00:00Z", resolve_at="2026-12-04T19:59:59Z")]
        _, objs = self.resolve(rows)
        by = {o["id"]: o for o in objs}
        self.assertEqual(by["b-up"]["status"], "resolved")
        self.assertAlmostEqual(by["b-up"]["price_at_resolve"], 55.0, places=6)   # 50 * 1.1
        self.assertEqual(by["b-up"]["outcome"], 1)
        # made 12:00 UTC = 16:00 Dubai on 12-03 -> asof bar 12-03 -> ratio 1.1 -> 55 < 56
        self.assertAlmostEqual(by["b-above"]["price_at_resolve"], 55.0, places=6)
        self.assertEqual(by["b-above"]["outcome"], 0)

    def test_uae_unsettled_bar_not_used(self):
        snap = self.snapshot()
        # Monday 2026-12-07 bar exists but it is 12:00 Dubai: not completed yet.
        for t in DFM[:4]:
            bars = snap["assets"][t]["bars"]
            b = dict(bars[-1], t=bars[-1]["t"] + 3 * DAY, c=bars[-1]["c"] * 2)
            bars.append(b)
        rows = [fc(id="mon", target="EMAAR", price_at=10.0, resolve_at="2026-12-07T05:00:00Z")]
        _, objs = self.resolve(rows, snap=snap)
        self.assertEqual(objs[0]["status"], "open")
        # settled=True overrides the clock; after 15:15 Dubai it counts as well
        snap["assets"]["EMAAR"]["bars"][-1]["settled"] = True
        _, objs = self.resolve(rows, snap=snap)
        self.assertEqual(objs[0]["price_at_resolve"], 22.0)
        del snap["assets"]["EMAAR"]["bars"][-1]["settled"]
        late = utc(2026, 12, 7, 11, 20)
        snap["fetched_at_utc"] = iso(late)
        _, objs = self.resolve(rows, now=late, snap=snap)
        self.assertEqual(objs[0]["price_at_resolve"], 22.0)

    def test_placeholder_bars_dropped(self):
        a = stock_asset("EMAAR", [10.0] * 25 + [11.0], date(2026, 12, 4))
        ph = {"t": a["bars"][-1]["t"] - 7 * DAY, "o": 10.0, "h": 10.0, "l": 10.0, "c": 10.0, "v": 0.0}
        a["bars"] = sorted(a["bars"][:-1] + [ph, a["bars"][-1]], key=lambda b: b["t"])
        series = ledger._completed_series(a, NOW, crypto=False)
        self.assertEqual(len(series), 26)       # the traded bar beats a same-date placeholder
        a2 = stock_asset("EMAAR", [10.0, 10.0, 11.0], date(2026, 12, 4))
        a2["bars"][1].update(o=10.0, h=10.0, l=10.0, v=0.0)      # flat v=0 holiday print
        self.assertEqual([c for _, c in ledger._completed_series(a2, NOW, crypto=False)], [10.0, 11.0])
        a2["bars"][1].update(c=10.5, o=10.5, h=10.5, l=10.5)     # a real move with v=0 is kept
        self.assertEqual(len(ledger._completed_series(a2, NOW, crypto=False)), 3)
        # crypto is never filtered
        c = crypto_asset("BTCUSDT", [5.0, 5.0, 5.0], date(2026, 12, 6))
        for b in c["bars"]:
            b.update(o=5.0, h=5.0, l=5.0, v=0.0)
        self.assertEqual(len(ledger._completed_series(c, NOW, crypto=True)), 3)

    def test_missing_file(self):
        self.assertIsNone(ledger.resolve_forecasts({}, self.path("none.jsonl"), NOW))
        self.assertFalse(os.path.exists(self.path("none.jsonl")))
        self.assertIsNone(ledger.resolve_forecasts(None, None, None))


class ScoreForecastsTest(TmpDir):
    def test_brier_and_baselines(self):
        res = lambda **kw: fc(status="resolved", resolved_at=iso(NOW), **kw)  # noqa: E731
        rows = [
            res(id="s1", p=0.7, outcome=1, made_at="2026-11-01T07:00:00Z"),
            res(id="s2", p=0.4, outcome=1, made_at="2026-11-02T07:00:00Z"),
            res(id="s3", p=0.8, outcome=0, target="ETHUSDT", made_at="2026-11-01T07:00:00Z",
                event="close_above", level=100.0),                       # == close_up
            res(id="s4", p=0.2, outcome=0, event="close_below", level=90.0,
                made_at="2026-11-01T07:00:00Z"),                         # no baseline match
            res(id="c1", p=0.55, outcome=1, source="baseline_climatology", made_at="2026-11-01T00:10:00Z"),
            res(id="c2", p=0.52, outcome=1, source="baseline_climatology", made_at="2026-11-02T00:10:00Z"),
            res(id="c3", p=0.50, outcome=0, source="baseline_climatology", target="ETHUSDT",
                made_at="2026-11-01T00:10:00Z"),
            res(id="t1", p=0.45, outcome=1, source="baseline_trend", made_at="2026-11-01T00:10:00Z"),
            res(id="t9", p=0.45, outcome=1, source="baseline_trend", horizon_days=30,
                made_at="2026-11-02T00:10:00Z"),                          # other horizon
            fc(id="o1"), fc(id="o2", source="baseline_trend"),
            res(id="u1", p=0.5, outcome=None, error="unresolvable"),
            res(id="u2", p=0.5, outcome=True),                             # bool is not 0/1
        ]
        p = self.path("forecasts.jsonl")
        write_jsonl(p, rows, ["{broken"])
        s = ledger.score_forecasts(p)
        for k in ("open", "resolved", "brier", "brier_climatology", "brier_trend", "by_source"):
            self.assertIn(k, s)
        self.assertEqual(s["open"], 2)
        self.assertEqual(s["resolved"], 9)
        self.assertEqual(s["unscorable"], 2)
        sess = [(0.7, 1), (0.4, 1), (0.8, 0), (0.2, 0)]
        self.assertAlmostEqual(s["brier"], sum((a - b) ** 2 for a, b in sess) / 4, places=4)
        # climatology matches s1, s2, s3 (s4 is close_below)
        clim = [(0.55, 1), (0.52, 1), (0.50, 0)]
        self.assertAlmostEqual(s["brier_climatology"], sum((a - b) ** 2 for a, b in clim) / 3, places=4)
        self.assertEqual(s["matched"]["climatology"]["n"], 3)
        sm = [(0.7, 1), (0.4, 1), (0.8, 0)]
        self.assertAlmostEqual(s["matched"]["climatology"]["brier_session"],
                               sum((a - b) ** 2 for a, b in sm) / 3, places=4)
        # trend matches s1 only
        self.assertAlmostEqual(s["brier_trend"], (0.45 - 1) ** 2, places=4)
        self.assertEqual(s["matched"]["trend"]["n"], 1)
        self.assertEqual(s["by_source"]["session"]["n"], 4)
        self.assertEqual(s["by_source"]["baseline_climatology"]["n"], 3)
        self.assertEqual(s["by_source"]["baseline_trend"]["n"], 2)
        self.assertNotIn("reliability", s)
        json.dumps(s)

    def test_reliability_and_empty(self):
        rows = [fc(id=f"r{i}", p=(i % 10) / 10 + 0.05, outcome=i % 2, status="resolved")
                for i in range(20)]
        p = self.path("f.jsonl")
        write_jsonl(p, rows)
        s = ledger.score_forecasts(p)
        self.assertIn("reliability", s)
        self.assertEqual(sum(b["n"] for b in s["reliability"]), 20)
        self.assertEqual(s["reliability"][0]["bin"], "0.0-0.1")
        self.assertEqual(len(s["reliability"]), 10)
        empty = ledger.score_forecasts(self.path("missing.jsonl"))
        self.assertEqual((empty["open"], empty["resolved"], empty["brier"], empty["brier_climatology"],
                          empty["brier_trend"], empty["by_source"]), (0, 0, None, None, None, {}))


FC_KEYS = {"id", "made_at", "target", "horizon_days", "event", "level", "p", "price_at", "resolve_at",
           "source", "drivers", "status", "outcome", "resolved_at", "price_at_resolve"}


class BaselineForecastsTest(TmpDir):
    def snapshot(self, now=NOW, with_btc=True):
        last_crypto = (now.date() - timedelta(days=0))     # today's bar is partial
        assets = {}
        if with_btc:
            assets["BTCUSDT"] = crypto_asset("BTCUSDT", walk(400, 40000, seed=1), last_crypto)
        assets["ETHUSDT"] = crypto_asset("ETHUSDT", walk(400, 2000, seed=2), last_crypto)
        for k, t in enumerate(DFM):
            assets[t] = stock_asset(t, walk(220, 5 + k, vol=0.012, seed=10 + k), date(2026, 12, 4))
        assets["ALDAR"] = stock_asset("ALDAR", walk(60, 9, seed=99), date(2026, 12, 4), market="ADX")
        return {"fetched_at_utc": iso(now), "assets": assets}

    def test_rows_and_once_per_day(self):
        p = self.path("forecasts.jsonl")
        snap = self.snapshot()
        sigs = [{"ticker": "BTCUSDT", "signal": "SELL"}]
        added = ledger.add_baseline_forecasts(sigs, snap, p, NOW)
        self.assertEqual(len(added), 12)
        self.assertEqual(ledger.add_baseline_forecasts(sigs, snap, p, NOW + timedelta(hours=5)), [])
        objs = ledger.load_forecasts(p)
        self.assertEqual(len(objs), 12)
        self.assertEqual(len({o["id"] for o in objs}), 12)
        for o in objs:
            self.assertEqual(set(o), FC_KEYS)
            self.assertEqual((o["event"], o["status"]), ("close_up", "open"))
            self.assertIn(o["target"], ("BTCUSDT", "ETHUSDT", "DFM_BASKET"))
            self.assertIn(o["horizon_days"], (7, 30))
            self.assertIn(o["source"], ("baseline_climatology", "baseline_trend"))
            self.assertTrue(0 < o["p"] < 1)
            self.assertTrue(o["id"].endswith("-2026-12-07"))
        btc = {(o["source"], o["horizon_days"]): o for o in objs if o["target"] == "BTCUSDT"}
        c7 = btc[("baseline_climatology", 7)]
        # completed BTC bars end 2026-12-06; price_at is that close; resolves end of 12-13 UTC
        closes = [b["c"] for b in snap["assets"]["BTCUSDT"]["bars"][:-1]]
        self.assertEqual(c7["price_at"], closes[-1])
        self.assertEqual(c7["resolve_at"], "2026-12-13T23:59:59+00:00")
        self.assertIn("asof_bar=2026-12-06", c7["drivers"])
        ups = sum(1 for i in range(len(closes) - 7) if closes[i + 7] > closes[i])
        n = len(closes) - 7
        self.assertAlmostEqual(c7["p"], (ups + 1) / (n + 2), places=4)
        # trend: same share conditioned on above/below the 50-day
        sma = [sum(closes[i - 49:i + 1]) / 50 if i >= 49 else None for i in range(len(closes))]
        st = [None if s is None else c > s for c, s in zip(closes, sma)]
        cur = st[-1]
        idx = [i for i in range(len(closes) - 7) if st[i] is cur]
        ups_t = sum(1 for i in idx if closes[i + 7] > closes[i])
        self.assertAlmostEqual(btc[("baseline_trend", 7)]["p"], (ups_t + 1) / (len(idx) + 2), places=4)
        self.assertIn(f"state={'above' if cur else 'below'}_50d", btc[("baseline_trend", 7)]["drivers"])
        self.assertIn("signal=SELL", btc[("baseline_trend", 7)]["drivers"])
        bask = [o for o in objs if o["target"] == "DFM_BASKET"]
        self.assertTrue(all("asof_bar=2026-12-04" in o["drivers"] for o in bask))
        self.assertEqual(bask[0]["resolve_at"], "2026-12-11T19:59:59+00:00")   # end of day Dubai
        lvl, d = ledger.basket_level(snap, NOW)
        self.assertEqual(d, "2026-12-04")
        self.assertAlmostEqual(bask[0]["price_at"], lvl, places=4)

    def test_next_day_and_retry_missing_target(self):
        p = self.path("forecasts.jsonl")
        added = ledger.add_baseline_forecasts([], self.snapshot(with_btc=False), p, NOW)
        self.assertEqual(len(added), 8)
        added = ledger.add_baseline_forecasts([], self.snapshot(), p, NOW + timedelta(hours=1))
        self.assertEqual(sorted({o["target"] for o in added}), ["BTCUSDT"])
        self.assertEqual(len(added), 4)
        nxt = NOW + timedelta(days=1)
        self.assertEqual(len(ledger.add_baseline_forecasts([], self.snapshot(nxt), p, nxt)), 12)
        self.assertEqual(len(ledger.load_forecasts(p)), 24)

    def test_short_history_and_garbage(self):
        p = self.path("forecasts.jsonl")
        snap = {"assets": {"BTCUSDT": crypto_asset("BTCUSDT", walk(20), NOW.date())}}
        self.assertEqual(ledger.add_baseline_forecasts([], snap, p, NOW), [])
        self.assertEqual(ledger.add_baseline_forecasts(None, None, p, NOW), [])
        self.assertEqual(ledger.add_baseline_forecasts([], {}, None, NOW), [])

    def test_round_trip_resolution(self):
        """Baselines written today resolve from a later snapshot and score."""
        p = self.path("forecasts.jsonl")
        snap = self.snapshot()
        ledger.add_baseline_forecasts([], snap, p, NOW)
        later = NOW + timedelta(days=9)
        snap2 = self.snapshot(later)
        # extend the DFM names by 7 more sessions to 2026-12-15
        for t in DFM:
            snap2["assets"][t] = stock_asset(t, walk(227, 5 + DFM.index(t), vol=0.012,
                                                     seed=10 + DFM.index(t)), date(2026, 12, 15))
        ledger.resolve_forecasts(snap2, p, later)
        objs = ledger.load_forecasts(p)
        st = {(o["target"], o["horizon_days"]): o["status"] for o in objs}
        self.assertEqual(st[("BTCUSDT", 7)], "resolved")
        self.assertEqual(st[("DFM_BASKET", 7)], "resolved")
        self.assertEqual(st[("BTCUSDT", 30)], "open")
        for o in objs:
            if o["status"] == "resolved":
                self.assertIn(o["outcome"], (0, 1))
                self.assertIsNotNone(o["price_at_resolve"])
        s = ledger.score_forecasts(p)
        self.assertEqual(s["resolved"], 6)
        self.assertEqual(s["open"], 6)
        self.assertIsNone(s["brier"])                      # no session forecasts yet
        self.assertEqual(s["by_source"]["baseline_climatology"]["n"], 3)


# =========================================================================== smoke on real data

REAL_SNAPSHOT = HERE / "data" / "snapshot.json"
REAL_SIGNALS = HERE / "data" / "signals.json"


@unittest.skipUnless(REAL_SNAPSHOT.exists(), "no data/snapshot.json")
class RealDataSmokeTest(TmpDir):
    def test_real_snapshot(self):
        snap = overlays.load_json(str(REAL_SNAPSHOT), {})
        sigs = overlays.load_json(str(REAL_SIGNALS), {})
        now = datetime.now(timezone.utc)
        r = overlays.regime_state(sigs, snap, {}, {}, [], now)
        self.assertIn(r["crypto"]["state"], ("risk_on", "neutral", "risk_off"))
        v, alerts = overlays.venue_health(snap, {}, sigs, news=None, now=now)
        self.assertIn(v["status"], ("ok", "warn", "alert", "unknown"))
        p = self.path("forecasts.jsonl")
        added = ledger.add_baseline_forecasts(sigs, snap, p, now)
        for o in added:
            self.assertEqual(set(o), FC_KEYS)
            self.assertTrue(0 < o["p"] < 1)
        ledger.resolve_forecasts(snap, p, now)
        json.dumps(ledger.score_forecasts(p))
        h = self.path("signals_history.csv")
        n = ledger.append_signals_history(sigs, now, h)
        self.assertEqual(n, len(overlays._signals_list(sigs)))


if __name__ == "__main__":
    unittest.main(verbosity=1)

#!/usr/bin/env python3
"""Unit tests for fetch_external.py, news.py and notify.py (stdlib unittest).

    python advisor/test_external.py          # or: python -m unittest advisor/test_external.py

No network: every request goes through a fake that serves fixture payloads
(shapes from data/probe.json 'head' fields, completed by hand). Files are
written to temporary directories only.
"""
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_external as fx  # noqa: E402
import news  # noqa: E402
import notify  # noqa: E402

DAY = 86400
NOW = datetime(2026, 12, 7, 7, 50, tzinfo=timezone.utc)
NOW_TS = int(NOW.timestamp())
MIDNIGHT = int(datetime(2026, 12, 7, tzinfo=timezone.utc).timestamp())

WATCHLIST = json.loads((HERE / "watchlist.json").read_text(encoding="utf-8"))


# =========================================================================== fixtures

def fng_payload(n=31):
    rows = []
    for i in range(n):  # newest first
        rows.append({"value": str(6 + i), "value_classification": "Extreme Fear" if i < 5 else "Fear",
                     "timestamp": str(MIDNIGHT - i * DAY)})
    rows[0]["time_until_update"] = "58318"
    return {"name": "Fear and Greed Index", "data": rows, "metadata": {"error": None}}


def okx_funding_payload(rate="-0.0001138400092384"):
    return {"code": "0", "msg": "", "data": [{
        "formulaType": "withRate", "fundingRate": rate, "fundingTime": "1796630400000",
        "impactValue": "20000", "instId": "BTC-USDT-SWAP", "instType": "SWAP",
        "interestRate": "0.0001", "maxFundingRate": "0.00375", "method": "current_period",
        "minFundingRate": "-0.00375", "nextFundingRate": "", "nextFundingTime": "1796659200000",
        "ts": str((NOW_TS - 60) * 1000)}]}


def okx_funding_hist_payload(n=30):
    rows = []
    for i in range(n):  # newest first, every 8h
        t = (MIDNIGHT - i * 8 * 3600) * 1000
        rows.append({"fundingRate": "0.0001", "fundingTime": str(t), "instId": "BTC-USDT-SWAP",
                     "instType": "SWAP", "method": "current_period",
                     "realizedRate": str(0.0001 if i % 2 == 0 else 0.0003)})
    return {"code": "0", "msg": "", "data": rows}


def okx_oi_payload():
    return {"code": "0", "data": [{"instId": "BTC-USDT-SWAP", "instType": "SWAP",
                                   "oi": "3398955.75000001088", "oiCcy": "33989.5575000001088",
                                   "oiUsd": "1624588682.96025520028096", "ts": str(NOW_TS * 1000)}],
            "msg": ""}


def okx_oi_hist_payload(n=40, coins=True):
    rows = []
    for i in range(n):  # newest first
        t = str((MIDNIGHT - i * DAY) * 1000)
        v = 33989.5575 / (1 + 0.01 * i)  # OI grew ~1% a day into today
        if coins:
            rows.append([t, str(v * 100), str(v), str(v * 47000)])
        else:
            rows.append([t, str(v * 47000), "123456789"])
    return {"code": "0", "data": rows, "msg": ""}


def llama_stable_payload(n=40):
    out = []
    for i in range(n):  # oldest first
        t = MIDNIGHT - (n - 1 - i) * DAY
        out.append({"date": str(t), "totalCirculating": {"peggedUSD": 1e11 + i * 1e9},
                    "totalCirculatingUSD": {"peggedUSD": 1e11 + i * 1e9, "peggedEUR": 5e8}})
    return out


def llama_cex_payload(n=10):
    tvl = [{"date": MIDNIGHT - (n - 1 - i) * DAY, "totalLiquidityUSD": 150e9 - i * 1e9}
           for i in range(n)]
    tvl.append({"date": NOW_TS - 1800, "totalLiquidityUSD": 140e9})  # live hourly point
    return {"id": "2269", "name": "Binance CEX", "symbol": "BNB", "tvl": tvl,
            "currentChainTvls": {"Ethereum": 60e9, "Bitcoin": 70e9, "Tron": 10e9,
                                 "Ethereum-borrowed": 1e9, "staking": 2e9},
            "chainTvls": {}}


def kraken_payload(pair, price):
    return {"error": [], "result": {pair: {
        "a": [str(price), "1", "1.000"], "b": [str(price), "1", "1.000"],
        "c": [str(price), "0.00025000"], "v": ["1", "2"], "p": ["1", "2"], "t": [1, 2],
        "l": ["1", "2"], "h": ["1", "2"], "o": str(price)}}}


def coinbase_payload():
    return {"ask": "47777.41", "bid": "47777.4", "volume": "31720.19", "trade_id": 1173101326,
            "price": "47777.35", "size": "0.00021039", "time": "2026-12-07T07:48:01.310144948Z"}


def yahoo_payload(symbol="DX-Y.NYB", n=60, start=100.0, step=0.5, scale=1.0, live_dup=False,
                  gmtoffset=-18000):
    """Business-day bars at 14:30 UTC; the last bar is 'today' (Mon Dec 7)."""
    ts, closes = [], []
    d = datetime(2026, 12, 7, 14, 30, tzinfo=timezone.utc)
    days = []
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    days.reverse()
    for i, day in enumerate(days):
        ts.append(int(day.timestamp()))
        closes.append((start + i * step) * scale)
    closes[3] = None  # a hole Yahoo sometimes leaves
    meta = {"currency": "USD", "symbol": symbol, "exchangeName": "NYB", "instrumentType": "INDEX",
            "regularMarketTime": ts[-1] + 3600, "gmtoffset": gmtoffset,
            "regularMarketPrice": closes[-1], "chartPreviousClose": start}
    if live_dup:  # a second bar for the same session, stamped at the live tick
        ts.append(ts[-1] + 3600)
        closes.append(closes[-1])
    return {"chart": {"result": [{"meta": meta, "timestamp": ts,
                                  "indicators": {"quote": [{"close": closes, "open": closes}]}}],
                      "error": None}}


def tv_payload(cols=fx.TV_COLS):
    full = {"DFM:DFMGI": ["DFMGI", 6750.77, -0.1315, 1.2, -3.4],
            "ADX:FADGI": ["FADGI", 10186.76, 0.5319, -0.8, 2.25]}
    return {"totalCount": 2, "data": [{"s": s, "d": v[: len(cols)]} for s, v in full.items()]}


def coingecko_payload():
    return {"data": {"active_cryptocurrencies": 21012, "markets": 1526,
                     "total_market_cap": {"btc": 36351469.55},
                     "market_cap_percentage": {"btc": 57.123, "eth": 10.2},
                     "updated_at": NOW_TS - 120}}


FRED_CSV = ("observation_date,DFII10\n2026-11-30,1.85\n2026-12-01,1.80\n2026-12-02,\n"
            "2026-12-03,1.90\n2026-12-04,.\n")

FARSIDE_HTML = """
<html><body><table class="etf">
<thead>
<tr><th></th><th>Blackrock</th><th>Fidelity</th><th>Grayscale</th><th></th></tr>
<tr><th><span class="tabletext">Fee</span></th><th>0.25%</th><th>0.25%</th><th>1.50%</th><th></th></tr>
<tr><th></th><th>IBIT</th><th>FBTC</th><th>GBTC</th><th>Total</th></tr>
</thead>
<tbody>
<tr><td><span class="tabletext">01 Dec 2026</span></td><td>120.5</td><td>(10.0)</td><td>-</td><td>110.5</td></tr>
<tr><td><span class="tabletext">02 Dec 2026</span></td><td>(300.0)</td><td>(12.3)</td><td>(5.0)</td><td><span class="redFont">(317.3)</span></td></tr>
<tr><td><span class="tabletext">03 Dec 2026</span></td><td>1,234.0</td><td>0.0</td><td>-</td><td>1,234.0</td></tr>
<tr><td><span class="tabletext">04 Dec 2026</span></td><td>(45.6)</td><td>0.0</td><td>-</td><td>(45.6)</td></tr>
<tr><td><span class="tabletext">07 Dec 2026</span></td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
<tr><td>Total</td><td>9,999.0</td><td>888.0</td><td>-</td><td>10,887.0</td></tr>
<tr><td>Average</td><td>12.0</td><td>3.0</td><td>-</td><td>15.0</td></tr>
<tr><td>Maximum</td><td>1,234.0</td><td>3.0</td><td>-</td><td>1,234.0</td></tr>
</tbody></table></body></html>
"""


def fake_external_net(fail=()):
    """http_get replacement serving fixture payloads by URL."""
    def body(obj):
        return obj.encode("utf-8") if isinstance(obj, str) else json.dumps(obj).encode("utf-8")

    def get(url, timeout=None, headers=None, data=None, retries=None):
        for f in fail:
            if f in url:
                raise RuntimeError("URLError: simulated outage")
        if "alternative.me" in url:
            return body(fng_payload())
        if "funding-rate-history" in url:
            return body(okx_funding_hist_payload())
        if "funding-rate" in url:
            return body(okx_funding_payload("0.0002" if "ETH" in url else "-0.0001138400092384"))
        if "open-interest-history" in url:
            return body(okx_oi_hist_payload(coins=True))
        if "open-interest-volume" in url:
            return body(okx_oi_hist_payload(coins=False))
        if "public/open-interest" in url:
            return body(okx_oi_payload())
        if "stablecoincharts" in url:
            return body(llama_stable_payload())
        if "binance-cex" in url:
            return body(llama_cex_payload())
        if "kraken" in url:
            return body(kraken_payload("USDTZUSD", 0.99935) if "USDT" in url
                        else kraken_payload("XXBTZUSD", 47792.9))
        if "coinbase" in url:
            return body(coinbase_payload())
        if "binance.vision" in url and "ticker/price" in url:
            return body({"symbol": "BTCUSDT", "price": "47800.10"})
        if "finance.yahoo" in url:
            if "TNX" in url:
                return body(yahoo_payload("^TNX", start=4.0, step=0.01, scale=10.0))
            if "DFMGI" in url:
                return body(yahoo_payload("DFMGI.AE", start=6500, step=5, gmtoffset=14400))
            return body(yahoo_payload())
        if "tradingview" in url:
            return body(tv_payload())
        if "coingecko" in url:
            return body(coingecko_payload())
        if "fred.stlouisfed" in url:
            return body(FRED_CSV)
        if "farside" in url:
            return body(FARSIDE_HTML)
        raise RuntimeError(f"unexpected url {url}")
    return get


# =========================================================================== fetch_external

class TestExternalParsers(unittest.TestCase):
    def test_fng(self):
        p = fx.parse_fng(fng_payload())
        self.assertEqual(p["value"], 6.0)
        self.assertEqual(p["label"], "Extreme Fear")
        self.assertEqual(p["asof_ts"], MIDNIGHT)
        ch = fx.changes(p["series"], p["value"], p["asof_ts"])
        self.assertAlmostEqual(ch["d1"], (6 / 7 - 1) * 100, places=2)
        self.assertAlmostEqual(ch["d7"], (6 / 13 - 1) * 100, places=2)
        self.assertAlmostEqual(ch["d30"], (6 / 36 - 1) * 100, places=2)
        with self.assertRaises(ValueError):
            fx.parse_fng({"data": []})

    def test_okx_funding_and_history(self):
        p = fx.parse_okx_funding(okx_funding_payload())
        self.assertAlmostEqual(p["value"], -0.0001138400092384)
        self.assertEqual(p["next_funding_ts"], 1796630400)
        h = fx.parse_okx_funding_history(okx_funding_hist_payload())
        self.assertEqual(len(h), 30)
        self.assertEqual(h, sorted(h))
        self.assertEqual(h[-1], (MIDNIGHT, 0.0001))  # realizedRate preferred
        with self.assertRaises(ValueError):
            fx.parse_okx_funding({"code": "51001", "msg": "Instrument ID does not exist", "data": []})

    def test_okx_oi(self):
        p = fx.parse_okx_oi(okx_oi_payload())
        self.assertAlmostEqual(p["value"], 33989.5575000001088)
        self.assertAlmostEqual(p["oi_usd"], 1624588682.96, places=1)
        s, basis = fx.parse_okx_oi_history(okx_oi_hist_payload(coins=True))
        self.assertEqual(basis, "coins")
        self.assertEqual(s[-1][0], MIDNIGHT)
        self.assertAlmostEqual(s[-1][1], 33989.5575)
        s2, basis2 = fx.parse_okx_oi_history(okx_oi_hist_payload(coins=False))
        self.assertEqual(basis2, "usd")
        self.assertAlmostEqual(s2[-1][1], 33989.5575 * 47000)
        ch = fx.changes(s, p["value"], NOW_TS)
        self.assertAlmostEqual(ch["d7"], 7.0, places=1)    # v0 / (v0 / 1.07)
        self.assertAlmostEqual(ch["d1"], 1.0, places=1)

    def test_llama_stablecoins(self):
        p = fx.parse_llama_stablecoins(llama_stable_payload())
        self.assertEqual(p["value"], 1e11 + 39e9)
        ch = fx.changes(p["series"], p["value"], p["asof_ts"])
        self.assertAlmostEqual(ch["d7"], (139 / 132 - 1) * 100, places=2)
        self.assertAlmostEqual(ch["d30"], (139 / 109 - 1) * 100, places=2)
        with self.assertRaises(ValueError):
            fx.parse_llama_stablecoins({"not": "a list"})

    def test_llama_cex(self):
        p = fx.parse_llama_cex(llama_cex_payload())
        self.assertEqual(p["value"], 140e9)  # the live last point
        self.assertEqual(p["current_chain_sum"], 140e9)  # borrowed/staking keys excluded
        ch = fx.changes(p["series"], p["value"], p["asof_ts"])
        # base for d1 = the daily point >= 18h before the live point -> yesterday 00:00 (142e9)
        self.assertAlmostEqual(ch["d1"], (140 / 142 - 1) * 100, places=2)
        only_chains = {"currentChainTvls": {"Ethereum": 1.0, "Bitcoin": 2.0, "Bitcoin-staking": 9.0}}
        self.assertEqual(fx.parse_llama_cex(only_chains)["value"], 3.0)
        with self.assertRaises(ValueError):
            fx.parse_llama_cex({"name": "Binance CEX"})

    def test_kraken_coinbase(self):
        self.assertEqual(fx.parse_kraken_ticker(kraken_payload("USDTZUSD", 0.99935))["value"], 0.99935)
        p = fx.parse_kraken_ticker(kraken_payload("XXBTZUSD", 47792.9))
        self.assertEqual((p["value"], p["pair"]), (47792.9, "XXBTZUSD"))
        with self.assertRaises(ValueError):
            fx.parse_kraken_ticker({"error": ["EQuery:Unknown asset pair"], "result": {}})
        c = fx.parse_coinbase_ticker(coinbase_payload())
        self.assertEqual(c["value"], 47777.35)
        self.assertEqual(fx.iso(c["asof_ts"]), "2026-12-07T07:48:01+00:00")
        with self.assertRaises(ValueError):
            fx.parse_coinbase_ticker({"message": "NotFound"})

    def test_yahoo(self):
        p = fx.parse_yahoo_chart(yahoo_payload())
        self.assertAlmostEqual(p["value"], 100 + 59 * 0.5)
        self.assertEqual(len(p["series"]), 59)  # the None close is dropped
        ch = fx.changes(p["series"], p["value"], p["asof_ts"], trading=True)
        self.assertAlmostEqual(ch["d1"], (129.5 / 129.0 - 1) * 100, places=3)  # vs previous session
        self.assertAlmostEqual(ch["d7"], (129.5 / 127.0 - 1) * 100, places=3)  # 5 sessions back
        self.assertIsNotNone(ch["d30"])
        # a live duplicate of today's bar must not turn d1 into ~0
        p2 = fx.parse_yahoo_chart(yahoo_payload(live_dup=True))
        ch2 = fx.changes(p2["series"], p2["value"], p2["asof_ts"], trading=True)
        self.assertAlmostEqual(ch2["d1"], ch["d1"], places=6)
        # ^TNX quoted x10 is scaled back to percent, history included
        t = fx.parse_yahoo_chart(yahoo_payload("^TNX", start=4.0, step=0.01, scale=10.0), scale_over=20.0)
        self.assertAlmostEqual(t["value"], 4.59, places=6)
        self.assertTrue(all(v < 20 for _, v in t["series"]))
        t2 = fx.parse_yahoo_chart(yahoo_payload("^TNX", start=4.0, step=0.01), scale_over=20.0)
        self.assertAlmostEqual(t2["value"], 4.59, places=6)
        with self.assertRaises(ValueError):
            fx.parse_yahoo_chart({"chart": {"result": None,
                                            "error": {"code": "Not Found", "description": "No data found"}}})

    def test_tradingview(self):
        p = fx.parse_tv_scan(tv_payload(), "ADX:FADGI")
        self.assertEqual(p, {"value": 10186.76, "d1": 0.532, "d7": -0.8, "d30": 2.25})
        q = fx.parse_tv_scan(tv_payload(fx.TV_COLS_MIN), "DFM:DFMGI", fx.TV_COLS_MIN)
        self.assertEqual((q["value"], q["d1"], q["d7"], q["d30"]), (6750.77, -0.132, None, None))
        with self.assertRaises(ValueError):
            fx.parse_tv_scan(tv_payload(), "ADX:EAND")

    def test_coingecko_fred(self):
        self.assertEqual(fx.parse_coingecko_global(coingecko_payload())["value"], 57.123)
        with self.assertRaises(ValueError):
            fx.parse_coingecko_global({"status": {"error_code": 429}})
        f = fx.parse_fred_csv(FRED_CSV)
        self.assertEqual(f["value"], 1.90)
        self.assertEqual(fx.iso(f["asof_ts"])[:10], "2026-12-03")
        self.assertEqual(len(f["series"]), 3)
        old = fx.parse_fred_csv("DATE,DFII10\n2020-01-02,0.10\n2020-01-03,.\n")
        self.assertEqual(old["value"], 0.10)
        with self.assertRaises(ValueError):
            fx.parse_fred_csv("observation_date,DFII10\n")

    def test_farside(self):
        p = fx.parse_farside(FARSIDE_HTML)
        self.assertEqual(p["value"], -45.6)           # 07 Dec has '-' -> latest numeric is 04 Dec
        self.assertEqual(fx.iso(p["asof_ts"])[:10], "2026-12-04")
        self.assertEqual([v for _, v in p["series"]], [110.5, -317.3, 1234.0, -45.6])
        self.assertEqual(fx.parse_flow_number("(1,234.5)"), -1234.5)
        self.assertIsNone(fx.parse_flow_number("-"))
        self.assertEqual(fx.parse_flow_number("0.0"), 0.0)
        with self.assertRaises(ValueError):
            fx.parse_farside("<html><body>Just a moment...</body></html>")

    def test_change_helpers(self):
        self.assertIsNone(fx.pct(1.0, 0.0))
        self.assertIsNone(fx.pct(1.0, -2.0))
        self.assertEqual(fx.pct(110, 100), 10.0)
        s = [(MIDNIGHT - 40 * DAY, 50.0)]  # only a very old point: too far for d1/d7/d30
        self.assertEqual(fx.changes(s, 60.0, MIDNIGHT), {"d1": None, "d7": None, "d30": None})


class TestExternalHistory(unittest.TestCase):
    def test_history_roundtrip_and_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "external_history.csv"
            hist = fx.load_history(path)
            self.assertEqual(hist, {})
            for d, v in (("2026-11-07", 50.0), ("2026-11-30", 90.0), ("2026-12-06", 99.0)):
                fx.upsert_history(hist, d, "btc_dominance", v)
            fx.upsert_history(hist, "2026-12-07", "btc_dominance", 1.0)
            fx.upsert_history(hist, "2026-12-07", "btc_dominance", 100.0)  # same date replaces
            fx.save_history(path, hist, "2026-12-07")
            rows = path.read_text().strip().splitlines()
            self.assertEqual(rows[0], "date_utc,feed,value")
            self.assertEqual(len(rows), 5)
            back = fx.load_history(path)
            self.assertEqual(back["btc_dominance"]["2026-12-07"], 100.0)
            ch = fx.changes_from_history(back["btc_dominance"], "2026-12-07", 100.0)
            self.assertAlmostEqual(ch["d1"], (100 / 99 - 1) * 100, places=2)
            self.assertAlmostEqual(ch["d7"], (100 / 90 - 1) * 100, places=2)
            self.assertAlmostEqual(ch["d30"], 100.0, places=2)

    def test_finalize(self):
        hist = {"usdt_usd_kraken": {"2026-12-06": 1.0}, "btc_funding_okx": {"2026-12-06": 0.0001}}
        feeds = {
            "usdt_usd_kraken": fx.record("usdt_usd_kraken", 0.99, source="x"),
            "btc_funding_okx": fx.record("btc_funding_okx", -0.0001, source="y"),
            "vix": fx.failed("vix", "z", "boom"),
        }
        prev = {"feeds": {"vix": {"ok": True, "asof": "2026-12-05T21:00:00+00:00", "last_ok_utc": None}}}
        fx.finalize(feeds, hist, "2026-12-07", prev, "2026-12-07T07:50:00+00:00")
        self.assertAlmostEqual(feeds["usdt_usd_kraken"]["d1"], -1.0, places=3)
        self.assertEqual(feeds["usdt_usd_kraken"]["d_from_history"], ["d1"])
        self.assertIsNone(feeds["btc_funding_okx"]["d1"])  # zero-crossing feed: no pct
        self.assertEqual(feeds["vix"]["last_ok_utc"], "2026-12-05T21:00:00+00:00")
        self.assertEqual(hist["usdt_usd_kraken"]["2026-12-07"], 0.99)
        self.assertNotIn("vix", hist)


CONTRACT_KEYS = {"value", "d1", "d7", "d30", "unit", "label", "asof", "source", "ok", "error"}


class TestExternalMain(unittest.TestCase):
    def run_main(self, tmp, net):
        out, hist = Path(tmp) / "external.json", Path(tmp) / "external_history.csv"
        with mock.patch.object(fx, "http_get", net), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            rc = fx.main(out_path=out, history_path=hist, now=NOW)
        self.assertEqual(rc, 0)
        return json.loads(out.read_text(encoding="utf-8")), hist

    def test_full_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, hist = self.run_main(tmp, fake_external_net())
            feeds = doc["feeds"]
            self.assertEqual(list(feeds), list(fx.FEEDS))
            self.assertEqual(doc["generated_at_utc"], "2026-12-07T07:50:00+00:00")
            for name, r in feeds.items():
                self.assertTrue(CONTRACT_KEYS <= set(r), name)
                self.assertTrue(r["ok"], f"{name}: {r['error']}")
                self.assertIsInstance(r["value"], float, name)
                self.assertTrue(r["source"].startswith("https://"), name)
            self.assertEqual(feeds["fng"]["label"], "Extreme Fear")
            self.assertAlmostEqual(feeds["btc_funding_okx"]["value"], -0.0001138400092384)
            # 21 settlements in the last 7 days: 11 at 0.0001 and 10 at 0.0003
            self.assertAlmostEqual(feeds["btc_funding_okx"]["mean7"], (11 * 1 + 10 * 3) / 21 * 1e-4, places=9)
            self.assertAlmostEqual(feeds["btc_funding_okx"]["last_settled"], 0.0001)
            self.assertAlmostEqual(feeds["eth_funding_okx"]["value"], 0.0002)
            self.assertEqual(feeds["btc_oi_okx"]["d_basis"], "coins")
            self.assertIsNotNone(feeds["btc_oi_okx"]["d7"])
            self.assertIsNotNone(feeds["stablecoin_supply_usd"]["d30"])
            self.assertIsNotNone(feeds["binance_cex_assets_usd"]["d1"])
            self.assertAlmostEqual(feeds["us10y"]["value"], 4.59, places=6)
            self.assertEqual(feeds["fadgi"]["value"], 10186.76)
            self.assertEqual(feeds["fadgi"]["d30"], 2.25)
            self.assertEqual(feeds["dfmgi"]["source"], fx.URLS["yahoo"].format(sym="DFMGI.AE"))
            self.assertEqual(feeds["btc_dominance"]["value"], 57.123)
            self.assertEqual(feeds["real_yield_10y"]["value"], 1.9)
            self.assertEqual(feeds["btc_etf_flow_usd_m"]["value"], -45.6)
            self.assertIsNone(feeds["btc_etf_flow_usd_m"]["d1"])
            rows = hist.read_text().strip().splitlines()
            self.assertEqual(len(rows), 1 + len(fx.FEEDS))
            self.assertTrue(all(r.startswith("2026-12-07,") for r in rows[1:]))
            # a second run the same day replaces rows, never duplicates them
            doc2, hist2 = self.run_main(tmp, fake_external_net())
            self.assertEqual(len(hist2.read_text().strip().splitlines()), 1 + len(fx.FEEDS))

    def test_partial_outage_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            net = fake_external_net(fail=("finance.yahoo", "open-interest-history", "farside"))
            doc, _ = self.run_main(tmp, net)
            f = doc["feeds"]
            for name in ("dxy", "us10y", "vix", "brent", "spx"):
                self.assertFalse(f[name]["ok"])
                self.assertIsNone(f[name]["value"])
                self.assertIn("outage", f[name]["error"])
            # DFMGI falls back to TradingView when Yahoo is down
            self.assertTrue(f["dfmgi"]["ok"])
            self.assertEqual(f["dfmgi"]["value"], 6750.77)
            self.assertIn("tradingview", f["dfmgi"]["source"])
            # OI history falls back to the USD aggregate
            self.assertTrue(f["btc_oi_okx"]["ok"])
            self.assertEqual(f["btc_oi_okx"]["d_basis"], "usd")
            self.assertFalse(f["btc_etf_flow_usd_m"]["ok"])
            self.assertTrue(f["fng"]["ok"])

    def test_total_outage_never_raises(self):
        def dead(*a, **k):
            raise RuntimeError("URLError: no network")
        with tempfile.TemporaryDirectory() as tmp:
            doc, hist = self.run_main(tmp, dead)
            self.assertEqual(len(doc["feeds"]), len(fx.FEEDS))
            self.assertTrue(all(not r["ok"] and r["error"] for r in doc["feeds"].values()))
            self.assertEqual(hist.read_text().strip(), "date_utc,feed,value")


# =========================================================================== news

RSS_FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/"
     xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:media="http://search.yahoo.com/mrss/">
<channel><title>Cointelegraph.com News</title><link>https://cointelegraph.com</link>
<item>
  <title><![CDATA[Binance halts withdrawals after $40M hot wallet hack]]></title>
  <link>https://cointelegraph.com/news/binance-halts-withdrawals</link>
  <dc:creator><![CDATA[Reporter]]></dc:creator>
  <pubDate>Mon, 07 Dec 2026 06:30:00 +0000</pubDate>
  <description><![CDATA[<p>Body</p>]]></description>
</item>
<item>
  <title>Fed&#8217;s Powell signals a December rate cut</title>
  <link>https://cointelegraph.com/news/powell-rate-cut</link>
  <pubDate>Sun, 06 Dec 2026 22:00:00 GMT</pubDate>
</item>
<item><title>No link item</title></item>
<item xmlns:atom="http://www.w3.org/2005/Atom"><title>Item with atom link first</title>
  <atom:link href="https://cointelegraph.com/self" rel="self"/>
  <link>https://cointelegraph.com/news/atom-first</link></item>
</channel></rss>"""

ATOM_FIXTURE = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Decrypt</title>
<entry><title>Tether freezes USDT tied to exploit</title>
<link rel="alternate" href="https://decrypt.co/1/tether-freezes"/>
<updated>2026-12-07T05:00:00Z</updated></entry>
</feed>"""

GNEWS_FIXTURE = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><rss version="2.0"
xmlns:media="http://search.yahoo.com/mrss/"><channel><generator>NFE/5.0</generator>
<title>"Fujairah when:2d" - Google News</title>
<item><title>Drone attack hits Fujairah oil terminal - Reuters</title>
<link>https://news.google.com/rss/articles/CBMiAAA?oc=5</link>
<guid isPermaLink="false">CBMiAAA</guid>
<pubDate>Mon, 07 Dec 2026 04:10:00 GMT</pubDate>
<description>&lt;a href="x"&gt;Drone attack&lt;/a&gt;</description>
<source url="https://www.reuters.com">Reuters</source></item>
<item><title>Emaar Development shares jump after Emaar offer - The National</title>
<link>https://news.google.com/rss/articles/CBMiBBB?oc=5</link>
<pubDate>Sun, 06 Dec 2026 09:00:00 GMT</pubDate>
<source url="https://www.thenationalnews.com">The National</source></item>
</channel></rss>"""

BROKEN_RSS = """<rss><channel>
<item><title>Bitcoin & Ethereum rally as CPI cools</title><link>https://theblock.co/post/1?a=1&b=2</link>
<pubDate>Mon, 07 Dec 2026 01:00:00 +0000</pubDate></item>
</channel></rss>"""


def binance_payload():
    return {"code": "000000", "message": None, "messageDetail": None, "data": {"catalogs": [
        {"catalogId": 48, "parentCatalogId": None, "catalogName": "New Cryptocurrency Listing",
         "catalogType": 1, "total": 2, "articles": [
             {"id": 1, "code": "a1b2c3", "title": "Binance Will List Foo (FOO) with Seed Tag Applied",
              "type": 1, "releaseDate": (NOW_TS - 3600) * 1000}]},
        {"catalogId": 161, "catalogName": "Delisting", "articles": [
            {"id": 2, "code": "d4e5f6", "title": "Notice of Removal of Spot Trading Pairs - 2026-12-09",
             "type": 1, "releaseDate": (NOW_TS - 7200) * 1000}]},
        {"catalogId": 157, "catalogName": "Wallet Maintenance Updates", "articles": [
            {"id": 3, "code": "g7h8i9",
             "title": "Binance Will Suspend Deposits and Withdrawals on the Solana Network During the Network Upgrade",
             "type": 1, "releaseDate": (NOW_TS - 9000) * 1000}]},
    ]}, "success": True}


class TestNewsParsers(unittest.TestCase):
    def test_rss(self):
        items = news.parse_rss(RSS_FIXTURE, "Cointelegraph")
        self.assertEqual(len(items), 3)  # the item without a link is dropped
        self.assertEqual(items[2]["link"], "https://cointelegraph.com/news/atom-first")
        self.assertIsNone(items[2]["published_utc"])
        a = items[0]
        self.assertEqual(a["title"], "Binance halts withdrawals after $40M hot wallet hack")
        self.assertEqual(a["link"], "https://cointelegraph.com/news/binance-halts-withdrawals")
        self.assertEqual(a["source"], "Cointelegraph")
        self.assertEqual(a["published_utc"], "2026-12-07T06:30:00+00:00")
        self.assertEqual(items[1]["title"], "Fed’s Powell signals a December rate cut")
        self.assertEqual(items[1]["published_utc"], "2026-12-06T22:00:00+00:00")

    def test_atom(self):
        items = news.parse_rss(ATOM_FIXTURE, "Decrypt")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["link"], "https://decrypt.co/1/tether-freezes")
        self.assertEqual(items[0]["published_utc"], "2026-12-07T05:00:00+00:00")

    def test_google_news_publisher(self):
        items = news.parse_rss(GNEWS_FIXTURE, "Google News", use_publisher=True)
        self.assertEqual([i["source"] for i in items], ["Reuters", "The National"])
        self.assertEqual(items[0]["title"], "Drone attack hits Fujairah oil terminal")
        plain = news.parse_rss(GNEWS_FIXTURE, "Google News")
        self.assertEqual(plain[0]["source"], "Google News")
        self.assertTrue(plain[0]["title"].endswith("- Reuters"))

    def test_broken_xml_falls_back(self):
        items = news.parse_rss(BROKEN_RSS, "The Block")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "Bitcoin & Ethereum rally as CPI cools")
        self.assertEqual(items[0]["published_utc"], "2026-12-07T01:00:00+00:00")
        self.assertEqual(news.parse_rss("", "x"), [])

    def test_encodings(self):
        latin = ('<?xml version="1.0" encoding="ISO-8859-1"?>\n<rss><channel><item>'
                 '<title>Caf\u00e9 crypto ban in Qu\u00e9bec</title><link>https://x/1</link>'
                 '</item></channel></rss>').encode("latin-1")
        txt = news.decode_body(latin)
        items = news.parse_rss(txt, "X")
        self.assertEqual(items[0]["title"], "Caf\u00e9 crypto ban in Qu\u00e9bec")
        self.assertEqual(news.parse_rss(latin, "X")[0]["title"], items[0]["title"])
        bom = "\ufeff\n" + RSS_FIXTURE
        self.assertEqual(len(news.parse_rss(bom, "Cointelegraph")), 3)

    def test_binance(self):
        items = news.parse_binance_announcements(binance_payload())
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["link"], "https://www.binance.com/en/support/announcement/a1b2c3")
        self.assertEqual(items[0]["source"], "Binance")
        self.assertEqual(items[0]["published_utc"], fx.iso(NOW_TS - 3600))
        self.assertEqual(items[1]["catalog"], "Delisting")
        with self.assertRaises(ValueError):
            news.parse_binance_announcements({"code": "100001", "message": "busy"})

    def test_item_id(self):
        link = "https://cointelegraph.com/news/x"
        self.assertEqual(news.item_id(link), hashlib.sha1(link.encode()).hexdigest()[:12])


TAG_CASES = [
    # (headline, tags expected to be present, tags expected absent, tickers expected exactly)
    ("Binance halts withdrawals after $40M hot wallet hack", {"venue"}, set(), []),
    ("Binance Will Suspend Deposits and Withdrawals on the Solana Network During the Network Upgrade",
     set(), {"venue"}, ["SOLUSDT"]),
    ("Binance offers zero-fee trading on BTC pairs", set(), {"offer_delisting", "venue"}, ["BTCUSDT"]),
    ("ADQ makes offer for minority stake in Aldar", {"offer_delisting", "uae_market"}, set(), ["ALDAR"]),
    ("Binance suspends withdrawals amid market turmoil", {"venue"}, set(), []),
    ("Binance Will List Foo (FOO) and add USDT trading pairs", set(), {"venue", "stablecoin"}, []),
    ("Bybit hacked for $1.4B in ETH", set(), {"venue"}, ["ETHUSDT"]),
    ("Tether freezes $10M in USDT linked to scam", {"stablecoin"}, set(), []),
    ("USDT briefly loses peg on Curve", {"stablecoin"}, set(), []),
    ("Circle's USDC supply hits record", {"stablecoin"}, set(), []),
    ("SEC sues crypto exchange over unregistered securities", {"regulation"}, set(), []),
    ("VARA grants Binance full licence in Dubai", {"regulation"}, {"venue"}, []),
    ("Fed's Powell signals a December rate cut", {"macro_event"}, set(), []),
    ("Bitcoin slides as US CPI comes in hot", {"macro_event"}, set(), ["BTCUSDT"]),
    ("Emaar Development shares jump after Emaar offer to buy out minorities",
     {"uae_market", "offer_delisting"}, set(), ["EMAAR", "EMAARDEV"]),
    ("FAB rights issue EGM approved by shareholders", {"uae_market", "offer_delisting"}, set(), ["FAB"]),
    ("e& reports higher third-quarter profit", {"uae_market"}, set(), ["EAND"]),
    ("Emirates NBD and Aldar lead DFM gains", {"uae_market"}, set(), ["ALDAR", "EMIRATESNBD"]),
    ("UAE stocks fall as oil slides", {"uae_market"}, set(), []),
    ("Drone attack hits Fujairah oil terminal", {"gulf_security"}, set(), []),
    ("Missile intercepted over Abu Dhabi, ministry says", {"gulf_security"}, set(), []),
    ("Iran threatens to close the Strait of Hormuz", {"gulf_security"}, set(), []),
    ("Dubai launches drone delivery pilot", set(), {"gulf_security"}, []),
    ("Binance Will Delist ABC, DEF on 2026-12-09", {"offer_delisting"}, {"venue"}, []),
    ("An avalanche of liquidations hits Bitcoin and Solana", set(), set(), ["BTCUSDT", "SOLUSDT"]),
    ("Avalanche AVAX and Chainlink LINK lead altcoin gains", set(), set(), ["AVAXUSDT", "LINKUSDT"]),
    ("Click the link to read the full report", set(), set(), []),
    ("XRP jumps as Ripple wins appeal; Dogecoin, Cardano follow", set(), set(),
     ["ADAUSDT", "DOGEUSDT", "XRPUSDT"]),
    ("Toncoin (TON) rebrands to Gram", set(), set(), ["GRAMUSDT"]),
]


class TestTagger(unittest.TestCase):
    def test_cases(self):
        for title, want, absent, tickers in TAG_CASES:
            with self.subTest(title=title):
                tags, tks = news.tag_item(title, WATCHLIST)
                self.assertTrue(want <= set(tags), f"{title}: got {tags}")
                self.assertFalse(absent & set(tags), f"{title}: got {tags}")
                self.assertEqual(tks, tickers, title)
                self.assertTrue(set(tags) <= set(news.TAGS))

    def test_empty_watchlist(self):
        tags, tks = news.tag_item("Emaar shares rise", {})
        self.assertEqual(tks, [])
        self.assertEqual(tags, [])
        self.assertEqual(news.tag_item("", WATCHLIST), ([], []))


class TestNewsMerge(unittest.TestCase):
    def mk(self, link, title, hours_ago, tier="secondary", source="Decrypt"):
        return {"id": news.item_id(link), "title": title, "link": link, "source": source,
                "source_tier": tier, "published_utc": fx.iso(NOW_TS - hours_ago * 3600),
                "tags": [], "tickers": [], "feed": "decrypt",
                "first_seen_utc": fx.iso(NOW_TS - hours_ago * 3600)}

    def test_window_dedupe_sort(self):
        old = [self.mk("https://a", "Binance hacked", 30),
               self.mk("https://b", "Old story", 24 * 8),
               self.mk("https://c", "Emaar Development offer", 2, tier="tertiary", source="Reuters")]
        new = [self.mk("https://a", "Binance hacked", 30),
               self.mk("https://c", "Emaar Development offer", 1, tier="primary", source="DFM"),
               self.mk("https://d", "Fresh", 0)]
        new[1]["first_seen_utc"] = fx.iso(NOW_TS)
        out = news.merge_items(old, new, NOW, WATCHLIST)
        self.assertEqual([i["link"] for i in out], ["https://d", "https://c", "https://a"])
        c = out[1]
        self.assertEqual(c["source_tier"], "primary")                    # better tier wins
        self.assertEqual(c["first_seen_utc"], fx.iso(NOW_TS - 2 * 3600))  # first sighting kept
        self.assertEqual(c["tickers"], ["EMAARDEV"])                      # re-tagged
        self.assertIn("offer_delisting", c["tags"])
        self.assertIn("venue", out[2]["tags"])

    def test_undated_item_uses_first_seen(self):
        it = self.mk("https://x", "Undated", 0)
        it["published_utc"] = None
        out = news.merge_items([], [it], NOW, WATCHLIST)
        self.assertEqual(len(out), 1)
        it2 = dict(it, first_seen_utc=fx.iso(NOW_TS - 9 * DAY))
        self.assertEqual(news.merge_items([], [it2], NOW, WATCHLIST), [])


class TestNewsMain(unittest.TestCase):
    def test_main(self):
        def getter(url):
            if "binance.com/bapi" in url:
                return json.dumps(binance_payload()).encode()
            if "cointelegraph" in url:
                return RSS_FIXTURE.encode()
            if "decrypt" in url:
                return ATOM_FIXTURE.encode()
            if "theblock" in url:
                raise RuntimeError("HTTPError: HTTP Error 403: Forbidden")
            if "news.google.com" in url and "Tether" in urllib.parse.unquote_plus(url):
                return b"<!DOCTYPE html><html><body>Just a moment...</body></html>"
            if "news.google.com" in url:
                return GNEWS_FIXTURE.encode()
            raise AssertionError(url)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "news.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(news.main(out_path=out, now=NOW, getter=getter), 0)
            doc = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(set(doc), {"generated_at_utc", "items", "feeds"})
            self.assertEqual(set(doc["feeds"]), set(news.FEEDS))
            self.assertFalse(doc["feeds"]["theblock"]["ok"])
            self.assertIn("403", doc["feeds"]["theblock"]["error"])
            self.assertEqual(doc["feeds"]["binance_announcements"]["count"], 3)
            self.assertEqual(doc["feeds"]["gnews_gulf"]["count"], 2)
            self.assertFalse(doc["feeds"]["gnews_tether"]["ok"])
            self.assertIn("not an RSS", doc["feeds"]["gnews_tether"]["error"])
            ids = [i["id"] for i in doc["items"]]
            self.assertEqual(len(ids), len(set(ids)))  # the 4 gnews feeds share items -> deduped
            for it in doc["items"]:
                self.assertEqual(it["id"], news.item_id(it["link"]))
                self.assertIn(it["source_tier"], ("primary", "secondary", "tertiary"))
                for k in ("title", "link", "source", "published_utc", "tags", "tickers"):
                    self.assertIn(k, it)
            by_title = {i["title"]: i for i in doc["items"]}
            self.assertEqual(by_title["Drone attack hits Fujairah oil terminal"]["source"], "Reuters")
            self.assertEqual(by_title["Drone attack hits Fujairah oil terminal"]["source_tier"], "tertiary")
            self.assertIn("venue", by_title["Binance halts withdrawals after $40M hot wallet hack"]["tags"])
            delist = by_title["Notice of Removal of Spot Trading Pairs - 2026-12-09"]
            self.assertEqual(delist["source_tier"], "primary")
            self.assertIn("offer_delisting", delist["tags"])
            maint = [i for i in doc["items"] if "Network Upgrade" in i["title"]][0]
            self.assertNotIn("venue", maint["tags"])
            # a later run that fetches nothing keeps the rolling window
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                news.main(out_path=out, now=NOW + timedelta(hours=1),
                          getter=lambda u: (_ for _ in ()).throw(RuntimeError("down")))
            doc2 = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(doc2["items"]), len(doc["items"]))
            self.assertTrue(all(not s["ok"] for s in doc2["feeds"].values()))


# =========================================================================== notify

PORTFOLIO = {"holdings": [
    {"ticker": "ETHUSDT", "qty": 0.01, "fill": {"state": "confirmed"}, "stop": 2000},
    {"ticker": "BTCUSDT", "qty": 0.001, "fill": {"state": "advised"}, "stop": 40000},
    {"ticker": "EMAAR", "qty": 10, "confirmed": True},
]}

VENUE_ALERT = {"ticker": "BINANCE", "severity": "actionable", "type": "venue_health",
               "msg": "BINANCE venue alert: USDT/USD 0.9850 on Kraken; Binance CEX assets -12.0% in a day. "
                      "No new deposits to Binance until this clears."}
VENUE_WARN = {"ticker": "BINANCE", "severity": "info", "type": "venue_health",
              "msg": "BINANCE venue warning: 2 venue headlines from 2 sources in 6h."}
STOP_ETH = {"ticker": "ETHUSDT", "severity": "actionable", "type": "stop_hit",
            "msg": "YOUR POSITION ETHUSDT: STOP HIT — last completed daily close 1950 is below the stop 2000. "
                   "Plan says exit to USDT now, at 1948.5, not at the stop level"}
STOP_BTC = {"ticker": "BTCUSDT", "severity": "actionable", "type": "stop_hit",
            "msg": "YOUR POSITION BTCUSDT: STOP HIT — ..."}
T1_EMAAR = {"ticker": "EMAAR", "severity": "actionable", "type": "target_hit",
            "msg": "YOUR POSITION EMAAR: TARGET 1 reached — last completed daily close 15.2 is above 15"}
NOISE = [{"ticker": "XRPUSDT", "severity": "info", "type": "rsi", "msg": "XRPUSDT: RSI crossed below 30"},
         {"ticker": "DOGEUSDT", "severity": "actionable", "type": "signal_change", "msg": "DOGE BUY"},
         {"ticker": "EAND", "severity": "info", "type": "data_health", "msg": "EAND: 4 failures"},
         {"ticker": "EMAARDEV", "severity": "info", "type": "event_gate", "msg": "offer"},
         {"ticker": "ETHUSDT", "severity": "actionable", "type": "held_signal", "msg": "turned SELL"},
         VENUE_WARN]


class Recorder:
    def __init__(self, ok=True):
        self.calls, self.ok = [], ok

    def __call__(self, title, message, priority="default", tags=None):
        self.calls.append((title, message, priority, tags))
        return self.ok


class TestNotifyPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "alert_state.json"

    def tearDown(self):
        self.tmp.cleanup()

    def run_(self, alerts, at, rec=None, **kw):
        rec = rec or Recorder()
        with redirect_stderr(io.StringIO()):
            sent = notify.process_alerts(alerts, self.state, at, portfolio=PORTFOLIO, send_fn=rec, **kw)
        return sent, rec

    def test_policy_and_cooldown(self):
        alerts = NOISE + [VENUE_ALERT, STOP_ETH, STOP_BTC, T1_EMAAR]
        sent, rec = self.run_(alerts, NOW)
        self.assertEqual([s["key"] for s in sent],
                         ["venue_health:BINANCE", "stop_hit:ETHUSDT", "target_hit:EMAAR:1"])
        # unconfirmed BTC, info alerts, signal changes, data_health, event_gate: never pushed
        titles = [c[0] for c in rec.calls]
        self.assertEqual(titles, ["Binance venue alert", "ETHUSDT stop hit", "EMAAR target reached"])
        venue_msg = rec.calls[0][1]
        self.assertTrue(venue_msg.startswith("BINANCE: no new deposits until this clears."))
        self.assertIn("USDT/USD 0.9850", venue_msg)
        self.assertEqual(rec.calls[0][2], "urgent")
        for _, msg, _, _ in rec.calls:
            self.assertLessEqual(len(msg), notify.MAX_LEN)
        # holding pushes carry no prices, amounts or balances
        self.assertNotRegex(rec.calls[1][1], r"\d")
        self.assertIn("convert to USDT", rec.calls[1][1])
        self.assertIn("take half off", rec.calls[2][1])
        st = json.loads(self.state.read_text())
        self.assertIn("BINANCE", st["active_venue"])

        # 1h later: same alerts, all cooling down
        sent, rec = self.run_(alerts, NOW + timedelta(hours=1))
        self.assertEqual(sent, [])
        self.assertEqual(rec.calls, [])
        # 7h later: cooldown over -> reminders go out again
        sent, _ = self.run_(alerts, NOW + timedelta(hours=7))
        self.assertEqual(len(sent), 3)
        # a second target level is a different key
        t2 = dict(T1_EMAAR, msg="YOUR POSITION EMAAR: TARGET 2 reached")
        sent, rec = self.run_([t2], NOW + timedelta(hours=8), venue_status="alert")
        self.assertEqual([s["key"] for s in sent], ["target_hit:EMAAR:2"])

    def test_all_clear(self):
        self.run_([VENUE_ALERT], NOW)
        # feeds down -> status unknown: hold, no all-clear
        sent, _ = self.run_([], NOW + timedelta(hours=1), venue_status="unknown")
        self.assertEqual(sent, [])
        # checks back to normal -> exactly one all-clear
        sent, rec = self.run_([VENUE_WARN], NOW + timedelta(hours=2), venue_status="warn")
        self.assertEqual([s["kind"] for s in sent], ["venue_clear"])
        self.assertEqual(rec.calls[0][0], "Binance all clear")
        self.assertIn("status now warn", rec.calls[0][1])
        sent, _ = self.run_([], NOW + timedelta(hours=3), venue_status="ok")
        self.assertEqual(sent, [])
        self.assertEqual(json.loads(self.state.read_text())["active_venue"], {})

    def test_flapping(self):
        self.run_([VENUE_ALERT], NOW)
        s1, _ = self.run_([], NOW + timedelta(hours=1))
        self.assertEqual([s["kind"] for s in s1], ["venue_clear"])
        # the alert comes back right after an all-clear: it must go out at once
        s2, _ = self.run_([VENUE_ALERT], NOW + timedelta(hours=2))
        self.assertEqual([s["kind"] for s in s2], ["venue_alert"])
        # clears again within 6h of the last all-clear: held (user still sees 'alert')
        s3, _ = self.run_([], NOW + timedelta(hours=3))
        self.assertEqual(s3, [])
        self.assertTrue(json.loads(self.state.read_text())["active_venue"]["BINANCE"]["clear_pending"])
        # back again while the clear was pending: no duplicate alert
        s4, _ = self.run_([VENUE_ALERT], NOW + timedelta(hours=4))
        self.assertEqual(s4, [])
        # finally clears after the clear cooldown
        s5, _ = self.run_([], NOW + timedelta(hours=8))
        self.assertEqual([s["kind"] for s in s5], ["venue_clear"])

    def test_failed_send_is_retried_and_no_clear_without_alert(self):
        sent, rec = self.run_([VENUE_ALERT, STOP_ETH], NOW, Recorder(ok=False))
        self.assertEqual(sent, [])
        self.assertEqual(len(rec.calls), 2)
        st = json.loads(self.state.read_text())
        self.assertEqual(st["active_venue"], {})
        sent, _ = self.run_([], NOW + timedelta(hours=1))
        self.assertEqual(sent, [])  # nothing was delivered, so nothing to clear
        sent, _ = self.run_([VENUE_ALERT, STOP_ETH], NOW + timedelta(minutes=70))
        self.assertEqual(len(sent), 2)  # not cooling: the earlier attempt never arrived

    def test_alerts_doc_and_raising_sender(self):
        def boom(*a, **k):
            raise RuntimeError("x")
        with redirect_stderr(io.StringIO()):
            sent = notify.process_alerts({"alerts": [VENUE_ALERT]}, self.state, NOW,
                                         portfolio=PORTFOLIO, send_fn=boom)
        self.assertEqual(sent, [])
        sent, _ = self.run_({"generated_at_utc": "x", "alerts": [VENUE_ALERT]}, NOW)
        self.assertEqual(len(sent), 1)

    def test_corrupt_state_and_portfolio_path(self):
        self.state.write_text("{not json")
        pf = Path(self.tmp.name) / "portfolio.json"
        pf.write_text(json.dumps(PORTFOLIO))
        rec = Recorder()
        with redirect_stderr(io.StringIO()):
            sent = notify.process_alerts([STOP_ETH], self.state, NOW, portfolio=pf, send_fn=rec)
        self.assertEqual(len(sent), 1)
        self.assertEqual(notify.confirmed_tickers(PORTFOLIO), {"ETHUSDT", "EMAAR"})
        self.assertEqual(notify.confirmed_tickers({}), set())


class TestNotifySend(unittest.TestCase):
    ENV_KEYS = ("NTFY_TOPIC", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "NTFY_SERVER")

    def env(self, **kw):
        base = {k: "" for k in self.ENV_KEYS}
        base.update(kw)
        return mock.patch.dict(os.environ, base)

    def test_not_configured(self):
        with self.env():
            self.assertFalse(notify.configured())
            with mock.patch("urllib.request.urlopen") as u:
                self.assertFalse(notify.send("t", "m"))
                u.assert_not_called()
        with self.env(TELEGRAM_BOT_TOKEN="123:abc"):
            self.assertFalse(notify.configured())  # token without chat id

    def test_unconfigured_process_alerts_is_a_true_noop(self):
        # integration: the workflow step runs without secrets -> nothing sent,
        # and no alert_state.json is created (no commit churn)
        with tempfile.TemporaryDirectory() as d, self.env():
            state = Path(d) / "alert_state.json"
            alerts = [{"ticker": "BINANCE", "severity": "actionable", "type": "venue_health",
                       "msg": "BINANCE venue alert: USDT/USD 0.9850 on Kraken. No new deposits"},
                      {"ticker": "ETHUSDT", "severity": "actionable", "type": "stop_hit",
                       "msg": "YOUR POSITION ETHUSDT: STOP HIT"}]
            with mock.patch("urllib.request.urlopen") as u:
                sent = notify.process_alerts(alerts, state, NOW, portfolio=PORTFOLIO)
                u.assert_not_called()
            self.assertEqual(sent, [])
            self.assertFalse(state.exists())

    def test_confirmed_in_book_style(self):
        # portfolio.json writes fill.state like cash.fill.state: "CONFIRMED by user <date> - ..."
        pf = {"holdings": [
            {"ticker": "BTCUSDT", "fill": {"state": "CONFIRMED by user 2026-12-05 - bought on Convert"}},
            {"ticker": "ETHUSDT", "fill": {"state": "unconfirmed"}},
            {"ticker": "SOLUSDT", "fill": {"state": "not confirmed yet"}},
            {"ticker": "EMAAR", "status": "Confirmed"}]}
        self.assertEqual(notify.confirmed_tickers(pf), {"BTCUSDT", "EMAAR"})

    def test_ntfy_and_telegram(self):
        seen = []

        class Resp:
            def __init__(self, status, body):
                self.status, self._b = status, body

            def read(self):
                return self._b

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            seen.append((req.full_url, dict(req.header_items()), req.data, timeout))
            if "telegram" in req.full_url:
                return Resp(200, b'{"ok":true,"result":{}}')
            return Resp(200, b"{}")

        with self.env(NTFY_TOPIC="advisor-secret-topic-123456", TELEGRAM_BOT_TOKEN="999:SECRETTOKEN",
                      TELEGRAM_CHAT_ID="4242"):
            self.assertTrue(notify.configured())
            with mock.patch("urllib.request.urlopen", fake_urlopen):
                ok = notify.send("Binance venue alert — now", "BINANCE: no new deposits. $1,200 balance 300",
                                 priority="urgent", tags=["rotating_light"])
        self.assertTrue(ok)
        self.assertEqual(len(seen), 2)
        url, headers, data, timeout = seen[0]
        self.assertEqual(url, "https://ntfy.sh/advisor-secret-topic-123456")
        self.assertEqual(headers["Title"], "Binance venue alert - now")
        self.assertEqual(headers["Priority"], "urgent")
        self.assertEqual(headers["Tags"], "rotating_light")
        self.assertEqual(timeout, notify.TIMEOUT)
        body = data.decode("utf-8")
        self.assertNotIn("1,200", body)
        self.assertNotIn("300", body)
        self.assertIn("[amount]", body)
        turl, _, tdata, _ = seen[1]
        self.assertEqual(turl, "https://api.telegram.org/bot999:SECRETTOKEN/sendMessage")
        self.assertIn(b"chat_id=4242", tdata)

    def test_failure_never_raises_or_leaks(self):
        def broken(req, timeout=None):
            raise OSError(f"connection refused to {req.full_url}")
        err = io.StringIO()
        with self.env(NTFY_TOPIC="topic-SECRET-xyz", TELEGRAM_BOT_TOKEN="111:TOKENSECRET",
                      TELEGRAM_CHAT_ID="77"):
            with mock.patch("urllib.request.urlopen", broken), redirect_stderr(err), \
                    redirect_stdout(io.StringIO()):
                self.assertFalse(notify.send("t", "m"))
        log = err.getvalue()
        self.assertIn("failed", log)
        self.assertNotIn("TOKENSECRET", log)
        self.assertNotIn("topic-SECRET-xyz", log)

    def test_scrub(self):
        s = notify.scrub("Deposit AED 400 and 250 USDT; hack drained $6.3B; USDT/USD 0.9850; "
                         "BTC -2.10% vs Kraken; balance 1234.5")
        for bad in ("400", "250", "6.3", "1234.5"):
            self.assertNotIn(bad, s)
        self.assertIn("USDT/USD 0.9850", s)
        self.assertIn("-2.10%", s)
        self.assertEqual(len(notify.scrub("x" * 500)), notify.MAX_LEN)


class TestNotifyMain(unittest.TestCase):
    def test_main_reads_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "alerts.json").write_text(json.dumps({"generated_at_utc": "x",
                                                       "alerts": [VENUE_ALERT, STOP_ETH]}))
            (d / "signals.json").write_text(json.dumps({"venue_health": {"status": "alert",
                                                                           "prev_status": "alert"}}))
            (d / "portfolio.json").write_text(json.dumps(PORTFOLIO))
            rec = Recorder()
            with mock.patch.object(notify, "send", rec), redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                rc = notify.main(d / "alerts.json", d / "signals.json", d / "alert_state.json",
                                 d / "portfolio.json", NOW, sentinel_path=d / "sentinel.json")
            self.assertEqual(rc, 0)
            self.assertEqual(len(rec.calls), 2)
            self.assertTrue((d / "alert_state.json").exists())

    def test_main_single_check_venue_alert_is_held(self):
        # one bad print (previous check was ok, no recent sentinel alert): no venue push
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "alerts.json").write_text(json.dumps({"generated_at_utc": "x",
                                                       "alerts": [VENUE_ALERT, STOP_ETH]}))
            (d / "signals.json").write_text(json.dumps({"venue_health": {"status": "alert",
                                                                           "prev_status": "ok"}}))
            (d / "portfolio.json").write_text(json.dumps(PORTFOLIO))
            rec = Recorder()
            with mock.patch.object(notify, "send", rec), redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                notify.main(d / "alerts.json", d / "signals.json", d / "alert_state.json",
                            d / "portfolio.json", NOW, sentinel_path=d / "sentinel.json")
            self.assertEqual(len(rec.calls), 1)          # the stop on the confirmed holding only
            # ... but a recent sentinel 'alert' check confirms it
            (d / "alert_state.json").unlink()
            (d / "sentinel.json").write_text(json.dumps({"checks": [
                {"utc": notify._iso(NOW), "status": "alert"}]}))
            rec2 = Recorder()
            with mock.patch.object(notify, "send", rec2), redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                notify.main(d / "alerts.json", d / "signals.json", d / "alert_state.json",
                            d / "portfolio.json", NOW, sentinel_path=d / "sentinel.json")
            self.assertEqual(len(rec2.calls), 2)


class TestReviewFixes(unittest.TestCase):
    def test_scrub_hides_coin_quantities(self):
        out = notify.scrub("You hold 0.0012 BTC and 40 shares of EMAAR; USDT/USD 0.9850")
        self.assertNotIn("0.0012", out)
        self.assertNotIn("40 shares", out)
        self.assertIn("0.9850", out)

    def test_confirmed_word_is_strict(self):
        ok = notify._is_confirmed_word
        self.assertTrue(ok("confirmed"))
        self.assertTrue(ok("CONFIRMED by user 2026-10-19 - bought 0.01 ETH"))
        for bad in ("unconfirmed", "not confirmed", "CONFIRMED pending: awaiting user",
                    "confirmed by someone", ""):
            self.assertFalse(ok(bad), bad)

    def test_alert_flag_cannot_confirm_a_holding(self):
        a = dict(STOP_ETH, ticker="SOLUSDT", holding_confirmed=True)
        rec = Recorder()
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            notify.process_alerts({"alerts": [a]}, Path(tmp) / "s.json", NOW,
                                  portfolio=PORTFOLIO, send_fn=rec)
        self.assertEqual(rec.calls, [])

    def test_confirm_venue_recovery_is_held_one_check(self):
        alerts = [VENUE_ALERT]
        out, st = notify.confirm_venue(alerts, "ok", "alert", {}, NOW)
        self.assertEqual(st, "alert")
        self.assertEqual(out, [])
        out, st = notify.confirm_venue(alerts, "ok", "ok", {}, NOW)
        self.assertEqual(st, "ok")


if __name__ == "__main__":
    unittest.main(verbosity=1)

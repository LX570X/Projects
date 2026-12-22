#!/usr/bin/env python3
"""Fetch free, keyless outside data (sentiment, leverage, liquidity, macro,
venue reference prices) into advisor/data/external.json.

    python advisor/fetch_external.py

Writes
  advisor/data/external.json         {"generated_at_utc", "feeds": {NAME: {...}}}
  advisor/data/external_history.csv  date_utc,feed,value  (one row per feed per
                                     UTC date; a later run the same day replaces it)

Every feed record has: value, d1, d7, d30 (percent changes), unit, label, asof,
source, ok, error. d1/d7/d30 come from the history the endpoint returns where
it returns one, otherwise from external_history.csv. Funding rates and ETF flows
cross zero, so a percent change means nothing for them: their d-fields stay null
and they carry `mean7` / `sum5` instead.

The output is CONTEXT for risk flags and the daily research pass. It must not
trigger buys (see ADVISOR.md). Stdlib only; every request has a timeout; a
failing feed is recorded as ok=false and never stops the others; main() never
raises.
"""
import csv
import html
import io
import json
import math
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
EXTERNAL_PATH = DATA_DIR / "external.json"
HISTORY_PATH = DATA_DIR / "external_history.csv"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")
TIMEOUT = 15
HISTORY_KEEP_DAYS = 800
DAY = 86400

FEEDS = (
    "fng", "btc_funding_okx", "eth_funding_okx", "btc_oi_okx",
    "stablecoin_supply_usd", "binance_cex_assets_usd",
    "usdt_usd_kraken", "btc_usd_kraken", "btc_usd_coinbase", "btc_usdt_binance",
    "dxy", "us10y", "vix", "brent", "spx", "dfmgi", "fadgi",
    "btc_dominance", "real_yield_10y", "btc_etf_flow_usd_m",
)
# Values that cross zero: a percent change is meaningless, d-fields stay null.
NO_PCT_FEEDS = {"btc_funding_okx", "eth_funding_okx", "btc_etf_flow_usd_m"}

UNITS = {
    "fng": "index_0_100", "btc_funding_okx": "rate_per_8h", "eth_funding_okx": "rate_per_8h",
    "btc_oi_okx": "BTC", "stablecoin_supply_usd": "USD", "binance_cex_assets_usd": "USD",
    "usdt_usd_kraken": "USD", "btc_usd_kraken": "USD", "btc_usd_coinbase": "USD",
    "btc_usdt_binance": "USDT",
    "dxy": "index", "us10y": "percent", "vix": "index", "brent": "USD/bbl", "spx": "index",
    "dfmgi": "index", "fadgi": "index", "btc_dominance": "percent",
    "real_yield_10y": "percent", "btc_etf_flow_usd_m": "USD_m",
}

OKX = "https://www.okx.com/api/v5"
URLS = {
    "fng": "https://api.alternative.me/fng/?limit=31",
    "okx_funding": OKX + "/public/funding-rate?instId={inst}",
    "okx_funding_hist": OKX + "/public/funding-rate-history?instId={inst}&limit=30",
    "okx_oi": OKX + "/public/open-interest?instType=SWAP&instId=BTC-USDT-SWAP",
    # coins-denominated history first; the USD aggregate is the fallback
    "okx_oi_hist": OKX + "/rubik/stat/contracts/open-interest-history?instId=BTC-USDT-SWAP&period=1D",
    "okx_oi_vol": OKX + "/rubik/stat/contracts/open-interest-volume?ccy=BTC&period=1D",
    "stablecoins": "https://stablecoins.llama.fi/stablecoincharts/all",
    "binance_cex": "https://api.llama.fi/protocol/binance-cex",
    "kraken": "https://api.kraken.com/0/public/Ticker?pair={pair}",
    "coinbase": "https://api.exchange.coinbase.com/products/BTC-USD/ticker",
    "binance_btc": "https://data-api.binance.vision/api/v3/ticker/price?symbol=BTCUSDT",
    "yahoo": "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=3mo&interval=1d",
    "tv": "https://scanner.tradingview.com/uae/scan",
    "coingecko": "https://api.coingecko.com/api/v3/global",
    "fred": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10",
    "farside": "https://farside.co.uk/btc/",
}
YAHOO = {  # feed -> (url-encoded symbol, divide-by-10-above)
    "dxy": ("DX-Y.NYB", None),
    "us10y": ("%5ETNX", 20.0),
    "vix": ("%5EVIX", None),
    "brent": ("BZ%3DF", None),
    "spx": ("%5EGSPC", None),
    "dfmgi": ("DFMGI.AE", None),
}
# Feeds whose live Yahoo quote (and the current day's bar) can sit on a different
# futures contract than the settled bars. 2026-12-19/22: BZ=F quoted ~87.6-88.5
# live while ICE Brent front-month settled 90.02 (Dec 18) and 90.61 (Dec 21);
# Yahoo later rewrote those bars to the settlements, so the 1-day change read
# -2.3% to -2.7% on days Brent rose. Use completed (prior-day) bars only.
SETTLED_ONLY = {"brent"}


def settled_view(p):
    """Value/asof/series from bars dated (exchange-local) before the live quote's
    day - i.e. the last settlement - for SETTLED_ONLY feeds. Unchanged if none."""
    series, asof = p.get("series") or [], p.get("asof_ts")
    if not series or asof is None:
        return p
    off = _f(p.get("gmtoffset")) or 0.0

    def day(t):
        return datetime.fromtimestamp(t + off, timezone.utc).date()
    prior = [(t, v) for t, v in series if day(t) < day(asof)]
    if not prior:
        return p
    out = dict(p)
    out["value"], out["asof_ts"] = prior[-1][1], prior[-1][0]
    out["series"] = prior
    out["basis"] = "last settlement (live quote can be another contract)"
    return out
TV_INDEX = {"dfmgi": "DFM:DFMGI", "fadgi": "ADX:FADGI"}
TV_COLS = ["name", "close", "change", "Perf.W", "Perf.1M"]
TV_COLS_MIN = ["name", "close", "change"]


# --------------------------------------------------------------------- http

def http_get(url, timeout=TIMEOUT, headers=None, data=None, retries=1):
    """bytes of the response body. Raises RuntimeError after `retries` retries."""
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers={
                "User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.8",
                **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:  # noqa: BLE001 - recorded per feed
            last = e
            if attempt < retries:
                time.sleep(1.0 + attempt)
    raise RuntimeError(f"{type(last).__name__}: {str(last)[:160]}")


def get_json(url, **kw):
    return json.loads(http_get(url, headers={"Accept": "application/json"}, **kw).decode("utf-8"))


def get_text(url, **kw):
    return http_get(url, **kw).decode("utf-8", errors="replace")


# --------------------------------------------------------------------- helpers

def _f(x):
    """Finite float or None (accepts numeric strings)."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(str(x).replace(",", "").strip()) if isinstance(x, str) else float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _ts(x):
    """Epoch seconds from seconds or milliseconds (number or string), else None."""
    v = _f(x)
    if v is None or v <= 0:
        return None
    return int(v / 1000) if v > 1e11 else int(v)


def iso(ts):
    if ts is None:
        return None
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat(timespec="seconds")


def pct(new, base, nd=3):
    """Percent change new vs base; None unless both are finite and base > 0."""
    new, base = _f(new), _f(base)
    if new is None or base is None or base <= 0:
        return None
    return round((new / base - 1.0) * 100.0, nd)


def _clean_series(series):
    """Sorted [(ts, value)] with non-finite values dropped and duplicate ts collapsed."""
    out = {}
    for t, v in series or []:
        t, v = _ts(t), _f(v)
        if t is not None and v is not None:
            out[t] = v
    return sorted(out.items())


def change_calendar(series, value, asof_ts, days, max_extra_days):
    """Percent change of `value` vs the latest point at least `days` days before
    `asof_ts` (6h slack), provided that point is not older than days+max_extra_days."""
    if value is None or asof_ts is None or not series:
        return None
    cutoff = asof_ts - days * DAY + 6 * 3600
    base = None
    for t, v in series:
        if t <= cutoff:
            base = (t, v)
        else:
            break
    if base is None or asof_ts - base[0] > (days + max_extra_days) * DAY:
        return None
    return pct(value, base[1])


def _dedupe_sessions(series, min_gap_h=20):
    """Daily trading bars: drop a bar followed by another less than `min_gap_h`
    later (Yahoo sometimes appends a live duplicate of the current session)."""
    out = []
    for t, v in series:
        if out and t - out[-1][0] < min_gap_h * 3600:
            out[-1] = (t, v)
        else:
            out.append((t, v))
    return out


def change_prev_session(series, value, asof_ts, gmtoffset=None):
    """Trading series: change vs the previous session close.

    With the exchange's `gmtoffset` (seconds, from Yahoo's meta) the base is the
    last bar dated (exchange-local) BEFORE the asof session date - robust to
    Yahoo's mixed bar timestamps. Without it: if the last bar is the
    current/latest session (started at or before asof, < 3.5 days old) the base
    is the bar before it, else the last bar itself. (2026-12-16: the 20 h
    dedupe below merged Monday's bar into Tuesday's, so the S&P 500 read -2.4%
    vs Friday for a -1.3% day.)"""
    if value is None or asof_ts is None or not series:
        return None
    off = _f(gmtoffset)
    if off is not None:
        def day(t):
            return datetime.fromtimestamp(t + off, timezone.utc).date()
        today = day(asof_ts)
        prior = [(t, v) for t, v in series if day(t) < today]
        return pct(value, prior[-1][1]) if prior else None
    s = _dedupe_sessions(series)
    if not s:
        return None
    if s[-1][0] <= asof_ts + 3600 and asof_ts - s[-1][0] < 3.5 * DAY:
        if len(s) < 2:
            return None
        return pct(value, s[-2][1])
    return pct(value, s[-1][1])


def changes(series, value, asof_ts, trading=False, gmtoffset=None):
    """{"d1","d7","d30"} from a fetched history."""
    s = _clean_series(series)
    if trading:
        d1 = change_prev_session(s, value, asof_ts, gmtoffset)
    else:
        d1 = change_calendar(s, value, asof_ts, 1, 1)
    return {"d1": d1,
            "d7": change_calendar(s, value, asof_ts, 7, 4 if trading else 3),
            "d30": change_calendar(s, value, asof_ts, 30, 5)}


def record(name, value=None, *, source, label=None, asof=None, d1=None, d7=None, d30=None,
           ok=None, error=None, **extra):
    """A feed record in the external.json contract shape (plus optional extras)."""
    value = _f(value)
    if ok is None:
        ok = value is not None and error is None
    rec = {"value": value, "d1": d1, "d7": d7, "d30": d30, "unit": UNITS.get(name, ""),
           "label": label, "asof": asof, "source": source, "ok": bool(ok),
           "error": None if ok else (error or "no value")}
    rec.update(extra)
    return rec


def failed(name, source, err):
    return record(name, None, source=source, ok=False, error=str(err)[:300])


# --------------------------------------------------------------------- parsers (pure)

def parse_fng(payload):
    """alternative.me {"data": [{"value","value_classification","timestamp"}...]} (newest first)."""
    rows = (payload or {}).get("data") or []
    pts = []
    for r in rows:
        if isinstance(r, dict):
            t, v = _ts(r.get("timestamp")), _f(r.get("value"))
            if t is not None and v is not None:
                pts.append((t, v, r.get("value_classification")))
    if not pts:
        raise ValueError("fng: no data rows")
    pts.sort()
    t, v, label = pts[-1]
    return {"value": v, "label": label, "asof_ts": t, "series": [(a, b) for a, b, _ in pts]}


def _okx_rows(payload, what):
    if not isinstance(payload, dict):
        raise ValueError(f"{what}: not a JSON object")
    if str(payload.get("code", "0")) != "0":
        raise ValueError(f"{what}: code {payload.get('code')} {payload.get('msg') or ''}".strip())
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{what}: empty data")
    return rows


def parse_okx_funding(payload):
    """public/funding-rate -> current period rate (decimal per 8h)."""
    row = _okx_rows(payload, "okx funding")[0]
    v = _f(row.get("fundingRate"))
    if v is None:
        raise ValueError("okx funding: no fundingRate")
    return {"value": v, "asof_ts": _ts(row.get("ts")), "next_funding_ts": _ts(row.get("fundingTime"))}


def parse_okx_funding_history(payload):
    """public/funding-rate-history -> [(ts, realised rate)] ascending."""
    out = []
    for r in _okx_rows(payload, "okx funding history"):
        if not isinstance(r, dict):
            continue
        v = _f(r.get("realizedRate"))
        if v is None:
            v = _f(r.get("fundingRate"))
        t = _ts(r.get("fundingTime"))
        if t is not None and v is not None:
            out.append((t, v))
    return sorted(out)


def parse_okx_oi(payload):
    """public/open-interest -> open interest in coins (oiCcy)."""
    row = _okx_rows(payload, "okx open interest")[0]
    v = _f(row.get("oiCcy"))
    if v is None:
        raise ValueError("okx open interest: no oiCcy")
    return {"value": v, "asof_ts": _ts(row.get("ts")), "oi_usd": _f(row.get("oiUsd"))}


def parse_okx_oi_history(payload):
    """rubik open-interest history -> (series ascending, basis).

    open-interest-history rows are [ts, oi, oiCcy, oiUsd] -> coins (basis 'coins');
    open-interest-volume rows are [ts, oi, vol] with oi in USD (basis 'usd')."""
    rows = _okx_rows(payload, "okx oi history")
    out, basis = [], None
    for r in rows:
        if not isinstance(r, (list, tuple)) or len(r) < 2:
            continue
        if len(r) >= 4:
            t, v, b = _ts(r[0]), _f(r[2]), "coins"
        else:
            t, v, b = _ts(r[0]), _f(r[1]), "usd"
        if t is not None and v is not None:
            out.append((t, v))
            basis = basis or b
    if not out:
        raise ValueError("okx oi history: no usable rows")
    return sorted(out), basis


def parse_llama_stablecoins(payload):
    """stablecoincharts/all -> total peggedUSD circulating (latest) + daily series."""
    if not isinstance(payload, list):
        raise ValueError("stablecoins: expected a list")
    pts = []
    for r in payload:
        if not isinstance(r, dict):
            continue
        tot = r.get("totalCirculatingUSD")
        if not isinstance(tot, dict):
            tot = r.get("totalCirculating")
        v = _f(tot.get("peggedUSD")) if isinstance(tot, dict) else None
        t = _ts(r.get("date"))
        if t is not None and v is not None and v > 0:
            pts.append((t, v))
    pts = _clean_series(pts)
    if not pts:
        raise ValueError("stablecoins: no peggedUSD points")
    return {"value": pts[-1][1], "asof_ts": pts[-1][0], "series": pts}


_LLAMA_SKIP = {"staking", "pool2", "borrowed", "doublecounted", "liquidstaking", "vesting",
               "offers", "treasury"}


def parse_llama_cex(payload):
    """api.llama.fi/protocol/binance-cex -> total assets (USD) + series.

    Prefers the `tvl` series [{date, totalLiquidityUSD}] (its last point is the
    value, so d1/d7 are internally consistent); falls back to the sum of
    `currentChainTvls` (chain keys only, no '-borrowed'/'staking' style keys)."""
    if not isinstance(payload, dict):
        raise ValueError("binance-cex: not a JSON object")
    pts = []
    for r in payload.get("tvl") or []:
        if isinstance(r, dict):
            t, v = _ts(r.get("date")), _f(r.get("totalLiquidityUSD"))
            if t is not None and v is not None and v > 0:
                pts.append((t, v))
    pts = _clean_series(pts)
    chain_sum = None
    cur = payload.get("currentChainTvls")
    if isinstance(cur, dict):
        vals = [_f(v) for k, v in cur.items()
                if isinstance(k, str) and "-" not in k and k.lower() not in _LLAMA_SKIP]
        vals = [v for v in vals if v is not None]
        chain_sum = sum(vals) if vals else None
    if pts:
        return {"value": pts[-1][1], "asof_ts": pts[-1][0], "series": pts,
                "current_chain_sum": chain_sum}
    if chain_sum:
        return {"value": chain_sum, "asof_ts": None, "series": [], "current_chain_sum": chain_sum}
    raise ValueError("binance-cex: neither tvl series nor currentChainTvls")


def parse_kraken_ticker(payload):
    """Kraken public Ticker -> last trade price (result.<pair>.c[0])."""
    if not isinstance(payload, dict):
        raise ValueError("kraken: not a JSON object")
    if payload.get("error"):
        raise ValueError("kraken: " + "; ".join(str(e) for e in payload["error"])[:200])
    res = payload.get("result")
    if not isinstance(res, dict) or not res:
        raise ValueError("kraken: empty result")
    pair, tick = next(iter(res.items()))
    c = tick.get("c") if isinstance(tick, dict) else None
    v = _f(c[0]) if isinstance(c, list) and c else None
    if v is None:
        raise ValueError("kraken: no last price")
    return {"value": v, "pair": pair}


def parse_coinbase_ticker(payload):
    """Coinbase Exchange product ticker -> price."""
    if not isinstance(payload, dict):
        raise ValueError("coinbase: not a JSON object")
    v = _f(payload.get("price"))
    if v is None:
        raise ValueError("coinbase: no price" + (f" ({payload.get('message')})" if payload.get("message") else ""))
    t = None
    if isinstance(payload.get("time"), str):
        t = _parse_iso_ts(payload["time"])
    return {"value": v, "asof_ts": t}


def _parse_iso_ts(s):
    try:
        s = s.strip().replace("Z", "+00:00")
        m = re.match(r"^(.*?\.\d{1,6})\d*(\+.*)?$", s)  # trim nanoseconds
        if m:
            s = m.group(1) + (m.group(2) or "")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except (ValueError, AttributeError):
        return None


def parse_yahoo_chart(payload, scale_over=None):
    """Yahoo v8 chart -> {value, asof_ts, series}. `scale_over`: any value above it
    is divided by 10 (Yahoo sometimes quotes ^TNX as yield x10)."""
    chart = (payload or {}).get("chart") if isinstance(payload, dict) else None
    if not isinstance(chart, dict):
        raise ValueError("yahoo: no chart object")
    if chart.get("error"):
        err = chart["error"]
        raise ValueError("yahoo: " + (err.get("description") if isinstance(err, dict) else str(err))[:200])
    res = chart.get("result") or []
    if not res or not isinstance(res[0], dict):
        raise ValueError("yahoo: empty result")
    r = res[0]
    meta = r.get("meta") or {}
    ts = r.get("timestamp") or []
    quote = ((r.get("indicators") or {}).get("quote") or [{}])[0] or {}
    closes = quote.get("close") or []

    def sc(v):
        return v / 10.0 if (v is not None and scale_over is not None and v > scale_over) else v

    series = _clean_series([(t, sc(_f(c))) for t, c in zip(ts, closes)])
    value = sc(_f(meta.get("regularMarketPrice")))
    asof = _ts(meta.get("regularMarketTime"))
    if value is None and series:
        value, asof = series[-1][1], series[-1][0]
    if value is None:
        raise ValueError("yahoo: no price")
    if asof is None and series:
        asof = series[-1][0]
    return {"value": value, "asof_ts": asof, "series": series, "symbol": meta.get("symbol"),
            "gmtoffset": _f(meta.get("gmtoffset"))}


def parse_tv_scan(payload, symbol, columns=TV_COLS):
    """TradingView scanner {"data": [{"s", "d": [...]}]} -> {value, d1, d7, d30}
    for one symbol (close, change, Perf.W, Perf.1M)."""
    rows = payload.get("data") if isinstance(payload, dict) else None
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and row.get("s") == symbol and isinstance(row.get("d"), list):
            d = dict(zip(columns, row["d"]))
            v = _f(d.get("close"))
            if v is None:
                raise ValueError(f"tradingview: {symbol} has no close")

            def r3(x):
                x = _f(x)
                return None if x is None else round(x, 3)
            return {"value": v, "d1": r3(d.get("change")), "d7": r3(d.get("Perf.W")),
                    "d30": r3(d.get("Perf.1M"))}
    raise ValueError(f"tradingview: {symbol} not in response")


def parse_coingecko_global(payload):
    """CoinGecko /global -> BTC market-cap dominance (percent)."""
    data = (payload or {}).get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise ValueError("coingecko: no data object")
    v = _f((data.get("market_cap_percentage") or {}).get("btc"))
    if v is None:
        raise ValueError("coingecko: no market_cap_percentage.btc")
    return {"value": v, "asof_ts": _ts(data.get("updated_at"))}


def _date_ts(s):
    try:
        return int(datetime.strptime(s.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    except (ValueError, AttributeError):
        return None


def parse_fred_csv(text):
    """FRED fredgraph.csv (header + 'YYYY-MM-DD,value'; '.' or '' when missing)."""
    pts = []
    for row in csv.reader(io.StringIO(text or "")):
        if len(row) < 2:
            continue
        t, v = _date_ts(row[0]), _f(row[1])
        if t is not None and v is not None:
            pts.append((t, v))
    pts = _clean_series(pts)
    if not pts:
        raise ValueError("fred: no numeric rows")
    return {"value": pts[-1][1], "asof_ts": pts[-1][0], "series": pts}


_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.S | re.I)
_CELL_RE = re.compile(r"<t([dh])\b[^>]*>(.*?)</t[dh]>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_FARSIDE_DATE_RE = re.compile(r"^(\d{1,2})\s+([A-Za-z]{3})[A-Za-z]*\.?\s+(\d{4})$")
_MONTHS = {m: i + 1 for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"))}


def _cell_text(c):
    return re.sub(r"\s+", " ", html.unescape(_TAG_RE.sub(" ", c))).strip()


def parse_flow_number(s):
    """Farside cell -> float ($M). '(12.3)' is negative; '-', '' are None."""
    s = (s or "").replace("−", "-").replace("$", "").replace(",", "").strip()
    if s in ("", "-", "–", "—", "n/a", "N/A"):
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").strip()
    v = _f(s)
    if v is None:
        return None
    return -abs(v) if neg else v


def parse_farside(html_text):
    """farside.co.uk/btc table -> latest dated row's Total ($M) + series of totals.

    Uses the column headed 'Total' when the header lines up with the data rows,
    else the last cell. Summary rows (Total/Average/Maximum/Minimum) have no
    date and are skipped; a dated row whose total is '-' (not yet published)
    is skipped too."""
    total_idx, header_len = None, None
    pts = []
    for row in _ROW_RE.findall(html_text or ""):
        cells = [_cell_text(c) for _, c in _CELL_RE.findall(row)]
        if not cells:
            continue
        low = [c.lower() for c in cells]
        if "total" in low and not _FARSIDE_DATE_RE.match(cells[0]):
            if low[0] != "total":  # a header row, not the 'Total' summary row
                total_idx, header_len = low.index("total"), len(cells)
            continue
        m = _FARSIDE_DATE_RE.match(cells[0])
        if not m:
            continue
        mon = _MONTHS.get(m.group(2).lower())
        if not mon:
            continue
        try:
            t = int(datetime(int(m.group(3)), mon, int(m.group(1)), tzinfo=timezone.utc).timestamp())
        except ValueError:
            continue
        idx = total_idx if (total_idx is not None and header_len == len(cells)) else len(cells) - 1
        v = parse_flow_number(cells[idx])
        if v is not None:
            pts.append((t, v))
    pts = sorted(dict(pts).items())
    if not pts:
        raise ValueError("farside: no dated row with a numeric Total")
    return {"value": pts[-1][1], "asof_ts": pts[-1][0], "series": pts}


# --------------------------------------------------------------------- history csv

def load_history(path):
    """{feed: {date_utc: value}} from external_history.csv (missing file -> {})."""
    hist = {}
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                d, feed, v = (row.get("date_utc") or "").strip(), (row.get("feed") or "").strip(), _f(row.get("value"))
                if d and feed and v is not None and _date_ts(d) is not None:
                    hist.setdefault(feed, {})[d] = v
    except FileNotFoundError:
        pass
    except Exception as e:  # noqa: BLE001 - a corrupt history must not stop the run
        print(f"[external] history unreadable ({e}); starting fresh", file=sys.stderr)
    return hist


def upsert_history(hist, date_utc, feed, value):
    v = _f(value)
    if v is not None:
        hist.setdefault(feed, {})[date_utc] = v


def save_history(path, hist, today, keep_days=HISTORY_KEEP_DAYS):
    lo = (datetime.strptime(today, "%Y-%m-%d") - timedelta(days=keep_days)).strftime("%Y-%m-%d")
    rows = [(d, feed, v) for feed, byd in hist.items() for d, v in byd.items() if d >= lo]
    rows.sort()
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["date_utc", "feed", "value"])
        for d, feed, v in rows:
            w.writerow([d, feed, repr(float(v))])
    os.replace(tmp, path)


def changes_from_history(byd, today, value, tolerance=None):
    """{"d1","d7","d30"} of `value` (today's) vs the CSV value N days earlier,
    taking the latest recorded date <= today-N within a small tolerance."""
    tolerance = tolerance or {1: 1, 7: 3, 30: 5}
    out = {"d1": None, "d7": None, "d30": None}
    if not byd or _f(value) is None:
        return out
    t0 = datetime.strptime(today, "%Y-%m-%d")
    dates = sorted(d for d in byd if d < today)
    for n, key in ((1, "d1"), (7, "d7"), (30, "d30")):
        target = (t0 - timedelta(days=n)).strftime("%Y-%m-%d")
        lo = (t0 - timedelta(days=n + tolerance[n])).strftime("%Y-%m-%d")
        cands = [d for d in dates if lo <= d <= target]
        if cands:
            out[key] = pct(value, byd[cands[-1]])
    return out


# --------------------------------------------------------------------- fetchers

def fetch_fng():
    url = URLS["fng"]
    p = parse_fng(get_json(url))
    return {"fng": record("fng", p["value"], source=url, label=p["label"], asof=iso(p["asof_ts"]),
                          **changes(p["series"], p["value"], p["asof_ts"]))}


def fetch_funding(name, inst, now_ts):
    url = URLS["okx_funding"].format(inst=inst)
    p = parse_okx_funding(get_json(url))
    extra = {"next_funding_utc": iso(p.get("next_funding_ts")), "mean7": None, "inst": inst}
    try:
        hist = parse_okx_funding_history(get_json(URLS["okx_funding_hist"].format(inst=inst)))
        last7 = [v for t, v in hist if t >= now_ts - 7 * DAY]
        if last7:
            extra["mean7"] = round(sum(last7) / len(last7), 10)
            extra["last_settled"] = hist[-1][1]
    except Exception as e:  # noqa: BLE001
        extra["history_error"] = str(e)[:200]
    return {name: record(name, p["value"], source=url, asof=iso(p.get("asof_ts") or now_ts), **extra)}


def fetch_btc_oi(now_ts):
    url = URLS["okx_oi"]
    p = parse_okx_oi(get_json(url))
    asof = p.get("asof_ts") or now_ts
    ch, basis, herr = {"d1": None, "d7": None, "d30": None}, None, None
    for key in ("okx_oi_hist", "okx_oi_vol"):
        try:
            series, basis = parse_okx_oi_history(get_json(URLS[key]))
        except Exception as e:  # noqa: BLE001
            herr = f"{key}: {str(e)[:150]}"
            continue
        if basis == "coins":
            ch = changes(series, p["value"], asof)
        else:  # USD aggregate: compare like with like (latest USD point vs older USD points)
            ch = changes(series, series[-1][1], series[-1][0])
        break
    extra = {"oi_usd": p.get("oi_usd"), "d_basis": basis}
    if herr and basis is None:
        extra["history_error"] = herr
    return {"btc_oi_okx": record("btc_oi_okx", p["value"], source=url, asof=iso(asof), **ch, **extra)}


def fetch_stablecoins():
    url = URLS["stablecoins"]
    p = parse_llama_stablecoins(get_json(url))
    return {"stablecoin_supply_usd": record(
        "stablecoin_supply_usd", p["value"], source=url, asof=iso(p["asof_ts"]),
        **changes(p["series"], p["value"], p["asof_ts"]))}


def fetch_binance_cex():
    url = URLS["binance_cex"]
    p = parse_llama_cex(get_json(url))
    ch = changes(p["series"], p["value"], p["asof_ts"]) if p["series"] else {}
    return {"binance_cex_assets_usd": record(
        "binance_cex_assets_usd", p["value"], source=url, asof=iso(p["asof_ts"]),
        current_chain_sum=p.get("current_chain_sum"), **ch)}


def fetch_kraken(now_ts):
    out = {}
    for name, pair in (("usdt_usd_kraken", "USDTZUSD"), ("btc_usd_kraken", "XBTUSD")):
        url = URLS["kraken"].format(pair=pair)
        try:
            p = parse_kraken_ticker(get_json(url))
            out[name] = record(name, p["value"], source=url, asof=iso(int(time.time())))
        except Exception as e:  # noqa: BLE001
            out[name] = failed(name, url, e)
    return out


def fetch_coinbase(now_ts):
    url = URLS["coinbase"]
    p = parse_coinbase_ticker(get_json(url))
    return {"btc_usd_coinbase": record("btc_usd_coinbase", p["value"], source=url,
                                       asof=iso(p.get("asof_ts") or int(time.time())))}


def parse_binance_price(payload):
    """data-api.binance.vision /ticker/price {"symbol": "BTCUSDT", "price": "47974.14"}."""
    if not isinstance(payload, dict) or payload.get("price") is None:
        raise ValueError("binance: no price")
    v = _f(payload.get("price"))
    if v is None or v <= 0:
        raise ValueError("binance: bad price")
    return {"value": v}


def fetch_binance_btc(now_ts=None):
    url = URLS["binance_btc"]
    p = parse_binance_price(get_json(url))
    return {"btc_usdt_binance": record("btc_usdt_binance", p["value"], source=url,
                                       asof=iso(int(time.time())))}


def fetch_venue_quotes(now_ts):
    """Binance BTCUSDT, Kraken (USDT/USD, BTC/USD) and Coinbase BTC/USD fetched AT
    THE SAME MOMENT. The venue check compares Binance with the others; until
    2026-12-09 the Binance price came from the market-data step 30-60 s earlier,
    which read as a -0.74% 'gap' while BTC was moving fast."""
    jobs = {"binance": lambda: fetch_binance_btc(now_ts), "kraken": lambda: fetch_kraken(now_ts),
            "coinbase": lambda: fetch_coinbase(now_ts)}
    out = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {k: ex.submit(fn) for k, fn in jobs.items()}
        for k, f in futs.items():
            try:
                out.update(f.result() or {})
            except Exception as e:  # noqa: BLE001
                names = {"binance": ["btc_usdt_binance"], "kraken": ["usdt_usd_kraken", "btc_usd_kraken"],
                         "coinbase": ["btc_usd_coinbase"]}[k]
                for n in names:
                    out[n] = failed(n, URLS.get("binance_btc" if k == "binance" else k, ""), e)
    return out


def fetch_yahoo(name):
    sym, scale = YAHOO[name]
    url = URLS["yahoo"].format(sym=sym)
    p = parse_yahoo_chart(get_json(url), scale_over=scale)
    # The last few daily bars as fetched, kept for diagnosis (2026-12-22: they
    # showed BZ=F's live quote on another contract than its settled bars).
    tail = [[iso(t), round(v, 4)] for t, v in p["series"][-3:]]
    extra = {}
    if name in SETTLED_ONLY:
        p = settled_view(p)
        if p.get("basis"):
            extra["basis"] = p["basis"]
    return {name: record(name, p["value"], source=url, asof=iso(p["asof_ts"]), bars_tail=tail, **extra,
                         **changes(p["series"], p["value"], p["asof_ts"], trading=True,
                                   gmtoffset=p.get("gmtoffset")))}


def fetch_tv_indices():
    """{symbol: parsed} for both UAE indices via one scanner call."""
    syms = list(TV_INDEX.values())
    last = None
    for cols in (TV_COLS, TV_COLS_MIN):
        body = json.dumps({"symbols": {"tickers": syms, "query": {"types": []}},
                           "columns": cols}).encode()
        try:
            payload = json.loads(http_get(URLS["tv"], data=body, headers={
                "Content-Type": "application/json", "Accept": "application/json"}).decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            last = e
            continue
        out = {}
        for s in syms:
            try:
                out[s] = parse_tv_scan(payload, s, cols)
            except Exception as e:  # noqa: BLE001
                out[s] = e
        return out
    raise RuntimeError(f"tradingview scanner: {last}")


def fetch_uae_indices(now_ts):
    out = {}
    try:
        tv = fetch_tv_indices()
    except Exception as e:  # noqa: BLE001
        tv = {s: e for s in TV_INDEX.values()}
    try:
        out.update(fetch_yahoo("dfmgi"))
        # Yahoo's DFMGI.AE series is often too short for a previous-session base
        # (d1/d30 come back empty), and finalize() then fills d1 from our own
        # once-a-day snapshots - an intraday value vs yesterday's run, and 0.0 on
        # weekends (2026-12-18/20). TradingView's session changes are the right
        # basis (as for FADGI), so take any missing d-field from there first.
        p = tv.get(TV_INDEX["dfmgi"])
        if isinstance(p, dict):
            rec = out["dfmgi"]
            filled = [k for k in ("d1", "d7", "d30") if rec.get(k) is None and p.get(k) is not None]
            for k in filled:
                rec[k] = p[k]
            if filled:
                rec["d_from_tv"] = filled
    except Exception as e:  # noqa: BLE001
        p = tv.get(TV_INDEX["dfmgi"])
        if isinstance(p, dict):
            out["dfmgi"] = record("dfmgi", p["value"], source=URLS["tv"] + " (DFM:DFMGI)",
                                  asof=iso(now_ts), d1=p["d1"], d7=p["d7"], d30=p["d30"],
                                  fallback_reason=f"yahoo: {str(e)[:120]}")
        else:
            out["dfmgi"] = failed("dfmgi", URLS["yahoo"].format(sym=YAHOO["dfmgi"][0]),
                                  f"yahoo: {e}; tradingview: {p}")
    p = tv.get(TV_INDEX["fadgi"])
    if isinstance(p, dict):
        out["fadgi"] = record("fadgi", p["value"], source=URLS["tv"] + " (ADX:FADGI)",
                              asof=iso(now_ts), d1=p["d1"], d7=p["d7"], d30=p["d30"])
    else:
        out["fadgi"] = failed("fadgi", URLS["tv"] + " (ADX:FADGI)", p)
    return out


def fetch_coingecko(now_ts):
    url = URLS["coingecko"]
    p = parse_coingecko_global(get_json(url))
    return {"btc_dominance": record("btc_dominance", p["value"], source=url,
                                    asof=iso(p.get("asof_ts") or now_ts))}


def fetch_fred():
    url = URLS["fred"]
    p = parse_fred_csv(get_text(url, headers={"Accept": "text/csv"}))
    return {"real_yield_10y": record("real_yield_10y", p["value"], source=url, asof=iso(p["asof_ts"]),
                                     **changes(p["series"], p["value"], p["asof_ts"], trading=True,
                                   gmtoffset=p.get("gmtoffset")))}


def fetch_farside():
    url = URLS["farside"]
    p = parse_farside(get_text(url, headers={"Accept": "text/html,application/xhtml+xml"}))
    last5 = [v for _, v in p["series"][-5:]]
    return {"btc_etf_flow_usd_m": record("btc_etf_flow_usd_m", p["value"], source=url,
                                         asof=iso(p["asof_ts"]), sum5=round(sum(last5), 1),
                                         n_days=len(p["series"]))}


def _tasks(now_ts):
    """[(feed names it covers, source for errors, callable)]."""
    y = URLS["yahoo"]
    t = [
        (["fng"], URLS["fng"], fetch_fng),
        (["btc_funding_okx"], URLS["okx_funding"].format(inst="BTC-USDT-SWAP"),
         lambda: fetch_funding("btc_funding_okx", "BTC-USDT-SWAP", now_ts)),
        (["eth_funding_okx"], URLS["okx_funding"].format(inst="ETH-USDT-SWAP"),
         lambda: fetch_funding("eth_funding_okx", "ETH-USDT-SWAP", now_ts)),
        (["btc_oi_okx"], URLS["okx_oi"], lambda: fetch_btc_oi(now_ts)),
        (["stablecoin_supply_usd"], URLS["stablecoins"], fetch_stablecoins),
        (["binance_cex_assets_usd"], URLS["binance_cex"], fetch_binance_cex),
        (["usdt_usd_kraken", "btc_usd_kraken", "btc_usd_coinbase", "btc_usdt_binance"],
         URLS["kraken"].format(pair="USDTZUSD,XBTUSD"), lambda: fetch_venue_quotes(now_ts)),
        (["dfmgi", "fadgi"], URLS["tv"], lambda: fetch_uae_indices(now_ts)),
        (["btc_dominance"], URLS["coingecko"], lambda: fetch_coingecko(now_ts)),
        (["real_yield_10y"], URLS["fred"], fetch_fred),
        (["btc_etf_flow_usd_m"], URLS["farside"], fetch_farside),
    ]
    for name in ("dxy", "us10y", "vix", "brent", "spx"):
        t.append(([name], y.format(sym=YAHOO[name][0]), (lambda n=name: fetch_yahoo(n))))
    return t


def _run_task(task):
    names, source, fn = task
    try:
        got = fn() or {}
    except Exception as e:  # noqa: BLE001
        got = {}
        err = e
    else:
        err = None
    out = {}
    for n in names:
        out[n] = got.get(n) or failed(n, source, err if err is not None else "no result")
    return out


def collect(now=None, workers=6):
    """Fetch every feed; returns {name: record} in FEEDS order. Never raises."""
    now = now or datetime.now(timezone.utc)
    now_ts = int(now.timestamp())
    feeds = {}
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_run_task, _tasks(now_ts)):
                feeds.update(res)
    except Exception as e:  # noqa: BLE001 - should not happen; record it everywhere
        for n in FEEDS:
            feeds.setdefault(n, failed(n, "", f"collector: {e}"))
    return {n: feeds.get(n) or failed(n, "", "not fetched") for n in FEEDS}


def finalize(feeds, hist, today, prev=None, now_iso=None):
    """Fill missing d-fields from the CSV history, carry last_ok_utc, and upsert
    today's values into `hist`. Mutates and returns `feeds`."""
    prev_feeds = (prev or {}).get("feeds") if isinstance(prev, dict) else None
    prev_feeds = prev_feeds if isinstance(prev_feeds, dict) else {}
    for name, rec in feeds.items():
        if rec.get("ok") and rec.get("value") is not None:
            if name not in NO_PCT_FEEDS:
                hch = changes_from_history(hist.get(name) or {}, today, rec["value"])
                for k in ("d1", "d7", "d30"):
                    if rec.get(k) is None and hch[k] is not None:
                        rec[k] = hch[k]
                        rec.setdefault("d_from_history", []).append(k)
            upsert_history(hist, today, name, rec["value"])
            rec["last_ok_utc"] = now_iso
        else:
            p = prev_feeds.get(name) if isinstance(prev_feeds.get(name), dict) else {}
            rec["last_ok_utc"] = p.get("last_ok_utc") or (p.get("asof") if p.get("ok") else None)
    return feeds


def write_json(path, doc):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def main(out_path=None, history_path=None, now=None):
    try:
        now = now or datetime.now(timezone.utc)
        out_path = Path(out_path or EXTERNAL_PATH)
        history_path = Path(history_path or HISTORY_PATH)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = now.astimezone(timezone.utc).isoformat(timespec="seconds")
        today = now.astimezone(timezone.utc).strftime("%Y-%m-%d")
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            prev = {}
        hist = load_history(history_path)
        feeds = finalize(collect(now), hist, today, prev, now_iso)
        write_json(out_path, {"generated_at_utc": now_iso, "feeds": feeds})
        try:
            save_history(history_path, hist, today)
        except Exception as e:  # noqa: BLE001
            print(f"[external] history not saved: {e}", file=sys.stderr)
        n_ok = sum(1 for r in feeds.values() if r.get("ok"))
        print(f"[external] {n_ok}/{len(feeds)} feeds ok -> {out_path}")
        for name, r in feeds.items():
            if r.get("ok"):
                print(f"  ok   {name:24s} {r['value']:.6g} {r.get('unit')}"
                      f"  d1={r.get('d1')} d7={r.get('d7')} d30={r.get('d30')}")
            else:
                print(f"  FAIL {name:24s} {r.get('error')}")
    except Exception as e:  # noqa: BLE001 - never fail the workflow over context data
        print(f"[external] unexpected error: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

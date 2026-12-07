#!/usr/bin/env python3
"""Offline replay of engine.analyze() on completed daily bars (merge gate).

Modes
  default   replay every bar-based asset in data/snapshot.json (plus the UAE
            names in data/uae_bars.json, the settled-bar store) using completed
            bars only: the rating for date D sees bars up to and including D.
  --long    download BTCUSDT / ETHUSDT daily klines since 2017 from
            data-api.binance.vision (paged by startTime, limit 1000), cache them
            in data/backtest_cache/ and replay those (needs network; the cache
            is reused and extended on later runs).

Report (text on stdout, JSON with --out)
  band table      per market and band: n, n_days, mean/median/hit of the 7- and
                  30-calendar-day forward return (first close on/after D+h)
  flips_per_30d   band changes per ticker per 30 days
  ic              mean per-date cross-sectional Spearman IC of score vs fwd7
                  (dates with >= 5 names) - can the score RANK assets?
  ts_ic           per-ticker time-series Spearman of score vs fwd7 - TIMING
  spread          BUY+STRONG BUY minus SELL+STRONG SELL mean fwd7
  baseline_sma50  the same spread for 'close above the 50-day average with a
                  0.5% buffer' - any engine change should beat this
  stop_target     BUY+ entries: stop or target 1 first within 30 bars
  strategies      per ticker: follow the band (long on BUY+, else cash),
                  SMA50 filter, buy-and-hold, plain periodic DCA, band-gated and
                  trend-gated DCA (contributions wait in cash until the gate
                  opens; never sells)
  segments        the same headline numbers per calendar year (--long) or
                  pre-live / live (snapshot mode)
All intervals are moving-block bootstrap 90% intervals (block 7 days or 7
steps, 500 resamples, fixed seed), because forward windows overlap and assets
move together.

The engine is imported lazily from --engine (default ./engine.py) and called
the way its current analyze() signature allows (ref=/prev= are passed only if
accepted), so the harness survives engine API changes and can compare two
engine files.

Usage:
  python3 advisor/backtest.py [--snapshot S] [--uae-bars U] [--out O]
  python3 advisor/backtest.py --long [--symbols BTCUSDT,ETHUSDT] [--cache-dir D] [--out O]
Stdlib only. Not financial advice.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import evaluate as ev  # noqa: E402  (shared statistics; stdlib-only module)

DUBAI = timezone(timedelta(hours=4))
BANDS = ev.BANDS
BUY_PLUS = ev.BUY_PLUS
SELL_PLUS = ev.SELL_PLUS
MARKETS = ev.MARKETS
HORIZONS = (7, 30)
MAX_GAP_DAYS = 7
LIVE_START = date(2026, 7, 17)       # first live signals.json
DEFAULT_WINDOW = 400                 # bars handed to analyze() (the live fetch keeps 400)
DEFAULT_MIN_BARS = 55
FEE_CRYPTO = 0.001                   # Binance spot taker
FEE_STOCK = 0.0015                   # UAE broker, approximate (minimum ticket not modelled)
TREND_BUFFER = 0.005                 # 0.5% hysteresis around the 50-day average
STOP_TARGET_BARS = 30
BLOCK = 7
N_BOOT = 500
SEED = 20261207

KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
LONG_START = date(2017, 1, 1)
HTTP_TIMEOUT = 20
DAY_MS = 86400 * 1000


# --------------------------------------------------------------------------- engine loading

class EngineAdapter:
    """Calls engine.analyze(ticker, asset, ...) with only the keyword arguments
    the current signature accepts (ref / prev / now)."""

    def __init__(self, module):
        self.module = module
        self.fn = getattr(module, "analyze")
        try:
            params = inspect.signature(self.fn).parameters
        except (TypeError, ValueError):
            params = {}
        self.params = list(params)
        self.var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        self.min_bars = getattr(module, "MIN_BARS", DEFAULT_MIN_BARS)
        self.fallbacks = 0

    def _kwargs(self, ref, prev):
        kw = {}
        for name, val in (("ref", ref), ("prev", prev), ("now", ref)):
            if name in self.params or (self.var_kw and name in ("ref", "prev")):
                kw[name] = val
        return kw

    def __call__(self, ticker, asset, ref=None, prev=None):
        kw = self._kwargs(ref, prev)
        try:
            return self.fn(ticker, asset, **kw)
        except TypeError as e:
            if not kw or "argument" not in str(e):
                raise
            # the signature looked compatible but the call was not (API drift)
            self.fallbacks += 1
            return self.fn(ticker, asset)


def load_engine(path=None):
    """Import engine.py from `path` under a private module name (no clash with
    an already imported `engine`). Its directory goes on sys.path so its own
    optional imports (overlays, ledger) resolve next to it."""
    path = os.path.abspath(path or os.path.join(HERE, "engine.py"))
    d = os.path.dirname(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    name = "_bt_engine_" + hashlib.sha1(path.encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    with open(path, "rb") as f:
        sha = hashlib.sha1(f.read()).hexdigest()
    return mod, path, sha


# --------------------------------------------------------------------------- bars

def _num(v):
    return ev._num(v)


def bar_date(bar, tz):
    return ev._bar_date(bar.get("t"), tz)


def _t_of(d):
    """Epoch seconds of a UAE store date (06:00 UTC = 10:00 Dubai, as Yahoo stamps it)."""
    return int(datetime(d.year, d.month, d.day, 6, 0, tzinfo=timezone.utc).timestamp())


def completed_bars(asset, ref):
    """Valid, completed, de-duplicated bars of a snapshot asset (UAE placeholders dropped)."""
    crypto = (asset.get("kind") or "") == "crypto"
    tz = timezone.utc if crypto else DUBAI
    loc = ref.astimezone(tz) if ref else None
    out, days = [], []
    for b in asset.get("bars") or []:
        if not isinstance(b, dict):
            continue
        c = _num(b.get("c"))
        d = bar_date(b, tz)
        if c is None or c <= 0 or d is None:
            continue
        flag = b.get("settled")
        if isinstance(flag, bool):
            done = flag
        elif loc is None:
            done = True
        elif crypto:
            done = d < loc.date()
        else:
            done = d < loc.date() or (d == loc.date() and (loc.hour, loc.minute) >= (15, 15))
        if not done:
            continue
        nb = {"t": b.get("t"), "o": _num(b.get("o")), "h": _num(b.get("h")),
              "l": _num(b.get("l")), "c": c, "v": _num(b.get("v"))}
        if days and days[-1] == d:
            out[-1] = nb
            continue
        out.append(nb)
        days.append(d)
    if not crypto:
        kept = []
        for b in out:
            if kept and ev._is_placeholder(b, kept[-1]["c"]):
                continue
            kept.append(b)
        out = kept
    return out


def store_bars(store, ticker, ref=None):
    """Bars of one ticker from data/uae_bars.json (contract 2), served like
    uae_store.bars_for: holidays and placeholders dropped, missing h/l filled
    from o/c, an unsettled bar only once its Dubai date is past."""
    if not isinstance(store, dict):
        return []
    days = ((store.get("bars") or {}).get(ticker)) or {}
    holidays = set(store.get("holidays") or [])
    today = (ref or datetime.now(timezone.utc)).astimezone(DUBAI).date()
    out, prev = [], None
    for ds, b in sorted(days.items()):
        if ds in holidays or not isinstance(b, dict):
            continue
        d = ev._to_date(ds)
        c = _num(b.get("c"))
        if d is None or c is None or c <= 0:
            continue
        if ev._is_placeholder(b, prev):
            continue
        if not b.get("settled") and d >= today:
            continue
        o, h, l = _num(b.get("o")), _num(b.get("h")), _num(b.get("l"))
        known = [x for x in (o, c) if x is not None]
        out.append({"t": _t_of(d), "o": o, "h": h if h is not None else max(known),
                    "l": l if l is not None else min(known), "c": c, "v": _num(b.get("v"))})
        prev = c
    return out


def merge_bars(primary, secondary, tz):
    """Union by market date; `primary` wins on a shared date."""
    by = {}
    for b in secondary:
        d = bar_date(b, tz)
        if d is not None:
            by[d] = b
    for b in primary:
        d = bar_date(b, tz)
        if d is not None:
            by[d] = b
    return [by[d] for d in sorted(by)]


def market_of(kind, source):
    return ev.market_of(kind, source)


def assets_from_snapshot(snapshot, store=None, tickers=None):
    """{ticker: {meta..., bars}} of every asset that has completed bars."""
    ref = ev._to_dt((snapshot or {}).get("fetched_at_utc")) or ev._to_dt((snapshot or {}).get("fetched_at_epoch"))
    out = {}
    for t, a in ((snapshot or {}).get("assets") or {}).items():
        if not isinstance(a, dict) or (tickers and t not in tickers):
            continue
        kind = a.get("kind") or "crypto"
        bars = completed_bars(a, ref)
        if kind != "crypto" and store:
            bars = merge_bars(store_bars(store, t, ref), bars, DUBAI)
        if bars:
            out[t] = {"kind": kind, "source": a.get("source") or "", "name": a.get("name"),
                      "currency": a.get("currency"), "market": a.get("market"), "bars": bars}
    # store-only UAE names (e.g. TradingView ADX names building history)
    if isinstance(store, dict):
        for t in (store.get("bars") or {}):
            if t in out or (tickers and t not in tickers):
                continue
            bars = store_bars(store, t, ref)
            if not bars:
                continue
            meta = ((snapshot or {}).get("assets") or {}).get(t) or {}
            src = meta.get("source") or ""
            if not src:
                last_src = next((b.get("src") for _d, b in sorted(store["bars"][t].items(), reverse=True)
                                 if isinstance(b, dict) and b.get("src")), "")
                src = (f"tradingview:ADX:{t}" if str(last_src).startswith("tradingview")
                       else f"yahoo:{t}" if str(last_src).startswith("yahoo") else str(last_src))
            out[t] = {"kind": "stock", "source": src, "name": meta.get("name"),
                      "currency": meta.get("currency") or "AED", "market": meta.get("market"),
                      "bars": bars}
    return out, ref


# --------------------------------------------------------------------------- long history (network)

def parse_klines(payload):
    """Binance kline arrays -> bars {t (open time, s), o, h, l, c, v, close_ms}."""
    out = []
    for k in payload or []:
        try:
            out.append({"t": int(k[0]) // 1000, "o": float(k[1]), "h": float(k[2]), "l": float(k[3]),
                        "c": float(k[4]), "v": float(k[5]), "close_ms": int(k[6])})
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _http_json(url, timeout=HTTP_TIMEOUT, opener=None):
    req = urllib.request.Request(url, headers={"User-Agent": "advisor-backtest/1.0",
                                               "Accept": "application/json"})
    op = opener or urllib.request.urlopen
    with op(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_klines(symbol, start, now=None, fetch=None, log=print, max_pages=60):
    """All completed daily klines of `symbol` from `start` (date) until now.
    `fetch(url)` -> parsed JSON (injectable for tests)."""
    now = now or datetime.now(timezone.utc)
    fetch = fetch or (lambda u: _http_json(u))
    start_ms = int(datetime(start.year, start.month, start.day, tzinfo=timezone.utc).timestamp() * 1000)
    now_ms = int(now.timestamp() * 1000)
    bars = []
    for _page in range(max_pages):
        url = f"{KLINES_URL}?symbol={symbol}&interval=1d&startTime={start_ms}&limit=1000"
        rows = None
        for attempt in range(3):
            try:
                rows = fetch(url)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    raise RuntimeError(f"{symbol}: {type(e).__name__}: {e}") from None
                time.sleep(1.5 * (attempt + 1))
        page = parse_klines(rows)
        if not page:
            break
        bars.extend(page)
        nxt = page[-1]["t"] * 1000 + DAY_MS
        if len(page) < 1000 or nxt > now_ms or nxt <= start_ms:
            break
        start_ms = nxt
    done = [b for b in bars if b["close_ms"] < now_ms]
    by = {b["t"]: b for b in done}
    return [by[t] for t in sorted(by)]


def load_long(symbols, cache_dir, since=LONG_START, now=None, fetch=None, offline=False, log=print):
    """{symbol: bars} from cache, extended from the API. Never raises; per-symbol errors returned."""
    now = now or datetime.now(timezone.utc)
    out, errors = {}, {}
    for sym in symbols:
        path = os.path.join(cache_dir, f"{sym}_1d.json")
        cached = []
        try:
            with open(path, encoding="utf-8") as f:
                cached = (json.load(f) or {}).get("bars") or []
        except FileNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001
            errors[sym] = f"cache unreadable: {e}"
        bars = list(cached)
        if not offline:
            start = since
            if cached:
                last = datetime.fromtimestamp(cached[-1]["t"], timezone.utc).date()
                start = last + timedelta(days=1)
            try:
                if start <= now.date() - timedelta(days=1):
                    new = fetch_klines(sym, start, now, fetch, log)
                    by = {b["t"]: b for b in cached}
                    for b in new:
                        by[b["t"]] = b
                    bars = [by[t] for t in sorted(by)]
                    if new:
                        os.makedirs(cache_dir, exist_ok=True)
                        tmp = path + ".tmp"
                        with open(tmp, "w", encoding="utf-8") as f:
                            json.dump({"symbol": sym, "interval": "1d", "source": KLINES_URL,
                                       "updated_utc": now.isoformat(timespec="seconds"), "bars": bars},
                                      f, separators=(",", ":"))
                        os.replace(tmp, path)
            except Exception as e:  # noqa: BLE001
                errors[sym] = str(e)
        if bars:
            out[sym] = bars
        elif sym not in errors:
            errors[sym] = "no bars (offline and no cache)" if offline else "no bars returned"
    return out, errors


# --------------------------------------------------------------------------- replay

def _ref_after(d, crypto):
    """A moment at which the bar dated d is complete."""
    if crypto:
        return datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(days=1, seconds=60)
    return datetime(d.year, d.month, d.day, 15, 30, tzinfo=DUBAI).astimezone(timezone.utc)


def trend_states(closes, sma50s, buffer=TREND_BUFFER):
    """'above' / 'below' with a +/-buffer hysteresis around the 50-day average."""
    out, st = [], None
    for c, s in zip(closes, sma50s):
        if s is None:
            out.append(None)
            continue
        if c > s * (1 + buffer):
            st = "above"
        elif c < s * (1 - buffer):
            st = "below"
        elif st is None:
            st = "above" if c >= s else "below"
        out.append(st)
    return out


def _sma_series(vals, n):
    out, s = [None] * len(vals), 0.0
    for i, v in enumerate(vals):
        s += v
        if i >= n:
            s -= vals[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def forward_returns(dates, closes, i, h, max_gap=MAX_GAP_DAYS):
    """% return from close i to the first close dated on/after dates[i] + h days."""
    target = dates[i] + timedelta(days=h)
    for j in range(i + 1, len(dates)):
        if dates[j] >= target:
            if (dates[j] - target).days > max_gap:
                return None
            return (closes[j] / closes[i] - 1.0) * 100.0
    return None


def replay_asset(adapter, ticker, meta, window=DEFAULT_WINDOW, errors=None):
    """Rows {ticker, market, date, band, score, close, fwd7, fwd30, trend, stop, t1, rr,
    buy_allowed, status} for every completed bar from MIN_BARS on."""
    errors = errors if errors is not None else []
    kind = meta.get("kind") or "crypto"
    crypto = kind == "crypto"
    tz = timezone.utc if crypto else DUBAI
    bars = meta["bars"]
    dates = [bar_date(b, tz) for b in bars]
    closes = [b["c"] for b in bars]
    s50 = _sma_series(closes, 50)
    s200 = _sma_series(closes, 200)
    trend = trend_states(closes, s50)
    market = market_of(kind, meta.get("source"))
    rows, prev = [], None
    start = max(0, int(adapter.min_bars or DEFAULT_MIN_BARS) - 1)
    for i in range(start, len(bars)):
        sub = bars[max(0, i - window + 1): i + 1]
        a = {"kind": kind, "source": meta.get("source"), "name": meta.get("name"),
             "currency": meta.get("currency"), "market": meta.get("market"), "ticker": ticker,
             "bars": sub, "last": closes[i]}
        try:
            r = adapter(ticker, a, ref=_ref_after(dates[i], crypto), prev=prev)
        except Exception as e:  # noqa: BLE001
            if len(errors) < 50:
                errors.append(f"{ticker} {dates[i]}: {type(e).__name__}: {e}")
            prev = None
            continue
        if not isinstance(r, dict):
            continue
        prev = r
        band = r.get("signal")
        row = {"ticker": ticker, "market": market, "date": dates[i], "i": i, "band": band,
               "score": _num(r.get("score")), "close": closes[i], "trend": trend[i],
               "above200": (closes[i] > s200[i]) if s200[i] is not None else None,
               "status": r.get("status"), "stop": _num(r.get("stop_suggest")),
               "t1": _num(r.get("target1")), "rr": _num(r.get("rr")),
               "buy_allowed": r.get("buy_allowed")}
        for h in HORIZONS:
            row[f"fwd{h}"] = forward_returns(dates, closes, i, h)
        rows.append(row)
    return rows, dates, closes


def rated(rows):
    return [r for r in rows if r.get("band") in BANDS and (r.get("status") in (None, "", "RATED"))]


# --------------------------------------------------------------------------- strategies

def _path(rows):
    """Steps (ret_next, band_on, trend_on) of a ticker's rated rows in date order."""
    rs = sorted(rated(rows), key=lambda r: r["date"])
    steps = []
    for a, b in zip(rs, rs[1:]):
        if a["close"] and b["close"]:
            steps.append((b["close"] / a["close"] - 1.0, a["band"] in BUY_PLUS, a["trend"] == "above"))
    return rs, steps


def run_switch(steps, which, fee):
    """Long/cash switching on gate `which` (1=band, 2=trend, None=always long).
    Returns (total_return, max_drawdown, exposure, switches, log_growth)."""
    eq, pk, mdd, pos, sw, inn, lg = 1.0, 1.0, 0.0, 0, 0, 0, 0.0
    for st in steps:
        want = 1 if which is None else (1 if st[which] else 0)
        if want != pos:
            eq *= 1 - fee
            lg += math.log(1 - fee)
            sw += 1
            pos = want
        if pos:
            eq *= 1 + st[0]
            lg += math.log(max(1e-12, 1 + st[0]))
            inn += 1
        pk = max(pk, eq)
        mdd = min(mdd, eq / pk - 1)
    n = len(steps)
    return eq - 1, mdd, (inn / n if n else None), sw, lg


def run_dca(steps, which, period, fee):
    """Periodic contributions of 1 (every `period` steps from step 0). which=None:
    invest at once; else contributions wait in cash until the gate is open, then
    all cash is invested at that close. Never sells. Returns (multiple - 1, invested)."""
    units = cash = invested = 0.0
    px = 1.0
    for k, st in enumerate(steps):
        if k % period == 0:
            cash += 1.0
            invested += 1.0
        if cash > 0 and (which is None or st[which]):
            units += cash * (1 - fee) / px
            cash = 0.0
        px *= 1 + st[0]
    if invested <= 0:
        return None, 0.0
    return (units * px + cash) / invested - 1.0, invested


def switch_log_steps(steps, which, fee):
    """Per-step log growth of long/cash switching (fee charged on the switch step)."""
    out, pos = [], 0
    for st in steps:
        want = 1 if which is None else (1 if st[which] else 0)
        g = 0.0
        if want != pos:
            g += math.log(1 - fee)
            pos = want
        if pos:
            g += math.log(max(1e-12, 1 + st[0]))
        out.append(g)
    return out


def dca_cohort_diffs(steps, which, period, fee):
    """Per-contribution (gated value - plain value), each per 1 contributed.
    Plain buys at the contribution close; gated buys at the first close at/after
    it with the gate open (else stays cash). mean() == gated - plain return on
    invested, exactly as run_dca() computes them."""
    n = len(steps)
    px = [1.0]
    for st in steps:
        px.append(px[-1] * (1 + st[0]))
    p_end = px[-1]
    # first open gate at/after k
    nxt, j = [None] * n, None
    for k in range(n - 1, -1, -1):
        if steps[k][which]:
            j = k
        nxt[k] = j
    out = []
    for k in range(0, n, period):
        plain = (1 - fee) * p_end / px[k]
        g = nxt[k]
        gated = (1 - fee) * p_end / px[g] if g is not None else 1.0
        out.append(gated - plain)
    return out


def block_ci_of_sum(vals, rng, n_boot, block=BLOCK, mean=False):
    """Moving-block bootstrap 90% interval of sum(vals) (or of the mean)."""
    n = len(vals)
    if n < 2 or n_boot <= 0:
        return [None, None]
    b = max(1, min(block, n))
    res = []
    for _ in range(n_boot):
        tot, cnt = 0.0, 0
        while cnt < n:
            s = rng.randrange(n - b + 1)
            for v in vals[s:s + b]:
                if cnt >= n:
                    break
                tot += v
                cnt += 1
        res.append(tot / n if mean else tot)
    res.sort()
    return [ev._quantile(res, 0.05), ev._quantile(res, 0.95)]


def strategies_for(rows, fee, period, n_boot=N_BOOT, seed=SEED):
    rs, steps = _path(rows)
    if len(steps) < 20:
        return None
    res = {"first": rs[0]["date"].isoformat(), "last": rs[-1]["date"].isoformat(), "steps": len(steps),
           "fee": fee, "dca_period_steps": period}
    for name, which in (("follow_band", 1), ("sma50_filter", 2), ("buy_hold", None)):
        tot, mdd, exp_, sw, _lg = run_switch(steps, which, fee if which else 0.0)
        res[name] = {"total_return_pct": round(tot * 100, 2), "max_drawdown_pct": round(mdd * 100, 2),
                     "exposure": round(exp_, 3) if exp_ is not None else None, "switches": sw}
    for name, which in (("dca_plain", None), ("dca_band_gated", 1), ("dca_trend_gated", 2)):
        m, inv = run_dca(steps, which, period, fee)
        res[name] = {"return_on_invested_pct": round(m * 100, 2) if m is not None else None,
                     "contributions": int(inv)}

    rng = random.Random(seed)
    bh = switch_log_steps(steps, None, 0.0)
    comp = {}

    def _pack(point, ci, extra=None):
        d = {"point": round(point, 4) if point is not None else None,
             "ci90": [round(x, 4) if x is not None else None for x in ci]}
        d.update(extra or {})
        return d
    for lab, which in (("follow_band_minus_buy_hold_log", 1), ("sma50_minus_buy_hold_log", 2)):
        d = [a - b for a, b in zip(switch_log_steps(steps, which, fee), bh)]
        comp[lab] = _pack(sum(d), block_ci_of_sum(d, rng, n_boot), {"unit": "log growth over the period"})
    for lab, which in (("dca_band_gated_minus_plain", 1), ("dca_trend_gated_minus_plain", 2)):
        d = dca_cohort_diffs(steps, which, period, fee)
        ci = block_ci_of_sum(d, rng, n_boot, block=3, mean=True) if len(d) >= 6 else [None, None]
        comp[lab] = _pack(sum(d) / len(d) if d else None, ci,
                          {"unit": "return on invested (fraction)", "contributions": len(d)})
    res["comparisons"] = comp
    return res


# --------------------------------------------------------------------------- statistics on the replay

def _ts_ic(rows, n_boot, seed):
    """Per-ticker time-series Spearman(score, fwd7), averaged; block-bootstrap CI over dates."""
    by_t = defaultdict(list)
    for r in rows:
        if r.get("fwd7") is not None and r.get("score") is not None:
            by_t[r["ticker"]].append(r)
    vals = {}
    for t, g in by_t.items():
        if len(g) >= 30:
            ic = ev.spearman([r["score"] for r in g], [r["fwd7"] for r in g])
            if ic is not None:
                vals[t] = ic
    if not vals:
        return {"ts_ic7": None, "n_tickers": 0, "ci90": [None, None], "by_ticker": {}}
    by_date = defaultdict(list)
    for t, g in by_t.items():
        if t in vals:
            for r in g:
                by_date[r["date"]].append(r)

    def stat(sample):
        per = defaultdict(lambda: ([], []))
        for d in sample:
            for r in by_date.get(d, ()):
                per[r["ticker"]][0].append(r["score"])
                per[r["ticker"]][1].append(r["fwd7"])
        ics = [ev.spearman(x, y) for x, y in per.values() if len(x) >= 10]
        ics = [i for i in ics if i is not None]
        return sum(ics) / len(ics) if ics else None
    lo, hi, _ = ev.block_bootstrap(list(by_date), stat, n_boot=max(50, n_boot // 5), seed=seed)
    return {"ts_ic7": ev._r(sum(vals.values()) / len(vals)), "n_tickers": len(vals),
            "ci90": [ev._r(lo), ev._r(hi)], "by_ticker": {t: ev._r(v) for t, v in sorted(vals.items())},
            "note": f"bootstrap with {max(50, n_boot // 5)} resamples (cost)"}


def _spread(rows, key_a, key_b, field, n_boot, seed):
    """mean fwd7 of rows where field in key_a minus where field in key_b, with CI."""
    by_date = defaultdict(list)
    for r in rows:
        if r.get("fwd7") is not None:
            by_date[r["date"]].append(dict(r, band=r.get(field)))
    a = [r["fwd7"] for g in by_date.values() for r in g if r["band"] in key_a]
    b = [r["fwd7"] for g in by_date.values() for r in g if r["band"] in key_b]
    if not a or not b:
        return {"point": None, "ci90": [None, None], "n_a": len(a), "n_b": len(b), "n_days": len(by_date)}
    lo, hi, _ = ev.block_bootstrap(list(by_date), ev.group_mean_stat(by_date, "fwd7", (key_a, key_b)),
                                   n_boot=n_boot, seed=seed)
    return {"point": ev._r(ev._mean(a) - ev._mean(b)), "ci90": [ev._r(lo), ev._r(hi)],
            "n_a": len(a), "n_b": len(b), "n_days": len(by_date)}


def _stop_target(rows_by_ticker, closes_by_ticker, horizon=STOP_TARGET_BARS):
    out = defaultdict(lambda: {"entries": 0, "stop_first": 0, "target1_first": 0, "neither": 0,
                               "rr_ge_1_5": 0, "mean_outcome_pct": None, "_o": []})
    for t, rows in rows_by_ticker.items():
        closes = closes_by_ticker[t]
        for r in rated(rows):
            if r["band"] not in BUY_PLUS or not r.get("stop") or not r.get("t1"):
                continue
            i = r["i"]
            if i + horizon >= len(closes):
                continue
            o = out[r["market"]]
            o["entries"] += 1
            if r.get("rr") is not None and r["rr"] >= 1.5:
                o["rr_ge_1_5"] += 1
            res = None
            for j in range(i + 1, i + horizon + 1):
                if closes[j] <= r["stop"]:
                    o["stop_first"] += 1
                    res = closes[j] / closes[i] - 1
                    break
                if closes[j] >= r["t1"]:
                    o["target1_first"] += 1
                    res = closes[j] / closes[i] - 1
                    break
            if res is None:
                o["neither"] += 1
                res = closes[i + horizon] / closes[i] - 1
            o["_o"].append(res * 100)
    final = {}
    for m, o in out.items():
        vals = o.pop("_o")
        o["mean_outcome_pct"] = ev._r(ev._mean(vals))
        final[m] = o
    return final


def summarize(rows, n_boot=N_BOOT, seed=SEED):
    """Market-level tables of a list of replay rows."""
    out = {"by_band": {}, "base": {}, "flips_per_30d": {}, "ic": {}, "ts_ic": {}, "spread": {},
           "baseline_sma50": {}}
    for mkt in MARKETS:
        m = [r for r in rated(rows) if r["market"] == mkt]
        if not m:
            continue
        out["by_band"][mkt] = {b: ev.band_stats([r for r in m if r["band"] == b])
                               for b in BANDS if any(r["band"] == b for r in m)}
        bs = ev.band_stats(m)
        out["base"][mkt] = {k: bs[k] for k in ("n", "n_days", "mean_fwd7", "hit7", "mean_fwd30", "hit30")}
        series = defaultdict(list)
        for r in m:
            series[r["ticker"]].append((r["date"], r["band"]))
        fl, n_t = ev.flips_per_30d(series)
        out["flips_per_30d"][mkt] = ev._r(fl, 3)
        icd = ev.daily_ic(m, "fwd7")
        lo, hi, _ = ev.block_bootstrap(list(icd), ev.mean_ic_stat(icd), n_boot=n_boot, seed=seed)
        out["ic"][mkt] = {"ic7": ev._r(ev._mean(list(icd.values()))), "n_dates": len(icd),
                          "ci90": [ev._r(lo), ev._r(hi)]}
        out["ts_ic"][mkt] = _ts_ic(m, n_boot, seed)
        out["spread"][mkt] = _spread(m, BUY_PLUS, SELL_PLUS, "band", n_boot, seed)
        tr = [r for r in m if r.get("trend")]
        base50 = _spread(tr, ("above",), ("below",), "trend", n_boot, seed)
        base50["mean_fwd7_above"] = ev._r(ev._mean([r["fwd7"] for r in tr if r["trend"] == "above"
                                                   and r.get("fwd7") is not None]))
        base50["mean_fwd7_below"] = ev._r(ev._mean([r["fwd7"] for r in tr if r["trend"] == "below"
                                                   and r.get("fwd7") is not None]))
        out["baseline_sma50"][mkt] = base50
    return out


def segments_for(rows, long_mode):
    """[(label, start, end, predicate)]: calendar years (long history) or
    pre-live / live, plus the bull / bear split by price vs the 200-day average."""
    ds = sorted({r["date"] for r in rows})
    if not ds:
        return []
    segs = []
    if long_mode or (ds[-1] - ds[0]).days > 3 * 365:
        segs = [(str(y), date(y, 1, 1), date(y, 12, 31), None) for y in range(ds[0].year, ds[-1].year + 1)]
    else:
        if ds[0] < LIVE_START:
            segs.append(("pre-live", ds[0], LIVE_START - timedelta(days=1), None))
        if ds[-1] >= LIVE_START:
            segs.append(("live", LIVE_START, ds[-1], None))
    segs.append((">SMA200", ds[0], ds[-1], lambda r: r.get("above200") is True))
    segs.append(("<SMA200", ds[0], ds[-1], lambda r: r.get("above200") is False))
    return segs


# --------------------------------------------------------------------------- driver

def run(assets, adapter, window=DEFAULT_WINDOW, n_boot=N_BOOT, seed=SEED, long_mode=False, log=print):
    errors, all_rows = [], []
    rows_by_t, closes_by_t, data = {}, {}, {}
    t0 = time.time()
    for t, meta in sorted(assets.items()):
        rows, dates, closes = replay_asset(adapter, t, meta, window, errors)
        rows_by_t[t], closes_by_t[t] = rows, closes
        all_rows.extend(rows)
        data[t] = {"market": market_of(meta.get("kind"), meta.get("source")), "source": meta.get("source"),
                   "bars": len(meta["bars"]), "first_bar": dates[0].isoformat() if dates else None,
                   "last_bar": dates[-1].isoformat() if dates else None, "rated_rows": len(rated(rows))}
    log(f"replayed {len(assets)} assets, {len(all_rows)} rows in {time.time() - t0:.1f}s")
    out = summarize(all_rows, n_boot, seed)
    out["stop_target"] = _stop_target(rows_by_t, closes_by_t)
    strat = {}
    for t, rows in rows_by_t.items():
        mk = data[t]["market"]
        crypto = mk == "crypto"
        s = strategies_for(rows, FEE_CRYPTO if crypto else FEE_STOCK, 30 if crypto else 21, n_boot, seed)
        if s:
            s["market"] = mk
            strat[t] = s
    out["strategies"] = strat
    segs = []
    for label, lo, hi, pred in segments_for(all_rows, long_mode):
        sub = [r for r in all_rows if lo <= r["date"] <= hi and (pred is None or pred(r))]
        if not rated(sub):
            continue
        seg = {"label": label, "start": lo.isoformat(), "end": hi.isoformat(), "markets": {}}
        for mkt in MARKETS:
            m = [r for r in rated(sub) if r["market"] == mkt]
            if not m:
                continue
            fb = []
            for t in ({r["ticker"] for r in m} if pred is None else ()):   # paths only over contiguous dates
                s = strategies_for([r for r in m if r["ticker"] == t],
                                   FEE_CRYPTO if mkt == "crypto" else FEE_STOCK,
                                   30 if mkt == "crypto" else 21, n_boot=0)
                if s:
                    fb.append(s["follow_band"]["total_return_pct"] - s["buy_hold"]["total_return_pct"])
            icd = ev.daily_ic(m, "fwd7")
            seg["markets"][mkt] = {
                "rows": len(m),
                "spread": _spread(m, BUY_PLUS, SELL_PLUS, "band", max(100, n_boot // 5), seed),
                "baseline_sma50": _spread([r for r in m if r.get("trend")], ("above",), ("below",), "trend",
                                          max(100, n_boot // 5), seed),
                "ic7": ev._r(ev._mean(list(icd.values()))), "ic_dates": len(icd),
                "follow_band_minus_buy_hold_pct_mean": ev._r(ev._mean(fb), 2), "tickers": len(fb)}
        segs.append(seg)
    out["segments"] = segs
    out["data"] = data
    out["errors"] = errors
    out["window"] = {"start": min((r["date"] for r in all_rows), default=None),
                     "end": max((r["date"] for r in all_rows), default=None)}
    for k in ("start", "end"):
        if out["window"][k] is not None:
            out["window"][k] = out["window"][k].isoformat()
    return out


def render_text(doc):
    L = []
    eng = doc.get("engine", {})
    L.append(f"BACKTEST ({doc.get('mode')}) {doc.get('window', {}).get('start')} .. "
             f"{doc.get('window', {}).get('end')}  engine {os.path.basename(str(eng.get('path')))} "
             f"sha1 {str(eng.get('sha1'))[:10]} analyze{tuple(eng.get('analyze_params') or [])}")
    for mkt in MARKETS:
        if mkt not in doc.get("by_band", {}):
            continue
        L.append(f"\n== {mkt}")
        for band, s in doc["by_band"][mkt].items():
            L.append(f"  {band:12s} n={s['n']:5d} days={s['n_days']:4d}  fwd7 mean {s['mean_fwd7']}% "
                     f"med {s['median_fwd7']}% hit {s['hit7']} | fwd30 mean {s['mean_fwd30']}% hit {s['hit30']}")
        b = doc["base"][mkt]
        L.append(f"  {'ALL':12s} n={b['n']:5d} days={b['n_days']:4d}  fwd7 mean {b['mean_fwd7']}% hit {b['hit7']}"
                 f" | fwd30 mean {b['mean_fwd30']}% hit {b['hit30']}")
        sp, bl = doc["spread"][mkt], doc["baseline_sma50"][mkt]
        L.append(f"  BUY+ minus SELL+ fwd7 {sp['point']}% 90% CI {sp['ci90']}  "
                 f"| SMA50 baseline above-below {bl['point']}% CI {bl['ci90']}")
        ic, ts = doc["ic"][mkt], doc["ts_ic"][mkt]
        L.append(f"  flips/30d {doc['flips_per_30d'].get(mkt)}  cross-sectional IC7 {ic['ic7']} "
                 f"(n={ic['n_dates']}, CI {ic['ci90']})  time-series IC7 {ts['ts_ic7']} (CI {ts['ci90']})")
        st = doc.get("stop_target", {}).get(mkt)
        if st:
            L.append(f"  BUY+ entries {st['entries']}: stop first {st['stop_first']}, T1 first "
                     f"{st['target1_first']}, neither {st['neither']} in {STOP_TARGET_BARS} bars; "
                     f"rr>=1.5 {st['rr_ge_1_5']}; mean outcome {st['mean_outcome_pct']}%")
    if doc.get("strategies"):
        L.append("\n== strategies (total %, maxDD %; DCA = return on invested %; CI = 90% block bootstrap)")
        for t, s in sorted(doc["strategies"].items(), key=lambda x: (x[1]["market"], x[0])):
            c = s["comparisons"]
            L.append(f"  {t:11s} {s['first']}..{s['last']} band {s['follow_band']['total_return_pct']:+8.1f} "
                     f"({s['follow_band']['max_drawdown_pct']:6.1f}) sma50 {s['sma50_filter']['total_return_pct']:+8.1f} "
                     f"B&H {s['buy_hold']['total_return_pct']:+8.1f} ({s['buy_hold']['max_drawdown_pct']:6.1f}) | "
                     f"DCA {s['dca_plain']['return_on_invested_pct']:+7.1f} band-gated "
                     f"{s['dca_band_gated']['return_on_invested_pct']:+7.1f} trend-gated "
                     f"{s['dca_trend_gated']['return_on_invested_pct']:+7.1f}")
            L.append(f"  {'':11s} band-B&H log {c['follow_band_minus_buy_hold_log']['point']} CI "
                     f"{c['follow_band_minus_buy_hold_log']['ci90']}; gatedDCA-DCA "
                     f"{c['dca_band_gated_minus_plain']['point']} CI {c['dca_band_gated_minus_plain']['ci90']}")
    if doc.get("segments"):
        L.append("\n== segments (BUY+ minus SELL+ fwd7 %, SMA50 above-below %, IC7, follow-band minus B&H %; "
                 "the SMA200 regime rows are not contiguous, so no strategy path)")
        for seg in doc["segments"]:
            for mkt, s in seg["markets"].items():
                L.append(f"  {seg['label']:9s} {mkt:6s} rows={s['rows']:5d} spread {s['spread']['point']} "
                         f"CI {s['spread']['ci90']} | sma50 {s['baseline_sma50']['point']} | IC7 {s['ic7']} "
                         f"(n={s['ic_dates']}) | band-B&H {s['follow_band_minus_buy_hold_pct_mean']}")
    if doc.get("errors"):
        L.append(f"\nerrors ({len(doc['errors'])}): " + "; ".join(doc["errors"][:5]))
    for n in doc.get("notes", []):
        L.append("note: " + n)
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay engine.analyze() on completed bars.")
    ap.add_argument("--snapshot", default=os.path.join(DATA_DIR, "snapshot.json"))
    ap.add_argument("--uae-bars", default=os.path.join(DATA_DIR, "uae_bars.json"))
    ap.add_argument("--engine", default=os.path.join(HERE, "engine.py"))
    ap.add_argument("--long", action="store_true", help="BTC/ETH daily history since 2017 (network)")
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT")
    ap.add_argument("--since", default=LONG_START.isoformat())
    ap.add_argument("--cache-dir", default=os.path.join(DATA_DIR, "backtest_cache"))
    ap.add_argument("--offline", action="store_true", help="--long from the cache only")
    ap.add_argument("--tickers", default="", help="comma list to restrict the snapshot replay")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    ap.add_argument("--quiet", action="store_true")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    log = (lambda *a, **k: None) if args.quiet else (lambda *a, **k: print(*a, file=sys.stderr, **k))
    try:
        mod, epath, esha = load_engine(args.engine)
        adapter = EngineAdapter(mod)
    except Exception as e:  # noqa: BLE001
        print(f"backtest: cannot load engine {args.engine}: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    notes, fetch_errors = [], {}
    try:
        if args.long:
            syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            since = ev._to_date(args.since) or LONG_START
            kl, fetch_errors = load_long(syms, args.cache_dir, since, offline=args.offline, log=log)
            assets = {s: {"kind": "crypto", "source": "binance", "name": s, "currency": "USDT",
                          "market": "BINANCE", "bars": [{k: b[k] for k in ("t", "o", "h", "l", "c", "v")}
                                                        for b in bars]}
                      for s, bars in kl.items()}
            if not assets:
                print(f"backtest --long: no data ({fetch_errors}); needs network to "
                      f"data-api.binance.vision or a cache in {args.cache_dir}", file=sys.stderr)
                return 3
            mode = "long"
            notes.append(f"long history from {KLINES_URL} (cache {args.cache_dir}); window {args.window} bars")
        else:
            snap = ev.load_json(args.snapshot, {}) or {}
            store = ev.load_json(args.uae_bars, None)
            want = {t.strip() for t in args.tickers.split(",") if t.strip()} or None
            assets, ref = assets_from_snapshot(snap, store, want)
            if not assets:
                print(f"backtest: no bar data in {args.snapshot}", file=sys.stderr)
                return 3
            mode = "snapshot"
            notes.append(f"snapshot fetched {snap.get('fetched_at_utc')}; uae_bars.json "
                         f"{'merged' if store else 'not found'}; names without bar history (scanner-only) "
                         f"are skipped")
        doc = run(assets, adapter, args.window, args.boot, args.seed, long_mode=args.long, log=log)
        doc = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode,
               "engine": {"path": epath, "sha1": esha, "analyze_params": adapter.params,
                          "engine_version": os.environ.get("GITHUB_SHA") or "local",
                          "signature_fallbacks": adapter.fallbacks},
               "params": {"window": args.window, "boot": args.boot, "seed": args.seed, "block": BLOCK,
                          "fee_crypto": FEE_CRYPTO, "fee_stock": FEE_STOCK, "trend_buffer": TREND_BUFFER,
                          "horizons_days": list(HORIZONS)},
               **doc, "fetch_errors": fetch_errors}
        notes.append("rating for date D uses bars up to D (completed); forward returns are close-to-close to the "
                     "first close on/after D+h calendar days; mean returns in percent, hit rates as fractions")
        notes.append("strategies trade at the close of the rating date; follow_band is long on BUY/STRONG BUY "
                     "else cash; DCA contributes every 30 steps (crypto) or 21 sessions (UAE)")
        doc["notes"] = notes
        if args.out:
            ev.write_json(args.out, doc)
            log(f"wrote {args.out}")
        print(render_text(doc))
        return 0
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"backtest failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

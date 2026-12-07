#!/usr/bin/env python3
"""Fetch daily OHLC history + live quotes for the advisor watchlist.

Designed to run on a GitHub Actions runner (full internet access).
Sources, tried in order until one succeeds per asset:
  crypto:     Binance public data mirror -> Binance.US -> Kraken -> CoinGecko
  DFM stocks: Yahoo Finance chart API (full history) -> TradingView scanner
  ADX stocks: TradingView scanner (Yahoo does not list ADX equities);
              the scanner returns precomputed daily indicators instead of bars.

UAE bars (Yahoo DFM bars and TradingView ADX daily closes) are merged every run
into the persistent store advisor/data/uae_bars.json (see uae_store.py), and the
snapshot serves the merged, cleaned history: Friday bars Yahoo deletes on Monday
are kept, holiday placeholders are dropped, the live bar is marked settled=false,
and change24h_pct is measured against the previous SETTLED session close.

Writes advisor/data/snapshot.json (+ uae_bars.json, symbol_map.json, scanner.json).
Stdlib only — no dependencies.
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import urllib.error
from datetime import datetime, timezone

import uae_store  # local module; stdlib only

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")
HISTORY_DAYS = 400  # >=260 so hi52/lo52 really cover 52 weeks
MAX_SANE_STOCK_PRICE = 10000.0  # AED; anything above is a bad symbol (bond/index)
PEG_SYMBOLS = ("USDCUSDT", "FDUSDUSDT")
TV_URL = "https://scanner.tradingview.com/uae/scan"
INDEX_TV = {"DFMGI": "DFM:DFMGI", "FADGI": "ADX:FADGI"}
# Extra description searches for names whose TradingView symbol has gone missing
# (ADX:EAND has returned "not in response" since 2026-10-14).
TV_RESOLVE_HINTS = {"EAND": ["Emirates Telecommunications", "Emirates Telecom", "Etisalat", "e&"]}
TV_RESOLVE_MAX_QUERIES = 5
TV_RESOLVE_RETRY_H = 6      # an unresolved name is searched again at most every 6 hours
TV_SEARCH_COLS = ["name", "description", "close"]


def get_json(url, timeout=20, retries=2, headers=None, data=None):
    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url, data=data,
                headers={"User-Agent": UA, "Accept": "application/json", **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001 - we want to fall through sources
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed: {last_err}")


# --------------------------------------------------------------------- crypto

def bars_from_binance_klines(rows):
    return [{"t": int(r[0] // 1000),
             "o": float(r[1]), "h": float(r[2]), "l": float(r[3]),
             "c": float(r[4]), "v": float(r[5])} for r in rows]


def fetch_crypto_binance(host, sym):
    kl = get_json(f"https://{host}/api/v3/klines?symbol={sym}&interval=1d&limit={HISTORY_DAYS}")
    tk = get_json(f"https://{host}/api/v3/ticker/24hr?symbol={sym}")
    return {
        "bars": bars_from_binance_klines(kl),
        "last": float(tk["lastPrice"]),
        "change24h_pct": float(tk["priceChangePercent"]),
        "high24h": float(tk["highPrice"]),
        "low24h": float(tk["lowPrice"]),
        "quote_volume24h": float(tk["quoteVolume"]),
    }


def fetch_crypto_kraken(pair):
    ohlc = get_json(f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval=1440")
    if ohlc.get("error"):
        raise RuntimeError(f"kraken error {ohlc['error']}")
    key = [k for k in ohlc["result"] if k != "last"][0]
    bars = [{"t": int(r[0]), "o": float(r[1]), "h": float(r[2]), "l": float(r[3]),
             "c": float(r[4]), "v": float(r[6])} for r in ohlc["result"][key]][-HISTORY_DAYS:]
    tick = get_json(f"https://api.kraken.com/0/public/Ticker?pair={pair}")
    t = tick["result"][[k for k in tick["result"]][0]]
    last = float(t["c"][0])
    open24 = float(t["o"])
    return {
        "bars": bars,
        "last": last,
        "change24h_pct": (last / open24 - 1.0) * 100 if open24 else None,
        "high24h": float(t["h"][1]),
        "low24h": float(t["l"][1]),
        "quote_volume24h": float(t["v"][1]) * last,
    }


def fetch_crypto_coingecko(cg_id):
    mc = get_json(f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart?vs_currency=usd&days={HISTORY_DAYS}&interval=daily")
    bars = [{"t": int(p[0] // 1000), "o": None, "h": None, "l": None, "c": float(p[1]), "v": None}
            for p in (mc.get("prices") or [])]
    sp = get_json(f"https://api.coingecko.com/api/v3/simple/price?ids={cg_id}&vs_currencies=usd&include_24hr_change=true&include_24hr_vol=true")
    d = sp[cg_id]
    return {
        "bars": bars,
        "last": float(d["usd"]),
        "change24h_pct": d.get("usd_24h_change"),
        "high24h": None,
        "low24h": None,
        "quote_volume24h": d.get("usd_24h_vol"),
    }


def fetch_crypto(asset, log, errors=None):
    attempts = []
    if asset.get("binance"):
        attempts.append(("binance", lambda: fetch_crypto_binance("data-api.binance.vision", asset["binance"])))
    if asset.get("binanceus"):
        attempts.append(("binance_us", lambda: fetch_crypto_binance("api.binance.us", asset["binanceus"])))
    for kp in asset.get("kraken") or []:
        attempts.append((f"kraken:{kp}", lambda kp=kp: fetch_crypto_kraken(kp)))
    if asset.get("coingecko"):
        attempts.append(("coingecko", lambda: fetch_crypto_coingecko(asset["coingecko"])))
    for source, fn in attempts:
        try:
            out = fn()
            if not out["bars"] or len(out["bars"]) < 30:
                raise RuntimeError(f"only {len(out['bars'])} bars")
            out.update({"source": source, "currency": "USD"})
            log.append(f"OK   crypto {asset['symbol']} via {source} ({len(out['bars'])} bars, last={out['last']})")
            return out
        except Exception as e:  # noqa: BLE001
            log.append(f"fail crypto {asset['symbol']} via {source}: {e}")
            if errors is not None:
                errors[asset["symbol"]] = f"{source}: {e}"[:300]
    return None


# ------------------------------------------------------- full-market scanner

STABLE_BASES = {"USDC", "FDUSD", "TUSD", "DAI", "EUR", "EURI", "AEUR", "USDP",
                "BUSD", "USD1", "XUSD", "PYUSD", "FRAX", "GUSD"}
SCAN_MIN_QUOTE_VOL = 5_000_000  # USD, 24h — below this, too illiquid to advise on
SCAN_TOP_N = 10


def fetch_binance_24h_all():
    """The bulk 24h ticker over ALL Binance pairs (one request; the scanner and
    the stablecoin pegs both read it)."""
    return get_json("https://data-api.binance.vision/api/v3/ticker/24hr")


def fetch_binance_24h_symbols(symbols):
    """24h tickers for a few symbols in one request (peg fallback)."""
    q = urllib.parse.quote(json.dumps(list(symbols), separators=(",", ":")))
    return get_json(f"https://data-api.binance.vision/api/v3/ticker/24hr?symbols={q}", retries=1)


def parse_pegs(tickers, symbols=PEG_SYMBOLS):
    """From a Binance 24h-ticker payload (list or single dict) return
    (pegs {SYMBOL: lastPrice|None}, ranges {SYMBOL: {last, high, low}|None})."""
    if isinstance(tickers, dict):
        tickers = [tickers]
    rows = {t.get("symbol"): t for t in (tickers or []) if isinstance(t, dict)}
    pegs, ranges = {}, {}
    for sym in symbols:
        t = rows.get(sym)
        vals = {}
        for key, field in (("last", "lastPrice"), ("high", "highPrice"), ("low", "lowPrice")):
            try:
                v = float(t[field]) if t and t.get(field) is not None else None
            except (TypeError, ValueError):
                v = None
            vals[key] = v if v is not None and v > 0 else None
        pegs[sym] = vals["last"]
        ranges[sym] = vals if vals["last"] is not None else None
    return pegs, ranges


def scan_binance_market(watch_symbols, log, tickers=None):
    """One bulk 24h-ticker call over ALL Binance pairs; keep liquid USDT pairs,
    rank by |24h move|, enrich the top movers with 60-day RSI/SMA context.
    `tickers`: that bulk payload when the caller already fetched it."""
    import engine  # local module; pure functions

    if tickers is None:
        tickers = fetch_binance_24h_all()
    candidates = []
    for t in tickers:
        sym = t.get("symbol", "")
        if not sym.endswith("USDT") or sym in watch_symbols:
            continue
        # Binance now lists pairs with non-ASCII names (e.g. Chinese meme
        # tokens); they break the klines URL and are not tradeable ideas here.
        if not (sym.isascii() and sym.isalnum()):
            continue
        base = sym[:-4]
        if base in STABLE_BASES or base.endswith(("UP", "DOWN", "BULL", "BEAR")):
            continue
        try:
            qv = float(t["quoteVolume"])
            chg = float(t["priceChangePercent"])
            last = float(t["lastPrice"])
        except (KeyError, ValueError):
            continue
        if qv < SCAN_MIN_QUOTE_VOL or last <= 0:
            continue
        candidates.append({"symbol": sym, "last": last, "change24h_pct": chg,
                           "quote_volume24h": qv})
    log.append(f"scanner: {len(candidates)} liquid USDT pairs on Binance")
    candidates.sort(key=lambda c: -abs(c["change24h_pct"]))
    movers = []
    for c in candidates[:SCAN_TOP_N + 2]:  # a couple spare in case klines fail
        if len(movers) >= SCAN_TOP_N:
            break
        try:
            kl = get_json(f"https://data-api.binance.vision/api/v3/klines?symbol={c['symbol']}&interval=1d&limit=60",
                          retries=1)
            closes = [float(r[4]) for r in kl]
            rsi = engine.rsi_series(closes)[-1] if len(closes) > 15 else None
            s20 = engine.sma(closes, 20)
            s50 = engine.sma(closes, 50)
            c["rsi"] = round(rsi, 1) if rsi is not None else None
            c["above_sma20"] = (c["last"] > s20) if s20 else None
            c["above_sma50"] = (c["last"] > s50) if s50 else None
            # quality setup: uptrend + healthy (not overheated) momentum + real liquidity
            c["setup"] = bool(c["above_sma50"] and rsi is not None and 45 <= rsi <= 70
                              and c["quote_volume24h"] >= 10_000_000 and c["change24h_pct"] > 0)
            movers.append(c)
        except Exception as e:  # noqa: BLE001
            log.append(f"scanner: klines failed for {c['symbol']}: {e}")
    log.append(f"scanner: kept top {len(movers)} movers")
    return movers


# ---------------------------------------------------------------- UAE stocks

def fetch_yahoo_chart(symbol):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?range=1y&interval=1d&includePrePost=false&events=div%2Csplit")
    data = get_json(url)
    result = (data.get("chart") or {}).get("result")
    if not result:
        raise RuntimeError(f"no chart result: {(data.get('chart') or {}).get('error')}")
    r = result[0]
    meta = r["meta"]
    if meta.get("exchangeName") == "YHD":
        raise RuntimeError("YHD placeholder symbol (delisted/unknown)")
    ts = r.get("timestamp") or []
    q = (r.get("indicators", {}).get("quote") or [{}])[0]
    bars = []
    for i, t in enumerate(ts):
        c = (q.get("close") or [None])[i] if i < len(q.get("close") or []) else None
        if c is None:
            continue
        def g(field):
            arr = q.get(field) or []
            return float(arr[i]) if i < len(arr) and arr[i] is not None else None
        bars.append({"t": int(t), "o": g("open"), "h": g("high"), "l": g("low"),
                     "c": float(c), "v": g("volume")})
    if len(bars) < 30:
        raise RuntimeError(f"only {len(bars)} usable bars")
    last = meta.get("regularMarketPrice")
    last = float(last) if last is not None else bars[-1]["c"]
    if last > MAX_SANE_STOCK_PRICE:
        raise RuntimeError(f"insane price {last} — wrong instrument")
    # previous close: Yahoo meta first, else second-to-last daily bar.
    # (meta.chartPreviousClose is the close before the RANGE START — never use it.)
    prev = meta.get("regularMarketPreviousClose")
    if not prev and len(bars) >= 2:
        prev = bars[-2]["c"] if abs(bars[-1]["c"] - last) / last < 0.05 else bars[-1]["c"]
    change = (last / float(prev) - 1.0) * 100 if prev else None
    return {
        "bars": bars[-HISTORY_DAYS:],
        "last": last,
        "change24h_pct": change,
        "high24h": meta.get("regularMarketDayHigh"),
        "low24h": meta.get("regularMarketDayLow"),
        "quote_volume24h": meta.get("regularMarketVolume"),
        "currency": meta.get("currency") or "AED",
        "yahoo_symbol": meta.get("symbol") or symbol,
        "exchange_name": meta.get("exchangeName"),
    }


TV_COLS = ["name", "description", "close", "change", "volume", "high", "low", "open",
           "currency", "RSI", "SMA20", "SMA50", "MACD.macd", "MACD.signal", "ATR",
           "BB.upper", "BB.lower", "price_52_week_high", "price_52_week_low",
           "High.1M", "Low.1M", "Recommend.All"]


def parse_tv_rows(payload, columns):
    """TradingView scanner response {"data": [{"s": "ADX:FAB", "d": [...]}]} ->
    {symbol: {column: value}}. Malformed rows are skipped."""
    out = {}
    for row in (payload or {}).get("data") or []:
        if not isinstance(row, dict) or not row.get("s") or not isinstance(row.get("d"), list):
            continue
        out[row["s"]] = dict(zip(columns, row["d"]))
    return out


def fetch_tv_scanner(tv_tickers):
    """One batch call to TradingView's public UAE scanner. Returns {tv_ticker: cols}."""
    payload = json.dumps({"symbols": {"tickers": tv_tickers, "query": {"types": []}},
                          "columns": TV_COLS}).encode()
    d = get_json(TV_URL, data=payload, headers={"Content-Type": "application/json"})
    return parse_tv_rows(d, TV_COLS)


def tv_search(text, field="description"):
    """Search the UAE scanner by a description/name match. Returns {symbol: cols}."""
    flt = [{"left": field, "operation": "match", "right": text}]
    bodies = [
        {"filter": flt, "options": {"lang": "en"}, "markets": ["uae"],
         "symbols": {"query": {"types": []}, "tickers": []},
         "columns": TV_SEARCH_COLS, "range": [0, 50]},
        {"filter": flt, "columns": TV_SEARCH_COLS},  # minimal form, if the full one is refused
    ]
    last = None
    for body in bodies:
        try:
            d = get_json(TV_URL, data=json.dumps(body).encode(), timeout=15, retries=0,
                         headers={"Content-Type": "application/json"})
            return parse_tv_rows(d, TV_SEARCH_COLS)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"tradingview search {field}~{text!r} failed: {last}")


_TV_JUNK = re.compile(r"\b(sukuk|bonds?|notes?|warrants?|rights?|etf|fund|reit|index)\b", re.I)


def pick_tv_candidate(rows, ticker, exchange, hints=(), exclude=()):
    """Best symbol for `ticker` among scanner search rows, or None.
    Score: same exchange +4, name == ticker +3, a hint in the description +2,
    debt/rights/fund lines -6, non-alphanumeric codes -3; needs >= 5."""
    best, best_key = None, None
    for sym, v in (rows or {}).items():
        if sym in exclude:
            continue
        try:
            close = float(v.get("close"))
        except (TypeError, ValueError):
            continue
        if not (0 < close <= MAX_SANE_STOCK_PRICE):
            continue
        exch, _, code = sym.partition(":")
        name = str(v.get("name") or code).upper()
        desc = str(v.get("description") or "")
        score = 0
        if exchange and exch.upper() == exchange.upper():
            score += 4
        if name == ticker.upper() or code.upper() == ticker.upper():
            score += 3
        if any(h and h.lower() in desc.lower() for h in hints):
            score += 2
        if _TV_JUNK.search(desc):
            score -= 6
        if not code.isalnum():
            score -= 3
        key = (score, -len(code), sym)
        if score >= 5 and (best_key is None or key > best_key):
            best, best_key = sym, key
    return best


def resolve_hints(ticker, name):
    """Description searches for a ticker: curated hints, then the watchlist name
    split around its parenthesis ('e& (Etisalat Group)' -> 'e&', 'Etisalat Group')."""
    hints = list(TV_RESOLVE_HINTS.get(ticker, []))
    if name:
        m = re.match(r"^\s*(.*?)\s*(?:\((.*)\))?\s*$", name)
        for part in (m.group(1), m.group(2)) if m else (name,):
            if part and part not in hints:
                hints.append(part)
    return hints


def resolve_tv_symbol(ticker, name, exchange, log, exclude=()):
    """Find a TradingView symbol for a watchlist name whose symbol is not found.
    Returns (symbol, vals_from_search, query) or (None, None, error)."""
    hints = resolve_hints(ticker, name)
    queries = [("description", h) for h in hints] + [("name", ticker)]
    err = "no candidate"
    for field, text in queries[:TV_RESOLVE_MAX_QUERIES]:
        try:
            rows = tv_search(text, field)
        except Exception as e:  # noqa: BLE001
            err = str(e)[:200]
            log.append(f"resolve {ticker}: {err}")
            continue
        sym = pick_tv_candidate(rows, ticker, exchange, hints, exclude)
        log.append(f"resolve {ticker}: {field}~{text!r} -> {len(rows)} rows, pick {sym}")
        if sym:
            return sym, rows[sym], f"{field}~{text}"
    return None, None, err


def _hours_since(iso, now_utc):
    """Hours from an ISO timestamp to now_utc; infinity when missing/unparseable."""
    try:
        t = datetime.fromisoformat(iso)
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return (now_utc - t).total_seconds() / 3600.0
    except Exception:  # noqa: BLE001
        return float("inf")


def load_symbol_map(path):
    """advisor/data/symbol_map.json: {"schema", "updated_utc", "map": {TICKER: {"tv", ...}},
    "unresolved": {TICKER: {...}}}. Watchlist-independent cache of resolved symbols."""
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        if isinstance(m, dict):
            m.setdefault("schema", 1)
            if not isinstance(m.get("map"), dict):
                m["map"] = {}
            if not isinstance(m.get("unresolved"), dict):
                m["unresolved"] = {}
            return m
    except Exception:  # noqa: BLE001
        pass
    return {"schema": 1, "updated_utc": None, "map": {}, "unresolved": {}}


def write_json(path, obj, indent=1):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
    os.replace(tmp, path)


def index_from_tv(vals, sym, session_date=None):
    """snapshot['indices'] entry from scanner columns."""
    def f(key):
        try:
            v = (vals or {}).get(key)
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None
    if not vals or f("close") is None:
        return {"close": None, "change": None, "ok": False, "src": f"tradingview:{sym}",
                "error": "not in response"}
    return {"close": f("close"), "change": f("change"), "open": f("open"), "high": f("high"),
            "low": f("low"), "session_date": session_date, "ok": True,
            "src": f"tradingview:{sym}"}


def update_data_health(prev_snap, tickers, ok, errors, now_iso, sources=None):
    """Per-ticker fetch health carried over from the previous snapshot.json:
    {TICKER: {consecutive_failures, last_ok_utc, last_error, source}}."""
    prev_snap = prev_snap if isinstance(prev_snap, dict) else {}
    prev_dh = prev_snap.get("data_health") if isinstance(prev_snap.get("data_health"), dict) else {}
    prev_assets = prev_snap.get("assets") if isinstance(prev_snap.get("assets"), dict) else {}
    prev_fail = set(prev_snap.get("failures") or [])
    out = {}
    for t in tickers:
        p = prev_dh.get(t) if isinstance(prev_dh.get(t), dict) else None
        if p is None:  # first run with data_health: bootstrap from the old snapshot
            if t in prev_assets:
                p = {"consecutive_failures": 0, "last_ok_utc": prev_snap.get("fetched_at_utc")}
            elif t in prev_fail:
                p = {"consecutive_failures": 1, "last_ok_utc": None}
            else:
                p = {"consecutive_failures": 0, "last_ok_utc": None}
        if ok.get(t):
            out[t] = {"consecutive_failures": 0, "last_ok_utc": now_iso, "last_error": None,
                      "source": (sources or {}).get(t)}
        else:
            try:
                n = int(p.get("consecutive_failures") or 0)
            except (TypeError, ValueError):
                n = 0
            out[t] = {"consecutive_failures": n + 1, "last_ok_utc": p.get("last_ok_utc"),
                      "last_error": (errors.get(t) or "no data")[:300], "source": None}
    return out


def asset_from_tv(vals):
    def f(key):
        v = vals.get(key)
        return float(v) if v is not None else None
    close = f("close")
    if close is None or close <= 0 or close > MAX_SANE_STOCK_PRICE:
        raise RuntimeError(f"tv close insane: {close}")
    return {
        "bars": [],
        "last": close,
        "change24h_pct": f("change"),
        "high24h": f("high"),
        "low24h": f("low"),
        "quote_volume24h": f("volume"),
        "currency": vals.get("currency") or "AED",
        "precomputed": {
            "rsi": f("RSI"), "sma20": f("SMA20"), "sma50": f("SMA50"),
            "macd": f("MACD.macd"), "macd_signal": f("MACD.signal"),
            "atr": f("ATR"), "bb_upper": f("BB.upper"), "bb_lower": f("BB.lower"),
            "hi52": f("price_52_week_high"), "lo52": f("price_52_week_low"),
            "hi20": f("High.1M"), "lo20": f("Low.1M"),
            "tv_recommend": f("Recommend.All"),
        },
    }


def uae_today_state(store, dfm_tickers, yahoo_ok_dfm, now_utc):
    """True when the store shows real trading today in >= 3 DFM names, False when
    Yahoo answered for >= 3 DFM names but none traded today, None when unknown."""
    today = uae_store.dubai_today(now_utc)
    live = 0
    for t in dfm_tickers:
        b = ((store.get("bars") or {}).get(t) or {}).get(today)
        if b and not uae_store.is_flat_zero(b):
            live += 1
    if live >= uae_store.SESSION_EVIDENCE_MIN:
        return True
    if yahoo_ok_dfm >= uae_store.SESSION_EVIDENCE_MIN:
        return False
    return None


def serve_uae(asset, store, ticker, holidays, now_utc, tv_change=None, session_date=None,
              date_known=True):
    """Serve the merged, cleaned store history as the asset's bars and measure
    change24h_pct against the previous SETTLED session close (not Yahoo's
    regularMarketPreviousClose, which goes stale around holidays and skipped bars)."""
    bars = uae_store.bars_for(store, ticker, holidays, now_utc)[-HISTORY_DAYS:]
    if bars or not asset.get("bars"):
        asset["bars"] = bars
    st = uae_store.session_stats(asset["bars"] if date_known else [], asset.get("last"),
                                 holidays, tv_change=tv_change, session_date=session_date)
    asset["prev_session_close"] = st["prev_session_close"]
    asset["prev_session_date"] = st["prev_session_date"]
    asset["sessions_spanned"] = st["sessions_spanned"]
    asset["session_date"] = st["session_date"]
    asset["prev_session_basis"] = st["basis"]
    if st["change_pct"] is not None:
        asset["change24h_pct"] = st["change_pct"]
    return st


def main():
    with open(os.path.join(HERE, "watchlist.json")) as f:
        wl = json.load(f)
    os.makedirs(DATA_DIR, exist_ok=True)

    preferred = {}
    prev = {}
    prev_path = os.path.join(DATA_DIR, "snapshot.json")
    store_path = os.path.join(DATA_DIR, "uae_bars.json")
    map_path = os.path.join(DATA_DIR, "symbol_map.json")
    if os.path.exists(prev_path):
        try:
            with open(prev_path) as f:
                prev = json.load(f)
            for tkr, a in (prev.get("assets") or {}).items():
                src = a.get("source") or ""
                if src.startswith("yahoo:"):
                    preferred[tkr] = src.split(":", 1)[1]
        except Exception:
            prev = {}

    log = []
    assets = {}
    failures = []
    errors = {}  # ticker -> last error message (data_health)

    for c in wl["crypto"]:
        out = fetch_crypto(c, log, errors)
        if out:
            out.update({"kind": "crypto", "name": c["name"], "market": "BINANCE", "ticker": c["symbol"]})
            assets[c["symbol"]] = out
        else:
            failures.append(c["symbol"])

    uae_now = datetime.now(timezone.utc)
    store = uae_store.load(store_path)
    merge_failed = set()  # tickers served from their raw source bars this run

    # Yahoo first (full daily history) for stocks that have candidate symbols
    pending_tv = []
    for s in wl["uae_stocks"]:
        variants = list(s.get("yahoo") or [])
        pref = preferred.get(s["ticker"])
        if pref in variants:
            variants.remove(pref)
            variants.insert(0, pref)
        got = None
        for sym in variants:
            try:
                got = fetch_yahoo_chart(sym)
                got["source"] = f"yahoo:{sym}"
                log.append(f"OK   stock {s['ticker']} via yahoo {sym} "
                           f"({len(got['bars'])} bars, last={got['last']} {got['currency']})")
                break
            except Exception as e:  # noqa: BLE001
                log.append(f"fail stock {s['ticker']} via yahoo {sym}: {e}")
                errors[s["ticker"]] = f"yahoo {sym}: {e}"[:300]
        if got:
            got.update({"kind": "stock", "name": s["name"], "market": s["exchange"], "ticker": s["ticker"]})
            assets[s["ticker"]] = got
            try:
                uae_store.merge(store, s["ticker"], got["bars"], uae_now, src="yahoo")
            except Exception as e:  # noqa: BLE001
                merge_failed.add(s["ticker"])
                log.append(f"uae store: merge failed for {s['ticker']}: {e}")
        elif s.get("tv"):
            pending_tv.append(s)
        else:
            failures.append(s["ticker"])
        if variants:
            time.sleep(0.4)  # be polite to Yahoo

    # Session calendar evidence from the DFM names (holidays = >= 8 flat v=0 names)
    dfm_tickers = [s["ticker"] for s in wl["uae_stocks"] if s.get("exchange") == "DFM"]
    yahoo_ok_dfm = sum(1 for t in dfm_tickers
                       if (assets.get(t) or {}).get("source", "").startswith("yahoo"))
    holidays, calendar, today_state = set(), [], None
    try:
        holidays = uae_store.detect_holidays(store, dfm_tickers)
        calendar = uae_store.session_calendar(store, dfm_tickers, holidays)
        today_state = uae_today_state(store, dfm_tickers, yahoo_ok_dfm, uae_now)
        log.append(f"uae store: {len(holidays)} holiday dates detected "
                   f"(latest {max(holidays) if holidays else '-'}), session today: {today_state}")
    except Exception as e:  # noqa: BLE001
        log.append(f"uae store: calendar step failed: {e}")

    # TradingView: ADX names (+ any DFM name Yahoo failed on) and the two indices
    symmap = load_symbol_map(map_path)
    symmap_before = json.dumps({k: symmap.get(k) for k in ("map", "unresolved")}, sort_keys=True)
    cands = {}
    for s in pending_tv:
        c = [s["tv"]]
        cached = (symmap["map"].get(s["ticker"]) or {}).get("tv")
        if cached and cached not in c:
            c.append(cached)
        cands[s["ticker"]] = c
    batch = []
    for sym in [x for c in cands.values() for x in c] + list(INDEX_TV.values()):
        if sym not in batch:
            batch.append(sym)
    tv, tv_ok = {}, False
    try:
        tv = fetch_tv_scanner(batch)
        tv_ok = True
    except Exception as e:  # noqa: BLE001
        log.append(f"fail tradingview batch: {e}")
    tv_dates = {}
    stamp = uae_now.isoformat(timespec="seconds")
    for s in pending_tv:
        t = s["ticker"]
        sym = next((x for x in cands[t] if tv.get(x)), None)
        vals = tv.get(sym) if sym else None
        prior = symmap["unresolved"].get(t) or {}
        recent = _hours_since(prior.get("last_attempt_utc"), uae_now) < TV_RESOLVE_RETRY_H
        if vals is None and tv_ok and recent:
            log.append(f"resolve {t}: {'/'.join(cands[t])} not in scanner response; "
                       f"last search {prior.get('last_attempt_utc')} found nothing, retry after "
                       f"{TV_RESOLVE_RETRY_H}h")
        elif vals is None and tv_ok:
            log.append(f"resolve {t}: {'/'.join(cands[t])} not in scanner response, searching")
            try:
                rsym, _, query = resolve_tv_symbol(t, s.get("name"), s.get("exchange"), log,
                                                   exclude=set(cands[t]))
                got = fetch_tv_scanner([rsym]).get(rsym) if rsym else None
                if got:
                    sym, vals = rsym, got
                    symmap["map"][t] = {"tv": rsym, "watchlist_tv": s["tv"],
                                        "description": got.get("description"),
                                        "query": query, "resolved_utc": stamp}
                    symmap["unresolved"].pop(t, None)
                    log.append(f"resolve {t}: using {rsym} (cached in symbol_map.json)")
                else:
                    old = symmap["unresolved"].get(t) or {}
                    symmap["unresolved"][t] = {"watchlist_tv": s["tv"],
                                               "first_failed_utc": old.get("first_failed_utc") or stamp,
                                               "last_attempt_utc": stamp,
                                               "error": (query if not rsym else f"{rsym} returned no row")}
            except Exception as e:  # noqa: BLE001
                log.append(f"resolve {t} failed: {e}")
        if not vals:
            log.append(f"fail stock {t} via tradingview {s['tv']}: not in response")
            errors[t] = ("tradingview batch failed" if not tv_ok
                         else f"tradingview {s['tv']} not in response; resolver found no symbol")
            failures.append(t)
            continue
        try:
            out = asset_from_tv(vals)
            out.update({"kind": "stock", "name": s["name"], "market": s["exchange"],
                        "ticker": t, "source": f"tradingview:{sym}"})
            if sym != s["tv"]:
                out["tv_symbol_resolved"] = sym
            assets[t] = out
            log.append(f"OK   stock {t} via tradingview {sym} "
                       f"(precomputed indicators, last={out['last']} {out['currency']})")
        except Exception as e:  # noqa: BLE001
            log.append(f"fail stock {t} via tradingview {sym}: {e}")
            errors[t] = f"tradingview {sym}: {e}"[:300]
            failures.append(t)
            continue
        try:
            sd, why = uae_store.merge_tv_snapshot(store, t, vals, uae_now, holidays, today_state, calendar)
            tv_dates[t] = sd
            log.append(f"uae store: {t} tradingview bar -> {sd} ({why})")
        except Exception as e:  # noqa: BLE001
            log.append(f"uae store: tradingview merge failed for {t}: {e}")

    indices = {}
    for name, sym in INDEX_TV.items():
        vals = tv.get(sym)
        sd = None
        if vals:
            try:
                sd, _why = uae_store.merge_tv_snapshot(store, name, vals, uae_now, holidays,
                                                       today_state, calendar)
            except Exception as e:  # noqa: BLE001
                log.append(f"uae store: index merge failed for {name}: {e}")
        indices[name] = index_from_tv(vals, sym, sd)
        log.append(f"index {name}: close={indices[name]['close']} change={indices[name]['change']}")

    # Serve merged, cleaned UAE history + previous-settled-session change
    for s in wl["uae_stocks"]:
        t = s["ticker"]
        a = assets.get(t)
        if not a:
            continue
        for k in ("prev_session_close", "prev_session_date", "sessions_spanned", "session_date",
                  "prev_session_basis"):
            a.setdefault(k, None)
        if t in merge_failed:
            continue
        try:
            is_tv = (a.get("source") or "").startswith("tradingview")
            st = serve_uae(a, store, t, holidays, uae_now,
                           tv_change=a.get("change24h_pct") if is_tv else None,
                           session_date=tv_dates.get(t) if is_tv else None,
                           date_known=not is_tv or tv_dates.get(t) is not None)
            if (st.get("sessions_spanned") or 1) > 1:
                log.append(f"note {t}: move measured from {st['prev_session_date']} "
                           f"over {st['sessions_spanned']} sessions")
        except Exception as e:  # noqa: BLE001
            log.append(f"uae store: serving failed for {t} (raw source bars kept): {e}")

    try:
        store["holidays"] = sorted(holidays)
        uae_store.save(store_path, store, uae_now)
        log.append(f"uae store: saved {sum(len(v) for v in store['bars'].values())} bars "
                   f"for {len(store['bars'])} tickers")
    except Exception as e:  # noqa: BLE001
        log.append(f"uae store: save failed: {e}")
    try:
        if json.dumps({k: symmap.get(k) for k in ("map", "unresolved")}, sort_keys=True) != symmap_before:
            symmap["updated_utc"] = stamp
            write_json(map_path, symmap)
    except Exception as e:  # noqa: BLE001
        log.append(f"symbol_map save failed: {e}")

    # Stablecoin pegs from the bulk 24h ticker the scanner reads anyway
    bulk = None
    try:
        bulk = fetch_binance_24h_all()
    except Exception as e:  # noqa: BLE001
        log.append(f"binance bulk 24h ticker failed: {e}")
    pegs, pegs_range = parse_pegs(bulk or [])
    if any(v is None for v in pegs.values()):
        try:
            p2, r2 = parse_pegs(fetch_binance_24h_symbols(PEG_SYMBOLS))
            for k in PEG_SYMBOLS:
                if pegs.get(k) is None:
                    pegs[k], pegs_range[k] = p2.get(k), r2.get(k)
        except Exception as e:  # noqa: BLE001
            log.append(f"peg tickers failed: {e}")
    log.append("pegs: " + ", ".join(f"{k}={v}" for k, v in pegs.items()))

    try:
        movers = scan_binance_market({c["symbol"] for c in wl["crypto"]}, log, tickers=bulk)
        with open(os.path.join(DATA_DIR, "scanner.json"), "w") as f:
            json.dump({"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "movers": movers}, f, indent=1)
    except Exception as e:  # noqa: BLE001
        log.append(f"scanner failed (non-fatal): {e}")

    now = datetime.now(timezone.utc)
    tickers = [c["symbol"] for c in wl["crypto"]] + [s["ticker"] for s in wl["uae_stocks"]]
    data_health = update_data_health(prev, tickers, {t: t in assets for t in tickers}, errors,
                                     now.isoformat(timespec="seconds"),
                                     {t: a.get("source") for t, a in assets.items()})
    for t, h in data_health.items():
        if h["consecutive_failures"] >= 3:
            log.append(f"DATA HEALTH {t}: {h['consecutive_failures']} consecutive failures, "
                       f"last ok {h['last_ok_utc']}: {h['last_error']}")
    snapshot = {
        "fetched_at_utc": now.isoformat(timespec="seconds"),
        "fetched_at_epoch": int(now.timestamp()),
        "failures": failures,
        "assets": assets,
        "pegs": pegs,
        "pegs_range": pegs_range,
        "indices": indices,
        "data_health": data_health,
    }
    write_json(prev_path, snapshot)
    with open(os.path.join(DATA_DIR, "fetch_log.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"\nSnapshot: {len(assets)} assets ok, {len(failures)} failed: {failures}")
    if len(assets) < max(3, (len(wl["crypto"]) + len(wl["uae_stocks"])) // 3):
        sys.exit(1)


if __name__ == "__main__":
    main()

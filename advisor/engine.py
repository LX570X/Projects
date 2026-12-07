#!/usr/bin/env python3
"""Signal engine: turns data/snapshot.json into scored buy/sell/hold signals.

Indicators (daily bars): SMA20/50, EMA12/26, MACD(12,26,9), RSI14,
Bollinger(20,2), ATR14 (true range; falls back to close-to-close when
OHLC is missing), 20d/52w highs and lows.

Rating rules (revised 2026-12 after the engine audit):
  - Ratings come from COMPLETED daily bars only. A bar that is still being
    built (crypto: the bar dated today UTC; UAE: the bar dated today Dubai
    before 15:15, or any bar marked settled=false) is never scored. The live
    tick feeds only the provisional `signal_live` / `score_live`, and it
    REPLACES the unfinished bar - it is never appended next to it.
  - The band comes from the core terms only: price vs 50-day, 20/50 structure,
    50-day slope, MACD momentum and fresh MACD crosses (plus the TradingView
    consensus on the scanner path). The RSI/Bollinger 'stretch' no longer moves
    the band; it is published as `stretch_points` and `entry_hint`.
  - A band changes only when the score clears the cliff by HYSTERESIS_MARGIN.
  - Stops sit 1-3 ATR below price, targets at real overhead levels, and `rr`
    (reward to target 1 / risk to stop) gates `buy_allowed`.
  - Event-pinned names (offer / squeeze-out price) are not rated.

Overlays (calendar gates, shadow context score, regime, venue health) and the
ledger (signals history, forecasts) are optional imports: without them the
engine still writes the core signals.

Outputs:
  data/signals.json  - full per-asset analysis (+ regime, venue health, ...)
  data/alerts.json   - material changes vs the previous signals.json
  reports/latest.md  - human-readable report

Stdlib only. Not financial advice — a rules-based technical screen.
"""
import json
import math
import os
from datetime import datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
REPORT_DIR = os.path.join(HERE, "reports")

# Optional collaborators. Any failure to import (missing file, syntax error in a
# half-written module) must not stop the engine from rating the board.
try:
    import overlays  # noqa: E402
    OVERLAYS_ERR = None
except Exception as _e:  # noqa: BLE001
    overlays = None
    OVERLAYS_ERR = f"{type(_e).__name__}: {_e}"
try:
    import ledger  # noqa: E402
    LEDGER_ERR = None
except Exception as _e:  # noqa: BLE001
    ledger = None
    LEDGER_ERR = f"{type(_e).__name__}: {_e}"

BANDS = [(45, "STRONG BUY"), (20, "BUY"), (-20, "HOLD"), (-45, "SELL"), (-10**9, "STRONG SELL")]
# [lo, hi) score range of each band, used by the hysteresis rule.
BAND_LIMITS = {"STRONG BUY": (45, 10**9), "BUY": (20, 45), "HOLD": (-20, 20),
               "SELL": (-45, -20), "STRONG SELL": (-10**9, -45)}
UNRATED = ("INSUFFICIENT DATA", "STALE DATA", "EVENT-PINNED")
# A band only changes once the score is this far past the cliff. Replaying the
# record, 39% of band changes reversed within 3 days without it (2026-12 audit).
HYSTERESIS_MARGIN = 10
RR_MIN = 1.5             # buy_allowed needs reward/risk to target 1 of at least this

# Deadbands: a difference this small is noise, not signal. Without these, an
# sma20 sitting 0.09% above sma50 scored the same +15 as one sitting 5% above,
# which manufactured STRONG BUY ratings out of flat charts.
MA_DEADBAND = 0.005      # 0.5% min separation between the 20- and 50-day averages
MACD_DEADBAND = 0.0015   # MACD histogram must exceed 0.15% of price to count
MIN_BARS = 55            # below this the 50-day trend does not exist yet
# Identical closes before a quote is treated as frozen. Since 2026-12 this counts
# SESSIONS (a new completed bar date or a new expected session date), not runs:
# weekend and same-day re-runs no longer add to it, so the old calibration
# ("live UAE stocks repeat a close up to 7 runs over weekends") is now generous.
# Crypto trades 24/7, where three identical closes is already unambiguous.
# (TAQA, delisted 2026-08-07, ran to 27 runs.)
STALE_RUNS = {"crypto": 3, "stock": 10}

DUBAI = timezone(timedelta(hours=4))
UAE_OPEN = (10, 0)       # Dubai, Mon-Fri
UAE_SETTLE = (15, 15)    # a UAE session's bar is final after this (Dubai)


# --------------------------------------------------------------------------- indicators

def sma(vals, n):
    if len(vals) < n:
        return None
    return sum(vals[-n:]) / n


def sma_series(vals, n):
    out = [None] * len(vals)
    s = 0.0
    for i, v in enumerate(vals):
        s += v
        if i >= n:
            s -= vals[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def ema_series(vals, n):
    out = [None] * len(vals)
    if len(vals) < n:
        return out
    k = 2.0 / (n + 1)
    e = sum(vals[:n]) / n
    out[n - 1] = e
    for i in range(n, len(vals)):
        e = vals[i] * k + e * (1 - k)
        out[i] = e
    return out


def rsi_series(closes, n=14):
    out = [None] * len(closes)
    if len(closes) <= n:
        return out
    gains, losses = 0.0, 0.0
    for i in range(1, n + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0)
        losses += max(-d, 0)
    ag, al = gains / n, losses / n
    out[n] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    for i in range(n + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (n - 1) + max(d, 0)) / n
        al = (al * (n - 1) + max(-d, 0)) / n
        out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def macd_series(closes):
    e12, e26 = ema_series(closes, 12), ema_series(closes, 26)
    macd = [a - b if a is not None and b is not None else None for a, b in zip(e12, e26)]
    valid = [m for m in macd if m is not None]
    sig_valid = ema_series(valid, 9)
    sig = [None] * len(macd)
    j = 0
    for i, m in enumerate(macd):
        if m is not None:
            sig[i] = sig_valid[j]
            j += 1
    hist = [m - s if m is not None and s is not None else None for m, s in zip(macd, sig)]
    return macd, sig, hist


def atr(bars, n=14):
    if len(bars) < n + 1:
        return None
    trs = []
    for i in range(1, len(bars)):
        h, l, pc = bars[i].get("h"), bars[i].get("l"), bars[i - 1]["c"]
        if h is None or l is None:
            trs.append(abs(bars[i]["c"] - pc))
        else:
            trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    return sum(trs[-n:]) / n


def stdev(vals):
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5


def crossed(series_a, series_b, lookback=3):
    """Return 'bullish'/'bearish' if a crossed b within the last `lookback` bars.

    The NEWEST cross wins: a bearish cross followed by a bullish one inside the
    window is a bullish cross now. (Until 2026-12 the loop ran oldest-first and
    reported the stale cross on ~1% of asset-days.)
    """
    pairs = [(a, b) for a, b in zip(series_a, series_b) if a is not None and b is not None]
    if len(pairs) < lookback + 1:
        return None
    recent = pairs[-(lookback + 1):]
    for i in range(len(recent) - 1, 0, -1):
        pa, pb = recent[i - 1]
        ca, cb = recent[i]
        if pa <= pb and ca > cb:
            return "bullish"
        if pa >= pb and ca < cb:
            return "bearish"
    return None


# --------------------------------------------------------------------------- bands

def raw_band(score):
    return next(label for cutoff, label in BANDS if score >= cutoff)


def band_with_hysteresis(score, prev_band, margin=HYSTERESIS_MARGIN):
    """Band for `score`, keeping `prev_band` while the score stays within
    `margin` points of that band's own range. A score of 40 stays STRONG BUY if
    it was STRONG BUY (cliff 45, margin 10) but reads BUY from anything else."""
    raw = raw_band(score)
    if prev_band not in BAND_LIMITS or raw == prev_band:
        return raw
    lo, hi = BAND_LIMITS[prev_band]
    return prev_band if lo - margin <= score < hi + margin else raw


# --------------------------------------------------------------------------- time / bars

def _num(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _utc(v):
    """Aware UTC datetime from a datetime, ISO string or epoch seconds; else None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        if isinstance(v, datetime):
            dt = v
        elif isinstance(v, (int, float)):
            dt = datetime.fromtimestamp(float(v), timezone.utc)
        elif isinstance(v, str) and v.strip():
            s = v.strip()
            if s[-1] in "Zz":
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
        else:
            return None
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def snapshot_ref_time(snapshot, now=None):
    """The time the bars were fetched (never later than now). 'Is this bar
    finished?' is a question about the data, so it is asked at fetch time."""
    now = _utc(now) or datetime.now(timezone.utc)
    snap = snapshot if isinstance(snapshot, dict) else {}
    f = _utc(snap.get("fetched_at_utc")) or _utc(snap.get("fetched_at_epoch"))
    return f if f is not None and f < now else now


def market_tz(kind):
    return timezone.utc if kind == "crypto" else DUBAI


def bar_day(bar, tz):
    """Market date of a bar (UTC for crypto, Dubai for UAE)."""
    t = _num(bar.get("t")) if isinstance(bar, dict) else None
    if t is None:
        return None
    if t > 1e11:  # milliseconds
        t /= 1000.0
    try:
        return datetime.fromtimestamp(t, timezone.utc).astimezone(tz).date()
    except (OverflowError, OSError, ValueError):
        return None


def uae_session_live(ref):
    """True while a UAE session's bar is still being built: Mon-Fri 10:00 to
    15:15 Dubai (15:00 close plus the closing auction / settle)."""
    loc = ref.astimezone(DUBAI)
    return loc.weekday() <= 4 and UAE_OPEN <= (loc.hour, loc.minute) < UAE_SETTLE


def last_session_date(kind, ref):
    """Latest market date whose session is complete at `ref` (calendar-based;
    UAE holidays are not known, so a holiday counts as a session here)."""
    if kind == "crypto":
        return ref.astimezone(timezone.utc).date() - timedelta(days=1)
    loc = ref.astimezone(DUBAI)
    d = loc.date()
    if d.weekday() <= 4 and (loc.hour, loc.minute) >= UAE_SETTLE:
        return d
    d -= timedelta(days=1)
    while d.weekday() > 4:
        d -= timedelta(days=1)
    return d


def bar_settled(bar, kind, ref):
    """Is this bar final at `ref`? An explicit 'settled' flag from the fetcher
    wins; otherwise crypto bars are final once their UTC date is past, UAE bars
    once their Dubai date is past or it is 15:15 Dubai on that date."""
    flag = bar.get("settled")
    if isinstance(flag, bool):
        return flag
    tz = market_tz(kind)
    d = bar_day(bar, tz)
    if d is None:
        return True
    loc = ref.astimezone(tz)
    if d < loc.date():
        return True
    if d > loc.date():
        return False
    return kind != "crypto" and (loc.hour, loc.minute) >= UAE_SETTLE


def is_placeholder(bar, prev_close):
    """Holiday/no-trade filler: v == 0 and o == h == l == c == previous close."""
    try:
        o, h, l, c = bar.get("o"), bar.get("h"), bar.get("l"), bar.get("c")
        return (bar.get("v") == 0 and prev_close is not None and o == h == l == c
                and abs(c - prev_close) <= 1e-9 * max(1.0, abs(prev_close)))
    except TypeError:
        return False


def clean_bars(bars, kind):
    """Valid bars in order, one per market date (the later one wins). For UAE
    stocks, placeholder bars are dropped too: they shrink ATR and repeat a close
    that was never traded (audit: 10-11 per name in the Yahoo history)."""
    tz = market_tz(kind)
    out, days = [], []
    for b in bars or []:
        if not isinstance(b, dict):
            continue
        c = _num(b.get("c"))
        if c is None or c <= 0:
            continue
        d = bar_day(b, tz)
        if out and d is not None and d == days[-1]:
            out[-1] = b
            continue
        out.append(b)
        days.append(d)
    if kind != "crypto":
        kept = []
        for b in out:
            if kept and is_placeholder(b, kept[-1]["c"]):
                continue
            kept.append(b)
        out = kept
    return out


def split_bars(bars, kind, ref):
    """(completed, unfinished_bar_or_None)."""
    if bars and not bar_settled(bars[-1], kind, ref):
        return bars[:-1], bars[-1]
    return bars, None


def last_completed_close(bars, now=None):
    """Close of the most recent bar that is NOT the in-progress one.

    stop_trigger_rule (codified 2026-09-12) says a stop or target triggers on a
    DAILY CLOSE, never an intraday print. portfolio_report tested the live tick
    instead, so the two disagreed. On 2026-10-13 they disagreed in the direction
    that MISSES an exit: ETH's 2026-10-12 close of 2,447.17 breached the 2,449.83
    stop, but the live tick had recovered to 2,529.63, so stop_hit read False.
    The exit was caught by a manual gap check, not by the engine.

    This is the same class of error as the trail bug fixed on 2026-09-10 - a level
    derived from daily closes but tested against a mid-bar price.

    A bar whose UTC date is today is still being built (crypto bars roll at
    00:00 UTC; the UAE snapshot lands ~70 minutes into the session), so the last
    completed close is the newest bar dated strictly before today.
    """
    if not bars:
        return None
    today = (now or datetime.now(timezone.utc)).date()
    for b in reversed(bars):
        t = b.get("t")
        if t is None or b.get("draft"):
            continue  # a never-finalised mid-session capture is not a close
        if datetime.fromtimestamp(t, timezone.utc).date() < today:
            return b.get("c")
    return None


# --------------------------------------------------------------------------- scoring terms

def core_terms(closes):
    """Band-setting score of a close series whose LAST element is the price being
    rated: trend (+/-25), 20/50 structure (+/-15, deadband), 50-day slope (+/-10),
    MACD momentum (+/-15, deadband) and a fresh MACD cross (+/-10)."""
    px = closes[-1]
    s20s, s50s = sma_series(closes, 20), sma_series(closes, 50)
    s20, s50 = s20s[-1], s50s[-1]
    macd, sig, hist = macd_series(closes)
    score, why = 0, []
    if s50 is not None:
        if px > s50:
            score += 25; why.append(f"price above 50-day average ({_px(s50)}) — uptrend")
        else:
            score -= 25; why.append(f"price below 50-day average ({_px(s50)}) — downtrend")
    if s20 is not None and s50 is not None:
        sep = abs(s20 / s50 - 1) if s50 else 0
        if sep < MA_DEADBAND:
            why.append(f"20/50-day averages within {sep*100:.2f}% — no structural edge (not scored)")
        elif s20 > s50:
            score += 15; why.append("20-day avg above 50-day avg (bullish structure)")
        else:
            score -= 15; why.append("20-day avg below 50-day avg (bearish structure)")
    s50_prev = s50s[-11] if len(s50s) > 11 and s50s[-11] is not None else None
    slope = None
    if s50 is not None and s50_prev is not None:
        slope = s50 - s50_prev
        if s50 > s50_prev:
            score += 10; why.append("50-day average sloping up")
        else:
            score -= 10; why.append("50-day average sloping down")
    h = hist[-1] if hist else None
    if h is not None:
        if abs(h) < MACD_DEADBAND * px:
            why.append("MACD momentum flat (not scored)")
        elif h > 0:
            score += 15; why.append("MACD momentum positive")
        else:
            score -= 15; why.append("MACD momentum negative")
    mx = crossed(macd, sig)
    if mx == "bullish":
        score += 10; why.append("fresh MACD bullish cross (last 3 sessions)")
    elif mx == "bearish":
        score -= 10; why.append("fresh MACD bearish cross (last 3 sessions)")
    return {"score": score, "why": why, "sma20": s20, "sma50": s50, "slope": slope,
            "macd_hist": h, "macd_cross": mx}


def stretch_terms(rsi, pct_b):
    """(points, reasons) of the RSI-extreme / Bollinger 'stretch'. Reported only:
    since 2026-12 it does NOT enter the score or the band, because it moved the
    rating against price (masked crashes as 'oversold relief', downgraded
    rallies). It feeds `entry_hint` instead."""
    pts, why = 0, []
    if rsi is not None:
        if rsi < 30:
            pts += 20; why.append(f"RSI {rsi:.0f} oversold — bounce candidate (timing hint, not scored)")
        elif rsi > 70:
            pts -= 20; why.append(f"RSI {rsi:.0f} overbought — pullback risk (timing hint, not scored)")
        else:
            why.append(f"RSI {rsi:.0f} neutral")
    if pct_b is not None:
        if pct_b < 0:
            pts += 10; why.append("price below lower Bollinger band (stretched down; not scored)")
        elif pct_b > 1:
            pts -= 10; why.append("price above upper Bollinger band (stretched up; not scored)")
    return pts, why


def trend_direction(px, s20, s50, slope=None):
    """'up' = above a rising 50-day, 'down' = below a falling one, else 'mixed'.
    Without a slope (scanner path) the 20/50 structure stands in for it."""
    if px is None or s50 is None:
        return None
    if slope is not None:
        rising = slope > 0
    elif s20 is not None:
        rising = s20 > s50
    else:
        rising = None
    if px > s50 and rising:
        return "up"
    if px < s50 and rising is False:
        return "down"
    return "mixed"


def entry_hint(trend, rsi, pct_b):
    if (rsi is not None and rsi > 70) or (pct_b is not None and pct_b > 1):
        return "extended - wait"
    if trend == "up" and rsi is not None and rsi < 40:
        return "pullback in uptrend"
    if trend == "down" and rsi is not None and rsi < 30:
        return "oversold - downtrend"
    return "neutral"


def _px(v):
    """Readable price for reason text: 69,234 / 1,992 / 12.05 / 0.2401 (never 6.923e+04)."""
    v = _num(v)
    if v is None:
        return "n/a"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:.4g}" if a < 100 else f"{v:.1f}"
    return f"{v:.4g}"


def trade_levels(last, atr14, lo20=None, s50=None, hi20=None, hi52=None):
    """(stop, target1, target2, rr) for a long idea entered at `last`.

    stop    = the tighter of 2xATR and 20-day swing low - 0.25xATR, bounded to
              1..3 ATR below price.
    target1 = the nearest real overhead level (50-day, 20-day high, 52-week
              high) above price + 0.2%, capped at 3xATR.
    target2 = the next level beyond target1, capped at 5xATR.
    rr      = (target1 - last) / (last - stop).
    Until 2026-12 the stop was the WIDER of the two and target1 a flat 2xATR, so
    reward/risk could never exceed 1.0.
    """
    last, atr14 = _num(last), _num(atr14)
    if not last or last <= 0 or not atr14 or atr14 <= 0:
        return None, None, None, None
    stop = last - 2 * atr14
    lo20 = _num(lo20)
    if lo20 is not None and lo20 < last:
        stop = max(stop, lo20 - 0.25 * atr14)
    stop = min(max(stop, last - 3 * atr14), last - 1 * atr14)
    stop = max(stop, 0.0)
    overhead = sorted(x for x in (_num(s50), _num(hi20), _num(hi52))
                      if x is not None and x > last * 1.002)
    t1 = min([last + 3 * atr14] + overhead[:1])
    beyond = [x for x in overhead if x > t1 * 1.002]
    t2 = min([last + 5 * atr14] + beyond[:1])
    rr = (t1 - last) / (last - stop) if last > stop else None
    return stop, t1, t2, (round(rr, 2) if rr is not None else None)


def _base(ticker, a, last):
    """Signal dict with every key present (existing keys first, then the 2026-12
    additions), so consumers never meet a missing key."""
    return {
        "ticker": ticker, "name": a.get("name"), "market": a.get("market"),
        "kind": a.get("kind"), "currency": a.get("currency"),
        "source": a.get("source"), "last": last,
        "change24h_pct": a.get("change24h_pct"),
        # 'score' is the CORE score since 2026-12 (stretch excluded), so it always
        # equals core_score; both keys are kept for the dashboard and history.
        "score": 0, "signal": "INSUFFICIENT DATA", "reasons": [],
        "rsi": None, "sma20": None, "sma50": None,
        "macd_hist": None, "macd_cross": None, "pct_b": None,
        "atr14": None, "stop_suggest": None, "target1": None, "target2": None,
        "hi52": None, "lo52": None, "hi20": None, "lo20": None,
        "core_score": 0, "prev_close": None, "hi52_bars": None,
        "off_52w_high_pct": None, "off_window_high_pct": None,
        "bar_date": None, "session_date": None, "bar_close": None,
        "signal_live": "INSUFFICIENT DATA", "score_live": 0, "band_raw": None,
        "status": "INSUFFICIENT DATA", "entry_hint": "neutral", "rr": None, "rr_basis": None,
        "buy_allowed": False, "gates": [], "score_ctx": 0, "ctx_items": [],
        "stretch_points": 0, "band_sessions": 1, "pinned_price": None,
    }


# --------------------------------------------------------------------------- analysis

def analyze_precomputed(ticker, a, ref=None, prev=None):
    """Analysis path for sources that provide daily indicators, not bars
    (TradingView scanner). Same scoring rules minus slope/cross detection.

    The scanner's indicators include the unfinished bar while a UAE session is
    live (Mon-Fri 10:00-15:15 Dubai). Then the rating is HELD at the previous
    run's signal for the same completed session (bar_date) and the live reading
    goes to signal_live; once a new session has completed since the last run
    (bar_date changed), the current reading becomes the rating.
    """
    ref = _utc(ref) or datetime.now(timezone.utc)
    prev = prev or {}
    p = a["precomputed"]
    last = a["last"]
    kind = a.get("kind") or "stock"
    s20, s50, rsi, atr14 = p.get("sma20"), p.get("sma50"), p.get("rsi"), p.get("atr")
    hist = (p["macd"] - p["macd_signal"]) if p.get("macd") is not None and p.get("macd_signal") is not None else None
    bb_up, bb_lo = p.get("bb_upper"), p.get("bb_lower")
    pct_b = (last - bb_lo) / (bb_up - bb_lo) if bb_up and bb_lo and bb_up > bb_lo else 0.5
    hi52, lo52 = p.get("hi52"), p.get("lo52")
    hi20, lo20 = p.get("hi20"), p.get("lo20")

    score = 0
    why = []
    if s50 is not None:
        if last > s50:
            score += 25; why.append(f"price above 50-day average ({_px(s50)}) — uptrend")
        else:
            score -= 25; why.append(f"price below 50-day average ({_px(s50)}) — downtrend")
    if s20 is not None and s50 is not None:
        sep = abs(s20 / s50 - 1) if s50 else 0
        if sep < MA_DEADBAND:
            why.append(f"20/50-day averages within {sep*100:.2f}% — no structural edge (not scored)")
        elif s20 > s50:
            score += 15; why.append("20-day avg above 50-day avg (bullish structure)")
        else:
            score -= 15; why.append("20-day avg below 50-day avg (bearish structure)")
    if hist is not None:
        if abs(hist) < MACD_DEADBAND * last:
            why.append("MACD momentum flat (not scored)")
        elif hist > 0:
            score += 15; why.append("MACD momentum positive")
        else:
            score -= 15; why.append("MACD momentum negative")
    tvr = p.get("tv_recommend")
    if tvr is not None:
        if tvr >= 0.3:
            score += 10; why.append("TradingView technical consensus bullish")
        elif tvr <= -0.3:
            score -= 10; why.append("TradingView technical consensus bearish")
    stretch, stretch_why = stretch_terms(rsi, pct_b)
    why += stretch_why

    bar_date = last_session_date(kind, ref).isoformat()
    live = kind != "crypto" and uae_session_live(ref)
    out = _base(ticker, a, last)
    if s50 is None:
        score = 0
        band = signal_live = "INSUFFICIENT DATA"
        score_live = 0
        why = ["no 50-day average from the scanner — indicators unreliable, not rated"]
    else:
        computed = score
        hold = (live and prev.get("bar_date") == bar_date
                and prev.get("signal") in BAND_LIMITS and isinstance(prev.get("score"), int))
        if hold:
            band, score = prev["signal"], prev["score"]
            score_live = computed
            signal_live = band_with_hysteresis(computed, band)
            why.insert(0, f"UAE session in progress: rating held at the {bar_date} reading "
                          f"(score {score}); live reading {signal_live} (score {computed}) is provisional")
        else:
            band = band_with_hysteresis(computed, prev.get("signal"))
            score_live, signal_live = computed, band
            if live:
                why.insert(0, "UAE session in progress: scanner indicators include the unfinished bar "
                              "(first reading since the last completed session)")
            if band != raw_band(computed):
                why.append(f"score {computed} is within the {HYSTERESIS_MARGIN}-point hysteresis "
                           f"margin of {band} — band held (raw {raw_band(computed)})")

    trend = trend_direction(last, s20, s50, None)
    stop = target1 = target2 = rr = None
    if band not in UNRATED:
        stop, target1, target2, rr = trade_levels(last, atr14, lo20, s50, hi20, hi52)
    # Since 2026-12 the fetcher serves the UAE bar store (uae_bars.json) on
    # scanner names too. When it holds the settled bar of the last completed
    # session (bar_date), that close is what stops/targets trigger on; a store
    # gap gives None and portfolio_report falls back to the live tick as before.
    session_close = None
    for b in reversed(a.get("bars") or []):
        # A "draft" bar (captured mid-session and never finalised) is NOT the
        # session's close - using it would label an intraday print as the daily
        # close and can miss a stop. Fall back to the live tick instead.
        if isinstance(b, dict) and b.get("settled") is not False and not b.get("draft") \
                and bar_day(b, DUBAI) is not None and bar_day(b, DUBAI).isoformat() == bar_date:
            session_close = _num(b.get("c"))
            break
    out.update({
        "score": score, "signal": band, "reasons": why,
        "rsi": round(rsi, 1) if rsi is not None else None,
        "sma20": s20, "sma50": s50,
        "macd_hist": hist, "macd_cross": None,
        "pct_b": round(pct_b, 3),
        "atr14": atr14, "stop_suggest": stop,
        "target1": target1, "target2": target2,
        "hi52": hi52, "lo52": lo52, "hi20": hi20, "lo20": lo20,
        "core_score": score,
        # The TradingView path gets indicators, and bar history only from the UAE
        # store. Without the completed session's close there is nothing to test a
        # stop against; portfolio_report then falls back to the live tick and says
        # so rather than silently skipping the check.
        "prev_close": session_close,
        "off_52w_high_pct": round((last / hi52 - 1) * 100, 2) if hi52 else None,
        "bar_date": bar_date, "session_date": bar_date,
        "bar_close": None if live else last,
        "signal_live": signal_live, "score_live": score_live,
        "band_raw": raw_band(score) if band not in UNRATED else band,
        "entry_hint": entry_hint(trend, rsi, pct_b) if band not in UNRATED else "neutral",
        "rr": rr, "stretch_points": stretch,
        "intraday": live,
    })
    return out


def _analyze_bars(ticker, a, ref, prev):
    kind = a.get("kind") or "crypto"
    tz = market_tz(kind)
    bars = clean_bars(a.get("bars") or [], kind)
    completed, partial = split_bars(bars, kind, ref)
    last = _num(a.get("last"))
    if last is None or last <= 0:
        src = partial or (completed[-1] if completed else None)
        last = _num(src.get("c")) if src else None
    out = _base(ticker, a, last)
    out["session_date"] = last_session_date(kind, ref).isoformat()
    out["prev_close"] = last_completed_close(a.get("bars") or [], ref)
    closes = [float(b["c"]) for b in completed]
    if not closes:
        out["reasons"] = ["no completed daily bars yet — not rated"]
        return out
    close = closes[-1]
    bd = bar_day(completed[-1], tz)
    bar_date = bd.isoformat() if bd else None

    # Live series: the tick REPLACES the unfinished bar. It is added as a new
    # provisional bar only when a session is in progress that has no bar yet -
    # never on a price-difference tolerance (that appended today's bar twice).
    live_closes = closes
    if last is not None:
        if partial is not None:
            live_closes = closes + [last]
        elif bd is not None and (
                (kind == "crypto" and bd < ref.astimezone(timezone.utc).date())
                or (kind != "crypto" and uae_session_live(ref) and bd < ref.astimezone(DUBAI).date())):
            live_closes = closes + [last]

    core = core_terms(closes)
    s20, s50 = core["sma20"], core["sma50"]
    rsi = rsi_series(closes)[-1]
    bb_win = closes[-20:]
    bb_mid = sum(bb_win) / len(bb_win)
    bb_sd = stdev(bb_win)
    bb_up, bb_lo = bb_mid + 2 * bb_sd, bb_mid - 2 * bb_sd
    pct_b = (close - bb_lo) / (bb_up - bb_lo) if bb_up > bb_lo else 0.5
    stretch, stretch_why = stretch_terms(rsi, pct_b)
    atr14 = atr(completed)

    # 52-week window includes the unfinished bar: its intraday range is real.
    win = bars[-260:]
    hi52_bars = len(win)
    highs = [b["h"] for b in win if _num(b.get("h")) is not None]
    lows = [b["l"] for b in win if _num(b.get("l")) is not None]
    if highs and lows:
        hi52, lo52 = max(highs), min(lows)
    else:
        hi52, lo52 = max(b["c"] for b in win), min(b["c"] for b in win)
    if last is not None:
        hi52, lo52 = max(hi52, last), min(lo52, last)
    hi20 = max(closes[-20:])
    lo20 = min(closes[-20:])

    prev_signal = (prev or {}).get("signal")
    insufficient = s50 is None or len(closes) < MIN_BARS
    if insufficient:
        band = "INSUFFICIENT DATA"
        score = 0
        why = [f"only {len(closes)} completed daily bars (need {MIN_BARS}) — indicators unreliable, not rated"]
    else:
        score = core["score"]
        band = band_with_hysteresis(score, prev_signal)
        why = core["why"] + stretch_why
        if band != raw_band(score):
            why.append(f"score {score} is within the {HYSTERESIS_MARGIN}-point hysteresis margin "
                       f"of {band} — band held (raw {raw_band(score)})")

    if live_closes is closes:
        score_live, signal_live = score, band
    else:
        lc = core_terms(live_closes)
        if lc["sma50"] is None or len(live_closes) < MIN_BARS:
            score_live, signal_live = 0, "INSUFFICIENT DATA"
        else:
            score_live = lc["score"]
            signal_live = band_with_hysteresis(score_live, band if band in BAND_LIMITS else None)
        if signal_live != band:
            why.append(f"live (unfinished bar at {last:.6g}): would read {signal_live} "
                       f"(score {score_live}) if the session closed here — provisional, not the rating")

    trend = trend_direction(close, s20, s50, core["slope"])
    stop = target1 = target2 = rr = None
    if not insufficient:
        stop, target1, target2, rr = trade_levels(last, atr14, lo20, s50, hi20, hi52)

    out.update({
        "score": score, "signal": band, "reasons": why,
        "rsi": round(rsi, 1) if rsi is not None else None,
        "sma20": s20, "sma50": s50,
        "macd_hist": core["macd_hist"], "macd_cross": core["macd_cross"],
        "pct_b": round(pct_b, 3),
        "atr14": atr14, "stop_suggest": stop,
        "target1": target1, "target2": target2,
        "hi52": hi52, "lo52": lo52, "hi20": hi20, "lo20": lo20,
        "core_score": score,
        "hi52_bars": hi52_bars,
        # Do NOT call it a 52-week high unless the window really spans ~52 weeks.
        "off_52w_high_pct": (round((last / hi52 - 1) * 100, 2)
                             if hi52 and last and hi52_bars >= 250 else None),
        "off_window_high_pct": round((last / hi52 - 1) * 100, 2) if hi52 and last else None,
        "bar_date": bar_date, "bar_close": close,
        "signal_live": signal_live, "score_live": score_live,
        "band_raw": raw_band(score) if not insufficient else band,
        "entry_hint": entry_hint(trend, rsi, pct_b) if not insufficient else "neutral",
        "rr": rr, "stretch_points": stretch,
        "intraday": partial is not None or live_closes is not closes,
    })
    return out


def buy_allowed(sig):
    rr = sig.get("rr")
    gates = [g for g in (sig.get("gates") or []) if isinstance(g, dict)]
    return bool(sig.get("status") == "RATED" and sig.get("signal") in ("BUY", "STRONG BUY")
                and rr is not None and rr >= RR_MIN
                and not any(g.get("gate") in ("block_new_buys", "not_rated") for g in gates))


VENUE_GATE = {"id": "venue-alert", "gate": "block_new_buys",
              "title": "Binance venue alert - no new deposits or buys there"}


def apply_venue_veto(signals, venue):
    """News/venue may only VETO. When venue_health is 'alert' (stablecoin depeg,
    Binance price gap, CEX outflow), every crypto name - all of which are bought
    on Binance - gets a block_new_buys gate, so the dashboard cannot show 'buy ok'
    next to a 'no new deposits' venue card."""
    if not isinstance(venue, dict) or venue.get("status") != "alert":
        return signals
    for s in signals:
        if s.get("kind") != "crypto":
            continue
        gates = [g for g in (s.get("gates") or []) if isinstance(g, dict)]
        if not any(g.get("id") == VENUE_GATE["id"] for g in gates):
            gates.append(dict(VENUE_GATE))
            if s.get("status") == "RATED":
                s["reasons"] = list(s.get("reasons") or []) + [
                    "new buys blocked: " + VENUE_GATE["title"]]
        s["gates"] = gates
        s["buy_allowed"] = buy_allowed(s)
    return signals


def rr_basis(sig):
    """'atr_cap' when target 1 is the 3xATR cap (no real overhead level within
    reach - typical at new highs), so rr = 1.5 is nominal, by construction, not
    a measured reward; 'level' when target 1 is a real overhead level."""
    t1, last, atr = _num(sig.get("target1")), _num(sig.get("last")), _num(sig.get("atr14"))
    if t1 is None or last is None or not atr:
        return None
    return "atr_cap" if abs(t1 - (last + 3 * atr)) <= 1e-9 * max(1.0, abs(t1)) else "level"


def apply_status(sig, entry=None, gates=None, pinned=None):
    """Status, EVENT-PINNED override, gates and buy_allowed. A watchlist
    `offer_price` or an active calendar 'not_rated' gate pins the name: the price
    is set by the offer / squeeze-out, not by the chart, so it is not rated and
    gets no stop or targets (ADPORTS at 6.20 vs a 6.25 offer read 'BUY')."""
    gates = [{"id": g.get("id"), "gate": g.get("gate"), "title": g.get("title")}
             for g in (gates or []) if isinstance(g, dict)]
    sig["gates"] = gates
    pin = _num((entry or {}).get("offer_price"))
    if pin is None:
        pin = _num(pinned)
    not_rated = [g for g in gates if g.get("gate") == "not_rated"]
    if pin is not None or not_rated:
        titles = "; ".join(str(g.get("title")) for g in not_rated)
        what = (f"pinned near the offer/settlement price {pin:g}" if pin is not None
                else "pinned by a corporate event")
        sig["status"] = "EVENT-PINNED"
        sig["signal"] = sig["signal_live"] = "EVENT-PINNED"
        sig["stop_suggest"] = sig["target1"] = sig["target2"] = sig["rr"] = None
        sig["pinned_price"] = pin
        sig["entry_hint"] = "neutral"
        sig["reasons"] = ([f"EVENT-PINNED: {what}{' (' + titles + ')' if titles else ''} — the "
                           f"event sets the price, not the chart; not rated, no stop or targets"]
                          + list(sig.get("reasons") or []))
    elif sig.get("signal") in UNRATED:
        sig["status"] = "INSUFFICIENT DATA"
    else:
        sig["status"] = "RATED"
    blocked = [g for g in gates if g.get("gate") == "block_new_buys"]
    if blocked and sig["status"] == "RATED":
        sig["reasons"] = list(sig.get("reasons") or []) + [
            "new buys blocked by event window: " + "; ".join(str(g.get("title")) for g in blocked)]
    sig["rr_basis"] = rr_basis(sig) if sig.get("rr") is not None else None
    sig["buy_allowed"] = buy_allowed(sig)
    return sig


def analyze(ticker, a, ref=None, prev=None, entry=None, gates=None, pinned=None):
    """Rate one asset.

    ref    - when the data was fetched (decides which bar is unfinished);
             defaults to now. Pass it explicitly when replaying history.
    prev   - this ticker's signal from the previous signals.json (hysteresis,
             held scanner ratings).
    entry  - its watchlist.json entry (offer_price pins it).
    gates  - overlays.event_gates() result; pinned - overlays.pinned_price().
    """
    ref = _utc(ref) or datetime.now(timezone.utc)
    if a.get("precomputed"):
        sig = analyze_precomputed(ticker, a, ref, prev)
    else:
        sig = _analyze_bars(ticker, a, ref, prev)
    return apply_status(sig, entry, gates, pinned)


# --------------------------------------------------------------------------- state across runs

def _is_legacy(prev):
    """True for a signal written by the pre-2026-12 engine (live-bar scoring with
    the stretch term in the band)."""
    return isinstance(prev, dict) and bool(prev) and "stretch_points" not in prev


def _stretch_note(prev, cur):
    """Label a band change that is only the RSI/Bollinger term moving.

    A pullback from a stretched condition mechanically raises the score without
    the trend, structure or momentum having improved at all — on 2026-08-23 a
    red day across the board produced seven 'upgrades'. Say so in the alert
    rather than letting it read as new strength.

    The term is symmetric, so the wording has to be too. Above the RSI line the
    extreme costs points and losing the extreme gives them back; below it the
    extreme ADDS points (oversold relief) and leaving the extreme takes them
    away. Calling that second case a 'penalty applied' was wrong — nothing was
    penalised, relief was withdrawn (DEWA and EAND, 2026-10-05).

    Since 2026-12 the stretch no longer enters the score (score == core_score),
    so this only fires against a legacy previous signal; kept so the wording
    stays correct if a stretch term is ever re-introduced.
    """
    pc, cc = prev.get("core_score"), cur.get("core_score")
    if pc is None or cc is None:
        return ""
    oversold = (cur.get("rsi") is not None and cur["rsi"] < 50)
    if cur["score"] > prev["score"] and cc <= pc:
        if oversold:
            return " — oversold relief applied, trend/momentum unchanged"
        return " — penalty relief only, trend/momentum unchanged"
    if cur["score"] < prev["score"] and cc >= pc:
        if oversold:
            return " — oversold relief withdrawn, trend/momentum unchanged"
        return " — stretch penalty applied, trend/momentum unchanged"
    return ""


def _transition_note(prev, cur):
    if not _is_legacy(prev):
        return ""
    return (" — first run of the revised engine (completed bars only, RSI/Bollinger no longer "
            "scored, band hysteresis): a formula change, not new price action")


def resolve_states(prev_signals, signals):
    """Annotate signals with state carried across runs, counted in SESSIONS.

    - prev_band / prev_trend_state: the band and trend state at the previous
      completed session (bar_date), so an A->B->A whipsaw over two sessions
      never re-alerts however many runs happen in between.
    - trend_state: completed close vs 50-day with a 0.5% buffer (no flip inside it).
    - stale_runs: consecutive sessions with an unchanged price.
    - band_sessions: consecutive completed bar dates in the current band.
    """
    prev = {s["ticker"]: s for s in (prev_signals or []) if isinstance(s, dict) and s.get("ticker")}
    for s in signals:
        p = prev.get(s["ticker"]) or {}
        bar_changed = (not p) or p.get("bar_date") != s.get("bar_date")
        new_session = bar_changed or p.get("session_date") != s.get("session_date")
        if bar_changed:
            s["prev_band"] = p.get("signal")
            s["prev_trend_state"] = p.get("trend_state")
        else:
            s["prev_band"] = p.get("prev_band")
            s["prev_trend_state"] = p.get("prev_trend_state")
        raw = None
        px = s.get("bar_close") if s.get("bar_close") is not None else s.get("last")
        if s.get("sma50") and px is not None:
            if px > s["sma50"] * 1.005:
                raw = "above"
            elif px < s["sma50"] * 0.995:
                raw = "below"
        if not bar_changed and p.get("trend_state"):
            s["trend_state"] = p["trend_state"]   # same completed session: hold
        else:
            s["trend_state"] = raw or p.get("trend_state")

        # Frozen-quote detection. A source can keep returning a delisted or
        # suspended instrument's last-ever print and the fetch still "succeeds",
        # so a stale price is invisible in the fetch log. TAQA stopped trading on
        # ADX on 2026-08-07 and was rated BUY(+25) on the same 2.66 print for
        # 27 straight days before anyone noticed. Count sessions with an identical
        # price and stop rating the asset once it is clearly not moving.
        if p.get("last") is not None and s["last"] == p["last"]:
            s["stale_runs"] = (p.get("stale_runs") or 0) + (1 if new_session else 0)
        else:
            s["stale_runs"] = 0
        limit = STALE_RUNS.get(s.get("kind"), 10)
        if s["stale_runs"] >= limit and s["signal"] not in UNRATED:
            s["signal"] = s["signal_live"] = "STALE DATA"
            s["score"] = s["core_score"] = 0
            s["status"] = "INSUFFICIENT DATA"
            s["buy_allowed"] = False
            s["reasons"] = [f"price unchanged at {s['last']:g} for {s['stale_runs']} "
                            f"consecutive sessions — quote looks frozen, not rated"] + s.get("reasons", [])

        if p.get("signal") == s["signal"] and isinstance(p.get("band_sessions"), int):
            s["band_sessions"] = p["band_sessions"] + (1 if bar_changed else 0)
        else:
            s["band_sessions"] = 1


def _hairline_note(prev, cur):
    """Label a band change driven by a 50-day cross too small to be trusted.

    resolve_states() debounces trend_state with a 0.5% buffer around the 50-day
    average, so a hairline cross raises no trend alert. The SCORING has no such
    buffer: the price-vs-50-day term is the largest single component at +/-25 and
    flips the instant price crosses, which moves the score 50 points and fires a
    band-change alert the trend logic deliberately suppressed.

    On 2026-10-14 both of the day's band changes were this artefact. BNB went
    BUY 35 -> HOLD -15 sitting 0.14% BELOW its 50-day, and ADCB went SELL -25 ->
    BUY 25 sitting 0.42% ABOVE its own - in opposite directions, on the same
    mechanism, neither confirmed as a trend change by the system's own buffer.

    Note the asymmetry this exposes: the smaller 20/50 structure term (+/-15) IS
    protected by MA_DEADBAND while the larger trend term is not. Adding a deadband
    to the trend term would reprice the whole board and break comparability with
    the record, so that is proposed in the book rather than done here. This
    function only makes the alert say what it is standing on (and, since
    2026-12, demotes it to severity 'info'). Prices are completed closes where
    available, since that is what the band is scored on.
    """
    try:
        c_last = cur.get("bar_close") if cur.get("bar_close") is not None else cur.get("last")
        p_last = prev.get("bar_close") if prev.get("bar_close") is not None else prev.get("last")
        c_sma, p_sma = cur.get("sma50"), prev.get("sma50")
        if not all(isinstance(v, (int, float)) and v for v in (c_last, c_sma, p_last, p_sma)):
            return ""
        if (c_last > c_sma) == (p_last > p_sma):
            return ""  # the trend term did not flip, so this is not the cause
        gap = c_last / c_sma - 1
        if abs(gap) >= 0.005:
            return ""  # a real cross, outside the buffer - trend_state flipped too
        side = "below" if gap < 0 else "above"
        return (f" - HAIRLINE 50-day cross: price is only {abs(gap) * 100:.2f}% {side} "
                f"the average, inside the 0.5% buffer, so no trend change was confirmed")
    except (TypeError, ZeroDivisionError):
        return ""


# --------------------------------------------------------------------------- alerts

def diff_alerts(prev_signals, signals):
    """Changes vs the previous run. Band changes compare COMPLETED-bar bands
    (signal), never signal_live. A change explained by noise - a hairline 50-day
    cross, a stretch-only move, or the 2026-12 formula change - is 'info'."""
    alerts = []
    prev = {s["ticker"]: s for s in (prev_signals or []) if isinstance(s, dict) and s.get("ticker")}
    for s in signals:
        p = prev.get(s["ticker"])
        if s["signal"] == "EVENT-PINNED":
            if p and p.get("signal") != "EVENT-PINNED":
                pin = s.get("pinned_price")
                alerts.append({"ticker": s["ticker"], "severity": "info", "type": "signal_change",
                               "msg": f"{s['ticker']}: {p.get('signal')} -> EVENT-PINNED"
                                      + (f" (pinned near {pin:g})" if pin is not None else "")
                                      + " — not rated while the event is live"})
            continue
        if s["signal"] in ("INSUFFICIENT DATA", "STALE DATA"):
            continue  # never alert on an asset we cannot actually rate
        chg = s.get("change24h_pct")
        # ADX names carry TradingView's own change field, which has been observed
        # reading exactly 0.0 while our consecutive readings moved (ADNOCDRILL,
        # 2026-09-15: 5.91 -> 5.82, a 1.5% move reported as 0.0%). Because the
        # big_move alert keys off this field alone, a real move can pass unflagged.
        # Fall back to the move between our own last two readings, which is what we
        # can actually vouch for, and say so in the message.
        derived = None
        if p and p.get("last") and s.get("last") is not None:
            try:
                derived = (s["last"] / p["last"] - 1) * 100
            except ZeroDivisionError:
                derived = None
        from_our_readings = False
        if (chg is None or chg == 0) and derived is not None and abs(derived) > 0.005:
            chg, from_our_readings = derived, True
        threshold = 4.0 if s["kind"] == "crypto" else 2.5
        big_move = chg is not None and abs(chg) >= threshold
        prev_chg = (p or {}).get("change24h_pct")
        was_big = prev_chg is not None and abs(prev_chg) >= threshold
        if big_move and not was_big:
            span = "since the last reading" if from_our_readings else "in the last day"
            alerts.append({"ticker": s["ticker"], "severity": "info",
                           "type": "big_move",
                           "msg": f"{s['ticker']} moved {chg:+.1f}% {span} (now {s['last']:.6g} {s['currency']})"})
        if not p:
            continue
        if p.get("signal") != s["signal"] and p.get("prev_band") != s["signal"]:
            note = _transition_note(p, s) or _stretch_note(p, s)
            note += _hairline_note(p, s)
            directional = "BUY" in s["signal"] or "SELL" in s["signal"]
            sev = "actionable" if directional and not note and p.get("signal") not in UNRATED else "info"
            alerts.append({"ticker": s["ticker"], "severity": sev,
                           "type": "signal_change",
                           "msg": f"{s['ticker']}: {p.get('signal')} -> {s['signal']} "
                                  f"(score {p.get('score')} -> {s['score']})" + note})
        if p.get("rsi") is not None and s.get("rsi") is not None:
            for level, direction in [(30, "below"), (70, "above")]:
                was = p["rsi"] < level if direction == "below" else p["rsi"] > level
                now = s["rsi"] < level if direction == "below" else s["rsi"] > level
                if now and not was:
                    alerts.append({"ticker": s["ticker"], "severity": "info", "type": "rsi",
                                   "msg": f"{s['ticker']}: RSI crossed {direction} {level} (now {s['rsi']})"})
        if p.get("macd_cross") != s.get("macd_cross") and s.get("macd_cross"):
            alerts.append({"ticker": s["ticker"], "severity": "info", "type": "macd",
                           "msg": f"{s['ticker']}: MACD {s['macd_cross']} cross"})
        ps, ns = p.get("trend_state"), s.get("trend_state")
        if ps and ns and ps != ns and p.get("prev_trend_state") != ns:
            legacy = _is_legacy(p)
            alerts.append({"ticker": s["ticker"], "severity": "info" if legacy else "actionable",
                           "type": "trend",
                           "msg": f"{s['ticker']}: price crossed {ns} its 50-day average — trend change"
                                  + (" (first run of the revised engine: now judged on the completed "
                                     "close)" if legacy else "")})
    return alerts


def gate_alerts(prev_signals, signals):
    """One 'event_gate' info alert per calendar event that newly applies to at
    least one signal (grouped, so a market-wide FOMC window is one alert)."""
    had = {}
    for s in prev_signals or []:
        if isinstance(s, dict) and s.get("ticker"):
            had[s["ticker"]] = {g.get("id") for g in (s.get("gates") or []) if isinstance(g, dict)}
    new = {}
    for s in signals:
        for g in s.get("gates") or []:
            if g.get("id") in had.get(s["ticker"], set()):
                continue
            e = new.setdefault(g.get("id"), {"gate": g.get("gate"), "title": g.get("title"), "tickers": []})
            e["tickers"].append(s["ticker"])
    effects = {"block_new_buys": "new buys blocked", "not_rated": "not rated (event-pinned)",
               "info": "for information"}
    alerts = []
    for gid, e in new.items():
        tk = e["tickers"]
        names = ", ".join(tk[:6]) + (f" +{len(tk) - 6} more" if len(tk) > 6 else "")
        alerts.append({"ticker": tk[0] if len(tk) == 1 else "*", "severity": "info",
                       "type": "event_gate",
                       "msg": f"Event window open: {e['title']} ({gid}) — "
                              f"{effects.get(e['gate'], e['gate'])} for {names}"})
    return alerts


def data_health_alerts(data_health):
    alerts = []
    for t, h in sorted((data_health or {}).items()):
        if not isinstance(h, dict):
            continue
        n = _num(h.get("consecutive_failures")) or 0
        if n >= 3:
            err = h.get("last_error")
            alerts.append({"ticker": t, "severity": "info", "type": "data_health",
                           "msg": f"{t}: data fetch failed {int(n)} runs in a row "
                                  f"(last OK {h.get('last_ok_utc') or 'never'})"
                                  + (f" — {str(err)[:120]}" if err else "")})
    return alerts


def portfolio_report(portfolio, signals):
    """Per-holding live status: value, P&L vs reference, stop/target flags."""
    sig_by = {s["ticker"]: s for s in signals}
    out = []
    for h in (portfolio or {}).get("holdings", []):
        s = sig_by.get(h["ticker"])
        if not s:
            continue
        last = s["last"]
        # Stops and targets trigger on a DAILY CLOSE (stop_trigger_rule,
        # 2026-09-12), so they are tested against the last completed close -
        # NOT the live tick, which is mid-bar at the 07:10 UTC snapshot.
        trig = s.get("prev_close")
        basis = "last completed daily close"
        if trig is None:
            trig, basis = last, "live tick (no bar history from this source)"
        out.append({
            "ticker": h["ticker"], "qty": h["qty"], "last": last,
            "currency": s.get("currency"),
            "value": h["qty"] * last,
            "ref_price": h.get("ref_price"),
            "pnl_pct": (last / h["ref_price"] - 1) * 100 if h.get("ref_price") else None,
            "stop": h.get("stop"), "target1": h.get("target1"), "target2": h.get("target2"),
            "trigger_px": trig, "trigger_basis": basis,
            "stop_hit": h.get("stop") is not None and trig <= h["stop"],
            "t1_hit": h.get("target1") is not None and trig >= h["target1"],
            "t2_hit": h.get("target2") is not None and trig >= h["target2"],
            "signal": s["signal"], "plan": h.get("plan"),
        })
    return out


def portfolio_alerts(prev_port, port):
    alerts = []
    prev = {p["ticker"]: p for p in (prev_port or [])}
    for p in port:
        b = prev.get(p["ticker"], {})
        if p["stop_hit"] and not b.get("stop_hit"):
            alerts.append({"ticker": p["ticker"], "severity": "actionable", "type": "stop_hit",
                           "msg": (f"YOUR POSITION {p['ticker']}: STOP HIT — {p['trigger_basis']} "
                                   f"{p['trigger_px']:.6g} is below the stop {p['stop']:.6g}. "
                                   f"Plan says exit to USDT now, at {p['last']:.6g}, not at the stop level")})
        if p["t1_hit"] and not b.get("t1_hit"):
            alerts.append({"ticker": p["ticker"], "severity": "actionable", "type": "target_hit",
                           "msg": (f"YOUR POSITION {p['ticker']}: TARGET 1 reached — {p['trigger_basis']} "
                                   f"{p['trigger_px']:.6g} is above {p['target1']:.6g} — plan says take half off, stop to entry")})
        if p["t2_hit"] and not b.get("t2_hit"):
            alerts.append({"ticker": p["ticker"], "severity": "actionable", "type": "target_hit",
                           "msg": (f"YOUR POSITION {p['ticker']}: TARGET 2 reached — {p['trigger_basis']} "
                                   f"{p['trigger_px']:.6g} is above {p['target2']:.6g} — plan says take remaining profit")})
        if "SELL" in p["signal"] and not p["stop_hit"]:
            was_sell = "SELL" in (b.get("signal") or "")
            if not was_sell:
                alerts.append({"ticker": p["ticker"], "severity": "actionable", "type": "held_signal",
                               "msg": f"YOUR POSITION {p['ticker']}: signal turned {p['signal']} — tighten stop or exit early"})
    return alerts


def uae_market_open(now_utc):
    dubai = now_utc + timedelta(hours=4)
    # UAE equities trade MONDAY-FRIDAY. A four-day week was asserted here
    # from 2026-10-14 to 2026-10-17, because the bar source then held ZERO Friday
    # bars in 206 spanning a year. REVERTED on 2026-10-17: a SETTLED Friday bar
    # (2026-10-16) exists for all ten names with a genuine intraday range -
    # EMIRATESNBD O 31.28 H 31.62 L 30.92 C 31.58 - and there is no Saturday bar.
    # Friday is a session. The missing year of Fridays is a defect in the source's
    # historical date stamps, which are separately known to be unstable for recent
    # bars. Do NOT re-derive the trading calendar from this source's weekday counts.
    return dubai.weekday() <= 4 and (10, 0) <= (dubai.hour, dubai.minute) <= (15, 0)


def fmt_price(v):
    if v is None:
        return "—"
    return f"{v:,.2f}" if v >= 100 else f"{v:,.4g}"


def render_report(signals, snapshot, alerts, doc=None):
    now = datetime.now(timezone.utc)
    dubai = now + timedelta(hours=4)
    doc = doc or {}
    lines = []
    lines.append("# Trading Advisor — Signal Report")
    lines.append("")
    lines.append(f"- Data fetched: {snapshot['fetched_at_utc']} UTC")
    lines.append(f"- Report time: {dubai.strftime('%Y-%m-%d %H:%M')} Dubai time")
    lines.append(f"- UAE market (DFM/ADX): {'OPEN' if uae_market_open(now) else 'CLOSED'} "
                 "(hours Mon–Fri 10:00–15:00 Dubai)")
    if snapshot.get("failures"):
        lines.append(f"- Data failures this run: {', '.join(snapshot['failures'])}")
    reg = doc.get("regime") or {}
    if reg:
        parts = []
        for k, label in (("crypto", "crypto"), ("uae", "UAE")):
            r = reg.get(k) or {}
            flags = ", ".join(f.get("label", f.get("id", "")) for f in r.get("flags") or [])
            parts.append(f"{label} {r.get('state', 'n/a')}" + (f" ({flags})" if flags else ""))
        lines.append(f"- Regime (display only): {'; '.join(parts)}")
    vh = doc.get("venue_health") or {}
    if vh:
        lines.append(f"- Binance venue health: {vh.get('status', 'unknown')}"
                     + (f" — {'; '.join(vh.get('notes') or [])}" if vh.get("notes") else ""))
    if doc.get("calendar_active"):
        lines.append("- Event windows: " + "; ".join(f"{e.get('title')} [{e.get('gate')}]"
                                                    for e in doc["calendar_active"]))
    lines.append("- Ratings use completed daily bars only; 'live' readings are provisional.")
    lines.append("")
    lines.append("> Educational, rules-based technical screen — not licensed financial advice. "
                 "Markets can move against any signal; never risk money you cannot afford to lose.")
    for kind, title in [("crypto", "Crypto (Binance)"), ("stock", "UAE Stocks (trade via Al Ramz)")]:
        group = [s for s in signals if s["kind"] == kind]
        if not group:
            continue
        lines.append("")
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Asset | Price | 24h/1d | Signal | Score | Live | RSI | Stop | Target 1 | Target 2 | R:R | Hint |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s in sorted(group, key=lambda x: -x["score"]):
            chg = f"{s['change24h_pct']:+.1f}%" if s.get("change24h_pct") is not None else "—"
            live = s.get("signal_live") if s.get("signal_live") != s["signal"] else "="
            rr = f"{s['rr']:.1f}" if s.get("rr") is not None else "—"
            buy = " ✓" if s.get("buy_allowed") else ""
            lines.append(
                f"| {s['ticker']} ({s['name']}) | {fmt_price(s['last'])} {s['currency']} | {chg} "
                f"| **{s['signal']}**{buy} | {s['score']} | {live} | {s['rsi']} | {fmt_price(s['stop_suggest'])} "
                f"| {fmt_price(s['target1'])} | {fmt_price(s['target2'])} | {rr} | {s.get('entry_hint') or '—'} |")
        lines.append("")
        for s in sorted(group, key=lambda x: -x["score"]):
            lines.append(f"**{s['ticker']}** — {s['signal']} (score {s['score']}): " + "; ".join(s["reasons"]) + ".")
    if alerts:
        lines.append("")
        lines.append("## Alerts (changes since previous run)")
        for a in alerts:
            lines.append(f"- [{a['severity']}] {a['msg']}")
    lines.append("")
    lines.append("Position sizing: risk no more than 1–2% of capital per idea; "
                 "the suggested stop defines the risk per unit.")
    lines.append("")
    lines.append("Stops sit 1–3 ATR below price and targets at real overhead levels; ✓ marks a "
                 f"BUY with reward/risk to target 1 of at least {RR_MIN} and no event gate.")
    lines.append("")
    lines.append("Stops/targets are framed for LONG positions. For SELL-rated assets "
                 "they mark exit / invalidation levels if you already hold.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main

def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def load_watchlist(path):
    """{ticker: entry} from watchlist.json (crypto 'symbol', stocks 'ticker')."""
    wl = _load_json(path, {})
    out = {}
    if isinstance(wl, dict):
        for group in wl.values():
            for e in group if isinstance(group, list) else []:
                if isinstance(e, dict):
                    t = e.get("ticker") or e.get("symbol")
                    if t:
                        out[t] = e
    return out


def _safe(fn, default, label, errors):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        errors.append(f"{label}: {type(e).__name__}: {str(e)[:160]}")
        return default


def main(now=None):
    now = _utc(now) or datetime.now(timezone.utc)
    errors = []
    with open(os.path.join(DATA_DIR, "snapshot.json")) as f:
        snapshot = json.load(f)
    ref = snapshot_ref_time(snapshot, now)

    prev_doc, prev_signals, prev_port = {}, None, None
    sig_path = os.path.join(DATA_DIR, "signals.json")
    if os.path.exists(sig_path):
        try:
            with open(sig_path) as f:
                prev_doc = json.load(f)
            prev_signals = prev_doc.get("signals")
            prev_port = prev_doc.get("portfolio")
        except Exception:  # noqa: BLE001
            prev_doc = {}
    prev_by = {s["ticker"]: s for s in (prev_signals or []) if isinstance(s, dict) and s.get("ticker")}

    portfolio = None
    port_path = os.path.join(DATA_DIR, "portfolio.json")
    if os.path.exists(port_path):
        try:
            with open(port_path) as f:
                portfolio = json.load(f)
        except Exception:  # noqa: BLE001
            pass
    watch = load_watchlist(os.path.join(HERE, "watchlist.json"))

    calendar, external, news = [], {}, {}
    ctx_items, ctx_stale, ctx_gen = [], True, None
    if overlays is not None:
        calendar = _safe(lambda: overlays.load_calendar(os.path.join(DATA_DIR, "calendar.json")),
                         [], "load_calendar", errors)
        external = _safe(lambda: overlays.load_json(os.path.join(DATA_DIR, "external.json"), {}),
                         {}, "external.json", errors)
        news = _safe(lambda: overlays.load_json(os.path.join(DATA_DIR, "news.json"), {}),
                     {}, "news.json", errors)
        ctx_items, ctx_stale, ctx_gen = _safe(
            lambda: overlays.load_context(os.path.join(DATA_DIR, "context_signals.json"), now),
            ([], True, None), "load_context", errors)
    else:
        errors.append(f"overlays unavailable ({OVERLAYS_ERR})")

    signals = []
    for ticker, a in snapshot["assets"].items():
        try:
            probe = {"ticker": ticker, "market": a.get("market"), "kind": a.get("kind")}
            gates, pinned = [], None
            if overlays is not None:
                gates = _safe(lambda: overlays.event_gates(probe, calendar, now), [], "event_gates", errors)
                if hasattr(overlays, "pinned_price"):
                    pinned = _safe(lambda: overlays.pinned_price(probe, calendar, now), None,
                                   "pinned_price", errors)
            signals.append(analyze(ticker, a, ref=ref, prev=prev_by.get(ticker),
                                   entry=watch.get(ticker), gates=gates, pinned=pinned))
        except Exception as e:  # noqa: BLE001
            print(f"analyze failed for {ticker}: {e}")

    resolve_states(prev_signals, signals)

    # Shadow context score: computed, logged and shown, never added to the band.
    used = set()
    for s in signals:
        if overlays is not None and not ctx_stale and ctx_items:
            sc, ids = _safe(lambda: overlays.context_score(s, ctx_items, now), (0, []),
                            "context_score", errors)
            s["score_ctx"], s["ctx_items"] = int(sc or 0), list(ids or [])
            used.update(s["ctx_items"])

    data_health = snapshot.get("data_health") if isinstance(snapshot.get("data_health"), dict) else {}
    default_regime = {"crypto": {"state": "neutral", "flags": []}, "uae": {"state": "neutral", "flags": []}}
    regime, venue, venue_alerts, cal_active = default_regime, None, [], []
    if overlays is not None:
        regime = _safe(lambda: overlays.regime_state(signals, snapshot, external, news, calendar, now),
                       default_regime, "regime_state", errors)
        def _venue():
            try:
                return overlays.venue_health(snapshot, external, prev_doc, news=news, now=now)
            except TypeError:  # contract signature without the news/now keywords
                return overlays.venue_health(snapshot, external, prev_doc)
        venue, venue_alerts = _safe(_venue, (None, []), "venue_health", errors)
        cal_active = [{"id": e.get("id"), "title": e.get("title"), "gate": e.get("gate"),
                       "targets": e.get("targets")}
                      for e in _safe(lambda: overlays.active_events(calendar, now), [],
                                     "active_events", errors)]
    if not isinstance(venue, dict):
        venue = {"status": "unknown", "usdt_usd_kraken": None, "usdc_usdt_binance": None,
                 "btc_gap_pct": None, "binance_cex_assets_d1": None,
                 "notes": ["venue checks unavailable (overlays not loaded)"]}
    apply_venue_veto(signals, venue)

    port = portfolio_report(portfolio, signals)
    alerts = (portfolio_alerts(prev_port, port) + list(venue_alerts or [])
              + diff_alerts(prev_signals, signals) + gate_alerts(prev_signals, signals)
              + data_health_alerts(data_health))
    generated = now.isoformat(timespec="seconds")

    forecasts = {"open": 0, "resolved": 0, "brier": None, "brier_climatology": None,
                 "brier_trend": None, "by_source": {}}
    if ledger is not None:
        fc_path = os.path.join(DATA_DIR, "forecasts.jsonl")
        _safe(lambda: ledger.append_signals_history(
            signals, generated, os.path.join(DATA_DIR, "signals_history.csv")),
            0, "append_signals_history", errors)
        _safe(lambda: ledger.add_baseline_forecasts(signals, snapshot, fc_path, now),
              [], "add_baseline_forecasts", errors)
        _safe(lambda: ledger.resolve_forecasts(snapshot, fc_path, now), None, "resolve_forecasts", errors)
        forecasts = _safe(lambda: ledger.score_forecasts(fc_path), forecasts, "score_forecasts", errors)
    else:
        errors.append(f"ledger unavailable ({LEDGER_ERR})")

    doc = {
        "generated_at_utc": generated, "signals": signals, "portfolio": port,
        "engine_version": os.environ.get("GITHUB_SHA") or "local",
        "data_ref_utc": ref.isoformat(timespec="seconds"),
        "regime": regime, "venue_health": venue, "data_health": data_health,
        "calendar_active": cal_active,
        "context": {"stale": bool(ctx_stale), "generated_at_utc": ctx_gen, "items_used": len(used)},
        "forecasts": forecasts,
    }
    if errors:
        doc["engine_errors"] = errors
        for e in errors:
            print(f"engine: {e}")
    with open(sig_path, "w") as f:
        json.dump(doc, f, indent=1)
    with open(os.path.join(DATA_DIR, "alerts.json"), "w") as f:
        json.dump({"generated_at_utc": generated, "alerts": alerts}, f, indent=1)
    os.makedirs(REPORT_DIR, exist_ok=True)
    report = render_report(signals, snapshot, alerts, doc)
    with open(os.path.join(REPORT_DIR, "latest.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()

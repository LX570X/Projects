#!/usr/bin/env python3
"""Persistent store of UAE daily bars: advisor/data/uae_bars.json.

Why it exists (context.json data_notes, 2026-10-17 .. 2026-12-04):
  * Yahoo serves DFM Friday bars only on Saturday/Sunday and deletes them when
    Monday's bar appears, so a pure Yahoo history has no Fridays at all.
  * Yahoo fills UAE holidays with carried-forward placeholder bars
    (v == 0 and o == h == l == c == previous close) and sometimes skips or
    rewrites recent sessions.
  * TradingView gives the ADX names a single daily snapshot and no history.

The store keeps every session ever seen, keyed by Dubai date, so a later fetch
can improve a bar but never delete it:
  {"schema": 1, "updated_utc": iso, "holidays": [dates],
   "bars": {TICKER: {"YYYY-MM-DD": {"o","h","l","c","v","src","settled"}}}}

Rules (shared data contract 2):
  * a settled bar is never overwritten by an unsettled one, and a flat zero-volume
    placeholder never overwrites a bar that has real trading in it;
  * a bar is settled when its Dubai date is before today (Dubai, UTC+4) or the
    capture happened at/after 15:15 Dubai on that date;
  * placeholder bars and holiday dates (>= 8 of the DFM names flat with v == 0)
    are kept in the store (they are the holiday evidence) but never served.

Stdlib only. Everything except load/save is a pure function.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import date, datetime, time as dtime, timedelta, timezone

SCHEMA = 1
DUBAI = timezone(timedelta(hours=4))
SESSION_OPEN = dtime(10, 0)        # DFM/ADX continuous trading starts 10:00 Dubai
SETTLE_AT = dtime(15, 15)          # a session's bar is final after this (Dubai)
BAR_HOUR_UTC = 6                   # Yahoo stamps UAE daily bars 06:00 UTC (10:00 Dubai)
HOLIDAY_MIN_FLAT = 8               # of the (10) DFM names flat with v == 0 -> holiday
SESSION_EVIDENCE_MIN = 3           # DFM names with a real bar today -> market is open today
PRICE_DP = 6                       # Yahoo floats carry float32 noise (11.140000343322754)
MAX_DATES_PER_TICKER = 1500        # ~6 years of sessions; oldest dates pruned beyond this
REL_TOL = 1e-6
# Higher wins when two bars of equal settledness compete for the same date.
SRC_PRIORITY = {"yahoo": 30, "tradingview": 20, "tradingview_prev": 10}


# ----------------------------------------------------------------- dates/time

def _to_utc(now_utc):
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc


def dubai_now(now_utc=None):
    return _to_utc(now_utc).astimezone(DUBAI)


def dubai_today(now_utc=None):
    """Today's Dubai date as 'YYYY-MM-DD'."""
    return dubai_now(now_utc).date().isoformat()


def date_of(t):
    """Dubai date 'YYYY-MM-DD' of an epoch timestamp (seconds or milliseconds)."""
    t = float(t)
    if t > 1e11:
        t /= 1000.0
    return datetime.fromtimestamp(t, timezone.utc).astimezone(DUBAI).date().isoformat()


def t_of(date_str):
    """Epoch seconds of 06:00 UTC (10:00 Dubai, session open) on a Dubai date,
    the same stamp Yahoo uses for UAE daily bars."""
    d = date.fromisoformat(date_str)
    return int(datetime(d.year, d.month, d.day, BAR_HOUR_UTC, tzinfo=timezone.utc).timestamp())


def is_settled(date_str, now_utc=None):
    """True when the session on date_str is over: the Dubai date is before today,
    or it is today and the time is at/after 15:15 Dubai."""
    now = dubai_now(now_utc)
    today = now.date().isoformat()
    if date_str < today:
        return True
    return date_str == today and now.time() >= SETTLE_AT


def is_weekday(date_str):
    """UAE equities trade Monday-Friday (since 2022)."""
    return date.fromisoformat(date_str).weekday() <= 4


def previous_session(date_str, holidays=()):
    """The weekday (Mon-Fri) before date_str that is not a known holiday."""
    d = date.fromisoformat(date_str)
    hol = set(holidays or ())
    for _ in range(30):
        d -= timedelta(days=1)
        ds = d.isoformat()
        if d.weekday() <= 4 and ds not in hol:
            return ds
    return d.isoformat()


def expected_sessions(after_date, upto_date, holidays=()):
    """Number of UAE sessions in (after_date, upto_date]: weekdays minus holidays."""
    if not after_date or not upto_date or upto_date <= after_date:
        return 0
    hol = set(holidays or ())
    d = date.fromisoformat(after_date) + timedelta(days=1)
    end = date.fromisoformat(upto_date)
    n = 0
    while d <= end:
        if d.weekday() <= 4 and d.isoformat() not in hol:
            n += 1
        d += timedelta(days=1)
    return n


# ---------------------------------------------------------------- bar helpers

def _num(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _price(v):
    f = _num(v)
    return round(f, PRICE_DP) if f is not None else None


def _volume(v):
    f = _num(v)
    if f is None:
        return None
    return int(f) if f == int(f) else round(f, 3)


def _close_eq(a, b):
    if a is None or b is None:
        return False
    return abs(a - b) <= REL_TOL * max(1.0, abs(a), abs(b))


def is_flat_zero(bar):
    """No trading at all: volume exactly 0 and o == h == l == c (missing o/h/l
    count as equal). Holiday evidence when most DFM names show it on one date."""
    if not isinstance(bar, dict):
        return False
    v = _num(bar.get("v"))
    c = _num(bar.get("c"))
    if v is None or v != 0 or c is None:
        return False
    for k in ("o", "h", "l"):
        x = _num(bar.get(k))
        if x is not None and not _close_eq(x, c):
            return False
    return True


def is_placeholder(bar, prev_close):
    """Yahoo's carried-forward filler: v == 0 and o == h == l == c == previous close."""
    if prev_close is None or not is_flat_zero(bar):
        return False
    return _close_eq(_num(bar.get("c")), _num(prev_close))


def _src_base(src):
    return (src or "").split(":", 1)[0]


def _priority(src):
    return SRC_PRIORITY.get(_src_base(src), 1)


def normalize_bar(bar, src=None, settled=False):
    """Store form {o,h,l,c,v,src,settled}, or None when the bar has no usable close."""
    if not isinstance(bar, dict):
        return None
    c = _price(bar.get("c"))
    if c is None or c <= 0:
        return None
    out = {"o": _price(bar.get("o")), "h": _price(bar.get("h")), "l": _price(bar.get("l")),
           "c": c, "v": _volume(bar.get("v")),
           "src": bar.get("src") or src or "unknown", "settled": bool(settled)}
    if bar.get("c_src"):
        out["c_src"] = bar["c_src"]
    return out


def should_replace(old, new):
    """Merge precedence for two bars of the same ticker and date."""
    if old is None:
        return True
    old_flat, new_flat = is_flat_zero(old), is_flat_zero(new)
    if new_flat and not old_flat:
        return False                      # a placeholder never replaces real trading
    if old.get("settled") and not new.get("settled"):
        return False                      # a draft never replaces a settled bar
    if new.get("settled") and not old.get("settled"):
        return True                       # settled beats draft, whatever the source
    if old_flat and not new_flat:
        return True
    return _priority(new.get("src")) >= _priority(old.get("src"))


# ---------------------------------------------------------------- store I/O

def empty_store():
    return {"schema": SCHEMA, "updated_utc": None, "holidays": [], "bars": {}}


def load(path):
    """Read the store; a missing or corrupt file gives an empty store (never raises)."""
    try:
        with open(path, encoding="utf-8") as f:
            store = json.load(f)
    except Exception:  # noqa: BLE001 - missing/corrupt -> start fresh
        return empty_store()
    if not isinstance(store, dict) or not isinstance(store.get("bars"), dict):
        return empty_store()
    store.setdefault("schema", SCHEMA)
    store.setdefault("updated_utc", None)
    if not isinstance(store.get("holidays"), list):
        store["holidays"] = []
    for tk in list(store["bars"]):
        if not isinstance(store["bars"][tk], dict):
            store["bars"][tk] = {}
    return store


def dumps(store):
    """indent=1 layout with each bar on one line, so a day's update is a
    one-line-per-ticker git diff instead of a re-flowed file."""
    bars = store.get("bars") or {}
    lines = ["{",
             f' "schema": {json.dumps(store.get("schema", SCHEMA))},',
             f' "updated_utc": {json.dumps(store.get("updated_utc"))},',
             f' "holidays": {json.dumps(sorted(set(store.get("holidays") or [])))},']
    for k in sorted(k for k in store if k not in ("schema", "updated_utc", "holidays", "bars")):
        lines.append(f' {json.dumps(k)}: {json.dumps(store[k], ensure_ascii=False)},')
    lines.append(' "bars": {')
    tickers = sorted(bars)
    for i, tk in enumerate(tickers):
        dates = sorted((bars[tk] or {}).items())
        lines.append(f'  {json.dumps(tk)}: {{')
        for j, (d, b) in enumerate(dates):
            sep = "," if j < len(dates) - 1 else ""
            lines.append(f'   {json.dumps(d)}: {json.dumps(b, ensure_ascii=False)}{sep}')
        lines.append("  }" + ("," if i < len(tickers) - 1 else ""))
    lines.append(" }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def save(path, store, now_utc=None):
    """Atomic write (temp file + rename) so an interrupted run cannot truncate it."""
    store["updated_utc"] = _to_utc(now_utc).isoformat(timespec="seconds")
    text = dumps(store)
    json.loads(text)  # never write something we cannot read back
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".uae_bars.", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ---------------------------------------------------------------- merging

def merge(store, ticker, bars, now_utc=None, src=None):
    """Merge fetched daily bars for one ticker into the store (in place; returns it).

    Each bar needs 't' (epoch) or 'date' ('YYYY-MM-DD' Dubai) plus o/h/l/c/v;
    'src' on the bar wins over the src argument. Weekend and future dates are
    ignored. Settledness is decided here, from the capture time now_utc."""
    if store is None:
        store = empty_store()
    now_utc = _to_utc(now_utc)
    today = dubai_today(now_utc)
    tb = store.setdefault("bars", {}).setdefault(ticker, {})
    for b in bars or []:
        if not isinstance(b, dict):
            continue
        d = b.get("date")
        if not d:
            if b.get("t") is None:
                continue
            try:
                d = date_of(b["t"])
            except (TypeError, ValueError, OverflowError, OSError):
                continue
        if d > today or not is_weekday(d):
            continue
        nb = normalize_bar(b, src=src, settled=is_settled(d, now_utc))
        if nb is None:
            continue
        if should_replace(tb.get(d), nb):
            tb[d] = nb
    if len(tb) > MAX_DATES_PER_TICKER:
        for d in sorted(tb)[:len(tb) - MAX_DATES_PER_TICKER]:
            del tb[d]
    return store


def finalize_close(store, ticker, date_str, close, now_utc=None, src="tradingview_prev",
                   max_jump=0.15):
    """Record a settled close for a past session learned indirectly (TradingView's
    change column gives the previous session's final close). Updates a draft bar in
    place or creates a close-only bar; never touches a bar that is already settled.
    Returns True when the store changed."""
    c = _price(close)
    if c is None or c <= 0 or not is_weekday(date_str):
        return False
    if not is_settled(date_str, now_utc):
        return False
    tb = store.setdefault("bars", {}).setdefault(ticker, {})
    old = tb.get(date_str)
    if old is not None:
        if old.get("settled"):
            return False
        oc = _num(old.get("c"))
        if oc and abs(c / oc - 1) > max_jump:
            return False              # implausible: the date mapping is probably wrong
        nb = dict(old)
        nb["c"] = c
        if nb.get("h") is not None:
            nb["h"] = max(nb["h"], c)
        if nb.get("l") is not None:
            nb["l"] = min(nb["l"], c)
        nb["settled"] = True
        nb["c_src"] = "change"
        tb[date_str] = nb
        return True
    tb[date_str] = {"o": None, "h": None, "l": None, "c": c, "v": None,
                    "src": src, "settled": True, "c_src": "change"}
    return True


# ---------------------------------------------------------------- reading

def detect_holidays(store, dfm_tickers, min_flat=None):
    """Dates on which at least HOLIDAY_MIN_FLAT of the DFM names are flat with
    v == 0 (Yahoo's holiday filler). The threshold scales down for a shorter list
    (80%, at least 2). Detected from data, so there is no calendar to maintain."""
    tickers = [t for t in (dfm_tickers or []) if t in (store.get("bars") or {})]
    if min_flat is None:
        n = len(list(dfm_tickers or []))
        min_flat = min(HOLIDAY_MIN_FLAT, max(2, math.ceil(0.8 * n))) if n else HOLIDAY_MIN_FLAT
    counts = {}
    for tk in tickers:
        for d, b in store["bars"][tk].items():
            if is_flat_zero(b):
                counts[d] = counts.get(d, 0) + 1
    return {d for d, n in counts.items() if n >= min_flat}


def session_calendar(store, dfm_tickers, holidays=(), min_names=SESSION_EVIDENCE_MIN):
    """Sorted dates with real (non-flat) trading in at least min_names DFM names."""
    hol = set(holidays or ())
    counts = {}
    for tk in dfm_tickers or []:
        for d, b in ((store.get("bars") or {}).get(tk) or {}).items():
            if d not in hol and not is_flat_zero(b):
                counts[d] = counts.get(d, 0) + 1
    return sorted(d for d, n in counts.items() if n >= min_names)


def bars_for(store, ticker, holidays=None, now_utc=None):
    """Served bars for one ticker: ascending, holiday dates and placeholder bars
    dropped, as {t,o,h,l,c,v,settled,src} (+ draft: True for a past bar that was
    only ever captured mid-session). Missing h/l are filled from o/c so consumers
    that take max/min over highs never meet None.

    holidays: set of dates; None means the set saved in the store."""
    if holidays is None:
        holidays = set(store.get("holidays") or [])
    today = dubai_today(now_utc)
    out = []
    prev_c = None
    for d, b in sorted(((store.get("bars") or {}).get(ticker) or {}).items()):
        if d in holidays or not isinstance(b, dict):
            continue
        c = _num(b.get("c"))
        if c is None or c <= 0:
            continue
        if is_placeholder(b, prev_c):
            continue
        o, h, l = _num(b.get("o")), _num(b.get("h")), _num(b.get("l"))
        known = [x for x in (o, c) if x is not None]
        h = h if h is not None else max(known)
        l = l if l is not None else min(known)
        settled = bool(b.get("settled"))
        row = {"t": t_of(d), "o": o, "h": h, "l": l, "c": c, "v": _num(b.get("v")),
               "settled": settled, "src": b.get("src") or "unknown"}
        if not settled and d < today:
            row["settled"] = True     # the session is over; this is the best close we saw
            row["draft"] = True
        out.append(row)
        prev_c = c
    return out


def bar_date(bar):
    return bar.get("date") or date_of(bar["t"])


def session_stats(bars, last, holidays=(), tv_change=None, session_date=None):
    """Change of `last` against the previous SETTLED session close.

    bars: served bars (ascending). session_date: the session `last` belongs to
    (default: the newest bar's date). tv_change: TradingView's daily % change,
    which is always measured against the previous session close; it is used when
    the store has no previous settled bar or has a gap (sessions_spanned > 1).
    Returns {session_date, prev_session_close, prev_session_date,
    sessions_spanned, change_pct, basis}; values are None when unknown."""
    out = {"session_date": session_date, "prev_session_close": None, "prev_session_date": None,
           "sessions_spanned": None, "change_pct": None, "basis": None}
    lastf = _num(last)
    if out["session_date"] is None and bars:
        out["session_date"] = bar_date(bars[-1])
    sd = out["session_date"]
    prev = None
    if sd:
        for b in reversed(bars or []):
            if bar_date(b) < sd and b.get("settled") is not False:
                prev = b
                break
    if prev is not None:
        pd = bar_date(prev)
        out.update(prev_session_close=_num(prev["c"]), prev_session_date=pd,
                   sessions_spanned=max(1, expected_sessions(pd, sd, holidays)),
                   basis="store")
    tvc = _num(tv_change)
    if tvc is not None and lastf and tvc > -100 and (
            prev is None or out["sessions_spanned"] > 1 or prev.get("draft")):
        out.update(prev_session_close=round(lastf / (1 + tvc / 100.0), PRICE_DP),
                   prev_session_date=previous_session(sd, holidays) if sd else None,
                   sessions_spanned=1, basis="tradingview_change")
    pc = out["prev_session_close"]
    if out["basis"] == "store" and prev is not None and prev.get("draft"):
        # The previous session was only captured mid-session and never finalised:
        # its "close" is an intraday print. Do not measure a change from it; the
        # caller keeps the fetcher's own change figure.
        return out
    if lastf is not None and pc:
        out["change_pct"] = (lastf / pc - 1.0) * 100.0
    return out


# ------------------------------------------------- TradingView daily snapshots

def tv_session_date(now_utc, holidays=(), today_state=None):
    """Dubai session date a TradingView daily snapshot belongs to.

    today_state: True when DFM bars show a live session today, False when DFM data
    is present but shows none today (holiday or Yahoo lag), None when unknown.
    Returns (date_str or None, reason); None means ambiguous - do not store."""
    nd = dubai_now(now_utc)
    today = nd.date().isoformat()
    hol = set(holidays or ())
    if today in hol:
        return previous_session(today, hol), "holiday today: snapshot is the previous session"
    if not is_weekday(today):
        return previous_session(today, hol), "weekend: snapshot is the previous session"
    if nd.time() < SESSION_OPEN:
        return previous_session(today, hol), "before the open: snapshot is the previous session"
    if today_state is False:
        return None, "weekday after the open but no DFM session bar today (holiday or feed lag)"
    return today, "live session"


def tv_bar(vals):
    """Daily bar from TradingView scanner columns (open/high/low/close/volume)."""
    def f(k):
        return _num((vals or {}).get(k))
    return {"o": f("open"), "h": f("high"), "l": f("low"), "c": f("close"), "v": f("volume")}


def merge_tv_snapshot(store, ticker, vals, now_utc=None, holidays=(), today_state=None,
                      calendar=None, src="tradingview"):
    """Store a TradingView daily snapshot as a bar of the session it belongs to and,
    during a live session, finalize the previous session's close from the change
    column. Returns (session_date or None, note)."""
    now_utc = _to_utc(now_utc)
    bar = tv_bar(vals)
    if bar["c"] is None or bar["c"] <= 0:
        return None, "no close"
    sd, why = tv_session_date(now_utc, holidays, today_state)
    tb = (store.get("bars") or {}).get(ticker) or {}
    # A snapshot identical (close and volume) to a stored earlier session is that
    # session repeated (holiday the calendar does not know about, or no trades yet).
    for d in sorted(tb, reverse=True)[:3]:
        ob = tb[d]
        if sd and d < sd and bar["v"] and _close_eq(_num(ob.get("c")), bar["c"]) \
                and _num(ob.get("v")) == bar["v"]:
            sd, why = d, f"repeat of the {d} session"
            break
    if sd is None:
        return None, why
    merge(store, ticker, [dict(bar, date=sd, src=src)], now_utc)
    chg = _num((vals or {}).get("change"))
    if sd == dubai_today(now_utc) and chg is not None and chg > -100:
        prev_rule = previous_session(sd, holidays)
        cal_prev = None
        if calendar:
            earlier = [d for d in calendar if d < sd]
            cal_prev = earlier[-1] if earlier else None
        # Only when the weekday rule and the DFM calendar agree on which session
        # was the previous one (a missing Friday in the calendar would misplace it).
        if cal_prev is None or cal_prev == prev_rule:
            if finalize_close(store, ticker, prev_rule, bar["c"] / (1 + chg / 100.0), now_utc):
                why += f"; finalized {prev_rule} close from change"
    return sd, why


# ------------------------------------------------------- one-off history seed

def seed_from_snapshot(store, snap, uae_tickers=None):
    """Replay one historical snapshot.json into the store as if fetched then.
    Yahoo-sourced UAE assets merge their bars; TradingView-sourced ones store
    their close (last/high24h/low24h/quote_volume24h) for the session at that time
    and finalize the previous close from change24h_pct."""
    try:
        now = datetime.fromisoformat(snap["fetched_at_utc"])
    except Exception:  # noqa: BLE001
        return store
    assets = snap.get("assets") or {}
    dfm = [t for t, a in assets.items() if a.get("market") == "DFM"
           and (a.get("source") or "").startswith("yahoo")]
    for t, a in assets.items():
        if a.get("kind") != "stock" or (uae_tickers and t not in uae_tickers):
            continue
        if (a.get("source") or "").startswith("yahoo"):
            merge(store, t, [dict(b, src=b.get("src") or "yahoo") for b in a.get("bars") or []], now)
    hol = detect_holidays(store, dfm)
    cal = session_calendar(store, dfm, hol)
    today = dubai_today(now)
    live = sum(1 for t in dfm if today in (store["bars"].get(t) or {})
               and not is_flat_zero(store["bars"][t][today]))
    state = True if live >= SESSION_EVIDENCE_MIN else (False if len(dfm) >= SESSION_EVIDENCE_MIN else None)
    for t, a in assets.items():
        if a.get("kind") != "stock" or (uae_tickers and t not in uae_tickers):
            continue
        if (a.get("source") or "").startswith("tradingview"):
            vals = {"close": a.get("last"), "high": a.get("high24h"), "low": a.get("low24h"),
                    "volume": a.get("quote_volume24h"), "change": a.get("change24h_pct")}
            merge_tv_snapshot(store, t, vals, now, hol, state, cal)
    store["holidays"] = sorted(hol)
    return store


def seed_from_git(repo, store, rel_path="advisor/data/snapshot.json", log=print):
    """Walk every committed version of snapshot.json oldest-first and replay it.
    Read-only on the repo (git log / git show)."""
    out = subprocess.run(["git", "-C", repo, "log", "--reverse", "--format=%H", "--", rel_path],
                         capture_output=True, text=True, check=True).stdout.split()
    n = 0
    for sha in out:
        try:
            blob = subprocess.run(["git", "-C", repo, "show", f"{sha}:{rel_path}"],
                                  capture_output=True, text=True, check=True).stdout
            seed_from_snapshot(store, json.loads(blob))
            n += 1
        except Exception as e:  # noqa: BLE001
            log(f"skip {sha[:8]}: {e}")
    log(f"replayed {n} of {len(out)} snapshot versions")
    return store


def _main(argv):
    """python3 uae_store.py seed-git REPO OUT_PATH  - one-off backfill from git history
       python3 uae_store.py show PATH TICKER        - print served bars"""
    if len(argv) >= 3 and argv[0] == "seed-git":
        store = load(argv[2])
        seed_from_git(argv[1], store)
        save(argv[2], store)
        print(f"wrote {argv[2]}: " + ", ".join(f"{t}={len(v)}" for t, v in sorted(store["bars"].items())))
        return 0
    if len(argv) >= 3 and argv[0] == "show":
        store = load(argv[1])
        for b in bars_for(store, argv[2]):
            print(date_of(b["t"]), b)
        return 0
    print(_main.__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))

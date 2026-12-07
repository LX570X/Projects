#!/usr/bin/env python3
"""Does the score work? Forward-return evaluation of the signal record.

Reads data/signals_history.csv (contract 10), joins every rating to the close
7 and 30 calendar days later and writes data/eval.json (contract 11):

  by_band        per market and band: n, n_days, mean_fwd7, hit7, mean_fwd30, hit30
  base           the same over every rated row (the no-signal baseline)
  flips_per_30d  band changes per ticker per 30 days, averaged over tickers
  ic             mean per-date Spearman rank correlation of score vs fwd7
                 (dates with >= 5 names) - can the score RANK assets?
  verdict        judged ONLY on rows published by the current engine
                 (run_utc >= VERDICT_SINCE_UTC): 'insufficient data' (< 40
                 independent dates), 'positive spread' (mean fwd7 of BUY+STRONG
                 BUY minus SELL+STRONG SELL > 0 AND BUY+ minus the same-date
                 market mean > 0, each with a block-bootstrap 90% interval
                 above 0), 'timing only' (the first holds but not the second:
                 the bands time the whole market but do not pick assets - the
                 'unvalidated' label stays), otherwise 'no evidence of edge'

Conventions
  * Rows are deduped by (ticker, bar_date). When a row was published after its
    bar completed (run date > bar_date: the revised engine), the FIRST such
    publication is kept, so the entry is the price at first publication and the
    7-day window is not shortened (a Friday-dated DFM rating is published on
    Saturday at the Friday close, not on Monday mid-session). Otherwise (old
    rows dated by run day) the last row by run_utc, then file order, is kept.
  * Markets: crypto (kind == crypto), DFM (source yahoo:*), ADX (source
    tradingview:*).
  * Entry price = the row's `last` (the price when the rating was published).
    Exit price = the first completed close dated on/after bar_date + h calendar
    days (within MAX_GAP_DAYS) from snapshot.json bars, data/uae_bars.json
    (settled store, preferred for UAE names) or, when neither covers the date,
    a later history row's `last` for the same ticker and source.
  * Returns are in percent; hit rates are fractions (0..1).
  * Only rows rated in one of the five bands (status RATED or blank) count.
    UAE rows dated on a Saturday/Sunday or a store holiday (old runs were dated
    by run day and repeat the last session's quote) and UAE quotes frozen for >= STALE_DATES consecutive
    session dates are dropped, as are
    forward ratios beyond x3 / /3 (data errors, e.g. Yahoo .AB market caps).

The block bootstrap resamples whole calendar blocks of BLOCK_DAYS dates with a
fixed seed, because 7- and 30-day windows overlap and the assets of a market
move together; n_days (independent dates) is the honest sample size, not n.

CLI: python3 advisor/evaluate.py [--history H] [--snapshot S] [--uae-bars U]
                                 [--out O] [--quiet]
Stdlib only; never raises out of main().
"""
import argparse
import csv
import json
import math
import os
import random
import sys
from bisect import bisect_left
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

DUBAI = timezone(timedelta(hours=4))
UAE_SETTLE = (15, 15)

BANDS = ("STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL")
BUY_PLUS = ("STRONG BUY", "BUY")
SELL_PLUS = ("SELL", "STRONG SELL")
MARKETS = ("crypto", "DFM", "ADX")
HORIZONS = (7, 30)
MAX_GAP_DAYS = 7          # exit close may be at most this many days after the target date
MAX_RATIO = 3.0           # |log(exit/entry)| beyond log(3) is a data error, not a move
STALE_DATES = 5           # UAE quote identical on this many consecutive dates = frozen
MIN_IC_NAMES = 5
MIN_DAYS_VERDICT = 40
BLOCK_DAYS = 7
N_BOOT = 500
SEED = 20261207
MIN_FLIP_SPAN_DAYS = 14
# The verdict may only judge the engine that produces today's ratings. Rows
# published before the revised engine went live (completed-bar scoring, stretch
# out of the band, hysteresis; first run after 2026-12-07 08:00 UTC) come from a
# different formula - the backfilled history is all old-engine - so they feed
# the descriptive tables (by_band, ic, flips, spread) but never the verdict.
VERDICT_SINCE_UTC = "2026-12-07T08:00:00+00:00"


# --------------------------------------------------------------------------- small helpers

def _num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, str):
        v = v.strip()
        if not v:
            return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _to_dt(v):
    """Aware UTC datetime from ISO string / epoch / datetime; else None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        if isinstance(v, datetime):
            dt = v
        elif isinstance(v, (int, float)):
            t = float(v)
            if t > 1e11:
                t /= 1000.0
            dt = datetime.fromtimestamp(t, timezone.utc)
        else:
            s = str(v).strip()
            if not s:
                return None
            if s[-1] in "Zz":
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError, TypeError):
        return None


def _to_date(v):
    if isinstance(v, date) and not isinstance(v, datetime):
        return v
    try:
        return date.fromisoformat(str(v).strip()[:10])
    except (ValueError, TypeError):
        return None


def _r(v, nd=4):
    return None if v is None else round(v, nd)


def _mean(v):
    return sum(v) / len(v) if v else None


def _hit(v):
    return sum(1 for x in v if x > 0) / len(v) if v else None


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def load_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def market_of(kind, source):
    """crypto / DFM / ADX, or None when the row belongs to none of them."""
    if (kind or "").strip().lower() == "crypto":
        return "crypto"
    src = (source or "").strip().lower()
    if src.startswith("yahoo:"):
        return "DFM"
    if src.startswith("tradingview:"):
        return "ADX"
    return None


# --------------------------------------------------------------------------- statistics

def ranks(vals):
    """Average ranks (ties share the mean rank), 0-based."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(x, y):
    """Spearman rank correlation, None when undefined (n < 3 or a constant side)."""
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def block_bootstrap(dates, stat, block_days=BLOCK_DAYS, n_boot=N_BOOT, seed=SEED, conf=0.90):
    """Moving-block bootstrap over calendar dates.

    dates - the distinct dates (date objects) that carry observations.
    stat  - function(list_of_dates_with_multiplicity) -> float or None.
    Blocks are runs of `block_days` consecutive CALENDAR days starting at a
    uniformly drawn day of the span; enough blocks are drawn to cover the span.
    Returns (lo, hi, n_valid) of the central `conf` interval, or (None, None, 0).
    """
    ds = sorted(set(d for d in dates if d is not None))
    if len(ds) < 2:
        return None, None, 0
    present = set(ds)
    d0, d1 = ds[0], ds[-1]
    span = (d1 - d0).days + 1
    block_days = max(1, min(block_days, span))
    n_blocks = max(1, int(math.ceil(span / float(block_days))))
    starts = span - block_days + 1
    rng = random.Random(seed)
    out = []
    for _ in range(n_boot):
        sample = []
        for _b in range(n_blocks):
            s = rng.randrange(starts)
            for k in range(block_days):
                d = d0 + timedelta(days=s + k)
                if d in present:
                    sample.append(d)
        v = stat(sample) if sample else None
        if v is not None and math.isfinite(v):
            out.append(v)
    if len(out) < max(10, n_boot // 5):
        return None, None, len(out)
    out.sort()
    a = (1.0 - conf) / 2.0
    return _quantile(out, a), _quantile(out, 1.0 - a), len(out)


def group_mean_stat(rows_by_date, key, groups):
    """stat(dates) for the bootstrap: mean(key | band in group A) - mean(... group B)."""
    ga, gb = groups

    def stat(sample_dates):
        sa = na = sb = nb = 0
        for d in sample_dates:
            for r in rows_by_date.get(d, ()):
                v = r.get(key)
                if v is None:
                    continue
                if r["band"] in ga:
                    sa += v
                    na += 1
                elif r["band"] in gb:
                    sb += v
                    nb += 1
        if not na or not nb:
            return None
        return sa / na - sb / nb
    return stat


def mean_ic_stat(ic_by_date):
    def stat(sample_dates):
        v = [ic_by_date[d] for d in sample_dates if d in ic_by_date]
        return sum(v) / len(v) if v else None
    return stat


def daily_ic(rows, key="fwd7", score_key="score", min_names=MIN_IC_NAMES):
    """{date: spearman(score, fwd)} over dates with >= min_names usable names."""
    by = defaultdict(list)
    for r in rows:
        if r.get(key) is None or r.get(score_key) is None:
            continue
        by[r["date"]].append(r)
    out = {}
    for d, g in by.items():
        if len(g) < min_names:
            continue
        ic = spearman([r[score_key] for r in g], [r[key] for r in g])
        if ic is not None:
            out[d] = ic
    return out


def flips_per_30d(series_by_ticker, min_span_days=MIN_FLIP_SPAN_DAYS):
    """Mean over tickers of (band changes / days spanned * 30).
    series_by_ticker: {ticker: [(date, band), ...]} (any order; rated bands only)."""
    per = []
    for _t, seq in series_by_ticker.items():
        seq = sorted((d, b) for d, b in seq if d is not None and b in BANDS)
        if len(seq) < 2:
            continue
        span = (seq[-1][0] - seq[0][0]).days
        if span < min_span_days:
            continue
        ch = sum(1 for i in range(1, len(seq)) if seq[i][1] != seq[i - 1][1])
        per.append(ch / span * 30.0)
    return (sum(per) / len(per) if per else None), len(per)


def band_stats(rows):
    """{n, n_days, mean_fwd7, hit7, mean_fwd30, hit30, ...} of a list of rows."""
    f7 = [r["fwd7"] for r in rows if r.get("fwd7") is not None]
    f30 = [r["fwd30"] for r in rows if r.get("fwd30") is not None]
    med7 = sorted(f7)
    return {
        "n": len(f7),
        "n_days": len({r["date"] for r in rows if r.get("fwd7") is not None}),
        "mean_fwd7": _r(_mean(f7)), "hit7": _r(_hit(f7)),
        "mean_fwd30": _r(_mean(f30)), "hit30": _r(_hit(f30)),
        "median_fwd7": _r(_quantile(med7, 0.5)),
        "n30": len(f30),
        "n_days30": len({r["date"] for r in rows if r.get("fwd30") is not None}),
        "n_rows": len(rows),
    }


# --------------------------------------------------------------------------- inputs

def read_history(path):
    """Rows of signals_history.csv as dicts (missing file -> [])."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def _published_after_bar(r, d):
    """True when the row was published on a later (market-local) date than its bar."""
    run = _to_dt(r.get("run_utc"))
    if run is None or d is None:
        return False
    kind = (r.get("kind") or "").strip()
    tz = timezone.utc if kind == "crypto" else DUBAI
    return run.astimezone(tz).date() > d


def dedupe(rows):
    """One row per (ticker, bar_date): the FIRST publication after the bar
    completed when there is one, else the last row (run_utc, then file order)."""
    keyed = []
    for i, r in enumerate(rows):
        run = _to_dt(r.get("run_utc"))
        keyed.append((run.timestamp() if run else float("-inf"), i, r))
    keyed.sort(key=lambda x: (x[0], x[1]))
    last, first_after = {}, {}
    for _ts, _i, r in keyed:
        t = (r.get("ticker") or "").strip()
        d = _to_date(r.get("bar_date"))
        if not t or d is None:
            continue
        last[(t, d)] = r
        if (t, d) not in first_after and _published_after_bar(r, d):
            first_after[(t, d)] = r
    last.update(first_after)
    return last


def _ref_dates(snapshot):
    ref = _to_dt((snapshot or {}).get("fetched_at_utc")) or _to_dt((snapshot or {}).get("fetched_at_epoch"))
    return ref


def _bar_date(t, tz):
    t = _num(t)
    if t is None:
        return None
    if t > 1e11:
        t /= 1000.0
    try:
        return datetime.fromtimestamp(t, timezone.utc).astimezone(tz).date()
    except (OverflowError, OSError, ValueError):
        return None


def _is_placeholder(bar, prev_close):
    try:
        o, h, l, c = (_num(bar.get(k)) for k in ("o", "h", "l", "c"))
        v = _num(bar.get("v"))
        return (v == 0 and prev_close is not None and c is not None and o == h == l == c
                and abs(c - prev_close) <= 1e-9 * max(1.0, abs(prev_close)))
    except Exception:  # noqa: BLE001
        return False


def snapshot_closes(snapshot):
    """{ticker: {date: close}} of COMPLETED snapshot bars (market dates)."""
    out = {}
    ref = _ref_dates(snapshot)
    for t, a in ((snapshot or {}).get("assets") or {}).items():
        if not isinstance(a, dict):
            continue
        crypto = (a.get("kind") or "") == "crypto"
        tz = timezone.utc if crypto else DUBAI
        loc = ref.astimezone(tz) if ref else None
        series = {}
        prev = None
        for b in a.get("bars") or []:
            if not isinstance(b, dict):
                continue
            c = _num(b.get("c"))
            d = _bar_date(b.get("t"), tz)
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
                done = d < loc.date() or (d == loc.date() and (loc.hour, loc.minute) >= UAE_SETTLE)
            if not done:
                continue
            if not crypto and _is_placeholder(b, prev):
                continue
            series[d] = c
            prev = c
        if series:
            out[t] = series
    return out


def store_closes(store, ref=None):
    """{ticker: {date: close}} from data/uae_bars.json (contract 2): holidays and
    placeholders dropped; an unsettled bar counts only once its date is past."""
    out = {}
    if not isinstance(store, dict):
        return out
    holidays = set(store.get("holidays") or [])
    today = (ref or datetime.now(timezone.utc)).astimezone(DUBAI).date()
    for t, days in (store.get("bars") or {}).items():
        if not isinstance(days, dict):
            continue
        series = {}
        prev = None
        for ds, b in sorted(days.items()):
            if ds in holidays or not isinstance(b, dict):
                continue
            d = _to_date(ds)
            c = _num(b.get("c"))
            if d is None or c is None or c <= 0:
                continue
            if _is_placeholder(b, prev):
                continue
            if not b.get("settled") and d >= today:
                continue
            series[d] = c
            prev = c
        if series:
            out[t] = series
    return out


class PriceBook:
    """Exit-price lookup: bars first (store, then snapshot), history `last` next."""

    def __init__(self, bars_by_ticker, hist_by_key):
        self.bars = {}
        for t, s in bars_by_ticker.items():
            ds = sorted(s)
            self.bars[t] = (ds, [s[d] for d in ds])
        self.hist = {}
        for k, s in hist_by_key.items():
            ds = sorted(s)
            self.hist[k] = (ds, [s[d] for d in ds])

    @staticmethod
    def _first_on_after(series, target, max_gap):
        if not series:
            return None
        ds, cs = series
        i = bisect_left(ds, target)
        if i < len(ds) and (ds[i] - target).days <= max_gap:
            return cs[i], ds[i]
        return None

    def exit(self, ticker, source, target, max_gap=MAX_GAP_DAYS):
        """(close, date, origin) of the first close on/after target, or None."""
        hit = self._first_on_after(self.bars.get(ticker), target, max_gap)
        if hit:
            return hit[0], hit[1], "bars"
        hit = self._first_on_after(self.hist.get((ticker, source)), target, max_gap)
        if hit:
            return hit[0], hit[1], "history"
        return None


def build_rows(history_rows, snapshot, store, notes=None):
    """Deduped, rated rows with fwd7 / fwd30 attached.
    Returns (rows, all_rows, stats) where all_rows keeps unrated rows (flip series)."""
    notes = notes if notes is not None else []
    kept = dedupe(history_rows)
    ref = _ref_dates(snapshot)
    snap = snapshot_closes(snapshot)
    stor = store_closes(store, ref)
    bars = dict(snap)
    for t, s in stor.items():           # settled store wins over the snapshot
        merged = dict(bars.get(t) or {})
        merged.update(s)
        bars[t] = merged

    hist = defaultdict(dict)
    for (t, d), r in kept.items():
        last = _num(r.get("last"))
        if last is not None and last > 0:
            hist[(t, (r.get("source") or "").strip())][d] = last
    book = PriceBook(bars, hist)
    holidays = set()
    for ds in ((store or {}).get("holidays") or []) if isinstance(store, dict) else []:
        hd = _to_date(ds)
        if hd:
            holidays.add(hd)

    def non_session(mkt, d):
        return mkt not in (None, "crypto") and (d.weekday() >= 5 or d in holidays)

    # frozen UAE quotes: identical `last` on STALE_DATES consecutive session dates
    stale = set()
    for (t, src), s in hist.items():
        ds = sorted(d for d in s if d.weekday() < 5 and d not in holidays)
        run = 1
        for i in range(1, len(ds)):
            run = run + 1 if s[ds[i]] == s[ds[i - 1]] else 1
            if run >= STALE_DATES:
                stale.add((t, ds[i]))

    stats = {"rows_in": len(history_rows), "deduped": len(kept), "unrated": 0, "unknown_market": 0,
             "stale_dropped": 0, "weekend_dropped": 0, "ratio_dropped": 0, "exit_from_bars": 0, "exit_from_history": 0}
    rows, all_rows = [], []
    for (t, d), r in sorted(kept.items(), key=lambda x: (x[0][1], x[0][0])):
        source = (r.get("source") or "").strip()
        kind = (r.get("kind") or "").strip()
        mkt = market_of(kind, source)
        band = (r.get("signal") or "").strip()
        status = (r.get("status") or "").strip().upper()
        base = {"ticker": t, "date": d, "market": mkt, "band": band, "source": source,
                "score": _num(r.get("score")), "last": _num(r.get("last")),
                "run": _to_dt(r.get("run_utc"))}
        if not non_session(mkt, d):
            all_rows.append(base)       # flip series: sessions only for UAE
        if mkt is None:
            stats["unknown_market"] += 1
            continue
        if band not in BANDS or (status and status != "RATED"):
            stats["unrated"] += 1
            continue
        if non_session(mkt, d):
            # UAE weekend/holiday runs repeat the last session's quote (old runs
            # were dated by run day, not by session)
            stats["weekend_dropped"] += 1
            continue
        if mkt != "crypto" and (t, d) in stale:
            stats["stale_dropped"] += 1
            continue
        entry = base["last"]
        row = dict(base)
        for h in HORIZONS:
            row[f"fwd{h}"] = None
            if entry is None or entry <= 0:
                continue
            hit = book.exit(t, source, d + timedelta(days=h))
            if not hit:
                continue
            px, _xd, origin = hit
            if abs(math.log(px / entry)) > math.log(MAX_RATIO):
                stats["ratio_dropped"] += 1
                continue
            row[f"fwd{h}"] = (px / entry - 1.0) * 100.0
            stats["exit_from_" + origin] += 1
        rows.append(row)
    return rows, all_rows, stats


# --------------------------------------------------------------------------- evaluation

def selection_stat(rows_by_date):
    """stat(dates) for the bootstrap: mean over dates of (BUY+ mean fwd7 minus
    the same-date mean of every rated name) - selection with the common move removed."""
    def stat(sample_dates):
        v = []
        for d in sample_dates:
            g = rows_by_date.get(d, ())
            gb = [r["fwd7"] for r in g if r["band"] in BUY_PLUS]
            if gb and len(g) >= 3:
                v.append(_mean(gb) - _mean([r["fwd7"] for r in g]))
        return sum(v) / len(v) if v else None
    return stat


def _verdict(mrows, n_boot=N_BOOT, seed=SEED, since=VERDICT_SINCE_UTC):
    """(verdict, basis) on the current engine's rows only (run >= since)."""
    cut = _to_dt(since)
    cur = [r for r in mrows if r.get("run") is not None and cut is not None and r["run"] >= cut]
    by_date = defaultdict(list)
    for r in cur:
        if r.get("fwd7") is not None:
            by_date[r["date"]].append(r)
    n_days = len(by_date)
    buy = [r["fwd7"] for g in by_date.values() for r in g if r["band"] in BUY_PLUS]
    sell = [r["fwd7"] for g in by_date.values() for r in g if r["band"] in SELL_PLUS]
    spread = (_mean(buy) - _mean(sell)) if buy and sell else None
    basis = {"since_utc": since, "rows": len(cur), "n_days": n_days,
             "buy_minus_sell_fwd7": _r(spread), "ci90": [None, None],
             "selection_fwd7": None, "selection_ci90": [None, None]}
    if n_days < MIN_DAYS_VERDICT or spread is None:
        return "insufficient data", basis
    lo, hi, _ = block_bootstrap(list(by_date), group_mean_stat(by_date, "fwd7", (BUY_PLUS, SELL_PLUS)),
                                n_boot=n_boot, seed=seed)
    sel_stat = selection_stat(by_date)
    sel = sel_stat(list(by_date))
    slo, shi, _ = block_bootstrap(list(by_date), sel_stat, n_boot=n_boot, seed=seed)
    basis.update(ci90=[_r(lo), _r(hi)], selection_fwd7=_r(sel), selection_ci90=[_r(slo), _r(shi)])
    if not (spread > 0 and lo is not None and lo > 0):
        return "no evidence of edge", basis
    if sel is not None and sel > 0 and slo is not None and slo > 0:
        return "positive spread", basis
    return "timing only", basis


def evaluate(history_rows, snapshot=None, store=None, now=None, n_boot=N_BOOT, seed=SEED):
    """Contract 11 document from history rows (list of dicts) and price sources."""
    now = _to_dt(now) or datetime.now(timezone.utc)
    notes = []
    rows, all_rows, st = build_rows(history_rows, snapshot, store, notes)
    dates_all = [r["date"] for r in all_rows]
    doc = {
        "generated_at_utc": now.isoformat(timespec="seconds"),
        "window": {"start": min(dates_all).isoformat() if dates_all else None,
                   "end": max(dates_all).isoformat() if dates_all else None},
        "by_band": {}, "base": {}, "flips_per_30d": {}, "ic": {}, "verdict": {},
        "spread": {}, "notes": notes,
    }
    for mkt in MARKETS:
        mrows = [r for r in rows if r["market"] == mkt]
        bb = {}
        for band in BANDS:
            g = [r for r in mrows if r["band"] == band]
            if g:
                bb[band] = band_stats(g)
        doc["by_band"][mkt] = bb
        b = band_stats(mrows)
        doc["base"][mkt] = {"mean_fwd7": b["mean_fwd7"], "hit7": b["hit7"],
                            "mean_fwd30": b["mean_fwd30"], "hit30": b["hit30"],
                            "n": b["n"], "n_days": b["n_days"], "n30": b["n30"]}

        series = defaultdict(list)
        for r in all_rows:
            if r["market"] == mkt and r["band"] in BANDS:
                series[r["ticker"]].append((r["date"], r["band"]))
        fl, n_t = flips_per_30d(series)
        doc["flips_per_30d"][mkt] = _r(fl, 3)

        ic_by_date = daily_ic(mrows, "fwd7")
        ic_lo, ic_hi, _ = block_bootstrap(list(ic_by_date), mean_ic_stat(ic_by_date),
                                          n_boot=n_boot, seed=seed)
        ic_vals = list(ic_by_date.values())
        doc["ic"][mkt] = {"ic7": _r(_mean(ic_vals)), "n_dates": len(ic_vals),
                          "share_pos": _r(_hit(ic_vals), 3),
                          "ci90": [_r(ic_lo), _r(ic_hi)]}

        by_date = defaultdict(list)
        for r in mrows:
            if r.get("fwd7") is not None:
                by_date[r["date"]].append(r)
        n_days = len(by_date)
        buy = [r["fwd7"] for r in mrows if r["band"] in BUY_PLUS and r.get("fwd7") is not None]
        sell = [r["fwd7"] for r in mrows if r["band"] in SELL_PLUS and r.get("fwd7") is not None]
        spread = (_mean(buy) - _mean(sell)) if buy and sell else None
        lo = hi = None
        if spread is not None and n_days >= 2:
            lo, hi, _ = block_bootstrap(list(by_date), group_mean_stat(by_date, "fwd7", (BUY_PLUS, SELL_PLUS)),
                                        n_boot=n_boot, seed=seed)
        # selection only: BUY+ minus the same-date market mean (removes the common move)
        diffs = []
        for d, g in by_date.items():
            gb = [r["fwd7"] for r in g if r["band"] in BUY_PLUS]
            if gb and len(g) >= 3:
                diffs.append(_mean(gb) - _mean([r["fwd7"] for r in g]))
        doc["spread"][mkt] = {"buy_minus_sell_fwd7": _r(spread), "ci90": [_r(lo), _r(hi)],
                              "n_buy": len(buy), "n_sell": len(sell), "n_days": n_days,
                              "buy_minus_date_mean_fwd7": _r(_mean(diffs)),
                              "n_dates_selection": len(diffs)}
        doc["verdict"][mkt], vinfo = _verdict(mrows, n_boot, seed)
        doc["spread"][mkt]["verdict_basis"] = vinfo
        notes.append(f"{mkt}: {len(mrows)} rated rows, {n_days} dates with a 7-day outcome, "
                     f"{len(ic_vals)} IC dates, flips averaged over {n_t} tickers")

    notes.append(f"rows read {st['rows_in']}, after dedupe by (ticker, bar_date) {st['deduped']}; "
                 f"unrated/not RATED {st['unrated']}; unknown market {st['unknown_market']}; "
                 f"UAE weekend/holiday-dated rows dropped {st['weekend_dropped']}; frozen UAE quotes dropped "
                 f"{st['stale_dropped']}; implausible ratios dropped {st['ratio_dropped']}")
    notes.append(f"exit prices: {st['exit_from_bars']} from completed bars, {st['exit_from_history']} "
                 f"from later history rows' last")
    notes.append("entry = row 'last' (price when the rating was published); exit = first completed close "
                 f"on/after bar_date + h calendar days (max {MAX_GAP_DAYS}d later); mean_fwd* in percent, "
                 "hit* as fractions")
    notes.append(f"verdict: judged only on rows published since {VERDICT_SINCE_UTC} (the current engine; "
                 f"older/backfilled rows are descriptive only); 'insufficient data' if < {MIN_DAYS_VERDICT} "
                 f"dates; 'positive spread' needs BUY+ minus SELL+ mean fwd7 > 0 AND BUY+ minus the same-date "
                 f"mean > 0, each with a {BLOCK_DAYS}-day block-bootstrap 90% interval above 0 ({n_boot} "
                 f"resamples, seed {seed}); 'timing only' = the bands time the market but do not select assets")
    return doc


def render_text(doc):
    lines = [f"eval {doc.get('window', {}).get('start')} .. {doc.get('window', {}).get('end')}"]
    for mkt in MARKETS:
        lines.append(f"== {mkt}: verdict {doc['verdict'].get(mkt)}; flips/30d "
                     f"{doc['flips_per_30d'].get(mkt)}; IC7 {doc['ic'].get(mkt, {}).get('ic7')} "
                     f"(n={doc['ic'].get(mkt, {}).get('n_dates')}, 90% "
                     f"{doc['ic'].get(mkt, {}).get('ci90')})")
        for band, s in doc["by_band"].get(mkt, {}).items():
            lines.append(f"   {band:12s} n={s['n']:5d} days={s['n_days']:4d} fwd7 {s['mean_fwd7']}% "
                         f"hit7 {s['hit7']} | fwd30 {s['mean_fwd30']}% hit30 {s['hit30']} (n30={s['n30']})")
        b = doc["base"].get(mkt, {})
        lines.append(f"   {'ALL':12s} n={b.get('n')} fwd7 {b.get('mean_fwd7')}% hit7 {b.get('hit7')} | "
                     f"fwd30 {b.get('mean_fwd30')}% hit30 {b.get('hit30')}")
        sp = doc["spread"].get(mkt, {})
        lines.append(f"   BUY+ minus SELL+ fwd7 {sp.get('buy_minus_sell_fwd7')}% 90% CI {sp.get('ci90')}; "
                     f"BUY+ minus same-date mean {sp.get('buy_minus_date_mean_fwd7')}%")
    lines.extend("note: " + n for n in doc.get("notes", []))
    return "\n".join(lines)


def write_json(path, doc):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--history", default=os.path.join(DATA_DIR, "signals_history.csv"))
    ap.add_argument("--snapshot", default=os.path.join(DATA_DIR, "snapshot.json"))
    ap.add_argument("--uae-bars", default=os.path.join(DATA_DIR, "uae_bars.json"))
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "eval.json"))
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quiet", action="store_true")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        hist = read_history(args.history)
        snap = load_json(args.snapshot, {}) or {}
        store = load_json(args.uae_bars, None)
        doc = evaluate(hist, snap, store, n_boot=args.boot, seed=args.seed)
        if not hist:
            doc["notes"].insert(0, f"no signal history at {args.history}")
        if store is None:
            doc["notes"].append("uae_bars.json not found; UAE exits from snapshot bars / history rows only")
        write_json(args.out, doc)
        if not args.quiet:
            print(render_text(doc))
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"evaluate failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

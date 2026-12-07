"""Signal history and forecast ledger (stdlib only, never raises).

- append_signals_history(): one CSV row per signal per run
  (data/signals_history.csv, contract 10). evaluate.py dedupes by
  (ticker, bar_date) keeping the last row.
- forecasts.jsonl (contract 7): probability forecasts written before the
  outcome is known, resolved automatically from snapshot closes and scored
  with the Brier score against two baselines written here every UTC day:
    baseline_climatology  p = share of past up-moves over the horizon
    baseline_trend        p = the same share, conditioned on the current
                              above/below-50-day state
  Both use Laplace smoothing (ups + 1) / (n + 2) so p is never 0 or 1.

Resolution rule: a forecast resolves once now >= resolve_at AND a completed
bar dated on or after the resolve date (market time: UTC for crypto, Dubai for
UAE and DFM_BASKET) exists. The resolving close is the latest completed close
dated on or before the resolve date (weekends/holidays fall back to the prior
session). DFM_BASKET is an equal-weight (geometric) basket of the DFM names: it
resolves as price_at * exp(mean(ln(c_i(D1) / c_i(D0)))), so the result does not
depend on the basket's base date or on a name dropping out.
"""

import csv
import io
import json
import math
import os
import sys
from bisect import bisect_right
from datetime import date, datetime, time, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

DUBAI = timezone(timedelta(hours=4))
UAE_SETTLE = time(15, 15)          # Dubai: a session's bar is final after this

HISTORY_HEADER = ["run_utc", "bar_date", "ticker", "kind", "source", "last", "score",
                  "core_score", "score_ctx", "signal", "signal_live", "status", "stale_runs"]

BASELINE_TARGETS = ("BTCUSDT", "ETHUSDT", "DFM_BASKET")
BASELINE_HORIZONS = (7, 30)
BASELINE_SOURCES = ("baseline_climatology", "baseline_trend")
EVENTS = ("close_up", "close_above", "close_below")
MIN_BASELINE_SAMPLES = 20
RELIABILITY_MIN_N = 20
BASKET_MIN_NAMES = 3
GIVE_UP_DAYS = 30          # close an open forecast this long after resolve_at if no data


# --------------------------------------------------------------------------- helpers

def _to_dt(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        if isinstance(v, datetime):
            return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
        if isinstance(v, (int, float)):
            return datetime.fromtimestamp(float(v), timezone.utc) if math.isfinite(v) else None
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return None
            if s[-1] in "Zz":
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:  # noqa: BLE001
        return None
    return None


def _now(now):
    return _to_dt(now) or datetime.now(timezone.utc)


def _iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _num(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except Exception:  # noqa: BLE001
        return None
    return f if math.isfinite(f) else None


def _signals_list(signals):
    if isinstance(signals, dict):
        signals = signals.get("signals")
    return [s for s in signals if isinstance(s, dict)] if isinstance(signals, list) else []


def _assets(snapshot):
    a = snapshot.get("assets") if isinstance(snapshot, dict) else None
    return a if isinstance(a, dict) else {}


def _ref_time(snapshot, now):
    """Reference time for 'completed': the snapshot's fetch time if it is earlier
    than now (a close is only final if it was fetched after the session ended)."""
    ref = now
    if isinstance(snapshot, dict):
        f = _to_dt(snapshot.get("fetched_at_utc")) or _to_dt(snapshot.get("fetched_at_epoch"))
        if f is not None and f < ref:
            ref = f
    return ref


def _is_crypto(target, asset=None):
    if isinstance(asset, dict) and asset.get("kind"):
        return asset.get("kind") == "crypto"
    return str(target).upper().endswith("USDT")


def _tz_for(target, snapshot):
    if target == "DFM_BASKET":
        return DUBAI
    return timezone.utc if _is_crypto(target, _assets(snapshot).get(target)) else DUBAI


def _bar_date(b, tz):
    t = _num(b.get("t")) if isinstance(b, dict) else None
    if t is None:
        return None
    if t > 1e11:            # milliseconds
        t /= 1000.0
    try:
        return datetime.fromtimestamp(t, timezone.utc).astimezone(tz).date()
    except Exception:  # noqa: BLE001
        return None


def _bar_rank(b):
    """Preference between two bars for the same date: settled, then traded."""
    v = _num(b.get("v"))
    return (b.get("settled") is True, v is not None and v > 0)


def _completed_series(asset, ref, crypto):
    """[(date, close)] of completed bars, ascending, one per date (a settled /
    traded bar beats a placeholder; otherwise the last one wins).
    Stocks: placeholder bars (v == 0 and o == h == l == c == previous close) dropped."""
    bars = asset.get("bars") if isinstance(asset, dict) else None
    if not isinstance(bars, list):
        return []
    tz = timezone.utc if crypto else DUBAI
    ref_local = ref.astimezone(tz)
    ref_date = ref_local.date()
    by_date = {}
    for b in bars:
        if not isinstance(b, dict):
            continue
        d = _bar_date(b, tz)
        c = _num(b.get("c"))
        if d is None or c is None or c <= 0:
            continue
        if crypto:
            done = d < ref_date
        else:
            settled = b.get("settled")
            done = (settled is True or d < ref_date
                    or (d == ref_date and settled is not False and ref_local.time() >= UAE_SETTLE))
        if done:
            old = by_date.get(d)
            if old is None or _bar_rank(b) >= _bar_rank(old):
                by_date[d] = b
    out = []
    prev_c = None
    for d in sorted(by_date):
        b = by_date[d]
        c = _num(b.get("c"))
        if not crypto and prev_c is not None:
            v = _num(b.get("v"))
            o, h, l = _num(b.get("o")), _num(b.get("h")), _num(b.get("l"))
            if v == 0 and o == h == l == c and abs(c - prev_c) <= 1e-9 * max(1.0, abs(c)):
                continue
        out.append((d, c))
        prev_c = c
    return out


def _dfm_series(snapshot, ref):
    """{ticker: [(date, close)]} for the DFM names in the snapshot."""
    out = {}
    for t, a in _assets(snapshot).items():
        if isinstance(a, dict) and a.get("market") == "DFM" and a.get("kind", "stock") == "stock":
            s = _completed_series(a, ref, crypto=False)
            if s:
                out[t] = s
    return out


def _close_on_or_before(series, d):
    """(date, close) of the latest point dated <= d, or None. series ascending."""
    dates = [x[0] for x in series]
    i = bisect_right(dates, d)
    return series[i - 1] if i else None


def _basket_ratio(names, d0, d1):
    """exp(mean ln(c(d1)/c(d0))) over names priced at both dates, or None."""
    logs = []
    for s in names.values():
        a, b = _close_on_or_before(s, d0), _close_on_or_before(s, d1)
        if a and b and a[1] > 0 and b[1] > 0:
            logs.append(math.log(b[1] / a[1]))
    if len(logs) < min(BASKET_MIN_NAMES, max(len(names), 1)) or not logs:
        return None
    return math.exp(sum(logs) / len(logs))


def _basket_chain(names):
    """Chain-linked equal-weight (geometric) basket level, [(date, level)]."""
    dates = sorted({d for s in names.values() for d, _ in s})
    if not dates:
        return []
    maps = {t: dict(s) for t, s in names.items()}
    out = [(dates[0], 100.0)]
    last = {t: m[dates[0]] for t, m in maps.items() if dates[0] in m}
    level = 100.0
    for d in dates[1:]:
        logs = []
        for t, m in maps.items():
            if d in m:
                if t in last and last[t] > 0:
                    logs.append(math.log(m[d] / last[t]))
                last[t] = m[d]
        if logs:
            level *= math.exp(sum(logs) / len(logs))
        out.append((d, level))
    return out


def basket_level(snapshot, now=None):
    """(level, bar_date) of the DFM basket at its last completed date: the
    geometric mean of the DFM names' closes on or before that date."""
    try:
        now = _now(now)
        names = _dfm_series(snapshot, _ref_time(snapshot, now))
        if not names:
            return None, None
        d0 = max(s[-1][0] for s in names.values())
        logs = []
        for s in names.values():
            p = _close_on_or_before(s, d0)
            if p:
                logs.append(math.log(p[1]))
        if not logs:
            return None, None
        return math.exp(sum(logs) / len(logs)), d0.isoformat()
    except Exception:  # noqa: BLE001
        return None, None


def _series_for(target, snapshot, ref):
    if target == "DFM_BASKET":
        return _basket_chain(_dfm_series(snapshot, ref))
    a = _assets(snapshot).get(target)
    if not isinstance(a, dict):
        return []
    return _completed_series(a, ref, crypto=_is_crypto(target, a))


# --------------------------------------------------------------------------- signals history

def _cell(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v) if math.isfinite(v) else ""
    return str(v)


def append_signals_history(signals, run_utc, path):
    """Append one row per signal (contract 10 header). Returns rows written."""
    try:
        run = _to_dt(run_utc)
        run_s = _iso(run) if run else (str(run_utc) if run_utc else _iso(datetime.now(timezone.utc)))
        rows = []
        for s in _signals_list(signals):
            r = {k: _cell(s.get(k)) for k in HISTORY_HEADER}
            r["run_utc"] = run_s
            rows.append(r)
        if not rows:
            return 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        existing = None
        ends_nl = True
        if os.path.exists(path) and os.path.getsize(path) > 0:
            # Only the header line and the last byte are needed to append; the
            # file grows by ~30 rows per hourly run, so avoid reading it all.
            with open(path, encoding="utf-8", newline="") as f:
                first = f.readline()
            if first.strip():
                existing = [h.strip() for h in next(csv.reader(io.StringIO(first)), [])]
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                ends_nl = f.read(1) in (b"\n", b"\r")
        if not existing:
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=HISTORY_HEADER, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            return len(rows)
        missing = [k for k in HISTORY_HEADER if k not in existing]
        if not missing:
            with open(path, "a", encoding="utf-8", newline="") as f:
                if not ends_nl:
                    f.write("\n")
                w = csv.DictWriter(f, fieldnames=existing, lineterminator="\n",
                                   extrasaction="ignore", restval="")
                w.writerows(rows)
            return len(rows)
        # Older header without some of our columns: rewrite with the union header.
        header = existing + missing
        with open(path, encoding="utf-8", newline="") as f:
            content = f.read()
        old = list(csv.DictReader(io.StringIO(content)))
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header, lineterminator="\n",
                               extrasaction="ignore", restval="")
            w.writeheader()
            w.writerows(old)
            w.writerows(rows)
        os.replace(tmp, path)
        return len(rows)
    except Exception as e:  # noqa: BLE001
        print(f"append_signals_history failed: {e}", file=sys.stderr)
        return 0


# --------------------------------------------------------------------------- forecasts file io

def _read_lines(path):
    """[(raw_line, obj_or_None)] for each non-empty line."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                raw = line.rstrip("\n")
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:  # noqa: BLE001
                    obj = None
                out.append((raw, obj if isinstance(obj, dict) else None))
    except Exception:  # noqa: BLE001
        return []
    return out


def load_forecasts(path):
    return [o for _, o in _read_lines(path) if o is not None]


def _append_lines(path, objs):
    if not objs:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    need_nl = False
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            need_nl = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8") as f:
        if need_nl:
            f.write("\n")
        for o in objs:
            f.write(json.dumps(o, ensure_ascii=False, separators=(",", ":")) + "\n")


# --------------------------------------------------------------------------- resolution

def _resolve_at(fc):
    r = _to_dt(fc.get("resolve_at"))
    if r is not None:
        return r
    m, h = _to_dt(fc.get("made_at")), _num(fc.get("horizon_days"))
    return m + timedelta(days=h) if m is not None and h is not None else None


def _asof_from_drivers(fc):
    for d in fc.get("drivers") or []:
        if isinstance(d, str) and d.startswith("asof_bar="):
            try:
                return date.fromisoformat(d.split("=", 1)[1].strip())
            except Exception:  # noqa: BLE001
                return None
    return None


def _made_bar_date(fc, tz):
    """Last bar date that was complete when the forecast was made."""
    a = _asof_from_drivers(fc)
    if a is not None:
        return a
    m = _to_dt(fc.get("made_at"))
    if m is None:
        return None
    loc = m.astimezone(tz)
    if tz is DUBAI and loc.time() >= UAE_SETTLE:
        return loc.date()
    return loc.date() - timedelta(days=1)


def _outcome(event, price_at, level, price_end):
    if event == "close_up":
        return 1 if price_end > price_at else 0
    if event == "close_above" and level is not None:
        return 1 if price_end > level else 0
    if event == "close_below" and level is not None:
        return 1 if price_end < level else 0
    return None


def _give_up(fc, now, why):
    out = dict(fc)
    out.update(status="resolved", outcome=None, resolved_at=_iso(now),
               price_at_resolve=None, error=why)
    return out


def _try_resolve(fc, snapshot, ref, now):
    """Updated copy of an open forecast, or None if it cannot resolve yet.
    A forecast still unresolvable GIVE_UP_DAYS after resolve_at (target gone
    from the snapshot, data gap) is closed with outcome None so it stops
    counting as open; score_forecasts reports it as 'unscorable'."""
    target = str(fc.get("target") or "")
    r_at = _resolve_at(fc)
    if not target or r_at is None:
        return _give_up(fc, now, "unresolvable: missing target or resolve_at/horizon")
    if now < r_at:
        return None
    out = _try_resolve_due(fc, snapshot, ref, now, target, r_at)
    if out is None and now - r_at > timedelta(days=GIVE_UP_DAYS):
        return _give_up(fc, now, f"unresolvable: no completed close for {target} "
                                 f"within {GIVE_UP_DAYS} days of resolve_at")
    return out


def _try_resolve_due(fc, snapshot, ref, now, target, r_at):
    tz = _tz_for(target, snapshot)
    r_date = r_at.astimezone(tz).date()
    event = fc.get("event")
    level = _num(fc.get("level"))
    price_at = _num(fc.get("price_at"))
    if event not in EVENTS or (event == "close_up" and price_at is None) \
            or (event in ("close_above", "close_below") and level is None):
        return _give_up(fc, now, "unresolvable: bad event, level or price_at")
    if target == "DFM_BASKET":
        names = _dfm_series(snapshot, ref)
        if not names or max(s[-1][0] for s in names.values()) < r_date:
            return None
        d0 = _made_bar_date(fc, tz)
        ratio = _basket_ratio(names, d0, r_date) if d0 else None
        if ratio is None or price_at is None:
            return None
        price_end = price_at * ratio
    else:
        a = _assets(snapshot).get(target)
        if not isinstance(a, dict):
            return None
        series = _completed_series(a, ref, crypto=_is_crypto(target, a))
        if not series or series[-1][0] < r_date:
            return None
        p = _close_on_or_before(series, r_date)
        if p is None:
            return None
        price_end = p[1]
    out = dict(fc)
    out.update(status="resolved", outcome=_outcome(event, price_at, level, price_end),
               resolved_at=_iso(now), price_at_resolve=round(price_end, 8))
    return out


def resolve_forecasts(snapshot, path, now):
    """Resolve due open forecasts from snapshot closes; rewrite the file in place.
    Unparseable lines are kept verbatim."""
    try:
        now = _now(now)
        lines = _read_lines(path)
        if not lines:
            return None
        ref = _ref_time(snapshot, now)
        changed = False
        out = []
        for raw, obj in lines:
            if obj is None or obj.get("status", "open") != "open":
                out.append(raw)
                continue
            try:
                new = _try_resolve(obj, snapshot, ref, now)
            except Exception:  # noqa: BLE001
                new = None
            if new is None:
                out.append(raw)
            else:
                changed = True
                out.append(json.dumps(new, ensure_ascii=False, separators=(",", ":")))
        if changed:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("\n".join(out) + "\n")
            os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001
        print(f"resolve_forecasts failed: {e}", file=sys.stderr)
    return None


# --------------------------------------------------------------------------- scoring

def _valid_scored(fc):
    p = _num(fc.get("p"))
    o = fc.get("outcome")
    return (fc.get("status") == "resolved" and p is not None and 0 <= p <= 1
            and o in (0, 1) and not isinstance(o, bool))


def _brier(pairs):
    return round(sum((p - o) ** 2 for p, o in pairs) / len(pairs), 4) if pairs else None


def _reliability(pairs):
    bins = {}
    for p, o in pairs:
        i = min(int(p * 10), 9)
        bins.setdefault(i, []).append((p, o))
    out = []
    for i in sorted(bins):
        xs = bins[i]
        out.append({"bin": f"{i / 10:.1f}-{(i + 1) / 10:.1f}", "n": len(xs),
                    "mean_p": round(sum(p for p, _ in xs) / len(xs), 3),
                    "freq": round(sum(o for _, o in xs) / len(xs), 3)})
    return out


def _made_date(fc):
    """UTC date (YYYY-MM-DD) of made_at, or None."""
    m = _to_dt(fc.get("made_at"))
    return m.astimezone(timezone.utc).date().isoformat() if m else None


def _is_up_event(fc):
    """close_up, or close_above at the entry price (the same event)."""
    ev = fc.get("event")
    if ev == "close_up":
        return True
    if ev == "close_above":
        lv, pa = _num(fc.get("level")), _num(fc.get("price_at"))
        return lv is not None and pa is not None and pa > 0 and abs(lv / pa - 1.0) < 1e-6
    return False


def score_forecasts(path):
    """Brier scores for the ledger (contract 8 'forecasts' block, plus extras).

    brier            - session forecasts (the ones being judged), all resolved
    brier_climatology/brier_trend - the baselines on the SAME subset of session
                       close_up forecasts (same target, horizon, made_at UTC date;
                       close_above at price_at counts as close_up). Other
                       session events have no baseline and are left out;
                       matched.* holds n and the session Brier on that subset
    by_source        - {source: {n, brier, mean_p, freq}} over all resolved rows
    reliability      - 10 bins for session forecasts once n >= 20
    """
    res = {"open": 0, "resolved": 0, "brier": None, "brier_climatology": None,
           "brier_trend": None, "by_source": {}}
    try:
        rows = load_forecasts(path)
        res["open"] = sum(1 for r in rows if r.get("status", "open") == "open")
        scored = [r for r in rows if _valid_scored(r)]
        res["resolved"] = len(scored)
        res["unscorable"] = sum(1 for r in rows if r.get("status") == "resolved"
                                and not _valid_scored(r))
        by = {}
        for r in scored:
            by.setdefault(str(r.get("source") or "unknown"), []).append(
                (float(r["p"]), int(r["outcome"])))
        res["by_source"] = {s: {"n": len(v), "brier": _brier(v),
                                "mean_p": round(sum(p for p, _ in v) / len(v), 3),
                                "freq": round(sum(o for _, o in v) / len(v), 3)}
                            for s, v in sorted(by.items())}
        res["brier_all"] = _brier([x for v in by.values() for x in v])
        session = [r for r in scored if r.get("source") == "session"]
        res["brier"] = _brier([(float(r["p"]), int(r["outcome"])) for r in session])

        base = {}
        for r in scored:
            if r.get("source") in BASELINE_SOURCES and r.get("event") == "close_up":
                key = (r.get("source"), r.get("target"), _num(r.get("horizon_days")), _made_date(r))
                base.setdefault(key, r)
        matched = {}
        for src, name in (("baseline_climatology", "climatology"), ("baseline_trend", "trend")):
            s_pairs, b_pairs = [], []
            for r in session:
                if not _is_up_event(r):
                    continue
                b = base.get((src, r.get("target"), _num(r.get("horizon_days")), _made_date(r)))
                if b is None:
                    continue
                s_pairs.append((float(r["p"]), int(r["outcome"])))
                b_pairs.append((float(b["p"]), int(b["outcome"])))
            bs, bb = _brier(s_pairs), _brier(b_pairs)
            res["brier_" + name] = bb
            matched[name] = {"n": len(s_pairs), "brier_session": bs,
                             "skill": (round(1 - bs / bb, 4) if bs is not None and bb else None)}
        res["matched"] = matched
        if len(session) >= RELIABILITY_MIN_N:
            res["reliability"] = _reliability([(float(r["p"]), int(r["outcome"])) for r in session])
        rel_src = {s: _reliability(v) for s, v in by.items() if len(v) >= RELIABILITY_MIN_N}
        if rel_src:
            res["reliability_by_source"] = rel_src
    except Exception as e:  # noqa: BLE001
        res["error"] = str(e)[:200]
    return res


# --------------------------------------------------------------------------- baselines

def _up_share(series, h, cond=None):
    """(ups, n): count of points i where close at (date_i + h days) > close_i,
    using the latest close on or before date_i + h and only windows the data
    fully covers. `cond(i)` filters the starting points."""
    if not series:
        return 0, 0
    dates = [d for d, _ in series]
    last = dates[-1]
    ups = n = 0
    for i, (d, c) in enumerate(series):
        end = d + timedelta(days=h)
        if end > last:
            break
        if cond is not None and not cond(i):
            continue
        j = bisect_right(dates, end) - 1
        if j <= i:
            continue
        n += 1
        if series[j][1] > c:
            ups += 1
    return ups, n


def _sma50_states(series):
    """[True/False/None] per point: close > its 50-point simple average."""
    closes = [c for _, c in series]
    out = []
    run = 0.0
    for i, c in enumerate(closes):
        run += c
        if i >= 50:
            run -= closes[i - 50]
        out.append(c > run / 50 if i >= 49 else None)
    return out


def _laplace(ups, n):
    return round((ups + 1) / (n + 2), 4)


def _end_of_day(d, tz):
    return datetime.combine(d, time(23, 59, 59), tzinfo=tz).astimezone(timezone.utc)


def add_baseline_forecasts(signals, snapshot, path, now):
    """Write climatology and trend baselines for BTCUSDT, ETHUSDT and DFM_BASKET
    at 7 and 30 days, at most once per UTC date. Returns the rows added."""
    try:
        now = _now(now)
        today = now.astimezone(timezone.utc).date().isoformat()
        # At most once per UTC date, per (source, target, horizon): a target whose
        # data was missing on the day's first run is retried on later runs.
        done = {(r.get("source"), r.get("target"), _num(r.get("horizon_days")))
                for r in load_forecasts(path)
                if r.get("source") in BASELINE_SOURCES and _made_date(r) == today}
        ref = _ref_time(snapshot, now)
        sig_by = {s.get("ticker"): s for s in _signals_list(signals)}
        added = []
        for target in BASELINE_TARGETS:
            series = _series_for(target, snapshot, ref)
            if len(series) < MIN_BASELINE_SAMPLES + 2:
                continue
            tz = _tz_for(target, snapshot)
            d0, c0 = series[-1]
            if target == "DFM_BASKET":
                lvl, lvl_date = basket_level(snapshot, ref)
                if lvl is None or lvl_date != d0.isoformat():
                    continue
                price_at = round(lvl, 6)
            else:
                price_at = c0
            states = _sma50_states(series)
            cur = states[-1]
            sig = sig_by.get(target) or {}
            for h in BASELINE_HORIZONS:
                r_at = _iso(_end_of_day(d0 + timedelta(days=h), tz))
                common = {"made_at": _iso(now), "target": target, "horizon_days": h,
                          "event": "close_up", "level": None, "price_at": price_at,
                          "resolve_at": r_at, "status": "open", "outcome": None,
                          "resolved_at": None, "price_at_resolve": None}
                ups, n = _up_share(series, h)
                if n >= MIN_BASELINE_SAMPLES and \
                        ("baseline_climatology", target, float(h)) not in done:
                    fc = dict(common)
                    fc.update(id=f"bl-clim-{target}-{h}d-{today}", p=_laplace(ups, n),
                              source="baseline_climatology",
                              drivers=[f"asof_bar={d0.isoformat()}", f"ups={ups}/{n}"])
                    added.append(fc)
                if cur is not None and ("baseline_trend", target, float(h)) not in done:
                    ups_t, n_t = _up_share(series, h, cond=lambda i, cur=cur: states[i] is cur)
                    if n_t >= MIN_BASELINE_SAMPLES:
                        fc = dict(common)
                        drv = [f"asof_bar={d0.isoformat()}",
                               f"state={'above' if cur else 'below'}_50d",
                               f"ups={ups_t}/{n_t}"]
                        if sig.get("signal"):
                            drv.append(f"signal={sig.get('signal')}")
                        fc.update(id=f"bl-trend-{target}-{h}d-{today}", p=_laplace(ups_t, n_t),
                                  source="baseline_trend", drivers=drv)
                        added.append(fc)
        # Key order as in the contract.
        order = ["id", "made_at", "target", "horizon_days", "event", "level", "p", "price_at",
                 "resolve_at", "source", "drivers", "status", "outcome", "resolved_at",
                 "price_at_resolve"]
        added = [{k: fc.get(k) for k in order} for fc in added]
        _append_lines(path, added)
        return added
    except Exception as e:  # noqa: BLE001
        print(f"add_baseline_forecasts failed: {e}", file=sys.stderr)
        return []


def merge_missing_forecasts(local_path, other_path):
    """Append every forecast line of `other_path` whose id is missing from
    `local_path`. forecasts.jsonl is append-only and written by both the bot
    and the daily session; after a conflicted rebase resolved with '-X theirs'
    the session's lines can drop out of the merged file - this puts them back.
    Returns the number of lines restored. Never raises."""
    try:
        have = {o.get("id") for o in load_forecasts(local_path) if o.get("id")}
        add, seen = [], set()
        for o in load_forecasts(other_path):
            i = o.get("id")
            if i and i not in have and i not in seen:
                add.append(o)
                seen.add(i)
        _append_lines(local_path, add)
        return len(add)
    except Exception as e:  # noqa: BLE001
        print(f"merge_missing_forecasts failed: {e}", file=sys.stderr)
        return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "merge-missing":
        print(f"restored {merge_missing_forecasts(sys.argv[2], sys.argv[3])} forecast line(s)")
    else:
        print(json.dumps(score_forecasts(os.path.join(DATA_DIR, "forecasts.jsonl")), indent=1))

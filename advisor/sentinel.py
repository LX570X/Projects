#!/usr/bin/env python3
"""Hourly light check (venue, pegs, headlines) that runs WITHOUT the Claude
session, from .github/workflows/advisor-sentinel.yml on the default branch.

    python advisor/sentinel.py

Steps (each guarded; main() never raises and always exits 0):
  1. fetch_external.main()  -> data/external.json + data/external_history.csv
  2. news.main()            -> data/news.json
  3. one fresh Binance price call (data-api.binance.vision: BTCUSDT, USDCUSDT,
     FDUSDUSDT) laid over the last snapshot.json, so the Binance-vs-Kraken BTC
     gap and the pegs are compared at the same moment, never against a price
     that is up to a day old
  4. overlays.venue_health(...) on that view
  5. data/sentinel.json      {generated_at_utc, venue_health, new_flagged_news,
                              ...extra diagnostics}
  6. notify.process_alerts() on the venue alerts only. An 'alert' status is
     pushed only after CONFIRM_CHECKS consecutive sentinel checks (one bad tick
     never pushes); the all-clear is handled by notify.

It never runs the engine and never writes signals.json / snapshot.json /
alerts.json. News may veto (via the daily routine), never trigger, a buy.
"""
import importlib
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
DATA_DIR = HERE / "data"

TIMEOUT = 15
UA = "advisor-sentinel/1.0"
PRICE_SYMBOLS = ("BTCUSDT", "USDCUSDT", "FDUSDUSDT")
BINANCE_PRICE_URL = ("https://data-api.binance.vision/api/v3/ticker/price?symbols="
                     + urllib.parse.quote(json.dumps(list(PRICE_SYMBOLS), separators=(",", ":"))))
FLAG_TAGS = ("venue", "stablecoin", "regulation", "gulf_security", "offer_delisting")
FLAG_MAX_AGE_H = 48        # a "new" headline older than this is not flagged
FLAG_KEEP = 50
CONFIRM_CHECKS = 2         # consecutive 'alert' checks before a venue push
CHECKS_KEEP = 48           # status history kept in sentinel.json
SNAPSHOT_FRESH_H = 2       # a snapshot price younger than this may stand in for a failed fetch
DAILY_STALE_H = 26         # signals.json older than this -> the daily run was missed


# ------------------------------------------------------------------ helpers

def _utc(now=None):
    now = now or datetime.now(timezone.utc)
    return now if now.tzinfo else now.replace(tzinfo=timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds") if dt else None


def parse_dt(v):
    """Aware UTC datetime from an ISO string ('Z' allowed) or epoch; else None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        if isinstance(v, (int, float)):
            return datetime.fromtimestamp(float(v), timezone.utc)
        s = str(v).strip()
        if not s:
            return None
        if s[-1] in "Zz":
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:  # noqa: BLE001
        return None


def load_json(path, default):
    try:
        txt = Path(path).read_text(encoding="utf-8")
        return json.loads(txt) if txt.strip() else default
    except Exception:  # noqa: BLE001
        return default


def write_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def _import(name):
    """The sibling module, or None (a broken module must not stop the sentinel)."""
    try:
        return importlib.import_module(name)
    except Exception as e:  # noqa: BLE001
        print(f"[sentinel] cannot import {name}: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _age_h(dt, now):
    return round((now - dt).total_seconds() / 3600.0, 2) if dt else None


def http_get(url, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https host
        return r.read()


# ------------------------------------------------------------------ fresh Binance prices

def parse_binance_prices(payload):
    """{SYMBOL: float} from a /api/v3/ticker/price response (a list of
    {symbol, price}, or a single object). Non-positive / unparseable prices are
    skipped. Pure."""
    if isinstance(payload, (bytes, str)):
        try:
            payload = json.loads(payload)
        except Exception:  # noqa: BLE001
            return {}
    rows = payload if isinstance(payload, list) else [payload]
    out = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        sym = str(r.get("symbol") or "").upper()
        try:
            px = float(r.get("price"))
        except Exception:  # noqa: BLE001
            continue
        if sym and px > 0 and px == px and px != float("inf"):
            out[sym] = px
    return out


def fetch_binance_prices(getter=None):
    """(prices dict, error str|None). One request with a timeout; never raises."""
    try:
        body = (getter or http_get)(BINANCE_PRICE_URL)
        prices = parse_binance_prices(body)
        if not prices:
            return {}, "empty or unparseable response"
        return prices, None
    except Exception as e:  # noqa: BLE001
        return {}, f"{type(e).__name__}: {str(e)[:160]}"


def live_view(snapshot, prices, now):
    """(snapshot-shaped dict for overlays.venue_health, notes).

    The fresh BTCUSDT price (source 'binance') and the pegs replace the
    snapshot's. Without a fresh price, the snapshot's own values are used only
    when the snapshot is younger than SNAPSHOT_FRESH_H; otherwise BTC is
    blanked so no gap is computed against a stale price. Pure."""
    snap = snapshot if isinstance(snapshot, dict) else {}
    notes = []
    fetched = parse_dt(snap.get("fetched_at_utc")) or parse_dt(snap.get("fetched_at_epoch"))
    snap_fresh = bool(fetched and timedelta(0) <= now - fetched <= timedelta(hours=SNAPSHOT_FRESH_H))
    prices = prices or {}

    view = {k: v for k, v in snap.items() if k not in ("assets", "pegs")}
    old_pegs = snap.get("pegs") if isinstance(snap.get("pegs"), dict) else {}
    pegs = {}
    for sym in ("USDCUSDT", "FDUSDUSDT"):
        if sym in prices:
            pegs[sym] = prices[sym]
        elif snap_fresh:
            pegs[sym] = old_pegs.get(sym)
        else:
            pegs[sym] = None
    view["pegs"] = pegs

    assets = snap.get("assets") if isinstance(snap.get("assets"), dict) else {}
    btc_old = assets.get("BTCUSDT") if isinstance(assets.get("BTCUSDT"), dict) else {}
    btc = {k: v for k, v in btc_old.items() if k != "bars"}
    if "BTCUSDT" in prices:
        btc.update({"last": prices["BTCUSDT"], "source": "binance", "price_at_utc": iso(now)})
    elif snap_fresh and btc.get("last") is not None:
        notes.append("fresh Binance price unavailable; used snapshot BTCUSDT "
                     f"({_age_h(fetched, now)}h old)")
    else:
        btc["last"] = None
        notes.append("fresh Binance price unavailable and snapshot is stale; "
                     "Binance-vs-Kraken BTC gap not computed")
    view["assets"] = {"BTCUSDT": btc}
    return view, notes


# ------------------------------------------------------------------ headlines

def news_ids(news_doc):
    items = news_doc.get("items") if isinstance(news_doc, dict) else None
    return {str(i.get("id")) for i in (items or []) if isinstance(i, dict) and i.get("id")}


def flagged_news(news_doc, seen_ids, now, tags=FLAG_TAGS, max_age_h=FLAG_MAX_AGE_H,
                 limit=FLAG_KEEP):
    """Headlines not in `seen_ids` that carry a risk tag and are at most
    max_age_h old (undated ones are kept), newest first. Pure."""
    items = news_doc.get("items") if isinstance(news_doc, dict) else None
    out = []
    for it in items or []:
        if not isinstance(it, dict) or not it.get("id") or str(it["id"]) in seen_ids:
            continue
        hit = [t for t in (it.get("tags") or []) if t in tags]
        if not hit:
            continue
        pub = parse_dt(it.get("published_utc"))
        if pub is not None and now - pub > timedelta(hours=max_age_h):
            continue
        out.append({k: it.get(k) for k in ("id", "title", "link", "source", "source_tier",
                                           "published_utc", "tags", "tickers")})
    out.sort(key=lambda i: i.get("published_utc") or "", reverse=True)
    return out[:limit]


# ------------------------------------------------------------------ confirmation

def consecutive_alerts(prev_checks, status):
    """Number of consecutive 'alert' checks ending with this one. Pure."""
    if status != "alert":
        return 0
    n = 1
    for c in reversed(prev_checks or []):
        if isinstance(c, dict) and c.get("status") == "alert":
            n += 1
        else:
            break
    return n


def alerts_to_push(alerts, status, consecutive, required=CONFIRM_CHECKS, prev_checks=None):
    """(venue alerts passed to notify, venue_status passed to notify). An
    unconfirmed 'alert' passes no alert but status 'alert', so notify neither
    pushes it nor declares an all-clear for an alert already open. The all-clear
    is symmetric: a recovery ('ok'/'warn') right after an 'alert' check is held
    as 'alert' until `required` consecutive non-alert checks, so a peg hovering
    at the line cannot flap alert / clear / alert. Pure."""
    venue = [a for a in (alerts or []) if isinstance(a, dict) and a.get("type") == "venue_health"]
    if status == "alert" and consecutive < required:
        return [], "alert"
    if status in ("ok", "warn") and prev_checks:
        recent = [c.get("status") for c in prev_checks[-(required - 1):] if isinstance(c, dict)] \
            if required > 1 else []
        if "alert" in recent:
            return [], "alert"
    return venue, status


def previous_venue(prev_sentinel, signals):
    """The newest earlier venue_health (sentinel.json vs signals.json), wrapped
    as the prev_signals doc overlays.venue_health expects."""
    cands = []
    for doc in (prev_sentinel, signals):
        if isinstance(doc, dict) and isinstance(doc.get("venue_health"), dict):
            cands.append((parse_dt(doc.get("generated_at_utc")) or datetime.min.replace(
                tzinfo=timezone.utc), doc["venue_health"]))
    if not cands:
        return {}
    cands.sort(key=lambda c: c[0])
    return {"venue_health": cands[-1][1]}


# ------------------------------------------------------------------ main

def run(now=None, data_dir=None, fetch=True, getter=None, send_fn=None, portfolio=None):
    """One sentinel check. Returns the sentinel.json document. Never raises."""
    now = _utc(now)
    data_dir = Path(data_dir or DATA_DIR)
    p = {k: data_dir / v for k, v in {
        "external": "external.json", "history": "external_history.csv", "news": "news.json",
        "snapshot": "snapshot.json", "signals": "signals.json", "sentinel": "sentinel.json",
        "state": "alert_state.json", "portfolio": "portfolio.json"}.items()}
    errors = []
    prev_sentinel = load_json(p["sentinel"], {})
    seen = news_ids(load_json(p["news"], {}))

    if fetch:
        fx = _import("fetch_external")
        if fx is not None:
            try:
                fx.main(out_path=p["external"], history_path=p["history"], now=now)
            except Exception as e:  # noqa: BLE001
                errors.append(f"fetch_external: {type(e).__name__}: {str(e)[:160]}")
        else:
            errors.append("fetch_external: import failed")
        nw = _import("news")
        if nw is not None:
            try:
                kw = {"out_path": p["news"], "now": now}
                if getter is not None:
                    kw["getter"] = getter
                nw.main(**kw)
            except Exception as e:  # noqa: BLE001
                errors.append(f"news: {type(e).__name__}: {str(e)[:160]}")
        else:
            errors.append("news: import failed")
        prices, price_err = fetch_binance_prices(getter)
    else:
        prices, price_err = {}, "fetch disabled"

    external = load_json(p["external"], {})
    news_doc = load_json(p["news"], {})
    snapshot = load_json(p["snapshot"], {})
    signals = load_json(p["signals"], {})

    view, view_notes = live_view(snapshot, prices, now)
    prev_doc = previous_venue(prev_sentinel, signals)

    vh = {"status": "unknown", "usdt_usd_kraken": None, "usdc_usdt_binance": None,
          "btc_gap_pct": None, "binance_cex_assets_d1": None, "notes": []}
    alerts = []
    ov = _import("overlays")
    if ov is not None:
        try:
            vh, alerts = ov.venue_health(view, external, prev_doc, news=news_doc, now=now)
        except Exception as e:  # noqa: BLE001
            errors.append(f"venue_health: {type(e).__name__}: {str(e)[:160]}")
    else:
        errors.append("overlays: import failed")
        vh["notes"].append("overlays module unavailable")
    vh = dict(vh)
    vh["notes"] = list(vh.get("notes") or []) + view_notes

    prev_fail = prev_sentinel.get("inputs", {}).get("binance_fetch_failures", 0) \
        if isinstance(prev_sentinel.get("inputs"), dict) else 0
    fails = 0 if prices else int(prev_fail or 0) + 1
    if fails >= 2:
        vh["notes"].append(f"Binance price API unreachable {fails} sentinel checks in a row")

    status = vh.get("status") or "unknown"
    prev_checks = [c for c in (prev_sentinel.get("checks") or []) if isinstance(c, dict)]
    consecutive = consecutive_alerts(prev_checks, status)
    to_push, notify_status = alerts_to_push(alerts, status, consecutive, prev_checks=prev_checks)
    if status == "alert" and not to_push:
        vh["notes"].append(f"alert seen on {consecutive} of {CONFIRM_CHECKS} consecutive checks "
                           f"needed before a push")

    sent = []
    nt = _import("notify")
    if nt is not None:
        try:
            kw = {"portfolio": portfolio if portfolio is not None else p["portfolio"],
                  "venue_status": notify_status}
            if send_fn is not None:
                kw["send_fn"] = send_fn
            sent = nt.process_alerts(to_push, p["state"], now, **kw) or []
        except Exception as e:  # noqa: BLE001
            errors.append(f"notify: {type(e).__name__}: {str(e)[:160]}")
    else:
        errors.append("notify: import failed")

    feeds = external.get("feeds") if isinstance(external, dict) and isinstance(
        external.get("feeds"), dict) else {}
    nfeeds = news_doc.get("feeds") if isinstance(news_doc, dict) and isinstance(
        news_doc.get("feeds"), dict) else {}
    sig_at = parse_dt(signals.get("generated_at_utc")) if isinstance(signals, dict) else None
    snap_at = parse_dt(snapshot.get("fetched_at_utc")) if isinstance(snapshot, dict) else None
    checks = (prev_checks + [{"utc": iso(now), "status": status}])[-CHECKS_KEEP:]

    doc = {
        "generated_at_utc": iso(now),
        "venue_health": vh,
        "new_flagged_news": flagged_news(news_doc, seen, now),
        "alerts": [a for a in alerts if isinstance(a, dict)],
        "pushed": [{"key": s.get("key"), "title": s.get("title"), "kind": s.get("kind")}
                   for s in sent if isinstance(s, dict)],
        "confirm": {"consecutive_alert_checks": consecutive, "required": CONFIRM_CHECKS},
        "checks": checks,
        "inputs": {
            "binance_prices": prices or None,
            "binance_error": price_err,
            "binance_fetch_failures": fails,
            "snapshot_fetched_at_utc": iso(snap_at),
            "external_generated_at_utc": external.get("generated_at_utc") if isinstance(external, dict) else None,
            "external_feeds_ok": f"{sum(1 for f in feeds.values() if isinstance(f, dict) and f.get('ok'))}/{len(feeds)}",
            "news_generated_at_utc": news_doc.get("generated_at_utc") if isinstance(news_doc, dict) else None,
            "news_feeds_ok": f"{sum(1 for f in nfeeds.values() if isinstance(f, dict) and f.get('ok'))}/{len(nfeeds)}",
        },
        "daily_run": {
            "signals_generated_at_utc": iso(sig_at),
            "age_h": _age_h(sig_at, now),
            "stale": sig_at is None or now - sig_at > timedelta(hours=DAILY_STALE_H),
        },
        "errors": errors,
    }
    try:
        write_json(p["sentinel"], doc)
    except Exception as e:  # noqa: BLE001
        print(f"[sentinel] cannot write sentinel.json: {e}", file=sys.stderr)
    return doc


def main(now=None, data_dir=None):
    try:
        doc = run(now=now, data_dir=data_dir)
        vh = doc.get("venue_health") or {}
        print(f"[sentinel] venue {vh.get('status')} | new flagged headlines "
              f"{len(doc.get('new_flagged_news') or [])} | pushed {len(doc.get('pushed') or [])}"
              f" | daily run {'STALE' if doc['daily_run']['stale'] else 'ok'}"
              f" ({doc['daily_run']['age_h']}h)")
        for n in vh.get("notes") or []:
            print(f"  - {n}")
        for e in doc.get("errors") or []:
            print(f"  ! {e}")
    except Exception as e:  # noqa: BLE001 - never fail the workflow
        print(f"[sentinel] unexpected error: {type(e).__name__}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

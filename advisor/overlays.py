"""Overlays on top of the technical engine: event gates, shadow context score,
regime flags and venue health.

Everything here is stdlib-only and defensive: a missing, empty or malformed
input file yields a safe default, and no public function raises.

Policy (ADVISOR.md and the 2026-12 audit):
- Calendar gates are deterministic risk controls. They may BLOCK new buys
  ("block_new_buys") or suppress the rating ("not_rated"); they never trigger one.
- The context score runs in SHADOW mode: it is computed, logged and displayed,
  never added to the band.
- Regime flags are DISPLAY / LOG ONLY until the ledger shows they carry skill.
- Venue health may raise an actionable alert (all user crypto sits on Binance);
  it never recommends a buy.
"""

import json
import math
import os
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

DUBAI = timezone(timedelta(hours=4))

GATES = ("block_new_buys", "not_rated", "info")
EVENT_TYPES = ("macro", "corporate_action", "offer", "venue", "geopolitical", "options_expiry")

CONTEXT_TYPES = ("scheduled_event", "structural", "corporate_action", "venue_incident",
                 "positioning", "surprise")
CONTEXT_MAX_LIFE = timedelta(days=14)
MAGNITUDE_PTS = {1: 5, 2: 10, 3: 15}
TIER_WEIGHT = {"primary": 1.0, "secondary": 0.8, "tertiary": 0.4}

# Regime thresholds (starting values from the audit; recalibrate via eval.json).
FNG_EXTREME_FEAR = 10
FNG_EUPHORIA = 80
FUNDING_HOT = 0.0005          # 0.05% per 8h
OI_D7_HOT = 20.0              # percent
DXY_D30_HOT = 2.0             # percent
VIX_HOT = 25.0
BRENT_D1_SHOCK = 5.0          # percent, absolute
INDEX_D30_DOWN = -5.0         # percent
GULF_NEWS_WINDOW_H = 48
GULF_NEWS_MIN = 2
BREADTH_LOW = 2 / 11          # <= 2 of 11 above the 50-day -> downtrend breadth
BREADTH_HIGH = 8 / 11         # >= 8 of 11 above the 50-day -> risk_on candidate

# Flags that count toward the risk_off / risk_on decision. 'capitulation' and
# 'event_window' are context: capitulation supports the signal-agnostic DCA
# (audit), event windows are already enforced by calendar gates.
CRYPTO_RISK_FLAGS = ("extreme_fear", "euphoria", "leverage_buildup", "liquidity_drain",
                     "macro_risk_off")
UAE_RISK_FLAGS = ("oil_shock", "gulf_security", "index_downtrend")

# Venue health thresholds: alert level; warn is half the distance.
PEG_ALERT = 0.01              # stablecoin outside 0.99-1.01
GAP_ALERT = 1.5               # Binance BTC vs Kraken/Coinbase, percent
CEX_D1_ALERT = -10.0          # Binance CEX assets 1-day change, percent
VENUE_NEWS_WINDOW_H = 6
VENUE_NEWS_MIN_SOURCES = 2

_MISSING = object()


# --------------------------------------------------------------------------- helpers

def load_json(path, default):
    """Parsed JSON at `path`, or `default` when missing, empty or invalid."""
    try:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
        if not txt.strip():
            return default
        return json.loads(txt)
    except Exception:  # noqa: BLE001
        return default


def _to_dt(v):
    """Aware UTC datetime from a datetime, ISO string, YYYY-MM-DD or epoch; else None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        if isinstance(v, datetime):
            return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
        if isinstance(v, (int, float)):
            if not math.isfinite(v):
                return None
            return datetime.fromtimestamp(float(v), timezone.utc)
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return None
            if s.endswith("Z") or s.endswith("z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:  # noqa: BLE001
        return None
    return None


def _now(now):
    return _to_dt(now) or datetime.now(timezone.utc)


def _num(v):
    """Finite float or None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except Exception:  # noqa: BLE001
        return None
    return f if math.isfinite(f) else None


def _iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds") if dt else None


def _signals_list(signals):
    if isinstance(signals, dict):
        signals = signals.get("signals")
    return [s for s in (signals or []) if isinstance(s, dict)] if isinstance(signals, list) else []


def _feeds(external):
    if not isinstance(external, dict):
        return {}
    feeds = external.get("feeds")
    return feeds if isinstance(feeds, dict) else {}


def _feed(external, name, field="value"):
    """A numeric field of an external feed, or None if the feed is missing or not ok."""
    f = _feeds(external).get(name)
    if not isinstance(f, dict) or f.get("ok") is False:
        return None
    return _num(f.get(field))


def _flag(fid, label, detail, kind="risk"):
    return {"id": fid, "label": label, "detail": detail, "kind": kind}


def _targets(obj):
    t = obj.get("targets") if isinstance(obj, dict) else None
    if isinstance(t, str):
        t = [t]
    if not isinstance(t, list):
        return []
    return [str(x).strip() for x in t if isinstance(x, (str, int, float)) and str(x).strip()]


def _matches(targets, sig):
    """True if a target list applies to the signal: '*', the ticker, its market
    (DFM/ADX/BINANCE), 'crypto' for crypto and 'uae' for stocks."""
    if not isinstance(sig, dict):
        return False
    tset = {t.upper() for t in targets}
    if "*" in tset:
        return True
    ticker = str(sig.get("ticker") or "").upper()
    if ticker and ticker in tset:
        return True
    market = str(sig.get("market") or "").upper()
    if market and market in tset:
        return True
    kind = str(sig.get("kind") or "").lower()
    if kind == "crypto" and "CRYPTO" in tset:
        return True
    if kind == "stock" and "UAE" in tset:
        return True
    return False


def _class_hit(targets, cls, tickers=()):
    """True if a target list touches an asset class ('crypto' or 'uae')."""
    tset = {t.upper() for t in targets}
    if "*" in tset or cls.upper() in tset:
        return True
    if cls == "uae" and ({"DFM", "ADX"} & tset):
        return True
    if cls == "crypto" and "BINANCE" in tset:
        return True
    return bool(tset & {str(t).upper() for t in tickers})


# --------------------------------------------------------------------------- calendar

GATE_ALIASES = {"venue_freeze": "block_new_buys", "block": "block_new_buys",
                "no_new_buys": "block_new_buys", "block_buys": "block_new_buys",
                "unrated": "not_rated", "pinned": "not_rated"}


def _norm_gate(g):
    """One of GATES. Missing -> 'info'. An unrecognised value fails SAFE to
    'block_new_buys': a calendar entry exists to restrict, never to allow."""
    s = str(g or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not s:
        return "info"
    if s in GATES:
        return s
    return GATE_ALIASES.get(s, "block_new_buys")


def _clean_event(e):
    if not isinstance(e, dict):
        return None
    eid = str(e.get("id") or "").strip()
    start = _to_dt(e.get("start_utc"))
    if not eid or start is None:
        return None
    out = dict(e)
    out["id"] = eid
    out["title"] = str(e.get("title") or eid)
    out["targets"] = _targets(e)
    out["gate"] = _norm_gate(e.get("gate"))
    if out["gate"] != e.get("gate"):
        out["gate_raw"] = e.get("gate")
    for k in ("window_before_h", "window_after_h"):
        v = _num(e.get(k))
        out[k] = v if v is not None and v >= 0 else 0
    end = _to_dt(e.get("end_utc"))
    out["end_utc"] = e.get("end_utc") if end is not None else None
    out["pinned_price"] = _num(e.get("pinned_price"))
    return out


def load_calendar(path):
    """Events from calendar.json (a {"events": [...]} doc or a bare list), with
    invalid entries (no id or unparseable start_utc) dropped."""
    doc = load_json(path, {})
    events = doc.get("events") if isinstance(doc, dict) else doc
    if not isinstance(events, list):
        return []
    out = []
    for e in events:
        c = _clean_event(e)
        if c is not None:
            out.append(c)
    return out


def _event_window(e):
    start = _to_dt(e.get("start_utc"))
    if start is None:
        return None, None
    end = _to_dt(e.get("end_utc")) or start
    if end < start:
        end = start
    before = _num(e.get("window_before_h")) or 0.0
    after = _num(e.get("window_after_h")) or 0.0
    return start - timedelta(hours=max(before, 0.0)), end + timedelta(hours=max(after, 0.0))


def active_events(calendar, now):
    """Events whose window [start - before_h, (end or start) + after_h] contains now."""
    now = _now(now)
    if isinstance(calendar, dict):
        calendar = calendar.get("events")
    out = []
    for e in calendar or []:
        try:
            c = _clean_event(e)
            if c is None:
                continue
            lo, hi = _event_window(c)
            if lo is not None and lo <= now <= hi:
                out.append(c)
        except Exception:  # noqa: BLE001
            continue
    return out


def event_gates(sig, calendar, now):
    """[{id, gate, title}] for every active event that targets this signal."""
    out = []
    try:
        for e in active_events(calendar, now):
            if _matches(e.get("targets") or [], sig):
                out.append({"id": e["id"], "gate": e["gate"], "title": e["title"]})
    except Exception:  # noqa: BLE001
        return out
    return out


def pinned_price(sig, calendar, now):
    """Pinned price (offer / squeeze-out price) of an active not_rated event on
    this signal, or None. Helper for the EVENT-PINNED status."""
    try:
        for e in active_events(calendar, now):
            if e.get("gate") == "not_rated" and _matches(e.get("targets") or [], sig):
                p = _num(e.get("pinned_price"))
                if p is not None:
                    return p
    except Exception:  # noqa: BLE001
        return None
    return None


# --------------------------------------------------------------------------- context (shadow)

def _is_bare_site(url):
    """True for a homepage or a bare section index (https://x.com, /news, /news/)."""
    from urllib.parse import urlparse
    try:
        u = urlparse(str(url).strip())
    except ValueError:
        return True
    if not u.scheme or not u.netloc:
        return False  # not a URL (e.g. a named document); judged elsewhere
    parts = [p for p in (u.path or "").split("/") if p]
    return len(parts) == 0 or (len(parts) == 1 and not u.query and len(parts[0]) <= 12
                               and "." not in parts[0] and not any(ch.isdigit() for ch in parts[0]))


def validate_context_item(item, now):
    """(ok, reason). Rejects price_action and unknown types, items without real
    sources, without observed_at/expires_at, living > 14 days, or expired."""
    now = _now(now)
    if not isinstance(item, dict):
        return False, "not an object"
    if not str(item.get("id") or "").strip():
        return False, "missing id"
    typ = str(item.get("type") or "").strip()
    if typ == "price_action":
        return False, "type price_action rejected"
    if typ not in CONTEXT_TYPES:
        return False, f"unknown type {typ!r}"
    srcs = item.get("sources")
    if isinstance(srcs, str):
        srcs = [srcs]
    if not isinstance(srcs, list):
        return False, "no sources"
    srcs = [s.strip() for s in srcs if isinstance(s, str) and s.strip()
            and s.strip().lower() != "advisor data"]
    if not srcs:
        return False, "no sources"
    if item.get("verified") is True and all(_is_bare_site(u) for u in srcs):
        # 'verified' must be auditable: a site homepage or section index is not a
        # citation. Keep the item, at the unverified weight.
        item["verified"] = False
        item["verified_note"] = "downgraded: sources are site homepages, not article/filing URLs"
    if not _targets(item):
        return False, "no targets"
    observed = _to_dt(item.get("observed_at"))
    if observed is None:
        return False, "missing observed_at"
    expires = _to_dt(item.get("expires_at"))
    if expires is None:
        return False, "missing expires_at"
    if expires <= observed:
        return False, "expires_at not after observed_at"
    if expires > observed + CONTEXT_MAX_LIFE:
        return False, "expires_at more than 14 days after observed_at"
    if expires <= now:
        return False, "expired"
    d = _num(item.get("direction"))
    if d is None or d not in (-1, 0, 1):
        return False, "direction must be -1, 0 or 1"
    m = _num(item.get("magnitude"))
    if m is None or m not in (1, 2, 3):
        return False, "magnitude must be 1, 2 or 3"
    c = _num(item.get("confidence"))
    if c is None or not 0 <= c <= 1:
        return False, "confidence must be 0..1"
    hl = _num(item.get("half_life_days"))
    if hl is None or hl <= 0:
        return False, "half_life_days must be > 0"
    tier = item.get("source_tier") or "tertiary"
    if tier not in TIER_WEIGHT:
        return False, f"unknown source_tier {tier!r}"
    return True, None


def load_context(path, now, max_age_h=36):
    """(items, stale, generated_at). Valid, unexpired items only. If the file is
    missing, undated or older than max_age_h, returns ([], True, generated_at) so
    the engine falls back to technicals, never to stale news."""
    try:
        now = _now(now)
        doc = load_json(path, None)
        if not isinstance(doc, dict):
            return [], True, None
        generated_at = doc.get("generated_at_utc")
        gen = _to_dt(generated_at)
        max_age = _num(max_age_h)
        if max_age is None or max_age < 0:
            max_age = 36.0
        if gen is None or now - gen > timedelta(hours=max_age):
            return [], True, generated_at if isinstance(generated_at, str) else None
        items = []
        for it in doc.get("items") or []:
            ok, _ = validate_context_item(it, now)
            if ok:
                items.append(it)
        return items, False, generated_at
    except Exception:  # noqa: BLE001
        return [], True, None


def context_score(sig, items, now, cap=15):
    """(score, ids): capped, decayed sum of matching context items (SHADOW only).

    item points = direction * {1:5, 2:10, 3:15}[magnitude] * confidence
                  * 0.5 ** (age_days / half_life_days) * (1 if verified else 0.5)
                  * {primary: 1, secondary: 0.8, tertiary: 0.4}[source_tier]
    """
    try:
        now = _now(now)
        total = 0.0
        ids = []
        for it in items or []:
            try:
                if not isinstance(it, dict) or not _matches(_targets(it), sig):
                    continue
                d = int(_num(it.get("direction")) or 0)
                pts = MAGNITUDE_PTS.get(int(_num(it.get("magnitude")) or 0))
                conf = _num(it.get("confidence"))
                hl = _num(it.get("half_life_days"))
                obs = _to_dt(it.get("observed_at"))
                if pts is None or conf is None or not hl or hl <= 0 or obs is None:
                    continue
                age_days = max((now - obs).total_seconds() / 86400.0, 0.0)
                decay = 0.5 ** (age_days / hl)
                ver = 1.0 if it.get("verified") is True else 0.5
                tier = TIER_WEIGHT.get(it.get("source_tier") or "tertiary", TIER_WEIGHT["tertiary"])
                total += d * pts * max(min(conf, 1.0), 0.0) * decay * ver * tier
                ids.append(str(it.get("id")))
            except Exception:  # noqa: BLE001
                continue
        cap = abs(int(_num(cap) or 15))
        score = int(round(total))
        return max(-cap, min(cap, score)), ids
    except Exception:  # noqa: BLE001
        return 0, []


# --------------------------------------------------------------------------- regime

def _above_50d(sig):
    """True/False/None: is the asset above its 50-day average?"""
    ts = sig.get("trend_state")
    if ts in ("above", "below"):
        return ts == "above"
    last, s50 = _num(sig.get("last")), _num(sig.get("sma50"))
    if last is None or s50 is None or s50 <= 0:
        return None
    return last > s50


def _breadth(sigs):
    vals = [_above_50d(s) for s in sigs]
    vals = [v for v in vals if v is not None]
    return sum(1 for v in vals if v), len(vals)


def _news_items(news):
    items = news.get("items") if isinstance(news, dict) else news
    return [i for i in (items or []) if isinstance(i, dict)] if isinstance(items, list) else []


def _recent_tagged(news, tag, now, hours):
    lo = now - timedelta(hours=hours)
    out = []
    for it in _news_items(news):
        tags = it.get("tags") or []
        if not isinstance(tags, list) or tag not in tags:
            continue
        pub = _to_dt(it.get("published_utc"))
        if pub is None or pub < lo or pub > now + timedelta(hours=1):
            continue
        out.append(it)
    return out


def _fmt(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def _state(flags, risk_ids, above, total, breadth_flag_id="downtrend_breadth"):
    ids = {f["id"] for f in flags}
    n_risk = sum(1 for f in flags if f["id"] in risk_ids)
    if breadth_flag_id in ids or n_risk >= 2:
        return "risk_off"
    if total and above / total >= BREADTH_HIGH - 1e-9 and n_risk == 0:
        return "risk_on"
    return "neutral"


def regime_state(signals, snapshot, external, news, calendar, now):
    """{"crypto": {state, flags, breadth}, "uae": {...}}. Flags are DISPLAY/LOG ONLY.

    crypto: risk_off if downtrend_breadth or >= 2 risk flags; risk_on if >= 8 of
    11 above the 50-day and no risk flags; else neutral. The UAE block applies
    the same rule to its own breadth and risk flags.
    """
    try:
        now = _now(now)
        sigs = _signals_list(signals)
        crypto = [s for s in sigs if s.get("kind") == "crypto"]
        uae = [s for s in sigs if s.get("kind") == "stock"]
        events = active_events(calendar if calendar is not None else [], now)

        # ---- crypto
        cf = []
        fng = _feed(external, "fng")
        funding = _feed(external, "btc_funding_okx")
        oi_d7 = _feed(external, "btc_oi_okx", "d7")
        stable_d30 = _feed(external, "stablecoin_supply_usd", "d30")
        dxy_d30 = _feed(external, "dxy", "d30")
        vix = _feed(external, "vix")
        if fng is not None and fng <= FNG_EXTREME_FEAR:
            cf.append(_flag("extreme_fear", "Extreme fear",
                            f"Fear & Greed {fng:.0f} (<= {FNG_EXTREME_FEAR})"))
        if fng is not None and fng >= FNG_EUPHORIA:
            cf.append(_flag("euphoria", "Euphoria",
                            f"Fear & Greed {fng:.0f} (>= {FNG_EUPHORIA})"))
        if fng is not None and funding is not None and fng <= FNG_EXTREME_FEAR and funding < 0:
            cf.append(_flag("capitulation", "Capitulation",
                            f"Fear & Greed {fng:.0f} with negative BTC funding "
                            f"{funding * 100:.4f}%/8h - supports the plain DCA, not a buy signal",
                            kind="context"))
        if funding is not None and oi_d7 is not None and funding > FUNDING_HOT and oi_d7 > OI_D7_HOT:
            cf.append(_flag("leverage_buildup", "Leverage build-up",
                            f"BTC funding {funding * 100:.4f}%/8h and open interest "
                            f"{oi_d7:+.1f}% over 7d"))
        if stable_d30 is not None and stable_d30 < 0:
            cf.append(_flag("liquidity_drain", "Stablecoin supply shrinking",
                            f"stablecoin supply {stable_d30:+.2f}% over 30d"))
        macro = []
        if dxy_d30 is not None and dxy_d30 > DXY_D30_HOT:
            macro.append(f"DXY {dxy_d30:+.1f}% over 30d")
        if vix is not None and vix > VIX_HOT:
            macro.append(f"VIX {vix:.1f}")
        if macro:
            cf.append(_flag("macro_risk_off", "Macro risk-off", "; ".join(macro)))
        c_above, c_total = _breadth(crypto)
        if c_total and c_above / c_total <= BREADTH_LOW + 1e-9:
            cf.append(_flag("downtrend_breadth", "Downtrend breadth",
                            f"{c_above} of {c_total} coins above their 50-day average"))
        c_tick = [s.get("ticker") for s in crypto]
        c_ev = [e for e in events if e.get("type") == "macro"
                and _class_hit(e.get("targets") or [], "crypto", c_tick)]
        if c_ev:
            cf.append(_flag("event_window", "Event window",
                            "; ".join(e["title"] for e in c_ev), kind="context"))
        c_state = _state(cf, CRYPTO_RISK_FLAGS, c_above, c_total)

        # ---- UAE
        uf = []
        brent_d1 = _feed(external, "brent", "d1")
        if brent_d1 is not None and abs(brent_d1) > BRENT_D1_SHOCK:
            uf.append(_flag("oil_shock", "Oil shock", f"Brent {brent_d1:+.1f}% in a day"))
        gulf = _recent_tagged(news, "gulf_security", now, GULF_NEWS_WINDOW_H)
        if len(gulf) >= GULF_NEWS_MIN:
            uf.append(_flag("gulf_security", "Gulf security headlines",
                            f"{len(gulf)} gulf_security headlines in {GULF_NEWS_WINDOW_H}h"))
        u_tick = [s.get("ticker") for s in uae]
        u_ev = [e for e in events if e.get("type") in ("macro", "geopolitical")
                and _class_hit(e.get("targets") or [], "uae", u_tick)]
        if u_ev:
            uf.append(_flag("event_window", "Event window",
                            "; ".join(e["title"] for e in u_ev), kind="context"))
        idx = []
        for name, label in (("dfmgi", "DFM index"), ("fadgi", "ADX index")):
            d30 = _feed(external, name, "d30")
            if d30 is not None and d30 < INDEX_D30_DOWN:
                idx.append(f"{label} {d30:+.1f}% vs 30 days ago")
        if idx:
            uf.append(_flag("index_downtrend", "Index downtrend", "; ".join(idx)))
        u_above, u_total = _breadth(uae)
        if u_total and u_above / u_total <= BREADTH_LOW + 1e-9:
            uf.append(_flag("downtrend_breadth", "Downtrend breadth",
                            f"{u_above} of {u_total} UAE names above their 50-day average"))
        u_state = _state(uf, UAE_RISK_FLAGS, u_above, u_total)

        return {
            "crypto": {"state": c_state, "flags": cf,
                       "breadth": {"above_50d": c_above, "total": c_total}},
            "uae": {"state": u_state, "flags": uf,
                    "breadth": {"above_50d": u_above, "total": u_total}},
        }
    except Exception as e:  # noqa: BLE001
        return {"crypto": {"state": "neutral", "flags": [], "error": str(e)[:200]},
                "uae": {"state": "neutral", "flags": [], "error": str(e)[:200]}}


# --------------------------------------------------------------------------- venue health

def _peg_level(x):
    """'alert' | 'warn' | None for a stablecoin price that should be 1.0."""
    if x is None:
        return None
    dev = abs(x - 1.0)
    if dev > PEG_ALERT:
        return "alert"
    if dev > PEG_ALERT / 2:
        return "warn"
    return None


def _is_binance_source(src):
    """True for the Binance (global) price feed; False for fallbacks such as
    binance_us, kraken:* or coingecko, whose price says nothing about Binance."""
    s = str(src or "").strip().lower()
    return s == "binance" or (s.startswith("binance") and not s.startswith("binance_us")
                              and not s.startswith("binanceus") and not s.startswith("binance.us"))


def venue_health(snapshot, external, prev_signals, news=_MISSING, now=None):
    """(venue_health dict, alerts list) for Binance, where all user crypto sits.

    status 'alert': USDT/USD (Kraken) or USDC/USDT (Binance) outside 0.99-1.01,
      |Binance BTC vs Kraken/Coinbase| > 1.5%, or Binance CEX assets d1 < -10%.
    status 'warn': half those thresholds, or >= 2 venue-tagged headlines from
      distinct sources in the last 6h.
    status 'unknown': no external data to check against (and nothing tripped).

    `news` defaults to data/news.json; pass None to skip the headline check.
    `prev_signals` may be the previous signals.json doc or its signals list; the
    previous venue_health status (doc form) drives the all-clear note.
    """
    out = {"status": "unknown", "usdt_usd_kraken": None, "usdc_usdt_binance": None,
           "btc_gap_pct": None, "btc_gap_basis": None, "binance_cex_assets_d1": None, "notes": []}
    alerts = []
    try:
        now = _now(now)
        if news is _MISSING:
            news = load_json(os.path.join(DATA_DIR, "news.json"), {})
        snap = snapshot if isinstance(snapshot, dict) else {}
        notes = out["notes"]
        levels = []          # (level, reason)

        usdt = _feed(external, "usdt_usd_kraken")
        out["usdt_usd_kraken"] = usdt
        lv = _peg_level(usdt)
        if lv:
            levels.append((lv, f"USDT/USD {usdt:.4f} on Kraken"))

        pegs = snap.get("pegs") if isinstance(snap.get("pegs"), dict) else {}
        usdc = _num(pegs.get("USDCUSDT"))
        out["usdc_usdt_binance"] = usdc
        lv = _peg_level(usdc)
        if lv:
            levels.append((lv, f"USDC/USDT {usdc:.4f} on Binance"))
        fdusd = _num(pegs.get("FDUSDUSDT"))
        if fdusd is not None and _peg_level(fdusd):
            notes.append(f"FDUSD/USDT {fdusd:.4f} on Binance (informational)")

        assets = snap.get("assets") if isinstance(snap.get("assets"), dict) else {}
        btc = assets.get("BTCUSDT") if isinstance(assets.get("BTCUSDT"), dict) else {}
        b_last = _num(btc.get("last"))
        b_src = str(btc.get("source") or "")
        # Prefer the Binance quote fetched at the same moment as Kraken/Coinbase
        # (fetch_external btc_usdt_binance); the snapshot's last is 30-60 s older.
        b_sync = _feed(external, "btc_usdt_binance")
        if b_sync is not None and b_sync > 0:
            b_last, b_src = b_sync, "binance"
            out["btc_gap_basis"] = "same-moment quotes"
        elif b_last is not None:
            out["btc_gap_basis"] = "snapshot last vs later quotes (timing gap possible)"
        refs = [(n, _feed(external, k)) for n, k in (("Kraken", "btc_usd_kraken"),
                                                     ("Coinbase", "btc_usd_coinbase"))]
        refs = [(n, v) for n, v in refs if v is not None and v > 0]
        if b_last is not None and b_last > 0 and refs:
            if b_src and not _is_binance_source(b_src):
                notes.append(f"BTCUSDT came from {b_src}, not Binance - venue gap not computed")
            else:
                b_usd = b_last * usdt if usdt and 0.5 < usdt < 1.5 else b_last
                gaps = [(n, (b_usd / v - 1.0) * 100.0) for n, v in refs]
                name, gap = min(gaps, key=lambda g: abs(g[1]))
                out["btc_gap_pct"] = round(gap, 3)
                if abs(gap) > GAP_ALERT:
                    levels.append(("alert", f"Binance BTC {gap:+.2f}% vs {name} (closest reference)"))
                elif abs(gap) > GAP_ALERT / 2:
                    levels.append(("warn", f"Binance BTC {gap:+.2f}% vs {name} (closest reference)"))
                if not usdt:
                    notes.append("BTC gap not adjusted for USDT/USD (Kraken USDT feed missing)")

        cex = _feed(external, "binance_cex_assets_usd", "d1")
        out["binance_cex_assets_d1"] = cex
        if cex is not None:
            if cex < CEX_D1_ALERT:
                levels.append(("alert", f"Binance CEX assets {cex:+.1f}% in a day"))
            elif cex < CEX_D1_ALERT / 2:
                levels.append(("warn", f"Binance CEX assets {cex:+.1f}% in a day"))

        venue_news = _recent_tagged(news, "venue", now, VENUE_NEWS_WINDOW_H)
        srcs = sorted({str(i.get("source") or "").strip().lower() for i in venue_news} - {""})
        if len(srcs) >= VENUE_NEWS_MIN_SOURCES:
            levels.append(("warn", f"{len(venue_news)} venue headlines from {len(srcs)} sources "
                                   f"in {VENUE_NEWS_WINDOW_H}h"))

        dh = snap.get("data_health") if isinstance(snap.get("data_health"), dict) else {}
        bh = dh.get("BTCUSDT") if isinstance(dh.get("BTCUSDT"), dict) else {}
        cf = _num(bh.get("consecutive_failures"))
        if cf is not None and cf >= 2:
            notes.append(f"Binance price fetch failed {int(cf)} runs in a row")

        if any(l == "alert" for l, _ in levels):
            status = "alert"
        elif levels:
            status = "warn"
        elif usdt is None and out["btc_gap_pct"] is None and cex is None:
            status = "unknown"
            notes.append("no external venue data (Kraken/Coinbase/DefiLlama feeds missing)")
        else:
            status = "ok"
        out["status"] = status
        for _, reason in levels:
            notes.append(reason)

        prev_status = None
        if isinstance(prev_signals, dict) and isinstance(prev_signals.get("venue_health"), dict):
            prev_status = prev_signals["venue_health"].get("status")
        if prev_status and prev_status != status and prev_status != "unknown":
            notes.append(f"status changed from {prev_status} to {status}")
        out["prev_status"] = prev_status  # notify needs 2 consecutive checks to push/clear

        reasons = "; ".join(r for _, r in levels)
        if status == "alert":
            alerts.append({"ticker": "BINANCE", "severity": "actionable", "type": "venue_health",
                           "msg": f"BINANCE venue alert: {reasons}. No new deposits to Binance "
                                  f"until this clears."})
        elif status == "warn":
            alerts.append({"ticker": "BINANCE", "severity": "info", "type": "venue_health",
                           "msg": f"BINANCE venue warning: {reasons}."})
        elif status == "ok" and prev_status in ("alert", "warn"):
            alerts.append({"ticker": "BINANCE", "severity": "info", "type": "venue_health",
                           "msg": f"BINANCE venue checks back to normal (was {prev_status})."})
        return out, alerts
    except Exception as e:  # noqa: BLE001
        out["status"] = "unknown"
        out["notes"].append(f"venue_health error: {str(e)[:200]}")
        return out, alerts

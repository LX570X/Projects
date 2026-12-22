#!/usr/bin/env python3
"""Render reports/dashboard.html from data/signals.json + data/snapshot.json.

Optionally merges data/context.json (news/catalyst notes maintained by the
advisor session). Pure stdlib; deterministic output for a given input and
clock (main(now=...) pins the clock for tests).

Optional inputs (every one may be missing or malformed; the section that uses
it is then hidden or says 'not available yet', it never breaks the page):
  data/portfolio.json   - last confirmation date + pending instruction banner
  data/external.json    - outside data (Fear & Greed, funding, DXY, ...)
  data/news.json        - latest headlines
  data/calendar.json    - event windows behind the per-asset gates
  data/eval.json        - 'does the rating work?' back-test table
  data/forecasts.jsonl  - next forecast resolution date
  data/sentinel.json    - last hourly venue check (status line + staleness note)
  signals.json keys added 2026-12 (regime, venue_health, calendar_active,
  data_health, context, forecasts and the per-signal status/gate fields).
"""
import html
import json
import math
import os
import sys
from datetime import date, datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "reports", "dashboard.html")

DUBAI = timedelta(hours=4)
RR_MIN = 1.5            # display threshold; mirrors engine.RR_MIN (buy_allowed needs R:R >= 1.5)
CONTEXT_STALE_H = 36    # context.json 'updated' older than this -> stale warning
FAIL_SHOW = 3           # data_health: list tickers with this many consecutive failures


def load(name, default=None):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return default
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001 - a bad optional file must not kill the page
        print(f"[dashboard] could not read {name}: {type(e).__name__}: {e}", file=sys.stderr)
        return default


def load_jsonl(name):
    p = os.path.join(DATA, name)
    rows = []
    if not os.path.exists(p):
        return rows
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    rows.append(r)
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard] could not read {name}: {type(e).__name__}: {e}", file=sys.stderr)
    return rows


def esc(s):
    return html.escape(str(s), quote=True)


def _d(x):
    return x if isinstance(x, dict) else {}


def _l(x):
    return x if isinstance(x, list) else []


def _num(v):
    """float(v) for real numbers (not bool / NaN / inf), else None."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def fmt(v, currency=""):
    v = _num(v)
    if v is None:
        return "—"
    a = abs(v)
    if a >= 1000:
        s = f"{v:,.0f}" if a >= 10000 else f"{v:,.1f}"
    elif a >= 10:
        s = f"{v:,.2f}"
    else:
        s = f"{v:.4g}"
    return f"{s}{' ' + esc(currency) if currency else ''}"


def fmt_int(v, signed=True):
    v = _num(v)
    if v is None:
        return "—"
    return f"{int(round(v)):+d}" if signed else f"{int(round(v))}"


def pct(v, digits=1, signed=True):
    v = _num(v)
    if v is None:
        return "—"
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def parse_iso(s):
    """Aware UTC datetime from an ISO string / epoch, or None. Naive -> UTC."""
    if s is None or isinstance(s, bool):
        return None
    if isinstance(s, (int, float)):
        if not 1e9 <= s <= 1e10:   # epoch seconds 2001..2286 only; anything else is not a time
            return None
        try:
            return datetime.fromtimestamp(float(s), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    s = str(s).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def dubai_date(s):
    """Dubai calendar date of a timestamp; a bare YYYY-MM-DD is taken as-is."""
    if isinstance(s, str) and len(s.strip()) == 10:
        try:
            return date.fromisoformat(s.strip())
        except ValueError:
            return None
    dt = parse_iso(s)
    return (dt + DUBAI).date() if dt else None


def when(dt):
    """'7 Dec 08:30 UTC' (portable: no %-d)."""
    if dt is None:
        return "—"
    return f"{dt.day} {dt.strftime('%b %H:%M')} UTC"


def ago(dt, now):
    if dt is None:
        return ""
    sec = (now - dt).total_seconds()
    fut = sec < 0
    sec = abs(sec)
    if sec < 5400:
        s = f"{max(1, int(sec // 60))} min"
    elif sec < 48 * 3600:
        s = f"{int(sec // 3600)} h"
    else:
        s = f"{int(sec // 86400)} days"
    return f"in {s}" if fut else f"{s} ago"


def json_script(obj):
    """JSON safe to embed inside <script> (no '</script>' breakout)."""
    return json.dumps(obj).replace("</", "<\\/").replace("<!--", "<\\!--")


def safe_link(url):
    u = str(url or "").strip()
    return u if u.lower().startswith(("https://", "http://")) else ""


def _safe(label, fn, *args, **kw):
    """Render an optional section; on any error log it and hide the section."""
    try:
        return fn(*args, **kw) or ""
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard] section '{label}' skipped: {type(e).__name__}: {e}", file=sys.stderr)
        return ""


def spark_svg(closes, up):
    pts = [c for c in (_num(x) for x in closes[-60:]) if c is not None]
    if len(pts) < 2:
        return ""
    lo, hi = min(pts), max(pts)
    rng = (hi - lo) or 1.0
    w, h, pad = 120, 32, 3
    step = (w - 2 * pad) / (len(pts) - 1)
    xy = [(pad + i * step, h - pad - (p - lo) / rng * (h - 2 * pad)) for i, p in enumerate(pts)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    area = f"{pad},{h - pad} " + line + f" {xy[-1][0]:.1f},{h - pad}"
    cls = "spark-up" if up else "spark-down"
    ex, ey = xy[-1]
    return (f'<svg class="spark {cls}" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="60-day price trend"><title>60-day trend</title>'
            f'<polygon class="spark-area" points="{area}"></polygon>'
            f'<polyline class="spark-line" points="{line}" fill="none"></polyline>'
            f'<circle class="spark-end" cx="{ex:.1f}" cy="{ey:.1f}" r="2.5"></circle></svg>')


SIGNAL_CLASS = {"STRONG BUY": "chip-buy chip-strong", "BUY": "chip-buy",
                "HOLD": "chip-hold", "SELL": "chip-sell", "STRONG SELL": "chip-sell chip-strong",
                "INSUFFICIENT DATA": "chip-hold", "STALE DATA": "chip-warn",
                "EVENT-PINNED": "chip-pin"}
CHIP_TEXT = {"INSUFFICIENT DATA": "NOT RATED"}   # signals table only; the reason goes on the sub-line
BAND_ORDER = ("STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL")
GATE_LABEL = {"block_new_buys": ("new buys paused", "chip-warn"),
              "not_rated": ("not rated", "chip-pin"),
              "info": ("info", "chip-hold")}
MARKET_LABEL = {"crypto": "Crypto", "DFM": "DFM (Dubai)", "ADX": "ADX (Abu Dhabi)"}


def market_key(s):
    """eval.json MARKET for a signal: crypto / DFM / ADX."""
    if s.get("kind") == "crypto":
        return "crypto"
    return str(s.get("market") or "").upper() or None


def is_unvalidated(s, verdicts):
    """True unless eval.json shows 'positive spread' for the asset's market
    (ADVISOR.md: ratings are UNVALIDATED until then, eval.json missing included)."""
    return _d(verdicts).get(market_key(s)) != "positive spread"


def buy_block_reason(s):
    """Why a BUY-band asset is not a buy right now (engine buy_allowed=False)."""
    gates = [g for g in _l(s.get("gates")) if isinstance(g, dict)
             and g.get("gate") in ("block_new_buys", "not_rated")]
    if gates:
        return "new buys paused: " + "; ".join(str(g.get("title") or g.get("id")) for g in gates)
    rr = _num(s.get("rr"))
    if rr is not None and rr < RR_MIN:
        return f"reward/risk {rr:.1f} is below {RR_MIN:g}"
    if s.get("status") not in (None, "RATED"):
        return f"status {s.get('status')}"
    return "entry rules not met"


# ----------------------------------------------------------------- signals table

def row(s, bars_by_ticker, ext=False, unit=True):
    chg = _num(s.get("change24h_pct"))
    chg_html = "—" if chg is None else f'<span class="{"delta-up" if chg >= 0 else "delta-down"}">{chg:+.1f}%</span>'
    trend = "—"
    last, sma50 = _num(s.get("last")), _num(s.get("sma50"))
    if sma50 is not None and last is not None:
        above = last > sma50
        trend = f'<span class="{"delta-up" if above else "delta-down"}">{"above" if above else "below"} 50d</span>'
    closes = bars_by_ticker.get(s.get("ticker"), [])
    up = len(closes) >= 2 and closes[-1] >= closes[0]
    sig = str(s.get("signal") or "—")
    tip = "; ".join(str(r) for r in _l(s.get("reasons")))
    if s.get("bar_date"):
        tip = f"Rated on the completed {s['bar_date']} bar. " + tip
    reasons = esc(tip)
    rsi = s.get("rsi")
    asset = (f'<td class="asset"><strong>{esc(s.get("ticker", ""))}</strong>'
             f'<span class="asset-name">{esc(s.get("name") or "")}</span></td>')
    unit_html = f'<span class="unit">{esc(s.get("currency") or "")}</span>' if unit else ""
    price = f'<td class="num">{fmt(s.get("last"))}{unit_html}</td>'
    stop_t = f'<td class="num">{fmt(s.get("stop_suggest"))}</td>\n<td class="num">{fmt(s.get("target1"))}</td>'
    if not ext:
        return f"""<tr title="{reasons}">
{asset}
<td><span class="chip {SIGNAL_CLASS.get(sig, 'chip-hold')}">{esc(sig)}</span></td>
{price}
<td class="num">{chg_html}</td>
<td class="num hide-sm spark-cell">{spark_svg(closes, up)}</td>
<td class="num hide-sm">{esc(rsi) if rsi is not None else '—'}</td>
<td class="hide-sm">{trend}</td>
<td class="num hide-sm">{fmt_int(s.get('score'))}</td>
{stop_t}
</tr>"""

    status = s.get("status")
    pinned = status == "EVENT-PINNED"
    rated = status in (None, "RATED")
    subs = []
    if pinned:
        pp = _num(s.get("pinned_price"))
        subs.append(f"pinned at {fmt(pp, s.get('currency') or '')}" if pp is not None else "pinned by event")
    elif sig == "INSUFFICIENT DATA":
        subs.append("insufficient data")
    elif status and not rated and status != sig:
        subs.append(esc(status.lower()))
    live = s.get("signal_live")
    if live and live != sig:
        subs.append(f'<span class="live-hint" title="Provisional reading on the unfinished bar">live: {esc(live)}</span>')
    bs = _num(s.get("band_sessions"))
    bs_html = ""
    if bs is not None and rated:
        n = int(bs)
        bs_html = f"{n} session{'s' if n != 1 else ''} in band"
    badge = ""
    hint = s.get("entry_hint")
    nominal = s.get("rr_basis") == "atr_cap" or str(hint or "").startswith("extended")
    if s.get("buy_allowed") is True and nominal:
        why_nom = ("reward/risk is nominal: no real resistance level within reach, so target 1 is just the 3xATR cap"
                   if s.get("rr_basis") == "atr_cap" else "price is extended - better entry on a pullback")
        badge = (f'<span class="chip chip-sm chip-hold" title="Entry rules pass, but {esc(why_nom)}">'
                 f'buy ok · wait</span> ')
    elif s.get("buy_allowed") is True:
        badge = '<span class="chip chip-sm chip-buy" title="All entry rules met">buy ok</span> '
    elif sig in ("BUY", "STRONG BUY") and s.get("buy_allowed") is False:
        badge = (f'<span class="chip chip-sm chip-warn" title="{esc(buy_block_reason(s))}">'
                 f'buy paused</span> ')
    sub_html = f'<span class="sub">{badge}{" · ".join(subs)}</span>' if subs or badge else ""
    if bs_html:  # least important: own line, hidden on phones
        sub_html += f'<span class="sub hide-sm">{bs_html}</span>'

    hint = s.get("entry_hint")
    hint_html = f'<span class="sub hint">{esc(hint)}</span>' if hint and hint != "neutral" else ""
    rr = _num(s.get("rr"))
    rr_html = "—" if rr is None else (
        f'<span class="{"rr-low" if rr < RR_MIN else ""}" title="reward to target 1 / risk to stop">{rr:.1f}</span>')
    ctx_v = _num(s.get("score_ctx"))
    ctx_ids = [str(i) for i in _l(s.get("ctx_items"))]
    if ctx_v is None or (ctx_v == 0 and not ctx_ids):
        ctx_html = '<span class="muted">—</span>'
    else:
        ctx_html = (f'<span class="shadow" title="news view (not used in rating): {esc(", ".join(ctx_ids))}">'
                    f'{fmt_int(ctx_v)}</span>')
    score_html = fmt_int(s.get("score")) if rated else '<span class="muted">—</span>'
    if pinned:
        stop_t = (f'<td class="num pin-cell" colspan="2">not rated · offer '
                  f'{fmt(s.get("pinned_price"))}</td>')
    return f"""<tr title="{reasons}">
{asset}
<td><span class="chip {SIGNAL_CLASS.get(sig, 'chip-hold')}">{esc(CHIP_TEXT.get(sig, sig))}</span>{sub_html}</td>
{price}
<td class="num">{chg_html}</td>
<td class="num hide-sm spark-cell">{spark_svg(closes, up)}</td>
<td class="num hide-sm">{esc(rsi) if rsi is not None else '—'}</td>
<td class="hide-sm">{trend}{hint_html}</td>
<td class="num hide-sm">{score_html}</td>
<td class="num hide-sm">{rr_html}</td>
<td class="num hide-sm">{ctx_html}</td>
{stop_t}
</tr>"""


def idea_card(s, note=None, unvalidated=False):
    buy = "BUY" in s["signal"]
    blocked = buy and s.get("buy_allowed") is False
    if blocked:
        sizing = (f'<p class="idea-note gate-note"><strong>Not a buy today</strong> — '
                  f'{esc(buy_block_reason(s))}. No sizing shown.</p>')
    elif buy:
        sizing = f'<div class="sizing" data-ticker="{esc(s["ticker"])}"></div>'
    else:
        sizing = '<p class="idea-note">Not a new position — if you hold it, consider reducing or exiting.</p>'
    unv = (' <span class="chip chip-sm chip-warn" title="The back-test shows no positive spread for this '
           'market yet: treat as a research candidate, not an instruction">unvalidated</span>'
           if unvalidated else "")
    return f"""<div class="idea" data-ticker="{esc(s['ticker'])}">
<div class="idea-head"><span class="chip {SIGNAL_CLASS.get(s['signal'], 'chip-hold')}">{esc(s['signal'])}</span>
<strong>{esc(s['ticker'])}</strong><span class="asset-name">{esc(s.get('name') or '')} · {esc(s.get('market') or '')}</span>{unv}</div>
<p class="idea-why">{esc('; '.join(str(r) for r in _l(s.get('reasons'))[:3]))}.</p>
{f'<p class="idea-note">{esc(note)}</p>' if note else ''}
<div class="levels">
<div><span class="lvl-label">{'Entry zone' if buy else 'Exit / avoid at'}</span><span class="lvl-val">{fmt(s.get('last'), s.get('currency') or '')}</span></div>
<div><span class="lvl-label">Stop</span><span class="lvl-val">{fmt(s.get('stop_suggest'))}</span></div>
<div><span class="lvl-label">Target 1</span><span class="lvl-val">{fmt(s.get('target1'))}</span></div>
<div><span class="lvl-label">Target 2</span><span class="lvl-val">{fmt(s.get('target2'))}</span></div>
</div>
{sizing}</div>"""


# ----------------------------------------------------------------- banners

def confirm_banner(book, now):
    """'Days since you last confirmed your holdings' + pending instruction."""
    book = _d(book)
    if not book:
        return ""
    dubai_today = (now + DUBAI).date()
    cands = []
    fill = _d(_d(book.get("cash")).get("fill"))
    d = dubai_date(fill.get("as_of"))
    if d:
        cands.append((d, "cash balance"))
    instructions = [i for i in _l(book.get("instructions")) if isinstance(i, dict)]
    for ins in instructions:
        d = dubai_date(ins.get("confirmed_at"))
        if d:
            cands.append((d, "instruction " + str(ins.get("id") or "")))
    parts = []
    if cands:
        last, what = max(cands, key=lambda c: c[0])
        days = max(0, (dubai_today - last).days)
        cls = "banner-crit" if days > 30 else ("banner-warn" if days > 7 else "")
        parts.append(f"""<div class="banner {cls}" role="status">
<span class="big">{days} day{'s' if days != 1 else ''}</span>
<span>since you last confirmed your holdings (last confirmation {esc(last.isoformat())}, {esc(what.strip())}).
<span class="muted">To reset this, reply with your current balances from Binance Wallet &gt; Overview.</span></span>
</div>""")
    else:
        parts.append('<div class="banner banner-warn" role="status"><span>No confirmed holdings on record yet — '
                     'reply with your current balances so the advisor works from real numbers.</span></div>')

    pend = []
    for ins in instructions:
        if ins.get("confirmed_at") or ins.get("requires_action") is False:
            continue
        pend.append((str(ins.get("issued_at") or ""), ins))
    act = _d(book.get("last_action"))
    if act.get("action") or act.get("end_state"):
        status = str(act.get("execution") or "")
        is_pending = "PENDING" in status.upper() or not status
        label = "Pending instruction" if is_pending else "Last instruction"
        parts.append(f"""<div class="banner {'banner-warn' if is_pending else ''}" role="status">
<span class="chip {'chip-warn' if is_pending else 'chip-hold'}">{esc(label)}</span>
<span><strong>{esc(act.get('action') or act.get('ticker') or '')}</strong>{(' · issued ' + esc(act['date'])) if act.get('date') else ''}{(' — ' + esc(status)) if status else ''}</span>
</div>""")
    elif pend:
        pend.sort(key=lambda p: p[0], reverse=True)
        ins = pend[0][1]
        parts.append(f"""<div class="banner banner-warn" role="status">
<span class="chip chip-warn">Pending instruction</span>
<span><strong>{esc(ins.get('end_state') or ins.get('id') or '')}</strong>{(' · issued ' + esc(ins['issued_at'])) if ins.get('issued_at') else ''}</span>
</div>""")
    return "\n".join(parts)


def context_age_h(ctx, now):
    dt = parse_iso(_d(ctx).get("updated"))
    if dt is None:
        return None, None
    return (now - dt).total_seconds() / 3600.0, dt


def stale_banner(ctx, now):
    age, dt = context_age_h(ctx, now)
    if age is None or age <= CONTEXT_STALE_H:
        return ""
    return (f'<div class="banner banner-crit" role="alert"><span class="chip chip-sell chip-strong">Stale news</span>'
            f'<span>News context was last updated {esc(ago(dt, now))} ({esc(when(dt))}). Catalysts, notes and '
            f'venue checks written by the daily session may be out of date.</span></div>')


# ----------------------------------------------------------------- market regime

STATE_CHIP = {"risk_on": ("Risk-on", "chip-buy"), "neutral": ("Neutral", "chip-hold"),
              "risk_off": ("Risk-off", "chip-sell")}

# (feed, label, change mode, horizons). mode: pct | bp | pts | None (no arrows)
EXT_ROWS = (
    ("fng", "Fear &amp; Greed", "pts", ("d1", "d7")),
    ("btc_funding_okx", "BTC funding (OKX)", None, ()),
    ("stablecoin_supply_usd", "Stablecoin supply", "pct", ("d7", "d30")),
    ("btc_etf_flow_usd_m", "BTC ETF net flow (day)", None, ()),
    ("dxy", "US dollar index (DXY)", "pct", ("d1", "d7")),
    ("us10y", "US 10-year yield", "bp", ("d1", "d7")),
    ("vix", "VIX (US volatility)", "pct", ("d1", "d7")),
    ("brent", "Brent oil", "pct", ("d1", "d7")),
    ("dfmgi", "DFM index", "pct", ("d1", "d7")),
    ("fadgi", "ADX index (FADGI)", "pct", ("d1", "d7")),
)


def big_usd(v):
    a = abs(v)
    if a >= 1e12:
        s = f"${a / 1e12:.2f}T"
    elif a >= 1e9:
        s = f"${a / 1e9:.1f}B"
    elif a >= 1e6:
        s = f"${a / 1e6:.1f}M"
    else:
        s = f"${a:,.0f}"
    return ("−" if v < 0 else "") + s


def ext_value(name, f):
    v = _num(f.get("value"))
    if v is None:
        return None
    if name == "fng":
        lab = f.get("label")
        return f"{v:.0f}" + (f' <span class="muted">{esc(lab)}</span>' if lab else "")
    if name in ("btc_funding_okx", "eth_funding_okx"):
        cls = "delta-up" if v > 0 else ("delta-down" if v < 0 else "")
        return f'<span class="{cls}">{v * 100:+.4f}%</span> <span class="muted">/8h</span>'
    if name in ("stablecoin_supply_usd", "binance_cex_assets_usd"):
        return big_usd(v)
    if name == "btc_etf_flow_usd_m":
        cls = "delta-up" if v > 0 else ("delta-down" if v < 0 else "")
        sign = "+" if v > 0 else ("−" if v < 0 else "")
        return f'<span class="{cls}">{sign}${abs(v):,.1f}M</span>'
    if name in ("us10y", "real_yield_10y", "btc_dominance"):
        return f"{v:.2f}%"
    if name == "brent":
        return f"${v:,.2f}" + (' <span class="muted">last settle</span>' if f.get("basis") else "")
    return fmt(v)


def ext_change(v, d, mode, label):
    """Arrow chip for a d1/d7/d30 percent change; bp / pts converted from value."""
    d = _num(d)
    if d is None or mode is None:
        return ""
    if mode in ("bp", "pts") and v is not None and d > -100:
        prev = v / (1 + d / 100.0)
        delta = (v - prev) * (100.0 if mode == "bp" else 1.0)
        mag, unit, flat = abs(delta), (" bp" if mode == "bp" else " pts"), 0.5
        txt = f"{mag:.0f}{unit}"
        val = delta
    else:
        val, flat = d, 0.05
        txt = f"{abs(d):.1f}%"
    arrow = "▲" if val > flat else ("▼" if val < -flat else "→")
    return f'<span class="chg" title="change over {esc(label)}">{arrow} {txt} <small>{esc(label)}</small></span>'


def outside_data(external, now):
    ext = _d(external)
    feeds = _d(ext.get("feeds"))
    if not feeds:
        return ('<h4>Outside data</h4><p class="na">Outside data not available yet '
                '(external.json has not been written).</p>')
    rows = []
    for name, label, mode, hz in EXT_ROWS:
        f = _d(feeds.get(name))
        asof = parse_iso(f.get("asof"))
        asof_html = (f'<span class="sub">as of {esc(when(asof))}</span>'
                     if asof and f.get("ok") is not False else "")
        if not f:
            val, chg = '<span class="na">not available yet</span>', ""
        elif f.get("ok") is False:
            err = f.get("error") or "feed failed"
            val, chg = f'<span class="na" title="{esc(err)}">unavailable</span>', ""
        else:
            val = ext_value(name, f)
            if val is None:
                val, chg = '<span class="na">—</span>', ""
            else:
                v = _num(f.get("value"))
                chg = "".join(ext_change(v, f.get(h), mode, h.replace("d", "") + "d") for h in hz)
        # changes sit in their own column on desktop and under the value on phones
        chg_sm = f'<span class="sub show-sm">{chg}</span>' if chg else ""
        rows.append(f'<tr><td>{label}{asof_html}</td><td class="num">{val}{chg_sm}</td>'
                    f'<td class="num chg-cell hide-sm">{chg or ""}</td></tr>')
    gen = parse_iso(ext.get("generated_at_utc"))
    n_ok = sum(1 for f in feeds.values() if isinstance(f, dict) and f.get("ok") is not False)
    foot = (f'<p class="ctx-updated">Fetched {esc(when(gen))} ({esc(ago(gen, now))}) · {n_ok} of {len(feeds)} '
            f'feeds OK. Arrows show the change over 1, 7 or 30 days.</p>') if gen else ""
    return (f'<h4>Outside data</h4><div class="table-wrap flat"><table class="mini ext">'
            f'<tbody>{"".join(rows)}</tbody></table></div>{foot}')


def regime_card(sig, external, now):
    regime = _d(sig.get("regime"))
    if not regime and not _d(external).get("feeds"):
        return ""
    blocks = []
    for key, label in (("crypto", "Crypto"), ("uae", "UAE stocks")):
        r = _d(regime.get(key))
        if not r:
            continue
        lab, chip = STATE_CHIP.get(r.get("state"), (str(r.get("state") or "unknown"), "chip-hold"))
        br = _d(r.get("breadth"))
        br_html = ""
        if _num(br.get("total")):
            br_html = (f'<span class="muted">{fmt_int(br.get("above_50d"), False)} of '
                       f'{fmt_int(br.get("total"), False)} above their 50-day average</span>')
        flags = []
        for fl in _l(r.get("flags")):
            if not isinstance(fl, dict):
                continue
            kind = fl.get("kind")
            fcls = "chip-warn" if kind == "risk" else "chip-hold"
            flags.append(f'<li><span class="chip chip-sm {fcls}">{esc(fl.get("label") or fl.get("id") or "")}</span> '
                         f'{esc(fl.get("detail") or "")}</li>')
        flags_html = f'<ul class="flags">{"".join(flags)}</ul>' if flags else '<p class="muted small">No flags.</p>'
        blocks.append(f'<div class="regime-mkt"><div class="regime-head"><strong>{esc(label)}</strong> '
                      f'<span class="chip {chip}">{esc(lab)}</span> {br_html}</div>{flags_html}</div>')
    states = ("".join(blocks) if blocks else
              '<p class="na">Regime not available yet (signals.json has no regime block).</p>')
    return f"""<div class="card">
<h3>Market regime</h3>
<p class="card-sub">Background conditions. Flags are for context only; they do not change any rating.</p>
<div class="split"><div>{states}</div><div>{outside_data(external, now)}</div></div>
</div>"""


# ----------------------------------------------------------------- venue health

VENUE_STATUS = {"ok": ("OK", "chip-buy", ""), "warn": ("WARNING", "chip-warn", "card-warn"),
                "alert": ("ALERT", "chip-sell chip-strong", "card-alert"),
                "unknown": ("UNKNOWN", "chip-hold", "")}


def venue_card(sig, sentinel=None, now=None):
    if "venue_health" not in sig:
        return ""
    vh = _d(sig.get("venue_health"))
    status = str(vh.get("status") or "unknown")
    lab, chip, ccls = VENUE_STATUS.get(status, (status.upper(), "chip-hold", ""))

    def peg(v):
        v = _num(v)
        if v is None:
            return '<span class="na">—</span>'
        off = (v - 1.0) * 100
        cls = "delta-down" if abs(off) >= 0.5 else ""
        return f'{v:.4f} <span class="sub {cls}">{off:+.2f}% from 1.00</span>'

    gap = _num(vh.get("btc_gap_pct"))
    cex = _num(vh.get("binance_cex_assets_d1"))
    rows = [("USDT on Kraken (USD)", peg(vh.get("usdt_usd_kraken"))),
            ("USDC/USDT on Binance", peg(vh.get("usdc_usdt_binance"))),
            ("BTC price, Binance vs other exchanges",
             '<span class="na">—</span>' if gap is None else
             f'<span class="{"delta-down" if abs(gap) >= 1 else ""}">{gap:+.2f}%</span>'),
            ("Binance reserves, 1 day",
             '<span class="na">—</span>' if cex is None else
             f'<span class="{"delta-down" if cex <= -5 else ""}">{cex:+.1f}%</span>')]
    dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    notes = [str(n) for n in _l(vh.get("notes")) if n]
    notes_html = (f'<ul class="flags">{"".join(f"<li>{esc(n)}</li>" for n in notes[:6])}</ul>' if notes else "")
    msg = {"ok": "Nothing unusual: your USDT on Binance looks normal.",
           "warn": "Something is slightly off — keep an eye on it, no action yet.",
           "alert": "Venue risk flagged: no new deposits to Binance until this clears.",
           "unknown": "Could not check (outside data missing) — not the same as OK."}.get(status, "")
    # the hourly sentinel (advisor/sentinel.py) may have checked after this build's signals
    sen_html = ""
    sen = _d(sentinel)
    s_at, g_at = parse_iso(sen.get("generated_at_utc")), parse_iso(sig.get("generated_at_utc"))
    s_vh = _d(sen.get("venue_health"))
    if s_at and s_vh.get("status") and (g_at is None or s_at > g_at) and now is not None:
        s_lab, s_chip, _ = VENUE_STATUS.get(str(s_vh["status"]), (str(s_vh["status"]).upper(), "chip-hold", ""))
        sen_html = (f'<p class="ctx-updated">Hourly check {esc(ago(s_at, now))}: '
                    f'<span class="chip chip-sm {s_chip}">{esc(s_lab)}</span></p>')
    return f"""<div class="card {ccls}">
<h3>Venue &amp; USDT health <span class="chip {chip}">{esc(lab)}</span></h3>
<p class="card-sub">{esc(msg)}</p>
<dl class="kv">{dl}</dl>
{notes_html}
{sen_html}
</div>"""


# ----------------------------------------------------------------- event gates

def targets_text(targets):
    t = [str(x) for x in _l(targets)]
    if not t or "*" in t:
        return "all assets"
    names = {"crypto": "all crypto", "uae": "all UAE stocks"}
    return ", ".join(names.get(x, x) for x in t)


def gates_card(sig, signals, calendar, now):
    has_any = "calendar_active" in sig or any("gates" in s for s in signals)
    if not has_any:
        return ""
    cal = {e.get("id"): e for e in _l(_d(calendar).get("events")) if isinstance(e, dict) and e.get("id")}
    active = [e for e in _l(sig.get("calendar_active")) if isinstance(e, dict)]
    affected = {}
    titles = {}
    for s in signals:
        for g in _l(s.get("gates")):
            if isinstance(g, dict) and g.get("id"):
                affected.setdefault(g["id"], []).append(s.get("ticker"))
                titles.setdefault(g["id"], (g.get("title"), g.get("gate")))
    ids = [e.get("id") for e in active]
    for gid, (title, gate) in titles.items():  # gates on assets not listed as active (e.g. watchlist offer)
        if gid not in ids:
            active.append({"id": gid, "title": title, "gate": gate, "targets": affected.get(gid)})
            ids.append(gid)
    items = []
    n_sig = len(signals)
    for e in active:
        gid = e.get("id")
        lab, chip = GATE_LABEL.get(e.get("gate"), (str(e.get("gate") or "info"), "chip-hold"))
        hit = [t for t in affected.get(gid, []) if t]
        if hit and len(hit) >= n_sig:
            scope = f"all {len(hit)} assets"
        elif len(hit) > 8:
            scope = f"{len(hit)} of {n_sig} assets"
        elif hit:
            scope = ", ".join(hit)
        else:
            scope = targets_text(e.get("targets"))
        timing = ""
        ce = _d(cal.get(gid))
        st, en = parse_iso(ce.get("start_utc")), parse_iso(ce.get("end_utc"))
        if st:
            after = _num(ce.get("window_after_h")) or 0
            lift = (en or st) + timedelta(hours=after)
            ev = f"event {when(st)}" if not en else f"{when(st)} → {when(en)}"
            timing = f'<span class="sub">{esc(ev)} · gate lifts {esc(when(lift))} ({esc(ago(lift, now))})</span>'
        items.append(f'<li><span class="chip chip-sm {chip}">{esc(lab)}</span> <strong>{esc(e.get("title") or gid)}</strong>'
                     f' <span class="muted">— {esc(scope)}</span>{timing}</li>')
    pinned = [s for s in signals if s.get("status") == "EVENT-PINNED" or s.get("signal") == "EVENT-PINNED"]
    pin_rows = []
    for s in pinned:
        pp, last = _num(s.get("pinned_price")), _num(s.get("last"))
        to = f' <span class="muted">({(pp / last - 1) * 100:+.1f}% to offer)</span>' if pp and last else ""
        pin_rows.append(f'<li><strong>{esc(s.get("ticker"))}</strong> pinned at '
                        f'<strong>{fmt(pp, s.get("currency") or "") if pp is not None else "the event price"}</strong>'
                        f' · last {fmt(last)}{to}</li>')
    body = (f'<ul class="flags">{"".join(items)}</ul>' if items else
            '<p class="muted small">No event gates active — nothing on the calendar is pausing buys.</p>')
    pin_html = (f'<h4>Event-pinned (not rated)</h4><p class="card-sub">The offer or squeeze-out price sets '
                f'these prices, not the chart, so they get no rating, stop or target.</p>'
                f'<ul class="flags">{"".join(pin_rows)}</ul>') if pin_rows else ""
    return f"""<div class="card">
<h3>Event gates</h3>
<p class="card-sub">Scheduled events can pause new buys; they never trigger one.</p>
{body}
{pin_html}
</div>"""


# ----------------------------------------------------------------- headlines

def headlines_section(news, now):
    news = _d(news)
    if not news:
        return ""
    items = [i for i in _l(news.get("items")) if isinstance(i, dict) and i.get("title")]
    items.sort(key=lambda i: parse_iso(i.get("published_utc")) or parse_iso(i.get("first_seen_utc"))
               or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    lis = []
    for it in items[:10]:
        link = safe_link(it.get("link"))
        title = esc(it.get("title"))
        head = (f'<a href="{esc(link)}" target="_blank" rel="noopener noreferrer">{title}</a>'
                if link else f"<strong>{title}</strong>")
        tier = str(it.get("source_tier") or "")
        tier_html = f'<span class="tier tier-{esc(tier)}">{esc(tier)}</span>' if tier else ""
        pub = parse_iso(it.get("published_utc")) or parse_iso(it.get("first_seen_utc"))
        meta = " · ".join(x for x in (esc(it.get("source") or ""), esc(ago(pub, now)) if pub else "") if x)
        chips = [f'<span class="tag">{esc(str(t).replace("_", " "))}</span>' for t in _l(it.get("tags"))]
        chips += [f'<span class="tag tag-ticker">{esc(t)}</span>' for t in _l(it.get("tickers"))]
        tags_html = f'<span class="tags">{"".join(chips)}</span>' if chips else ""
        lis.append(f'<li>{head}<span class="meta">{tier_html} {meta}</span>{tags_html}</li>')
    feeds = _d(news.get("feeds"))
    bad = [(k, _d(v).get("error")) for k, v in feeds.items() if _d(v).get("ok") is False]
    gen = parse_iso(news.get("generated_at_utc"))
    status = ""
    if feeds:
        status = f"{len(feeds) - len(bad)} of {len(feeds)} news feeds OK"
        if bad:
            status += " · failing: " + ", ".join(esc(k) for k, _ in bad[:6])
    if gen:
        status = (status + " · " if status else "") + f"checked {esc(ago(gen, now))}"
    body = (f'<ul class="news">{"".join(lis)}</ul>' if lis else
            '<p class="na">No headlines in the last 7 days.</p>')
    return f"""<section>
<p class="eyebrow">Latest headlines</p>
<p class="section-sub">Primary = the exchange or issuer itself; secondary = crypto press; tertiary = news searches.
Headlines can pause new buys (venue trouble, de-pegs, offers) but never trigger one.</p>
{body}
{f'<p class="ctx-updated">{status}</p>' if status else ''}
</section>"""


# ----------------------------------------------------------------- does the rating work?

NOTE_MAX_AGE_DAYS = 14  # older asset notes are not shown on the idea cards

VERDICT_CHIP = {"positive spread": "chip-buy", "no evidence of edge": "chip-warn",
                "timing only": "chip-warn", "insufficient data": "chip-hold"}


def eval_section(ev):
    ev = _d(ev)
    by_band = _d(ev.get("by_band"))
    verdict = _d(ev.get("verdict"))
    if not by_band and not verdict:
        return ""
    base = _d(ev.get("base"))
    flips = _d(ev.get("flips_per_30d"))
    ic = _d(ev.get("ic"))

    def cells(r):
        r = _d(r)
        m7, m30 = _num(r.get("mean_fwd7")), _num(r.get("mean_fwd30"))
        h7, h30 = _num(r.get("hit7")), _num(r.get("hit30"))

        def mcls(m):
            return "" if m is None else ("delta-up" if m >= 0 else "delta-down")
        return (f'<td class="num {mcls(m7)}">{pct(m7)}</td><td class="num">{pct(h7 * 100 if h7 is not None else None, 0, False)}</td>'
                f'<td class="num {mcls(m30)} hide-xs">{pct(m30)}</td>'
                f'<td class="num hide-xs">{pct(h30 * 100 if h30 is not None else None, 0, False)}</td>')

    blocks = []
    for m in ("crypto", "DFM", "ADX"):
        bands = _d(by_band.get(m))
        v = verdict.get(m) if isinstance(verdict.get(m), str) else None
        if not bands and not v:
            continue
        rows = []
        for b in BAND_ORDER:
            r = _d(bands.get(b))
            if not r:
                continue
            n, nd = _num(r.get("n")), _num(r.get("n_days"))
            n_html = fmt_int(n, False) + (f' <span class="muted">/{fmt_int(nd, False)}d</span>' if nd is not None else "")
            rows.append(f'<tr><td><span class="chip chip-sm {SIGNAL_CLASS.get(b, "chip-hold")}">{esc(b)}</span></td>'
                        f'<td class="num hide-xs">{n_html}</td>{cells(r)}</tr>')
        b0 = _d(base.get(m))
        if b0:
            rows.append(f'<tr class="base-row"><td>All rated (base)</td><td class="num hide-xs">'
                        f'{fmt_int(b0.get("n"), False)}</td>{cells(b0)}</tr>')
        vchip = VERDICT_CHIP.get(v, "chip-hold")
        unv = "" if v == "positive spread" else ' <span class="chip chip-sm chip-warn">unvalidated</span>'
        fl = _num(flips.get(m))
        icm = _d(ic.get(m))
        ic7 = _num(icm.get("ic7"))
        foot = []
        if fl is not None:
            foot.append(f"rating changes per 30 days: {fl:.1f}")
        if ic7 is not None:
            foot.append(f"rank IC (7d): {ic7:+.3f} over {fmt_int(icm.get('n_dates'), False)} dates")
        table = (f'<div class="table-wrap flat"><table class="mini eval"><thead><tr><th>Band</th>'
                 f'<th class="num hide-xs">n</th><th class="num">avg 7d</th><th class="num">up 7d</th>'
                 f'<th class="num hide-xs">avg 30d</th><th class="num hide-xs">up 30d</th></tr></thead>'
                 f'<tbody>{"".join(rows)}</tbody></table></div>') if rows else '<p class="na">No rated rows yet.</p>'
        blocks.append(f"""<div class="card">
<h3>{esc(MARKET_LABEL.get(m, m))} <span class="chip {vchip}">{esc(v or 'not evaluated')}</span>{unv}</h3>
{table}
{f'<p class="ctx-updated">{esc(" · ".join(foot))}</p>' if foot else ''}
</div>""")
    if not blocks:
        return ""
    win = _d(ev.get("window"))
    win_txt = (f"Window {esc(win.get('start'))} to {esc(win.get('end'))}. " if win.get("start") else "")
    gen = parse_iso(ev.get("generated_at_utc"))
    notes = [str(n) for n in _l(ev.get("notes")) if n]
    notes_html = (f'<details class="notes"><summary>Method notes</summary><ul>'
                  f'{"".join(f"<li>{esc(n)}</li>" for n in notes)}</ul></details>') if notes else ""
    return f"""<section id="eval">
<p class="eyebrow">Does the rating work?</p>
<p class="section-sub"><strong>Ratings are unvalidated unless the verdict says “positive spread”.</strong>
This back-test asks how prices moved in the 7 and 30 days after each rating: “avg” is the mean move and “up” is how
often the price was higher. A rating only earns trust when BUY-rated names clearly beat SELL-rated ones; past
results are no promise.</p>
<div class="cards cards-3">{"".join(blocks)}</div>
<p class="ctx-updated">{win_txt}{('Evaluated ' + esc(when(gen)) + '.') if gen else ''}</p>
{notes_html}
</section>"""


# ----------------------------------------------------------------- forecast scorecard

SOURCE_LABEL = {"session": "Advisor", "baseline_trend": "Trend",
                "baseline_climatology": "Climatology"}


def forecast_section(sig, forecast_rows, now):
    if "forecasts" not in sig:
        return ""
    fc = _d(sig.get("forecasts"))
    n_open, n_res = fmt_int(fc.get("open"), False), fmt_int(fc.get("resolved"), False)

    def b(v):
        v = _num(v)
        return '<span class="na">—</span>' if v is None else f"{v:.3f}"

    matched = _d(fc.get("matched"))
    rows = [("Advisor forecasts (Brier)", b(fc.get("brier"))),
            ("Climatology baseline", b(fc.get("brier_climatology"))),
            ("Trend baseline", b(fc.get("brier_trend")))]
    for name in ("climatology", "trend"):
        mm = _d(matched.get(name))
        sk = _num(mm.get("skill"))
        if sk is not None:
            word = "better" if sk > 0 else "worse"
            rows.append((f"Skill vs {name} (n={fmt_int(mm.get('n'), False)})",
                         f'<span class="{"delta-up" if sk > 0 else "delta-down"}">{sk * 100:+.0f}% {word}</span>'))
    dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    by = _d(fc.get("by_source"))
    src_rows = []
    for src, r in by.items():
        r = _d(r)
        freq = _num(r.get("freq"))
        mp = _num(r.get("mean_p"))
        src_rows.append(f'<tr><td>{esc(SOURCE_LABEL.get(src, src))}</td><td class="num">{fmt_int(r.get("n"), False)}</td>'
                        f'<td class="num">{b(r.get("brier"))}</td>'
                        f'<td class="num">{pct(mp * 100 if mp is not None else None, 0, False)}</td>'
                        f'<td class="num">{pct(freq * 100 if freq is not None else None, 0, False)}</td></tr>')
    src_html = (f'<div class="table-wrap flat"><table class="mini"><thead><tr><th>Source</th><th class="num">n</th>'
                f'<th class="num">Brier</th><th class="num" title="average forecast probability">said</th>'
                f'<th class="num" title="how often the event happened">true</th></tr></thead>'
                f'<tbody>{"".join(src_rows)}</tbody></table></div>') if src_rows else ""
    rel = [r for r in _l(fc.get("reliability")) if isinstance(r, dict)]
    rel_html = ""
    if rel:
        rr = "".join(f'<tr><td>{esc(r.get("bin"))}</td><td class="num">{fmt_int(r.get("n"), False)}</td>'
                     f'<td class="num">{pct((_num(r.get("mean_p")) or 0) * 100, 0, False)}</td>'
                     f'<td class="num">{pct((_num(r.get("freq")) or 0) * 100, 0, False)}</td></tr>' for r in rel)
        rel_html = (f'<h4>Calibration (advisor forecasts)</h4><div class="table-wrap flat"><table class="mini">'
                    f'<thead><tr><th>Bin</th><th class="num">n</th><th class="num">said</th>'
                    f'<th class="num">true</th></tr></thead><tbody>{rr}</tbody></table></div>')
    pending = ""
    if not _num(fc.get("resolved")):
        nxt = [parse_iso(r.get("resolve_at")) for r in forecast_rows
               if r.get("status", "open") == "open" and parse_iso(r.get("resolve_at"))]
        nxt = [d for d in nxt if d]
        first = min(nxt) if nxt else None
        pending = ('<p class="muted small">No forecast has resolved yet'
                   + (f'; the first one resolves {esc(when(first))} ({esc(ago(first, now))}).' if first else '.')
                   + '</p>')
    err = f'<p class="na">Scoring error: {esc(fc.get("error"))}</p>' if fc.get("error") else ""
    src_card = ""
    if src_html or rel_html:
        src_card = (f'<div class="card"><h3>By source</h3><p class="card-sub">“said” is the average probability '
                    f'given, “true” how often it happened.</p>{src_html}{rel_html}</div>')
    return f"""<section>
<p class="eyebrow">Forecast scorecard</p>
<p class="section-sub">Every forecast is written down before the outcome and scored automatically. Brier score:
0 is perfect, 0.25 is a coin flip, lower is better. The advisor only shows skill if it beats both simple baselines.</p>
<div class="cards cards-2">
<div class="card"><h3>{n_open} open · {n_res} resolved</h3>{pending}<dl class="kv">{dl}</dl>{err}</div>
{src_card}
</div>
</section>"""


# ----------------------------------------------------------------- data health

SENTINEL_STALE_H = 2   # ADVISOR.md: say so when sentinel.json is older than ~2h


def data_health_section(sig, snap, ctx, signals, now, sentinel=None):
    dh = _d(sig.get("data_health")) or _d(_d(snap).get("data_health"))
    has_info = bool(dh) or "data_health" in sig or "data_health" in _d(snap)
    failing = []
    for t, d in dh.items():
        d = _d(d)
        n = _num(d.get("consecutive_failures"))
        if n is not None and n >= FAIL_SHOW:
            failing.append((int(n), str(t), d))
    failing.sort(key=lambda x: (-x[0], x[1]))
    warn = []
    age, dt = context_age_h(ctx, now)
    if age is not None and age > CONTEXT_STALE_H:
        warn.append(f"News context (context.json) last updated {ago(dt, now)} — older than {CONTEXT_STALE_H} h, "
                    f"treat catalysts and venue notes as stale.")
    cs = _d(sig.get("context"))
    if cs.get("stale") is True:
        g = parse_iso(cs.get("generated_at_utc"))
        warn.append("Context signals are stale" + (f" (generated {ago(g, now)})" if g else "")
                    + " — the news view column shows nothing until the daily session refreshes them.")
    sen_at = parse_iso(_d(sentinel).get("generated_at_utc"))
    if sen_at and (now - sen_at).total_seconds() > SENTINEL_STALE_H * 3600:
        warn.append(f"The hourly venue check (sentinel) last ran {ago(sen_at, now)} — it should run every hour.")
    frozen = [s for s in signals if s.get("signal") == "STALE DATA"]
    for s in frozen:
        warn.append(f"{s.get('ticker')}: price unchanged for {fmt_int(s.get('stale_runs'), False)} sessions — "
                    f"quote looks frozen, not rated.")
    if not failing and not warn and not has_info:
        return ""
    rows = "".join(
        f'<tr><td><strong>{esc(t)}</strong></td><td class="num">{n}</td>'
        f'<td>{esc((d.get("last_ok_utc") or "never")[:10])}</td>'
        f'<td class="wrap">{esc(d.get("last_error") or "—")}</td></tr>' for n, t, d in failing)
    table = (f'<div class="table-wrap flat"><table class="mini"><thead><tr><th>Ticker</th>'
             f'<th class="num">Fails</th><th>Last OK</th><th>Last error</th></tr></thead>'
             f'<tbody>{rows}</tbody></table></div>') if failing else ""
    warn_html = "".join(f'<li>{esc(w)}</li>' for w in warn)
    ok = ('<p class="muted small">All price feeds healthy.</p>' if not failing and not warn else "")
    cls = "card-warn" if (failing or warn) else ""
    return f"""<section>
<p class="eyebrow">Data health</p>
<div class="card {cls}">
{f'<p class="card-sub">These tickers failed to fetch {FAIL_SHOW} or more runs in a row; their ratings use old data or are missing.</p>' if failing else ''}
{table}
{f'<ul class="flags">{warn_html}</ul>' if warn_html else ''}
{ok}
</div>
</section>"""


# ----------------------------------------------------------------- page

def main(now=None):
    sig = load("signals.json", None)
    if not isinstance(sig, dict):
        sig = {"signals": [], "generated_at_utc": ""}
    snap = _d(load("snapshot.json", None)) or {"assets": {}, "fetched_at_utc": ""}
    alerts = [a for a in _l(_d(load("alerts.json", {})).get("alerts")) if isinstance(a, dict) and a.get("msg")]
    ctx = _d(load("context.json", {}))
    book = _d(load("portfolio.json", {}))
    external = load("external.json", None)
    news = load("news.json", None)
    calendar = load("calendar.json", None)
    evaluation = load("eval.json", None)
    forecast_rows = load_jsonl("forecasts.jsonl")
    sentinel = load("sentinel.json", None)
    signals = [s for s in _l(sig.get("signals")) if isinstance(s, dict) and s.get("ticker")]
    for s in signals:
        s.setdefault("signal", "INSUFFICIENT DATA")
        s["signal"] = str(s.get("signal") or "INSUFFICIENT DATA")
        s.setdefault("score", 0)
        s.setdefault("reasons", [])
        s.setdefault("kind", "")
    bars = {t: [b.get("c") for b in _l(_d(a).get("bars")) if isinstance(b, dict)]
            for t, a in _d(snap.get("assets")).items()}
    bars = {t: [c for c in cs if _num(c) is not None] for t, cs in bars.items()}
    notes = _d(ctx.get("asset_notes"))
    ext_cols = any("status" in s or "entry_hint" in s for s in signals)
    verdicts = _d(_d(evaluation).get("verdict"))
    eval_html = _safe("eval", eval_section, evaluation)

    now = now or datetime.now(timezone.utc)
    dubai = now + timedelta(hours=4)
# UAE equities trade MONDAY-FRIDAY. A four-day week was asserted here
    # from 2026-10-14 to 2026-10-17, because the bar source then held ZERO Friday
    # bars in 206 spanning a year. REVERTED on 2026-10-17: a SETTLED Friday bar
    # (2026-10-16) exists for all ten names with a genuine intraday range -
    # EMIRATESNBD O 31.28 H 31.62 L 30.92 C 31.58 - and there is no Saturday bar.
    # Friday is a session. The missing year of Fridays is a defect in the source's
    # historical date stamps, which are separately known to be unstable for recent
    # bars. Do NOT re-derive the trading calendar from this source's weekday counts.
    open_uae = dubai.weekday() <= 4 and (10, 0) <= (dubai.hour, dubai.minute) <= (15, 0)

    def score_of(s):
        return _num(s.get("score")) or 0.0

    def rated(s):
        return s.get("status") in (None, "RATED")

    buys = [s for s in signals if "BUY" in s["signal"]]
    sells = [s for s in signals if "SELL" in s["signal"]]
    watch = sorted((s for s in signals if s["signal"] == "HOLD"), key=lambda s: -abs(score_of(s)))[:4]
    buys.sort(key=lambda s: -score_of(s))
    sells.sort(key=lambda s: score_of(s))

    def section_table(kind, label, sub):
        # unrated (event-pinned / insufficient / stale) names sink to the bottom
        group = sorted((s for s in signals if s["kind"] == kind),
                       key=lambda x: (0 if rated(x) else 1, -score_of(x)))
        if not group:
            return ""
        curs = {s.get("currency") for s in group}
        one_cur = next(iter(curs)) if ext_cols and len(curs) == 1 and next(iter(curs)) else None
        rows = "\n".join(row(s, bars, ext_cols, unit=not one_cur) for s in group)
        price_th = f'Price<span class="hide-sm"> · {esc(one_cur)}</span>' if one_cur else "Price"
        # ADVISOR.md: a market's ratings are unvalidated until eval.json says "positive spread"
        mk = ["crypto"] if kind == "crypto" else sorted({market_key(s) for s in group if market_key(s)})
        bits = []
        for m in mk:
            v = verdicts.get(m) if isinstance(verdicts.get(m), str) else None
            vc = VERDICT_CHIP.get(v, "chip-hold")
            tag = "" if v == "positive spread" else " — unvalidated"
            bits.append(f'{esc(MARKET_LABEL.get(m, m))} <span class="chip chip-sm {vc}">'
                        f'{esc(v or "not evaluated yet")}</span>{tag}')
        link = ' <a href="#eval">details</a>' if eval_html else ""
        track = f'<p class="track">Rating track record: {" · ".join(bits)}{link}</p>' if bits else ""
        if ext_cols:
            head = f"""<thead><tr><th>Asset</th><th>Signal</th><th class="num">{price_th}</th><th class="num">Change</th>
<th class="num hide-sm">60d</th><th class="num hide-sm">RSI</th><th class="hide-sm">Trend<span class="th-sub">entry hint</span></th>
<th class="num hide-sm">Score</th><th class="num hide-sm" title="reward to target 1 / risk to stop">R:R</th>
<th class="num hide-sm" title="Shadow score from verified news; shown for review only">News view<span class="th-sub">not used in rating</span></th>
<th class="num">Stop</th><th class="num">Target</th></tr></thead>"""
        else:
            head = """<thead><tr><th>Asset</th><th>Signal</th><th class="num">Price</th><th class="num">Change</th>
<th class="num hide-sm">60d</th><th class="num hide-sm">RSI</th><th class="hide-sm">Trend</th>
<th class="num hide-sm">Score</th><th class="num">Stop</th><th class="num">Target</th></tr></thead>"""
        return f"""<section>
<p class="eyebrow">{esc(label)}</p><p class="section-sub">{esc(sub)}</p>
{track}
<div class="table-wrap"><table class="{'sig-ext' if ext_cols else ''}">
{head}
<tbody>{rows}</tbody></table></div></section>"""

    port = [p for p in _l(sig.get("portfolio")) if isinstance(p, dict)]
    port_html = ""
    if port:
        cards = []
        for p in port:
            pnl = _num(p.get("pnl_pct"))
            pnl_html = "" if pnl is None else (
                f' · <span class="{"delta-up" if pnl >= 0 else "delta-down"}">{pnl:+.1f}% since added</span>')
            psig = str(p.get("signal") or "")
            if p.get("stop_hit"):
                action, chip = "STOP HIT — exit to USDT now.", "chip-sell chip-strong"
            elif p.get("t2_hit"):
                action, chip = "Target 2 reached — take remaining profit.", "chip-buy chip-strong"
            elif p.get("t1_hit"):
                action, chip = "Target 1 reached — sell half, move stop to your entry.", "chip-buy"
            elif "SELL" in psig:
                action, chip = f"Signal turned {psig} — tighten the stop or exit early.", "chip-sell"
            else:
                action, chip = "Hold. Act only if the stop or a target is hit — you'll be notified.", "chip-hold"
            plast = _num(p.get("last"))
            to_stop = (p["stop"] / plast - 1) * 100 if _num(p.get("stop")) and plast else None
            to_t1 = (p["target1"] / plast - 1) * 100 if _num(p.get("target1")) and plast else None
            qty = _num(p.get("qty"))
            cards.append(f"""<div class="idea">
<div class="idea-head"><span class="chip {SIGNAL_CLASS.get(psig, 'chip-hold')}">{esc(psig)}</span>
<strong>{esc(p.get('ticker', ''))}</strong><span class="asset-name">{f'{qty:g}' if qty is not None else '—'} units · {fmt(p.get('value'), p.get('currency') or 'USD')}{pnl_html}</span></div>
<p class="idea-why"><strong>{esc(action)}</strong></p>
<div class="levels">
<div><span class="lvl-label">Now</span><span class="lvl-val">{fmt(p.get('last'))}</span></div>
<div><span class="lvl-label">Stop{f' ({to_stop:+.1f}%)' if to_stop is not None else ''}</span><span class="lvl-val">{fmt(p.get('stop'))}</span></div>
<div><span class="lvl-label">Target 1{f' ({to_t1:+.1f}%)' if to_t1 is not None else ''}</span><span class="lvl-val">{fmt(p.get('target1'))}</span></div>
<div><span class="lvl-label">Target 2</span><span class="lvl-val">{fmt(p.get('target2'))}</span></div>
</div>
<p class="idea-note">{esc(p.get('plan') or '')}</p>
</div>""")
        port_html = (f'<section><p class="eyebrow">Your holdings</p>'
                     f'<div class="ideas">{"".join(cards)}</div></section>')

    # The standing instruction is rendered from the book, NOT from the holdings
    # list. On 2026-10-13 ETH was exited and holdings went empty, which would have
    # removed the "Your holdings" card and left the mobile view showing no
    # instruction at all on the one day it mattered most. An action the user has to
    # take should not be a side effect of still owning the thing.
    act_html = ""
    act = _d(book.get("last_action"))
    if act.get("end_state"):
        bits = []
        for label, key in (("Why", "why"), ("Do not", "do_not"), ("Status", "execution")):
            if act.get(key):
                bits.append(f'<p class="idea-note"><strong>{esc(label)}:</strong> {esc(act[key])}</p>')
        verdict = str(act.get("action") or "").upper()
        chip = "chip-sell chip-strong" if "SELL" in verdict else (
            "chip-buy chip-strong" if "BUY" in verdict else "chip-hold")
        act_html = f"""<section>
<p class="eyebrow">Do this now — {esc(act.get('date', ''))}</p>
<div class="idea idea-act{' idea-act-sell' if 'SELL' in verdict or 'CONVERT' in verdict else ''}">
<div class="idea-head"><span class="chip {chip}">{esc(act.get('action', ''))}</span>
<strong>{esc(act.get('ticker', ''))}</strong></div>
<p class="idea-why"><strong>{esc(act['end_state'])}</strong></p>
{''.join(bits)}
</div></section>"""

    ideas_html = ""
    if buys or sells:
        picks = buys[:4] + sells[:3]

        def note_for(s):
            # newest note only, and only if it is recent: asset_notes is an
            # append-only log, so its first entry can be months old (a July
            # "Bitcoin reclaims $65K" headline next to a $48k price).
            best, best_d = None, None
            for n in _l(notes.get(s["ticker"])):
                n = _d(n)
                try:
                    d = datetime.fromisoformat(str(n.get("date"))[:10]).replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if n.get("headline") and (best_d is None or d >= best_d):
                    best, best_d = n, d
            if best is None or (now - best_d).days > NOTE_MAX_AGE_DAYS:
                return None
            return f"{best_d:%d %b}: {best.get('headline')}"
        cards = "\n".join(idea_card(s, note_for(s), is_unvalidated(s, verdicts) and "BUY" in s["signal"])
                          for s in picks)
        any_unv = any(is_unvalidated(s, verdicts) and "BUY" in s["signal"] for s in picks)
        head = "Buy candidates — ratings unvalidated" if any_unv else "Action plan — right now"
        ideas_html = f'<section><p class="eyebrow">{head}</p><div class="ideas">{cards}</div></section>'

    calc_data = json_script([
        {"ticker": s["ticker"], "kind": s["kind"], "last": _num(s.get("last")),
         "stop": _num(s.get("stop_suggest")), "signal": s["signal"], "currency": s.get("currency")}
        for s in signals])
    calc_html = f"""<section class="calc" aria-label="Position size calculator">
<p class="eyebrow">Your money — position size calculator</p>
<p class="section-sub">Enter what you're willing to trade with. Each buy idea below then shows exactly
how much to buy so that a stop-out loses only the chosen risk share of your budget.</p>
<div class="calc-row">
<label>Crypto budget <input id="calc-crypto" type="number" min="0" step="50" placeholder="e.g. 1000"> USD</label>
<label>UAE stocks budget <input id="calc-stocks" type="number" min="0" step="500" placeholder="e.g. 10000"> AED</label>
<label>Risk per trade <select id="calc-risk"><option value="0.01" selected>1% (careful)</option><option value="0.02">2% (aggressive)</option></select></label>
</div>
<p id="calc-hint" class="ctx-updated">Fill in a budget to see buy amounts on the cards above.</p>
</section>
<script>
(function () {{
  var SIGNALS = {calc_data};
  var byTicker = {{}};
  SIGNALS.forEach(function (s) {{ byTicker[s.ticker] = s; }});
  var elC = document.getElementById('calc-crypto');
  var elS = document.getElementById('calc-stocks');
  var elR = document.getElementById('calc-risk');
  var hint = document.getElementById('calc-hint');
  try {{
    elC.value = localStorage.getItem('advisor.budget.crypto') || '';
    elS.value = localStorage.getItem('advisor.budget.stocks') || '';
    elR.value = localStorage.getItem('advisor.risk') || '0.01';
  }} catch (e) {{}}
  function fmtQty(q, kind) {{
    if (kind === 'stock') return Math.floor(q).toLocaleString() + ' shares';
    if (q >= 100) return q.toFixed(0) + ' units';
    return q.toPrecision(4) + ' units';
  }}
  function money(v, cur) {{
    return v.toLocaleString(undefined, {{maximumFractionDigits: 0}}) + ' ' + cur;
  }}
  function render() {{
    var budgets = {{ crypto: parseFloat(elC.value) || 0, stock: parseFloat(elS.value) || 0 }};
    var risk = parseFloat(elR.value) || 0.01;
    try {{
      localStorage.setItem('advisor.budget.crypto', elC.value);
      localStorage.setItem('advisor.budget.stocks', elS.value);
      localStorage.setItem('advisor.risk', elR.value);
    }} catch (e) {{}}
    var any = false;
    document.querySelectorAll('.sizing').forEach(function (el) {{
      var s = byTicker[el.getAttribute('data-ticker')];
      if (!s) {{ el.textContent = ''; return; }}
      var budget = budgets[s.kind];
      if (!budget || !s.stop || !s.last || s.stop >= s.last) {{
        el.innerHTML = '';
        return;
      }}
      any = true;
      var riskAmt = budget * risk;
      var perUnit = s.last - s.stop;
      var qty = riskAmt / perUnit;
      var cost = qty * s.last;
      var capped = '';
      if (cost > budget) {{
        qty = budget / s.last;
        cost = budget;
        capped = ' (capped by your budget)';
      }}
      if (s.kind === 'stock') {{
        qty = Math.floor(qty);
        cost = qty * s.last;
        if (qty < 1) {{ el.innerHTML = '<span class="size-line">Budget too small for this one at 1 share risk math.</span>'; return; }}
      }}
      el.innerHTML = '<span class="size-line"><strong>Buy ' + fmtQty(qty, s.kind) + '</strong> ≈ ' +
        money(cost, s.currency) + ' · if the stop hits you lose ≈ ' +
        money(Math.min(riskAmt, cost), s.currency) + capped + '</span>';
    }});
    hint.textContent = any
      ? 'Sizes assume you buy at the shown entry and honor the stop. Never add to a losing position.'
      : 'Fill in a budget to see buy amounts on the cards above.';
  }}
  [elC, elS, elR].forEach(function (el) {{ el.addEventListener('input', render); }});
  render();
}})();
</script>"""
    watch_html = ""
    if watch:
        items = "".join(f"<li><strong>{esc(s['ticker'])}</strong> — "
                        f"{esc(_l(s.get('reasons'))[0] if _l(s.get('reasons')) else 'neutral')}; "
                        f"turns interesting nearer {fmt(s.get('lo20'))} support or on a break of {fmt(s.get('hi20'))}.</li>"
                        for s in watch)
        watch_html = f'<section><p class="eyebrow">Watching</p><ul class="watch">{items}</ul></section>'

    scanner = _d(load("scanner.json", {}))
    scanner_html = ""
    movers = [m for m in _l(scanner.get("movers")) if isinstance(m, dict)]
    if movers:
        rows = []
        for m in movers:
            chg = _num(m.get("change24h_pct"))
            chg_html = "—" if chg is None else f'<span class="{"delta-up" if chg >= 0 else "delta-down"}">{chg:+.1f}%</span>'
            trend_bits = []
            if m.get("above_sma50") is True:
                trend_bits.append('<span class="delta-up">above 50d</span>')
            elif m.get("above_sma50") is False:
                trend_bits.append('<span class="delta-down">below 50d</span>')
            rsi = _num(m.get("rsi"))
            heat = ""
            if m.get("setup"):
                heat = ' <span class="chip chip-buy">quality setup</span>'
            elif rsi is not None and rsi >= 75:
                heat = ' <span class="chip chip-sell">overheated</span>'
            elif rsi is not None and rsi <= 25:
                heat = ' <span class="chip chip-buy">washed out</span>'
            vol_m = (_num(m.get("quote_volume24h")) or 0) / 1e6
            rows.append(f"""<tr>
<td class="asset"><strong>{esc(m.get('symbol', ''))}</strong></td>
<td class="num">{fmt(m.get('last'))}<span class="unit">USD</span></td>
<td class="num">{chg_html}</td>
<td class="num hide-sm">{vol_m:,.0f}M</td>
<td class="num">{esc(m.get('rsi')) if rsi is not None else '—'}{heat}</td>
<td>{' '.join(trend_bits) or '—'}</td>
</tr>""")
        scanner_html = f"""<section>
<p class="eyebrow">Market scanner — biggest movers across all of Binance (24h)</p>
<p class="section-sub">Every liquid USDT pair on Binance is scanned each cycle (volume ≥ $5M, no leveraged
tokens); these are the {len(movers)} biggest movers right now. Movers are usually news-driven and very
volatile — <strong>check the story before touching anything here</strong>. They are not part of the advised plan.</p>
<div class="table-wrap"><table>
<thead><tr><th>Coin</th><th class="num">Price</th><th class="num">24h</th>
<th class="num hide-sm">Volume</th><th class="num">RSI</th><th>Trend</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></section>"""

    alerts_html = ""
    if alerts:
        # actionable first (stable), so a venue alert is never cut off by info noise
        ordered = sorted(alerts, key=lambda a: 0 if a.get("severity") == "actionable" else 1)
        items = "".join(f'<li><span class="chip {"chip-sell" if a.get("severity") == "actionable" else "chip-hold"}">'
                        f'{esc(a.get("severity", ""))}</span> {esc(a.get("msg", ""))}</li>' for a in ordered[:12])
        more = (f'<p class="ctx-updated">{len(alerts) - 12} more alerts not shown.</p>' if len(alerts) > 12 else "")
        alerts_html = (f'<section><p class="eyebrow">Alerts — latest cycle</p><ul class="alerts">{items}</ul>'
                       f'{more}</section>')

    ctx_html = ""
    mnotes = [n for n in _l(ctx.get("market_notes")) if isinstance(n, dict)]
    if mnotes:
        items = "".join(f"<li><strong>{esc(n.get('market', ''))}</strong> {esc(n.get('note', ''))}</li>"
                        for n in mnotes[:8])
        ctx_html = (f'<section><p class="eyebrow">Context &amp; catalysts</p><ul class="ctx">{items}</ul>'
                    f'<p class="ctx-updated">News context updated {esc(ctx.get("updated", ""))}</p></section>')

    # ---- 2026-12 additions (each optional; a failure hides only that section)
    banners = "\n".join(x for x in (_safe("confirm banner", confirm_banner, book, now),
                                    _safe("stale banner", stale_banner, ctx, now)) if x)
    banners_html = f'<div class="banners">{banners}</div>' if banners else ""
    regime_html = _safe("regime", regime_card, sig, external, now)
    cond_cards = [x for x in (_safe("venue", venue_card, sig, sentinel, now),
                              _safe("gates", gates_card, sig, signals, calendar, now)) if x]
    cond_html = ""
    if regime_html or cond_cards:
        grid = f'<div class="cards cards-2">{"".join(cond_cards)}</div>' if cond_cards else ""
        cond_html = (f'<section><p class="eyebrow">Market conditions</p><div class="stack">{regime_html}'
                     f'{grid}</div></section>')
    news_html = _safe("headlines", headlines_section, news, now)
    fc_html = _safe("forecasts", forecast_section, sig, forecast_rows, now)
    health_html = _safe("data health", data_health_section, sig, snap, ctx, signals, now, sentinel)
    if ext_cols:
        method_html = """<p>Signals are a rules-based technical screen on completed daily bars: trend vs the 20/50-day
averages, the 50-day slope and MACD momentum, combined into a −100…+100 score. RSI and Bollinger stretch no
longer move the rating; they only set the entry hint. A rating changes only when the score clears the band edge by
a margin, and a “live” reading on the unfinished bar is provisional. Stops sit 1–3 ATR below price and targets at
real overhead levels; “buy ok” needs reward/risk of at least 1.5 and no event gate. Size positions so that a
stop-out costs at most 1–2% of your capital.</p>"""
    else:
        method_html = """<p>Signals are a rules-based technical screen: trend vs the 20/50-day averages, MACD momentum,
RSI extremes and Bollinger stretch, combined into a −100…+100 score. Stops are 2×ATR(14) capped
at the 20-day swing low; targets are 2× and 4×ATR. Size positions so that a stop-out costs at most
1–2% of your capital.</p>"""
    engine_v = str(sig.get("engine_version") or "")
    engine_txt = f" · engine {esc(engine_v[:7])}" if engine_v else ""

    doc = f"""<title>UAE + Crypto Trading Advisor</title>
<style>
:root {{
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e;
  --muted: #898781; --grid: #e1e0d9; --border: rgba(11,11,11,0.10);
  --accent: #2a78d6; --good: #0ca30c; --good-text: #006300;
  --warn: #fab219; --warn-text: #7a4f00; --crit: #d03b3b;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #ffffff; --ink-2: #c3c2b7;
    --muted: #898781; --grid: #2c2c2a; --border: rgba(255,255,255,0.10);
    --accent: #3987e5; --good: #0ca30c; --good-text: #0ca30c;
    --warn: #fab219; --warn-text: #fab219; --crit: #e66767;
  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #ffffff; --ink-2: #c3c2b7;
  --muted: #898781; --grid: #2c2c2a; --border: rgba(255,255,255,0.10);
  --accent: #3987e5; --good: #0ca30c; --good-text: #0ca30c;
  --warn: #fab219; --warn-text: #fab219; --crit: #e66767;
}}
* {{ box-sizing: border-box; }}
body {{ background: var(--page); color: var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif;
  margin: 0; padding: 32px 20px 60px; }}
main {{ max-width: 1060px; margin: 0 auto; display: flex; flex-direction: column; gap: 36px; }}
.eyebrow {{ font-size: 12px; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--muted); margin: 0 0 6px; }}
h1 {{ font-size: 30px; margin: 0 0 4px; letter-spacing: -0.01em; text-wrap: balance; }}
.asof {{ color: var(--ink-2); margin: 0; }}
.pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
.pill {{ border: 1px solid var(--border); background: var(--surface); border-radius: 999px;
  padding: 4px 12px; font-size: 13px; color: var(--ink-2); }}
.pill .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }}
.dot-open {{ background: var(--good); }} .dot-closed {{ background: var(--muted); }}
.section-sub {{ margin: 0 0 12px; color: var(--ink-2); }}
.table-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; background: var(--surface); }}
table {{ border-collapse: collapse; width: 100%; min-width: 860px; }}
table.sig-ext {{ min-width: 0; }}
table.sig-ext .spark {{ width: 84px; height: 26px; }}
table.sig-ext .sub, table.sig-ext .asset-name {{ white-space: normal; max-width: 160px; }}
table.sig-ext .sub.hint {{ white-space: nowrap; }}
th, td {{ text-align: left; padding: 9px 12px; border-top: 1px solid var(--grid); white-space: nowrap; }}
table.sig-ext th, table.sig-ext td {{ padding: 9px 8px; }}
thead th {{ border-top: 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--muted); font-weight: 600; }}
.th-sub {{ display: block; font-size: 10px; text-transform: none; letter-spacing: 0; font-weight: 400; }}
tbody tr:hover {{ background: color-mix(in srgb, var(--accent) 6%, transparent); }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.unit {{ color: var(--muted); font-size: 12px; margin-left: 4px; }}
.asset-name {{ display: block; color: var(--muted); font-size: 12px; font-weight: 400; }}
.sub {{ display: block; color: var(--muted); font-size: 11.5px; font-weight: 400; margin-top: 2px; }}
.muted {{ color: var(--muted); }} .small {{ font-size: 13px; margin: 4px 0; }}
.na {{ color: var(--muted); font-style: italic; font-weight: 400; }}
.live-hint {{ color: var(--accent); }}
.rr-low {{ color: var(--warn-text); }}
.shadow {{ color: var(--ink-2); font-style: italic; }}
.pin-cell {{ text-align: center !important; color: var(--accent); font-size: 13px; }}
.chip {{ display: inline-block; border-radius: 999px; padding: 2px 10px; font-size: 12px;
  font-weight: 700; letter-spacing: 0.02em; }}
.chip-sm {{ font-size: 11px; padding: 1px 7px; font-weight: 600; vertical-align: 1px; }}
.chip-buy {{ background: color-mix(in srgb, var(--good) 16%, transparent); color: var(--good-text); }}
.chip-sell {{ background: color-mix(in srgb, var(--crit) 14%, transparent); color: var(--crit); }}
.chip-hold {{ background: color-mix(in srgb, var(--muted) 16%, transparent); color: var(--ink-2); }}
.chip-warn {{ background: color-mix(in srgb, var(--warn) 24%, transparent); color: var(--warn-text); }}
.chip-pin {{ background: color-mix(in srgb, var(--accent) 14%, transparent); color: var(--accent); }}
.chip-strong {{ outline: 1.5px solid currentColor; }}
.delta-up {{ color: var(--good-text); }} .delta-down {{ color: var(--crit); }}
.spark-line {{ stroke: var(--accent); stroke-width: 2; }}
.spark-area {{ fill: color-mix(in srgb, var(--accent) 12%, transparent); }}
.spark-end {{ fill: var(--accent); }}
.spark-down .spark-line {{ stroke: var(--crit); }}
.spark-down .spark-area {{ fill: color-mix(in srgb, var(--crit) 10%, transparent); }}
.spark-down .spark-end {{ fill: var(--crit); }}
.ideas {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }}
.idea {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
.idea-head {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.idea-why {{ color: var(--ink-2); margin: 8px 0 4px; font-size: 13.5px; }}
.idea-note {{ color: var(--ink-2); margin: 4px 0; font-size: 13px; font-style: italic; }}
.gate-note {{ font-style: normal; margin-top: 10px; padding-top: 8px; border-top: 1px dashed var(--grid); }}
.levels {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px; }}
.lvl-label {{ display: block; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
.lvl-val {{ font-variant-numeric: tabular-nums; font-weight: 600; }}
ul.watch, ul.alerts, ul.ctx, ul.news {{ margin: 0; padding: 0 0 0 2px; list-style: none;
  display: flex; flex-direction: column; gap: 8px; }}
ul.alerts li, ul.watch li, ul.ctx li, ul.news li {{ background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 12px; }}
.ctx-updated {{ color: var(--muted); font-size: 12px; margin: 8px 0 0; }}
.idea-act {{ border-width: 2px; border-color: var(--accent); }}
.idea-act-sell {{ border-color: var(--crit); }}
.idea-act .idea-why {{ font-size: 17px; }}
.calc-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 4px 0 10px; }}
.calc-row label {{ display: flex; align-items: center; gap: 8px; background: var(--surface);
  border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 13.5px; color: var(--ink-2); }}
.calc-row input, .calc-row select {{ font: inherit; color: var(--ink); background: var(--page);
  border: 1px solid var(--grid); border-radius: 6px; padding: 4px 8px; width: 110px; }}
.size-line {{ display: block; margin-top: 10px; padding-top: 8px; border-top: 1px dashed var(--grid);
  font-size: 13.5px; color: var(--ink); }}
.banners {{ display: flex; flex-direction: column; gap: 10px; margin-top: -12px; }}
.banner {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; background: var(--surface);
  border: 1px solid var(--border); border-radius: 10px; padding: 10px 16px; color: var(--ink-2); font-size: 14px; }}
.banner .big {{ font-size: 22px; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }}
.banner-warn {{ border-color: var(--warn); background: color-mix(in srgb, var(--warn) 9%, var(--surface)); }}
.banner-crit {{ border-color: var(--crit); background: color-mix(in srgb, var(--crit) 8%, var(--surface)); }}
.banner-crit .big {{ color: var(--crit); }}
.stack {{ display: flex; flex-direction: column; gap: 14px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }}
.cards-2 {{ grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }}
.cards-3 {{ grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); }}
.card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; min-width: 0; }}
.card-warn {{ border: 2px solid var(--warn); }}
.card-alert {{ border: 2px solid var(--crit); }}
.card h3 {{ font-size: 16px; margin: 0 0 4px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
.card h4 {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); margin: 14px 0 6px; }}
.card .split h4 {{ margin-top: 4px; }}
.card-sub {{ color: var(--ink-2); font-size: 13px; margin: 0 0 10px; }}
.split {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 22px; }}
.regime-mkt + .regime-mkt {{ margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--grid); }}
.regime-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; font-size: 14px; }}
.regime-head .muted {{ font-size: 12.5px; }}
ul.flags {{ list-style: none; margin: 8px 0 0; padding: 0; display: flex; flex-direction: column; gap: 6px;
  font-size: 13.5px; color: var(--ink-2); }}
.kv {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 6px 14px; margin: 0; font-size: 14px;
  max-width: 560px; }}
.kv dt {{ color: var(--ink-2); }}
.kv dd {{ margin: 0; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }}
.kv dd .sub {{ font-weight: 400; }}
.table-wrap.flat {{ border: 0; border-radius: 0; background: transparent; }}
table.mini {{ min-width: 0; font-size: 13px; }}
table.mini th, table.mini td {{ padding: 6px 8px; }}
table.mini th:first-child, table.mini td:first-child {{ padding-left: 0; }}
table.mini th:last-child, table.mini td:last-child {{ padding-right: 0; }}
table.mini thead th {{ font-size: 11px; }}
table.mini td.wrap {{ white-space: normal; min-width: 120px; }}
table.ext td {{ vertical-align: top; }}
table.ext tr:first-child td {{ border-top: 0; }}
.chg-cell {{ white-space: normal !important; }}
.show-sm {{ display: none; }}
.chg {{ display: inline-block; font-size: 12px; color: var(--ink-2); margin-left: 8px; white-space: nowrap; }}
.chg small {{ color: var(--muted); font-size: 10.5px; }}
.base-row td {{ color: var(--ink-2); font-style: italic; }}
.track {{ margin: -4px 0 12px; font-size: 13px; color: var(--ink-2); }}
ul.news a {{ color: var(--ink); font-weight: 600; text-decoration: none; }}
ul.news a:hover {{ text-decoration: underline; }}
ul.news .meta {{ display: block; color: var(--muted); font-size: 12px; margin-top: 2px; }}
.tier {{ display: inline-block; font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
  border-radius: 4px; padding: 0 5px; margin-right: 4px; }}
.tier-primary {{ background: color-mix(in srgb, var(--accent) 16%, transparent); color: var(--accent); }}
.tier-secondary {{ background: color-mix(in srgb, var(--muted) 18%, transparent); color: var(--ink-2); }}
.tier-tertiary {{ border: 1px solid var(--grid); color: var(--muted); }}
.tags {{ display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }}
.tag {{ font-size: 11px; border: 1px solid var(--border); border-radius: 999px; padding: 0 8px; color: var(--ink-2); }}
.tag-ticker {{ border-color: color-mix(in srgb, var(--accent) 40%, transparent); color: var(--accent); }}
details.notes {{ margin-top: 10px; font-size: 13px; color: var(--ink-2); }}
details.notes summary {{ cursor: pointer; color: var(--accent); }}
details.notes ul {{ margin: 8px 0 0; padding-left: 18px; }}
@media (max-width: 700px) {{
  body {{ padding: 24px 16px 48px; }}
  .hide-sm {{ display: none; }}
  .show-sm {{ display: block; }}
  table.sig-ext td .unit {{ display: none; }}
  table.sig-ext td.asset, table.sig-ext thead th:first-child {{ position: sticky; left: 0; z-index: 1;
    background: var(--surface); }}
  table.mini td.wrap {{ min-width: 0; }}
  table, table.sig-ext {{ min-width: 0; }}
  th, td, table.sig-ext th, table.sig-ext td {{ padding: 8px 8px; }}
  .levels {{ grid-template-columns: repeat(2, 1fr); }}
  .split {{ grid-template-columns: minmax(0, 1fr); }}
  .ideas, .cards, .cards-2, .cards-3 {{ grid-template-columns: minmax(0, 1fr); }}
  .banner .big {{ font-size: 20px; }}
}}
@media (max-width: 420px) {{
  .hide-xs {{ display: none; }}
}}
footer {{ color: var(--ink-2); font-size: 13px; border-top: 1px solid var(--grid); padding-top: 16px; }}
footer p {{ max-width: 72ch; }}
a {{ color: var(--accent); }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
@media (prefers-reduced-motion: no-preference) {{
  tbody tr {{ transition: background 120ms ease; }}
}}
</style>
<main>
<header>
<p class="eyebrow">Live advisor — DFM · ADX · Binance</p>
<h1>UAE + Crypto Trading Desk</h1>
<p class="asof">Signals computed {esc(sig.get('generated_at_utc', ''))} UTC · data as of {esc(snap.get('fetched_at_utc', ''))} · {dubai.strftime('%H:%M')} Dubai time{engine_txt}</p>
<div class="pills">
<span class="pill"><span class="dot {'dot-open' if open_uae else 'dot-closed'}"></span>UAE market {'OPEN' if open_uae else 'CLOSED'} (Mon–Fri 10:00–15:00 Dubai)</span>
<span class="pill"><span class="dot dot-open"></span>Crypto 24/7</span>
<span class="pill" title="The hourly schedule cannot run until the workflow is on the default branch; the daily session refreshes it">Updates daily (~11:10 Dubai)</span>
</div>
</header>
{banners_html}
{act_html}
{cond_html}
{port_html}
{ideas_html}
{calc_html}
{section_table('crypto', 'Crypto — execute on Binance', 'Prices in USD (USDT pairs), daily bars, sorted by score.')}
{section_table('stock', 'UAE stocks — execute via Al Ramz', 'DFM and ADX listings, prices in AED, sorted by score.')}
{eval_html}
{fc_html}
{scanner_html}
{watch_html}
{alerts_html}
{ctx_html}
{news_html}
{health_html}
<footer>
<p class="eyebrow">Method &amp; risk</p>
{method_html}
<p><strong>This is educational analysis, not licensed financial advice.</strong> Markets can and do
move against any signal. Execution happens manually in your own Binance and Al Ramz accounts —
never trade money you cannot afford to lose.</p>
</footer>
</main>
"""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"wrote {OUT} ({len(doc)} bytes)")


if __name__ == "__main__":
    main()

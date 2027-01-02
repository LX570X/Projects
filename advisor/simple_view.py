#!/usr/bin/env python3
"""The plain-language part of the dashboard: what to do, is my money safe, can I
buy, what happened, why we wait, my plan, prices, dates, questions.

Pure functions: dictionaries in, HTML out. build_dashboard.py loads the files and
puts these sections above the (folded) technical ones.

Rules this module keeps:
- The headline, the three answers and every price verdict are COMPUTED from
  signals.json / calendar.json / portfolio.json, so they cannot go stale or
  disagree with the engine. Only the news text and the dates come from
  data/brief.json, which the daily session writes.
- There is ONE source for "what should I do": portfolio.json `instructions`.
  (Until 2027-01-02 the page read a second field, `last_action`, and kept showing
  the December list after the January one had been issued.)
"""
import html
import json
import re
import sys
from datetime import datetime, timedelta, timezone

DUBAI = timedelta(hours=4)
RR_MIN = 1.5
BRIEF_STALE_H = 36
CHART_SHOW = 130          # sessions drawn
CHART_WARMUP = 50         # extra closes so the 50-day average exists from the first point
CORE = ("BTCUSDT", "ETHUSDT")     # bought monthly whatever the rating
PEG_LOW, PEG_HIGH = 0.995, 1.005  # below PEG_LOW the ledger says: don't buy
MAX_HOLE_DAYS = 20                # a bigger hole in the price history is not drawn over
BLOCKING = ("block_new_buys", "not_rated")
ROWS_SHOWN = 6


def _d(x):
    return x if isinstance(x, dict) else {}


def _l(x):
    return x if isinstance(x, list) else []


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if v == v and abs(v) != float("inf") else None


def esc(s):
    return html.escape("" if s is None else str(s), quote=True)


def _dt(s):
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def day(d, weekday=True):
    """'Sat 2 January' in Dubai time."""
    d = d + DUBAI
    return f"{d:%a} {d.day} {d:%B}" if weekday else f"{d.day} {d:%B}"


def money(v, cur):
    v = _num(v)
    if v is None:
        return "—"
    a = abs(v)
    n = f"{v:,.0f}" if a >= 1000 else (f"{v:,.2f}" if a >= 1 else f"{v:.4f}")
    return f"${n}" if cur == "USD" else f"{n} {cur or ''}".strip()


def https(u):
    u = str(u or "").strip()
    return u if u.startswith("https://") else ""


def first_sentence(t, limit=150):
    """Fallback when an event has no `plain` text: its first sentence, cut at a word."""
    t = re.split(r"(?<=[.;])\s", str(t or "").strip(), maxsplit=1)[0].rstrip(";.")
    if len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0] + "…"
    return t


# --------------------------------------------------------------- instructions

def answer_key(s):
    """The database row id of an instruction or question: its own id, path-safe."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(s or "")).strip("-")


def pending_instruction(book):
    """Newest instruction that still needs the user, or None."""
    todo = [i for i in _l(_d(book).get("instructions")) if isinstance(i, dict)
            and i.get("requires_action") is not False and not i.get("confirmed_at")]
    return max(todo, key=lambda i: str(i.get("issued_at") or ""), default=None)


def steps_of(ins):
    """[{do, note}] from `steps`, else from the ledger's `end_state`."""
    out = []
    for st in _l(ins.get("steps")):
        if isinstance(st, dict) and st.get("do"):
            out.append({"do": str(st["do"]), "note": str(st.get("note") or "")})
    if out:
        return out
    es = ins.get("end_state")
    return [{"do": str(x), "note": ""} for x in (es if isinstance(es, list) else [es]) if x]


# --------------------------------------------------------------- is Binance usable today?

def binance_state(venue, brief, now):
    """ok | warn | peg | alert | unknown. Anything but ok/warn puts every step that
    sends money to Binance on hold (ADVISOR.md: no instruction may say deposit).
    `unknown` counts as ok only after a clean news search by the daily session
    (brief.json `binance_checked`, at most a day old)."""
    venue = _d(venue)
    st = venue.get("status")
    usdt = _num(venue.get("usdt_usd_kraken"))
    if st == "alert":
        return "alert"
    if usdt is not None and usdt < PEG_LOW:
        return "peg"
    if st in ("ok", "warn"):
        return st
    by_hand = _dt(_d(brief).get("binance_checked"))
    return "ok" if by_hand and 0 <= (now - by_hand).total_seconds() <= 86400 else "unknown"


def sends_money(ins):
    """Only these steps are held back; 'move your USDT out' must stay visible."""
    v = _d(ins).get("sends_money")
    return v if isinstance(v, bool) else str(_d(ins).get("id") or "").endswith("-monthly")


# --------------------------------------------------------------- verdicts

def latest_plain_note(notes, now, max_days=14):
    """Newest asset note of the last two weeks that has a `plain` sentence. Notes
    without one are analyst shorthand and stay in the technical part."""
    best = None
    for n in _l(notes):
        d = _dt(_d(n).get("date"))
        if d and n.get("plain") and 0 <= (now - d).days <= max_days and (best is None or d >= best[0]):
            best = (d, str(n["plain"]))
    return f"Note from {day(best[0], False)}: {best[1]}" if best else None


def blocking_gates(s):
    return [g for g in _l(s.get("gates")) if isinstance(g, dict) and g.get("gate") in BLOCKING]


def gate_text(g, calendar_by_id):
    e = _d(calendar_by_id.get(g.get("id")))
    return str(e.get("plain") or first_sentence(g.get("title") or e.get("title") or g.get("id")))


def verdict(s):
    """(words, tone, sort order). Tones: go, wait, no, fixed (the monthly buy)."""
    sig = str(s.get("signal") or "")
    if s.get("status") not in (None, "RATED"):
        return ("Takeover: skip", "wait", 4) if sig == "EVENT-PINNED" else ("No rating", "wait", 5)
    if "BUY" in sig:
        if s.get("buy_allowed") is True:
            return "Can buy", "go", 0
        return ("Paused", "wait", 1) if blocking_gates(s) else ("Wait for a dip", "wait", 2)
    if s.get("ticker") in CORE:
        return "Monthly buy only", "fixed", 0
    if sig == "HOLD":
        return "Watch", "wait", 3
    if sig == "STRONG SELL":
        return "Avoid", "no", 5
    if sig == "SELL":
        return "Not now", "no", 4
    return "No rating", "wait", 6


def why(s, calendar_by_id, hold=False):
    """Two to four short sentences a beginner can read."""
    out = []
    last, avg = _num(s.get("last")), _num(s.get("sma50"))
    reasons = " | ".join(str(r) for r in _l(s.get("reasons"))).lower()
    sig = str(s.get("signal") or "")
    if s.get("status") == "EVENT-PINNED":
        pin = _num(s.get("pinned_price"))
        at = f" at {money(pin, s.get('currency'))}" if pin is not None else ""
        return [f"The company is being bought out{at}, so the price can't tell us anything."]
    if last and avg:
        gap = (last / avg - 1) * 100
        side = "above" if gap >= 0 else "below"
        slope = ("rising" if "average sloping up" in reasons else
                 "falling" if "average sloping down" in reasons else None)
        out.append(f"The price is {abs(gap):.0f}% {side} its 50-day average"
                   + (f", and that average is {slope}." if slope else "."))
    rsi = _num(s.get("rsi"))
    if rsi is not None and rsi >= 70:
        out.append("It has gone up very fast, so it could also drop fast.")
    elif rsi is not None and rsi <= 30:
        out.append("It has dropped very fast, so a bounce is possible.")
    gates = blocking_gates(s)
    if "BUY" in sig and gates:
        out += [f"Paused: {gate_text(g, calendar_by_id)}." for g in gates[:2]]
        if (_num(s.get("rr")) or 0) < RR_MIN:
            out.append("Even without the pause, there is too little to gain for the risk at this price.")
    elif "BUY" in sig and s.get("buy_allowed") is not True:
        out.append("It looks healthy, but there is too little to gain for the risk at this price.")
    elif "BUY" in sig:
        out.append("It passes every buying rule today.")
    elif "SELL" in sig:
        out.append("We only buy extra when a price is above its average.")
    if s.get("ticker") in CORE and "BUY" not in sig:
        out.append("Your monthly buy is on hold today because of Binance, not because of this rating." if hold else
                   "Your small monthly buy still goes ahead. It doesn't depend on this rating.")
    return out


# --------------------------------------------------------------- the three answers

def answers(signals, state, usdt, calendar_by_id, broker=True):
    """[(question, word, tone, text)] - only claims the checks really support."""
    hold = state not in ("ok", "warn")
    peg = ""
    if usdt is not None:
        peg = (" 1 USDT is worth about $1, as it should be." if PEG_LOW <= usdt <= PEG_HIGH else f" 1 USDT is at ${usdt:.3f}.")
    venue = {"ok": ("None seen", "go", f"Today's checks look normal.{peg} No exchange is ever fully safe."),
             "warn": ("Maybe", "wait", f"One of my checks looks unusual.{peg} The details are under All the numbers."),
             "peg": ("Yes", "no", f"USDT is below its normal value.{peg} Don't send money there today."),
             "alert": ("Yes", "no", "Don't send money there today."),
             "unknown": ("Not checked", "wait", "I couldn't check Binance today. Don't send money there until I can.")}[state]

    def market(kind, one, many):
        """(word, tone, sentence, names that pass)"""
        group = [s for s in signals if s.get("kind") == kind]
        ok = [str(s.get("name") or s["ticker"]) for s in group if verdict(s)[1] == "go"]
        if ok:
            names = ", ".join(ok[:3]) + (f" and {len(ok) - 3} more" if len(ok) > 3 else "")
            return "Possible", "go", f"{names} {'passes' if len(ok) == 1 else 'pass'} the rules today.", ok
        rated = [s for s in group if s.get("status") in (None, "RATED")]
        if any("BUY" in str(s.get("signal")) for s in rated):
            shared = [g for g in blocking_gates(rated[0])
                      if all(g.get("id") in [x.get("id") for x in blocking_gates(s)] for s in rated)]
            if shared:
                return "Paused", "wait", gate_text(shared[0], calendar_by_id) + ".", []
        if not group:
            return "No data", "wait", "Prices didn't load today.", []
        return "Not yet", "wait", f"None of the {len(group)} {many if len(group) != 1 else one} passes the rules.", []

    word, tone, text, ok = market("crypto", "coin", "coins")
    if hold:
        word, tone, text = "Not today", "wait", "Binance comes first. The monthly buy waits too."
    elif ok:
        text += " Wait for my list before you buy."
    else:
        text += " Only the small monthly buy goes ahead."
    crypto = (word, tone, text)
    word, tone, text, ok = market("stock", "stock", "stocks")
    if not broker:
        extra = f" New buys are also paused: {text}" if word == "Paused" else f" {text}" if ok else ""
        word, tone, text = "Not yet", "wait", "You need a UAE broker account first." + extra
    return [("Any problem at Binance?", *venue), ("Buy extra crypto?", *crypto), ("Buy UAE stocks?", word, tone, text)]


def planned_exit(p, names):
    """What to do about a holding that reached its stop or a target, or None."""
    t = str(p.get("ticker") or "")
    name, coin = names.get(t) or t, t.endswith("USDT")
    act = (lambda part: f"Convert {part}{name} to USDT") if coin else (lambda part: f"Sell {part}{name}")
    if p.get("stop_hit"):
        return f"{act('your ')}. It fell to the safety price."
    if p.get("t2_hit"):
        return f"{act('the rest of your ')}. It reached the second target."
    if p.get("t1_hit"):
        return f"{act('half of your ')}. It reached the first target."
    return None


def headline(ins, exits, state, crypto_ok):
    """(the one-line answer, is it about the to-do list?). Most urgent first."""
    if state in ("alert", "peg"):
        return "Don't send money to Binance today.", False
    if exits:
        return exits[0].split(". ")[0] + ".", False
    if ins and state == "unknown" and sends_money(ins):
        return "Wait: I couldn't check Binance today.", False
    if ins:
        return f"One thing to do: {ins.get('title') or 'your latest list'}.", True
    if crypto_ok:
        return "A coin passes the rules. Wait for my list.", False
    return "Nothing to do today.", False


# --------------------------------------------------------------- HTML sections

ICON = {"go": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
        "wait": '<path d="M9 6v12M15 6v12"/>',
        "no": '<path d="M7 7l10 10M17 7L7 17"/>',
        "fixed": '<path d="M5 7h14v12H5zM5 11h14M9 4v4M15 4v4"/>'}


def icon(tone):
    return (f'<svg class="ico" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" '
            f'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">{ICON.get(tone, ICON["wait"])}</svg>')


def pill(text, tone):
    return f'<span class="pill {tone}">{icon(tone)}{esc(text)}</span>'


def ask_box(key, about, options):
    """Buttons whose answer is saved with the page; without a key, chat only."""
    if not key:
        return '<p class="say">Answer in the chat.</p>'
    btns = "".join(f'<button type="button" data-a="{esc(v)}"{" class=main" if main else ""}>{esc(label)}</button>'
                   for v, label, main in options)
    return (f'<div class="ask" data-q="{esc(key)}" data-about="{esc(about)}"><div class="btns" hidden>{btns}</div>'
            f'<p class="say" role="status">Answer in the chat.</p></div>')


def todo_card(ins, exits, hold, crypto_ok):
    urgent = "".join(f'<p class="urgent">{esc(x)}</p>' for x in exits)
    if not ins:
        text = ("I'll write the steps first, so please don't buy on your own." if crypto_ok and not hold else
                "" if exits else "Nothing to do. I'll send a phone alert when there is.")
        return f"""<div class="todo" id="todo"><h2>Your to-do list</h2>{urgent}
{f'<p class="empty">{text}</p>' if text else ''}</div>"""
    title = str(ins.get("title") or "your latest list")
    title = title[:1].upper() + title[1:]
    ask = ask_box(ins.get("_key"), ins.get("id"), [("done", "I did it", True), ("skipped", "I skipped it", False)])
    if hold and sends_money(ins):
        return f"""<div class="todo" id="todo"><h2>{esc(title)} is on hold</h2>{urgent}
<p class="urgent">Don't send money to Binance until this page says it's OK. The list will come back here.</p>
<p>Did you already do it?</p>{ask}</div>"""
    key = esc(ins.get("_key"))
    items = "".join(
        f'<li><label><input type="checkbox" id="s{n}"><span><b>{esc(st["do"])}</b>'
        + (f'<small>{esc(st["note"])}</small>' if st["note"] else "") + "</span></label></li>"
        for n, st in enumerate(steps_of(ins), 1))
    when = f'<p class="when">{esc(ins["when"])}</p>' if ins.get("when") else ""
    return f"""<div class="todo" id="todo" data-key="{key}"><h2>{esc(title)}</h2>{urgent}
<div class="list">{when}<ol class="steps">{items}</ol></div>
<p class="result" id="result" hidden></p>{ask}</div>"""


def hero(generated, head, is_todo, sub, ans, todo, nav):
    rows = "".join(f'<li><div><b>{esc(q)}</b><p>{esc(text)}</p></div>{pill(word, tone)}</li>'
                   for q, word, tone, text in ans)
    gen = _dt(generated)
    stamp = f"{day(gen)}, checked at {gen + DUBAI:%H:%M} Dubai time" if gen else "Not checked yet"
    links = "".join(f'<a href="#{i}">{label}</a>' for i, label in nav)
    return f"""<header class="band top"><div class="wrap grid">
<div class="head"><p class="stamp" id="stamp" data-t="{esc(generated)}">{esc(stamp)}</p>
<h1 id="h1"{' data-todo' if is_todo else ''}>{esc(head)}</h1><p class="sub" id="sub">{esc(sub)}</p></div>
{todo}
<ul class="answers">{rows}</ul>
</div></header>
<nav class="band links" aria-label="Sections"><div class="wrap scroll">{links}</div></nav>"""


def news_section(brief, fresh):
    items = [n for n in _l(_d(brief).get("news")) if isinstance(n, dict) and n.get("title")] if fresh else []
    if not items:
        return ""
    cards = []
    for n in items[:5]:
        link = https(n.get("link"))
        src = (f' <a href="{esc(link)}" rel="noopener">{esc(n.get("source") or "Source")}</a>' if link else "")
        means = f'<p class="means"><b>For you:</b> {esc(n["means"])}</p>' if n.get("means") else ""
        cards.append(f'<li><h3>{esc(n["title"])}</h3><p>{esc(n.get("text"))}{src}</p>{means}</li>')
    return f"""<section class="band" id="news"><div class="wrap"><h2>What happened</h2>
<p class="hint">Written on {esc(day(_dt(brief["updated"])))}.</p><ul class="news-list">{"".join(cards)}</ul></div></section>"""


def chart_section(signals):
    core = [s for s in signals if s.get("ticker") in CORE and _num(s.get("sma50")) and _num(s.get("last"))]
    if not core:
        return ""
    core.sort(key=lambda s: CORE.index(s["ticker"]))
    below = [s for s in core if s["last"] < s["sma50"]]
    title = ("Why we don't buy extra yet: prices are below their average" if len(below) == len(core) else
             "The main coins are back above their average" if not below else
             f"{core[0].get('name') if core[0] not in below else core[-1].get('name')} is back above its average")
    tabs = "".join(f'<button type="button" role="tab" id="c-{esc(s["ticker"])}" data-chart="{esc(s["ticker"])}" '
                   f'aria-selected="{"true" if i == 0 else "false"}">{esc(s.get("name"))}</button>'
                   for i, s in enumerate(core))
    facts = []
    for s in core:
        need = (s["sma50"] / s["last"] - 1) * 100
        facts.append(f'<li><b>{esc(s.get("name"))}</b> ' +
                     (f'must rise about {need:.0f}% to reach its average ({money(s["sma50"], "USD")}).' if need >= 0.5 else
                      f'is {-need:.0f}% above its average ({money(s["sma50"], "USD")}).' if need <= -0.5 else
                      f'is almost exactly at its average ({money(s["sma50"], "USD")}).') + "</li>")
    return f"""<section class="band zone" id="wait"><div class="wrap two">
<div><h2>{esc(title)}</h2>
<p>The grey line is the average price of the last 50 days. When the price stays above it, the market is usually healthy. Below it, falls are more common, so we don't buy extra.</p>
<p>This is only about extra buys. Your monthly buy doesn't depend on the price.</p>
<ul class="facts">{"".join(facts)}</ul></div>
<figure><div class="tabs" role="tablist" aria-label="Coin">{tabs}</div>
<div class="chart" id="bigchart" data-h="300"></div></figure></div></section>"""


PLAN = {"core_uae_stocks": ("UAE stocks", "Keep it in your bank until you have a UAE broker account."),
        "core_crypto": ("Bitcoin and Ethereum", "Bought every month, whatever the price."),
        "opportunity": ("Good chances", "Stays as USDT until something passes the buying rules."),
        "satellite": ("Small bets", "Stays as USDT until another coin looks strong.")}


def plan_section(book):
    plan = _d(_d(book).get("monthly_plan"))
    buckets = [b for b in _l(plan.get("buckets")) if isinstance(b, dict) and _num(b.get("aed"))]
    total = sum(b["aed"] for b in buckets)
    if not total:
        return ""
    most = max(b["aed"] for b in buckets)
    rows = []
    for i, b in enumerate(buckets, 1):
        name, note = PLAN.get(b.get("name"), (str(b.get("name") or "").replace("_", " ").capitalize(), ""))
        rows.append(f'<li class="p{i}" style="--w:{b["aed"] / most * 100:.1f}%"><div class="bar"><b>{b["aed"]:,.0f} AED</b></div>'
                    f'<div><h3>{esc(name)}</h3><p>{esc(note)}</p></div></li>')
    rest = [b for b in buckets if b.get("name") != "core_uae_stocks"]
    covered = (f'<p>Your monthly list already covers all of this. The {sum(b["aed"] for b in rest):,.0f} AED of USDT you buy '
               f'is the last {len(rest)} parts together. Don\'t buy them again.</p>' if 1 < len(rest) < len(buckets) else "")
    return f"""<section class="band" id="plan"><div class="wrap"><h2>Your plan: {total:,.0f} AED a month</h2>{covered}
<ul class="plan">{"".join(rows)}</ul></div></section>"""


def asset_row(s, calendar_by_id, note, hidden, hold=False):
    word, tone, _ = verdict(s)
    chg = _num(s.get("change24h_pct"))
    chg_html = (f'<small class="{"up" if chg >= 0 else "down"}">{"+" if chg >= 0 else "−"}{abs(chg):.1f}%</small>'
                if chg is not None else "")
    levels = ""
    if "BUY" in str(s.get("signal")) and s.get("buy_allowed") is True and _num(s.get("stop_suggest")):
        cur = s.get("currency")
        levels = (f'<dl class="lv"><div><dt>Price now</dt><dd>{money(s.get("last"), cur)}</dd></div>'
                  f'<div><dt>Sell if it falls to</dt><dd>{money(s.get("stop_suggest"), cur)}</dd></div>'
                  f'<div><dt>First target</dt><dd>{money(s.get("target1"), cur)}</dd></div></dl>')
    t = esc(s.get("ticker"))
    return f"""<details class="asset" name="asset"{' hidden' if hidden else ''}><summary>
<span class="nm"><b>{esc(s.get("name") or s.get("ticker"))}</b><small>{esc(str(s.get("ticker") or "").removesuffix("USDT"))}</small></span>
<span class="pr">{money(s.get("last"), s.get("currency"))}{chg_html}</span>{pill(word, tone)}</summary>
<div class="more"><div><p>{esc(" ".join(why(s, calendar_by_id, hold)))}</p>{levels}{f'<p class="note">{esc(note)}</p>' if note else ''}</div>
<div class="chart" data-chart="{t}" data-h="190"></div></div></details>"""


def last_session(group, snapshot):
    """Newest trading day in the group: the snapshot's own date, not signals.json
    (which can name a holiday)."""
    ds = [_dt(_d(_d(_d(snapshot).get("assets")).get(s["ticker"])).get("session_date")) for s in group]
    return max((d for d in ds if d), default=None)


def prices_section(signals, calendar_by_id, note_for, proven, snapshot=None, hold=False):
    panes, tabs = [], []
    for kind, label, sub in (("crypto", "Crypto", "Prices in US dollars. The small % is the change in the last 24 hours."),
                             ("stock", "UAE stocks", "Prices in dirhams. The market is open Monday to Friday, 10:00 to 15:00 Dubai time.")):
        group = [s for s in signals if s.get("kind") == kind]
        if not group:
            continue
        if kind == "stock" and last_session(group, snapshot):
            d = last_session(group, snapshot)
            sub += f" Last prices: {d:%a} {d.day} {d:%B}. The small % is the change on that day."
        group.sort(key=lambda s: (verdict(s)[2], CORE.index(s["ticker"]) if s["ticker"] in CORE else 9,
                                  -(_num(s.get("score")) or 0)))
        rows = "".join(asset_row(s, calendar_by_id, note_for(s), i >= ROWS_SHOWN, hold) for i, s in enumerate(group))
        more = (f'<button type="button" class="all">Show all {len(group)}</button>' if len(group) > ROWS_SHOWN else "")
        on = not panes
        tabs.append(f'<button type="button" role="tab" id="t-{kind}" aria-controls="p-{kind}" '
                    f'aria-selected="{"true" if on else "false"}">{label}</button>')
        panes.append(f'<div class="pane" id="p-{kind}" role="tabpanel" aria-labelledby="t-{kind}"{"" if on else " hidden"}>'
                     f'<p class="hint">{sub} Tap a name for the reason.</p>{rows}{more}</div>')
    if not panes:
        return ""
    trust = ("" if proven else '<p class="caveat"><b>These ratings are not proven yet.</b> They describe the trend; '
             'they don\'t predict the future. Use them to avoid bad moments, not to find sure wins.</p>')
    return f"""<section class="band" id="prices"><div class="wrap"><h2>Prices and ratings</h2>{trust}
<div class="tabs" role="tablist" aria-label="Market">{"".join(tabs)}</div>{"".join(panes)}</div></section>"""


def dates_section(brief, calendar, now):
    """Future dates from brief.json; if it has none, the calendar's future buy pauses."""
    rows = []
    for x in _l(_d(brief).get("dates")):
        w = _dt(_d(x).get("when"))
        if w and w > now and x.get("what"):
            rows.append((w, str(x["what"]), str(x.get("means") or ""), x.get("time") is not False))
    if not rows:
        for e in _l(_d(calendar).get("events")):
            w = _dt(_d(e).get("start_utc"))
            if w and w > now and e.get("gate") in BLOCKING:
                rows.append((w, str(e.get("plain") or first_sentence(e.get("title"))), "No extra buys around this time.", True))
    if not rows:
        return ""
    rows.sort(key=lambda r: r[0])
    items = "".join(f'<li><time datetime="{w:%Y-%m-%dT%H:%MZ}"><b>{(w + DUBAI).day}</b>{w + DUBAI:%b}</time><div><h3>{esc(what)}</h3>'
                    f'<p>{w + DUBAI:%A}{f", {w + DUBAI:%H:%M} Dubai time" if timed else ""}{". " + esc(m) if m else ""}</p></div></li>'
                    for w, what, m, timed in rows[:7])
    return f"""<section class="band zone" id="dates"><div class="wrap"><h2>Coming up</h2>
<p>These dates only affect extra buys, not your monthly buy.</p><ol class="dates">{items}</ol></div></section>"""


def questions_section(book, now):
    qs = [q for q in _l(_d(book).get("questions")) if isinstance(q, dict) and q.get("text") and q.get("options")]
    if not qs:
        return ""
    asof = _dt(_d(_d(_d(book).get("cash")).get("fill")).get("as_of"))
    bought = any((_dt(_d(i).get("confirmed_at")) or asof) > asof for i in _l(_d(book).get("instructions"))) if asof else True
    known = (f"The last time you told me what you own was {day(asof, False)}: only USDT, no coins or stocks. "
             if asof and not bought and not _l(_d(book).get("holdings")) and (now - asof).days > 14 else "")
    cards = []
    for q in qs[:5]:
        opts = [(_d(o).get("value"), _d(o).get("label"), False) for o in _l(q.get("options"))]
        cards.append(f'<li><h3>{esc(q["text"])}</h3><p>{esc(q.get("help"))}</p>{ask_box(q.get("_key"), q.get("about"), opts)}</li>')
    return f"""<section class="band zone" id="questions"><div class="wrap"><h2>Quick questions for you</h2>
<p>{esc(known)}Your answers help me give advice that fits. They are saved privately with this page, and I read them at the next daily check.</p>
<ul class="qs">{"".join(cards)}</ul></div></section>"""


WORDS = (("USDT", "A digital dollar. One USDT should always be worth about $1. It's where your money waits."),
         ("50-day average", "The average price over the last 50 days. We use it to see if a price is healthy or weak."),
         ("Monthly buy", "The same small amount of Bitcoin and Ethereum every month, so you don't have to guess the best day."),
         ("Convert", "The Binance button that swaps one coin for another in one step."),
         ("Monthly buy only", "Buy the small fixed amount from your list, and nothing more."),
         ("Paused", "The price trend is up, but an event blocks new buys for now. When the pause ends, the price may still be too high."),
         ("Wait for a dip", "It's healthy, but the price is too high for the risk. A small fall would help."),
         ("Sell if it falls to", "A safety price, also called a stop. Selling there keeps a loss small."),
         ("Broker", "The company that lets you buy UAE stocks. You need an account before you can buy any."))


def words_section():
    return ('<section class="band" id="words"><div class="wrap"><h2>What the words mean</h2><dl class="words">'
            + "".join(f"<div><dt>{esc(a)}</dt><dd>{esc(b)}</dd></div>" for a, b in WORDS) + "</dl></div></section>")


# --------------------------------------------------------------- chart data

def chart_data(signals, snapshot):
    """{"dates": {key: [...]}, "a": {ticker: [key, currency, closes, average now]}}.
    The page computes the older averages; the last one is the engine's own sma50, so
    chart and text agree. Identical date lists are stored once."""
    dates, assets, seen = {}, {}, {}
    for s in signals:
        bars = [b for b in _l(_d(_d(_d(snapshot).get("assets")).get(s["ticker"])).get("bars"))
                if isinstance(b, dict) and _num(b.get("c")) is not None and _num(b.get("t")) is not None]
        bars = bars[-(CHART_SHOW + CHART_WARMUP):]
        for i in range(len(bars) - 1, 0, -1):      # never draw a line across missing weeks
            if bars[i]["t"] - bars[i - 1]["t"] > MAX_HOLE_DAYS * 86400:
                bars = bars[i:]
                break
        if len(bars) < CHART_WARMUP + 10:
            continue
        ds = tuple(f"{datetime.fromtimestamp(b['t'], timezone.utc):%Y-%m-%d}" for b in bars)
        key = seen.setdefault(ds, f"d{len(seen)}")
        dates[key] = ds
        assets[s["ticker"]] = [key, s.get("currency") or "", [float(f"{b['c']:.5g}") for b in bars], _num(s.get("sma50"))]
    return {"dates": {k: list(v) for k, v in dates.items()}, "a": assets}


# --------------------------------------------------------------- assembly

def _try(label, fn, default=""):
    """One bad value may cost a section, never the page (the workflow would then
    drop the whole day's data)."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard] '{label}' skipped: {type(e).__name__}: {e}", file=sys.stderr)
        return default


def _with_keys(ins, book):
    """Give the open instruction and each question its database key. An empty or
    repeated key gets no buttons, because two cards would share one answer."""
    seen = set()

    def keyed(x):
        k = answer_key(x.get("id"))
        if not k or k in seen:
            print(f"[dashboard] no answer buttons for id {x.get('id')!r}: empty or repeated", file=sys.stderr)
            k = ""
        seen.add(k)
        return {**x, "_key": k}
    ins = keyed(ins) if ins else None
    return ins, {**_d(book), "questions": [keyed(q) for q in _l(_d(book).get("questions")) if isinstance(q, dict)]}


NAV = (("news", "What happened"), ("wait", "Price chart"), ("plan", "My plan"), ("questions", "Questions"),
       ("prices", "Prices"), ("dates", "Dates"), ("words", "Words"))


def build(sig, snapshot, book, brief, calendar, evaluation, now, asset_notes=None):
    """(top_html, body_html, chart_json). Sections that lack data are left out."""
    signals = [s for s in _l(_d(sig).get("signals")) if isinstance(s, dict) and isinstance(s.get("ticker"), str) and s["ticker"]]
    cal_by_id = {e["id"]: e for e in _l(_d(calendar).get("events")) if isinstance(e, dict) and isinstance(e.get("id"), str)}
    venue, brief = _d(_d(sig).get("venue_health")), _d(brief)
    ins, book = _try("questions", lambda: _with_keys(pending_instruction(book), book), (None, _d(book)))
    wrote = _dt(brief.get("updated"))
    fresh = bool(wrote and (now - wrote).total_seconds() / 3600 <= BRIEF_STALE_H)
    state = binance_state(venue, brief, now)
    hold = state not in ("ok", "warn")
    verdicts = _d(_d(evaluation).get("verdict"))
    proven = bool(verdicts) and all(v == "positive spread" for v in verdicts.values())

    def top(nav):
        names = {s["ticker"]: s.get("name") for s in signals}
        exits = [x for x in (planned_exit(p, names) for p in _l(_d(sig).get("portfolio")) if isinstance(p, dict)) if x]
        crypto_ok = any(s.get("kind") == "crypto" and verdict(s)[1] == "go" for s in signals)
        broker = _d(book.get("monthly_plan")).get("stocks_account_open") is not False
        head, is_todo = headline(ins, exits, state, crypto_ok)
        same_day = fresh and (wrote + DUBAI).date() == (now + DUBAI).date()
        if hold:
            sub = "Your list can wait. I'll say here when it's OK to continue."
        elif exits:
            sub = "This is the price we planned for. The details are in the list."
        else:
            sub = (str(brief.get("sub") or "") if same_day else "") or (
                "Everything else can wait." if ins else
                "I'll write the steps first, so please don't buy on your own." if crypto_ok else "Your money can stay where it is.")
        return hero(_d(sig).get("generated_at_utc"), head, is_todo, sub,
                    answers(signals, state, _num(venue.get("usdt_usd_kraken")), cal_by_id, broker),
                    todo_card(ins, exits, hold, crypto_ok), nav)

    body = [(i, h) for i, h in (
        ("news", _try("news", lambda: news_section(brief, fresh))),
        ("wait", _try("chart", lambda: chart_section(signals))),
        ("plan", _try("plan", lambda: plan_section(book))),
        ("questions", _try("questions", lambda: questions_section(book, now))),
        ("prices", _try("prices", lambda: prices_section(
            signals, cal_by_id, lambda s: latest_plain_note(_d(asset_notes).get(s["ticker"]), now), proven, snapshot, hold))),
        ("dates", _try("dates", lambda: dates_section(brief, calendar, now))),
        ("words", words_section())) if h]
    have = {i for i, _ in body}
    nav = [(i, label) for i, label in NAV if i in have] + [("details", "All the numbers")]
    top_html = _try("top", lambda: top(nav), '<header class="band top"><div class="wrap"><p class="stamp" id="stamp"></p>'
                    '<h1 id="h1">Not checked today.</h1><p class="sub" id="sub">Something went wrong with this page. '
                    'Ask me in the chat before you buy or sell.</p></div></header>')
    data = _try("chart data", lambda: chart_data(signals, snapshot), {"dates": {}, "a": {}})
    return top_html, "\n".join(h for _, h in body), json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")

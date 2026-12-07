#!/usr/bin/env python3
"""Phone push from GitHub Actions (ntfy and/or Telegram), limited to the push
policy in ADVISOR.md step 5:

  * a venue_health alert with severity "actionable" (and the all-clear when it
    passes), and
  * stop_hit / target_hit on a CONFIRMED holding (fill.state "confirmed" or
    "CONFIRMED by user <date> ...", or confirmed: true on the holding).

Nothing else is pushed: band changes, RSI/MACD, big moves, data_health and
event_gate alerts stay on the dashboard. Unconfirmed positions never push.

Configuration (Actions secrets, read from the environment, never printed):
  NTFY_TOPIC                          -> POST https://ntfy.sh/<topic>
  TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID -> Bot API sendMessage
Either, both or neither may be set; with neither, send() returns False and
nothing happens.

State lives in advisor/data/alert_state.json: per-key 6h cooldown, open venue
alerts (for the all-clear) and a short log. Push text carries tickers and
actions only - never amounts or balances.

    python advisor/notify.py      # reads data/alerts.json + signals.json
"""
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
STATE_PATH = DATA_DIR / "alert_state.json"
ALERTS_PATH = DATA_DIR / "alerts.json"
SIGNALS_PATH = DATA_DIR / "signals.json"
SENTINEL_PATH = DATA_DIR / "sentinel.json"
PORTFOLIO_PATH = DATA_DIR / "portfolio.json"

TIMEOUT = 15
COOLDOWN_H = 6
MAX_LEN = 200
LOG_KEEP = 50
HOLDING_TYPES = ("stop_hit", "target_hit")
NTFY_PRIORITIES = ("min", "low", "default", "high", "urgent", "1", "2", "3", "4", "5")
UA = "advisor-notify/1.0"


# --------------------------------------------------------------------- config / secrets

def _env(name):
    v = os.environ.get(name)
    return v.strip() if isinstance(v, str) and v.strip() else None


def configured():
    """True when at least one push channel has its secrets set."""
    return bool(_env("NTFY_TOPIC") or (_env("TELEGRAM_BOT_TOKEN") and _env("TELEGRAM_CHAT_ID")))


def _redact(text):
    """Remove any secret value from a string before it is logged."""
    s = str(text)
    for name in ("NTFY_TOPIC", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        v = _env(name)
        if v:
            s = s.replace(v, "***")
            s = s.replace(urllib.parse.quote(v, safe=""), "***")
    return s


def _log(msg):
    print(f"[notify] {_redact(msg)}", file=sys.stderr)


# --------------------------------------------------------------------- text hygiene

_ASCII = {"—": "-", "–": "-", "‘": "'", "’": "'", "“": '"', "”": '"',
          "…": "...", "−": "-", " ": " "}
_CCY = r"(?:AED|USD|USDT|USDC|FDUSD|EUR|GBP|Dhs?|dirhams?)"
_NUM = r"\d[\d,]*(?:\.\d+)?"
_SCALE = r"(?:\s?(?:[kKmMbB]n?|million|billion|thousand)\b)?"
_AMOUNT_RES = [
    re.compile(r"[$€£]\s?" + _NUM + _SCALE),                       # $1,200  $6.3B
    re.compile(r"(?<![/\w])" + _CCY + r"\s?" + _NUM + _SCALE),                 # AED 400, USDT 25
    re.compile(r"\b" + _NUM + _SCALE + r"\s?" + _CCY + r"\b(?!/)"),            # 400 AED, 25 USDT
    # coin / share quantities: 0.0012 BTC, 40 shares
    re.compile(r"\b" + _NUM + r"\s?(?:BTC|ETH|SOL|BNB|XRP|ADA|AVAX|LINK|TON|LTC|DOGE|TRX|DOT"
               r"|shares?|units?)\b(?!/)", re.I),
]
_BALANCE_RE = re.compile(r"\b(balance|balances|qty|quantity|position size|holding of|worth)\b[:\s]*"
                         + _NUM + _SCALE, re.I)


def scrub(text, limit=MAX_LEN):
    """Push-safe text: no money amounts or balances, single line, <= limit chars.
    Rates such as 'USDT/USD 0.9850' and percentages are kept."""
    s = str(text or "")
    for rx in _AMOUNT_RES:
        s = rx.sub("[amount]", s)
    s = _BALANCE_RE.sub(lambda m: m.group(1) + " [hidden]", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > limit:
        s = s[: limit - 3].rstrip() + "..."
    return s


def _header_safe(s, limit=120):
    s = "".join(_ASCII.get(ch, ch) for ch in str(s or ""))
    s = s.encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[\r\n\t]+", " ", s).strip()
    return s[:limit]


# --------------------------------------------------------------------- send

def _post(url, data, headers):
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"User-Agent": UA, **headers})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.status, resp.read()


def send(title, message, priority="default", tags=None):
    """Push one message to every configured channel. True if any accepted it.
    Returns False silently when nothing is configured; never raises."""
    try:
        if not configured():
            return False
        title = scrub(title, 80)
        message = scrub(message)
        ok = False
        topic = _env("NTFY_TOPIC")
        if topic:
            try:
                server = (_env("NTFY_SERVER") or "https://ntfy.sh").rstrip("/")
                prio = str(priority).lower() if str(priority).lower() in NTFY_PRIORITIES else "default"
                headers = {"Title": _header_safe(title), "Priority": prio,
                           "Content-Type": "text/plain; charset=utf-8"}
                if tags:
                    tag_list = [tags] if isinstance(tags, str) else list(tags)
                    headers["Tags"] = _header_safe(",".join(str(t) for t in tag_list), 200)
                status, _ = _post(f"{server}/{urllib.parse.quote(topic, safe='')}",
                                  message.encode("utf-8"), headers)
                ok = ok or 200 <= status < 300
            except Exception as e:  # noqa: BLE001
                _log(f"ntfy send failed: {type(e).__name__}: {_redact(str(e))[:120]}")
        token, chat = _env("TELEGRAM_BOT_TOKEN"), _env("TELEGRAM_CHAT_ID")
        if token and chat:
            try:
                body = urllib.parse.urlencode({"chat_id": chat, "text": f"{title}\n{message}",
                                               "disable_web_page_preview": "true"}).encode()
                status, raw = _post(f"https://api.telegram.org/bot{token}/sendMessage", body,
                                    {"Content-Type": "application/x-www-form-urlencoded"})
                try:
                    tg_ok = bool(json.loads(raw.decode("utf-8")).get("ok"))
                except Exception:  # noqa: BLE001
                    tg_ok = 200 <= status < 300
                ok = ok or tg_ok
            except Exception as e:  # noqa: BLE001
                _log(f"telegram send failed: {type(e).__name__}: {_redact(str(e))[:120]}")
        return ok
    except Exception as e:  # noqa: BLE001
        _log(f"send error: {type(e).__name__}")
        return False


_REAL_SEND = send   # process_alerts no-ops when this is the sender and nothing is configured


# --------------------------------------------------------------------- state

def _iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse(s):
    if not isinstance(s, str) or not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def load_state(path):
    try:
        st = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(st, dict):
            raise ValueError
    except Exception:  # noqa: BLE001
        st = {}
    st.setdefault("schema", 1)
    if not isinstance(st.get("keys"), dict):
        st["keys"] = {}
    if not isinstance(st.get("active_venue"), dict):
        st["active_venue"] = {}
    if not isinstance(st.get("log"), list):
        st["log"] = []
    return st


def save_state(path, st):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def _cooling(st, key, now, hours=COOLDOWN_H):
    last = _parse((st["keys"].get(key) or {}).get("last_sent_utc"))
    return last is not None and now - last < timedelta(hours=hours)


def _mark_sent(st, key, now, title):
    k = st["keys"].setdefault(key, {})
    k["last_sent_utc"] = _iso(now)
    k["count"] = int(k.get("count") or 0) + 1
    st["log"].append({"at_utc": _iso(now), "key": key, "title": title})
    st["log"] = st["log"][-LOG_KEEP:]


# --------------------------------------------------------------------- policy

_CONFIRMED_RE = re.compile(r"^confirmed(?:\s+by\s+user\s+\d{4}-\d{2}-\d{2}\b.*)?$", re.S)


def _is_confirmed_word(v):
    """Exactly 'confirmed', or the book's own style 'CONFIRMED by user
    2026-10-19 - ...' (portfolio.json cash.fill.state). 'unconfirmed', 'not
    confirmed' and 'CONFIRMED pending ...' never match."""
    s = str(v or "").strip().lower()
    return bool(_CONFIRMED_RE.match(s))


def confirmed_tickers(portfolio):
    """Tickers of holdings the user has CONFIRMED (fill.state 'confirmed' or
    'CONFIRMED by user ...', or an explicit confirmed flag/status)."""
    out = set()
    hs = portfolio.get("holdings") if isinstance(portfolio, dict) else None
    for h in hs if isinstance(hs, list) else []:
        if not isinstance(h, dict) or not h.get("ticker"):
            continue
        fill = h.get("fill") if isinstance(h.get("fill"), dict) else {}
        if (_is_confirmed_word(fill.get("state")) or h.get("confirmed") is True
                or _is_confirmed_word(h.get("status"))):
            out.add(str(h["ticker"]))
    return out


def _is_crypto(ticker):
    return str(ticker).upper().endswith("USDT")


def _nice(ticker):
    t = str(ticker or "").strip()
    return t.title() if t.isupper() and len(t) > 4 and not _is_crypto(t) else t


def _target_level(alert):
    m = re.search(r"TARGET\s*([12])", str(alert.get("msg") or ""), re.I)
    return m.group(1) if m else None


def holding_push(alert):
    """(key, title, message, priority, tags) for a stop/target alert."""
    t = str(alert.get("ticker"))
    crypto = _is_crypto(t)
    if alert.get("type") == "stop_hit":
        act = "convert to USDT now" if crypto else "exit at the next session open"
        return (f"stop_hit:{t}", f"{t} stop hit",
                f"{t}: STOP HIT on the daily close. Plan: {act}. Details on the dashboard.",
                "high", ["warning"])
    lvl = _target_level(alert)
    if lvl == "2":
        act = "convert the rest to USDT" if crypto else "take the remaining profit"
    else:
        act = "convert half to USDT, stop to entry" if crypto else "take half off, stop to entry"
    label = f"TARGET {lvl}" if lvl else "TARGET"
    return (f"target_hit:{t}:{lvl or 'x'}", f"{t} target reached",
            f"{t}: {label} reached on the daily close. Plan: {act}. Details on the dashboard.",
            "high", ["dart"])


def venue_push(alert):
    """Action first (the reasons may be cut at MAX_LEN, the action never is)."""
    t = str(alert.get("ticker") or "VENUE")
    msg = str(alert.get("msg") or "")
    m = re.search(r"alert:\s*(.*?)(?:\.\s*No new deposits.*)?$", msg, re.S | re.I)
    reasons = (m.group(1) if m else msg).strip().rstrip(".")
    text = f"{t}: no new deposits until this clears." + (f" {reasons}." if reasons else "")
    return (f"venue_health:{t}", f"{_nice(t)} venue alert", scrub(text), "urgent", ["rotating_light"])


def venue_clear_push(ticker, status=None):
    t = str(ticker)
    tail = f" (status now {status})" if status and status not in ("ok",) else ""
    return (f"venue_health:{t}:clear", f"{_nice(t)} all clear",
            f"{t}: venue alert cleared{tail}. Venue checks are back within limits; "
            f"the normal plan applies again.", "default", ["white_check_mark"])


def _load_portfolio(portfolio):
    if isinstance(portfolio, dict):
        return portfolio
    path = portfolio or PORTFOLIO_PATH
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def process_alerts(alerts, state_path=STATE_PATH, now=None, portfolio=None, send_fn=None,
                   venue_status=None):
    """Push what the policy allows; returns the list of pushes actually sent
    ([{key, title, message, kind}]). Never raises.

    alerts        list of {ticker, severity, type, msg} (or the alerts.json doc)
    portfolio     dict or path; default data/portfolio.json (confirmed holdings)
    send_fn       replacement for send(title, message, priority, tags) (tests)
    venue_status  signals.json venue_health.status, if known. 'unknown' (feeds
                  down) or 'alert' holds an open venue alert instead of declaring
                  the all-clear; 'ok'/'warn'/None let it clear.

    Cooldown: one push per key per 6h (keys venue_health:<T>, venue_health:<T>:clear,
    stop_hit:<T>, target_hit:<T>:<1|2>). A failed send is not recorded, so it is
    retried next run. After an all-clear, a returning alert is pushed at once; if
    an alert clears again within 6h of the last all-clear, the clear is held
    (clear_pending) until its cooldown ends, so the user is never left believing
    a live alert has cleared.
    """
    sent = []
    try:
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        sender = send_fn or send
        if sender is _REAL_SEND and not configured():
            # No push channel: a true no-op. No state is written either, so a
            # repository without secrets never commits alert_state.json churn.
            return sent
        if isinstance(alerts, dict):
            alerts = alerts.get("alerts")
        alerts = [a for a in (alerts or []) if isinstance(a, dict)]
        st = load_state(state_path)
        before = json.dumps({k: v for k, v in st.items() if k != "updated_utc"}, sort_keys=True)
        confirmed = confirmed_tickers(_load_portfolio(portfolio))

        def push(key, title, message, prio, tags, kind):
            ok = False
            try:
                ok = bool(sender(title, message, prio, tags))
            except Exception as e:  # noqa: BLE001
                _log(f"sender raised {type(e).__name__}")
            if ok:
                _mark_sent(st, key, now, title)
                sent.append({"key": key, "title": title, "message": message, "kind": kind})
            return ok

        # 1) venue alerts (actionable only)
        venue_now = set()
        for a in alerts:
            if a.get("type") != "venue_health" or a.get("severity") != "actionable":
                continue
            key, title, msg, prio, tags = venue_push(a)
            t = str(a.get("ticker") or "VENUE")
            venue_now.add(t)
            st["keys"].setdefault(key, {})["last_seen_utc"] = _iso(now)
            active = st["active_venue"].get(t)
            if active and active.get("clear_pending"):
                # the user was never told it cleared; still the same open alert
                active["clear_pending"] = False
                continue
            if _cooling(st, key, now):
                continue
            if push(key, title, msg, prio, tags, "venue_alert"):
                st["active_venue"][t] = {"since_utc": (active or {}).get("since_utc") or _iso(now),
                                         "last_alert_utc": _iso(now), "clear_pending": False}

        # 2) all-clear for venue alerts that are no longer present
        for t in list(st["active_venue"].keys()):
            if t in venue_now:
                continue
            if venue_status in ("unknown", "alert"):
                continue  # feeds down, or the caller still reports an alert: keep it open
            active = st["active_venue"][t]
            key, title, msg, prio, tags = venue_clear_push(t, venue_status)
            if not _cooling(st, key, now) and push(key, title, msg, prio, tags, "venue_clear"):
                del st["active_venue"][t]
                # a new alert after an all-clear must go out at once
                st["keys"].get(f"venue_health:{t}", {}).pop("last_sent_utc", None)
            else:
                active["clear_pending"] = True

        # 3) stop / target hits on confirmed holdings only
        for a in alerts:
            if a.get("type") not in HOLDING_TYPES:
                continue
            t = str(a.get("ticker") or "")
            if not t or t not in confirmed:
                continue  # portfolio.json is the only source of confirmation
            key, title, msg, prio, tags = holding_push(a)
            st["keys"].setdefault(key, {})["last_seen_utc"] = _iso(now)
            if _cooling(st, key, now):
                continue
            push(key, title, msg, prio, tags, a.get("type"))

        after = json.dumps({k: v for k, v in st.items() if k != "updated_utc"}, sort_keys=True)
        if after != before or not Path(state_path).exists():
            st["updated_utc"] = _iso(now)
            save_state(state_path, st)  # unchanged state is not rewritten (no empty commits)
    except Exception as e:  # noqa: BLE001
        _log(f"process_alerts error: {type(e).__name__}: {_redact(str(e))[:160]}")
    return sent


SENTINEL_RECENT_H = 3


def confirm_venue(alerts, status, prev_status, sentinel=None, now=None):
    """Two consecutive checks before a venue push OR an all-clear (one bad
    Kraken/Coinbase/DefiLlama print must not send 'no new deposits', and a peg
    hovering at the line must not flap alert/clear/alert).

    The daily run's 'previous check' is the previous signals.json
    (venue_health.prev_status) or, when it ran in the last SENTINEL_RECENT_H
    hours, the sentinel's last check. Returns (alerts, venue_status) to hand to
    process_alerts: an unconfirmed alert drops the venue alerts and reports
    'alert' (so nothing is pushed and nothing open is cleared); an unconfirmed
    recovery also reports 'alert' (hold the open alert one more check)."""
    if isinstance(now, datetime):
        now_dt = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    else:
        now_dt = _parse(now) or datetime.now(timezone.utc)
    prevs = [prev_status]
    checks = (sentinel or {}).get("checks") if isinstance(sentinel, dict) else None
    if isinstance(checks, list) and checks and isinstance(checks[-1], dict):
        try:
            t = _parse(checks[-1].get("utc"))
            if t is not None and now_dt is not None and \
                    0 <= (now_dt - t).total_seconds() <= SENTINEL_RECENT_H * 3600:
                prevs.append(checks[-1].get("status"))
        except Exception:  # noqa: BLE001
            pass
    items = alerts.get("alerts") if isinstance(alerts, dict) else alerts
    items = items if isinstance(items, list) else []
    non_venue = [a for a in items if not (isinstance(a, dict) and a.get("type") == "venue_health")]
    if status == "alert" and "alert" not in prevs:
        out = non_venue
    elif status in ("ok", "warn") and "alert" in prevs:
        out, status = non_venue, "alert"
    else:
        return alerts, status
    if isinstance(alerts, dict):
        return dict(alerts, alerts=out), status
    return out, status


def main(alerts_path=None, signals_path=None, state_path=None, portfolio_path=None, now=None,
         sentinel_path=None):
    try:
        def read(p, default):
            try:
                return json.loads(Path(p).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return default
        alerts = read(alerts_path or ALERTS_PATH, {})
        sig = read(signals_path or SIGNALS_PATH, {})
        vh = sig.get("venue_health") if isinstance(sig, dict) else None
        status = vh.get("status") if isinstance(vh, dict) else None
        prev = vh.get("prev_status") if isinstance(vh, dict) else None
        alerts, status = confirm_venue(alerts, status, prev, read(sentinel_path or SENTINEL_PATH, {}),
                                       now)
        sent = process_alerts(alerts, state_path or STATE_PATH, now,
                              portfolio=portfolio_path or PORTFOLIO_PATH, venue_status=status)
        chan = "configured" if configured() else "not configured"
        print(f"[notify] push channels {chan}; {len(sent)} sent"
              + ("".join(f"\n  - {s['title']}" for s in sent)))
    except Exception as e:  # noqa: BLE001
        _log(f"main error: {type(e).__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Headline watcher: RSS + Binance announcements -> advisor/data/news.json.

    python advisor/news.py

news.json = {"generated_at_utc", "items": [...], "feeds": {NAME: {ok, count, error}}}
Each item: id (sha1(link)[:12]), title, link, source, source_tier
(primary | secondary | tertiary), published_utc, tags, tickers, plus feed and
first_seen_utc. The file is a rolling 7 days, deduplicated by id, newest first.

Tags are keyword rules (tag_item): venue, stablecoin, regulation, macro_event,
uae_market, gulf_security, offer_delisting. `venue` means an INCIDENT at
Binance (hack, exploit, outage, frozen/suspended withdrawals...), not every
Binance mention; routine network-upgrade suspensions are excluded.

Headlines are context: they may VETO new buys (via overlays/venue_health) but
never trigger one. Stdlib only; every request has a timeout; a failing feed is
recorded and never stops the others; main() never raises.
"""
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
NEWS_PATH = DATA_DIR / "news.json"
WATCHLIST_PATH = HERE / "watchlist.json"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")
TIMEOUT = 15
KEEP_DAYS = 7
MAX_ITEMS = 800

BINANCE_LIST_URL = ("https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
                    "?type=1&pageNo=1&pageSize=20")
BINANCE_ARTICLE_URL = "https://www.binance.com/en/support/announcement/{code}"


def gnews_url(query, window="2d"):
    q = f"{query} when:{window}"
    return ("https://news.google.com/rss/search?q=" + urllib.parse.quote_plus(q)
            + "&hl=en-AE&gl=AE&ceid=AE:en")


# name -> (kind, url, tier, display source or None = use the item's publisher)
FEEDS = {
    "binance_announcements": ("binance", BINANCE_LIST_URL, "primary", "Binance"),
    "cointelegraph": ("rss", "https://cointelegraph.com/rss", "secondary", "Cointelegraph"),
    "theblock": ("rss", "https://www.theblock.co/rss.xml", "secondary", "The Block"),
    "decrypt": ("rss", "https://decrypt.co/feed", "secondary", "Decrypt"),
    "gnews_binance": ("gnews", gnews_url("Binance (hack OR withdrawal OR suspend OR exploit OR outage)"),
                      "tertiary", None),
    "gnews_tether": ("gnews", gnews_url("Tether USDT (depeg OR freeze OR redemption)"), "tertiary", None),
    "gnews_uae": ("gnews", gnews_url('(DFM OR ADX OR Emaar OR "Emirates NBD" OR Aldar OR FAB)'),
                  "tertiary", None),
    "gnews_gulf": ("gnews", gnews_url("(Fujairah OR Hormuz OR UAE attack)"), "tertiary", None),
}
TIER_RANK = {"primary": 0, "secondary": 1, "tertiary": 2}

TAGS = ("venue", "stablecoin", "regulation", "macro_event", "uae_market", "gulf_security",
        "offer_delisting")


# --------------------------------------------------------------------- http

def http_get(url, timeout=TIMEOUT, headers=None, retries=1):
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.8",
                **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:  # noqa: BLE001 - recorded per feed
            last = e
            if attempt < retries:
                time.sleep(1.0 + attempt)
    raise RuntimeError(f"{type(last).__name__}: {str(last)[:160]}")


# --------------------------------------------------------------------- small helpers

def decode_body(body):
    """bytes -> str using the XML declaration's encoding when there is one."""
    m = re.match(rb"^(?:\xef\xbb\xbf)?\s*<\?xml[^>]*encoding=[\"']([A-Za-z0-9._-]+)", body or b"")
    enc = m.group(1).decode("ascii") if m else "utf-8"
    try:
        return body.decode(enc, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def item_id(link):
    return hashlib.sha1((link or "").encode("utf-8")).hexdigest()[:12]


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds") if dt else None


def parse_date(s):
    """RFC 822 (RSS pubDate) or ISO 8601 (Atom/dc:date) -> aware UTC datetime or None."""
    if not s or not isinstance(s, str):
        return None
    s = s.strip()
    try:
        dt = parsedate_to_datetime(s)
        if dt is not None:
            return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError):
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except ValueError:
        return None


_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(s):
    s = html.unescape(_TAG_RE.sub(" ", s or ""))
    return re.sub(r"\s+", " ", s).strip()


def _local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _child(el, name):
    for c in el:
        if _local(c.tag) == name:
            return c
    return None


def _child_text(el, *names):
    """Text of the first child named like one of `names` (in order) that has text;
    an empty <atom:link/> before the real <link> is skipped."""
    for n in names:
        for c in el:
            if _local(c.tag) == n and (c.text or "").strip():
                return c.text.strip()
    return None


# --------------------------------------------------------------------- parsers (pure)

def _strip_publisher(title, publisher):
    if publisher:
        suffix = " - " + publisher
        if title.endswith(suffix) and len(title) > len(suffix):
            return title[: -len(suffix)].rstrip()
    return title


def _rss_regex_fallback(xml_text):
    """Very forgiving <item>/<entry> extraction for feeds that are not well-formed XML."""
    out = []
    for block in re.findall(r"<(?:item|entry)\b[^>]*>(.*?)</(?:item|entry)>", xml_text, re.S | re.I):
        def grab(tag):
            m = re.search(rf"<{tag}\b[^>]*>(.*?)</{tag}>", block, re.S | re.I)
            if not m:
                return None
            v = m.group(1)
            v = re.sub(r"^\s*<!\[CDATA\[(.*?)\]\]>\s*$", r"\1", v, flags=re.S)
            return v.strip()
        link = grab("link")
        if not link:
            m = re.search(r"<link\b[^>]*href=[\"']([^\"']+)[\"']", block, re.I)
            link = m.group(1) if m else grab("guid")
        src = grab("source")
        out.append({"title": grab("title"), "link": html.unescape(link or ""),
                    "date": grab("pubDate") or grab("published") or grab("updated") or grab("dc:date"),
                    "publisher": clean_text(src) if src else None})
    return out


def parse_rss(xml_text, source, use_publisher=False):
    """RSS 2.0 or Atom text -> [{title, link, source, published_utc, publisher}].

    `use_publisher`: aggregator feeds (Google News) carry the real outlet in
    <source>; the item's source becomes that outlet and the ' - Outlet' title
    suffix is removed. Items without title or link are dropped."""
    raw = []
    text = xml_text or ""
    if isinstance(text, bytes):
        text = decode_body(text)
    # the text is already decoded: drop the declaration (its encoding= would now be
    # wrong, and a BOM/blank line before it is a parse error) and any DOCTYPE
    text = re.sub(r"^\ufeff?\s*<\?xml[^>]*\?>", "", text)
    text = re.sub(r"<!DOCTYPE[^>\[]*(\[.*?\])?\s*>", "", text, flags=re.S | re.I)
    try:
        root = ET.fromstring(text.encode("utf-8"))
        for el in root.iter():
            name = _local(el.tag)
            if name not in ("item", "entry"):
                continue
            link = _child_text(el, "link")
            if not link:
                for c in el:
                    if _local(c.tag) == "link" and c.get("href") and c.get("rel", "alternate") == "alternate":
                        link = c.get("href")
                        break
            if not link:
                g = _child(el, "guid")
                if g is not None and (g.text or "").strip().startswith("http"):
                    link = g.text.strip()
            src = _child(el, "source")
            publisher = clean_text(src.text) if src is not None and src.text else None
            raw.append({"title": _child_text(el, "title"), "link": link,
                        "date": _child_text(el, "pubDate", "published", "updated", "date", "issued"),
                        "publisher": publisher})
    except ET.ParseError:
        raw = _rss_regex_fallback(text)
    out = []
    for r in raw:
        title = clean_text(r.get("title"))
        link = (r.get("link") or "").strip()
        if not title or not link:
            continue
        publisher = r.get("publisher") or None
        if use_publisher and publisher:
            title = _strip_publisher(title, publisher)
        out.append({"title": title, "link": link,
                    "source": (publisher if (use_publisher and publisher) else source),
                    "published_utc": iso(parse_date(r.get("date"))),
                    "publisher": publisher})
    return out


def parse_binance_announcements(payload):
    """bapi cms article list -> [{title, link, source, published_utc, catalog}]."""
    if not isinstance(payload, dict):
        raise ValueError("binance: not a JSON object")
    code = str(payload.get("code", "000000"))
    if code not in ("000000", "0"):
        raise ValueError(f"binance: code {code} {payload.get('message') or ''}".strip())
    data = payload.get("data") or {}
    cats = data.get("catalogs") if isinstance(data, dict) else None
    if not isinstance(cats, list):
        raise ValueError("binance: no catalogs")
    out = []
    for cat in cats:
        if not isinstance(cat, dict):
            continue
        cname = cat.get("catalogName")
        for a in cat.get("articles") or []:
            if not isinstance(a, dict) or not a.get("title") or not a.get("code"):
                continue
            pub = None
            try:
                ms = float(a.get("releaseDate"))
                pub = datetime.fromtimestamp(ms / 1000.0 if ms > 1e11 else ms, tz=timezone.utc)
            except (TypeError, ValueError, OverflowError, OSError):
                pass
            out.append({"title": clean_text(a["title"]),
                        "link": BINANCE_ARTICLE_URL.format(code=urllib.parse.quote(str(a["code"]))),
                        "source": "Binance", "published_utc": iso(pub), "catalog": cname})
    return out


# --------------------------------------------------------------------- tagging (pure)

def _rx(p, cs=False):
    return re.compile(p, 0 if cs else re.I)


_BINANCE = _rx(r"\bbinance\b")
# "post-hack" / "pre-hack" refer back to a past incident ("USDC balance hits a
# post-hack high" is good news), not to a new one.
_VENUE_STRONG = _rx(r"(?<!post-)(?<!pre-)\b(hack(?:ed|s|er|ers)?|exploit(?:ed|s)?|breach(?:ed|es)?|stolen|theft|"
                    r"drain(?:ed|s)?|heist|insolv\w*|bankrupt\w*|outages?|bank run|compromised|"
                    r"(?:data )?leak(?:ed|s)?|liquidity crisis|security incident)\b")
_VENUE_WEAK = _rx(r"\b(suspend(?:s|ed|ing)?|suspension|halt(?:s|ed|ing)?|paus(?:e|es|ed|ing)|"
                  r"freez(?:e|es|ing)|froze|frozen|withdrawals? (?:delay|disrupt|issue|problem)\w*|"
                  r"(?:delay|disrupt)\w* (?:to |of |in )?withdrawals?)\b")
_VENUE_ROUTINE = _rx(r"\b(network upgrade|upgrade|hard ?fork|maintenance|token swap|swap|rebrand\w*|"
                     r"migration|redenomination|airdrop|trading pairs?|trading bots?|margin|futures|conversions?|"
                     r"contracts?|delist\w*|earn|convert|launchpool|megadrop|simple earn|"
                     r"perpetual|options|copy trading)\b")
# Follow-ups to the KNOWN Oct 29 2026 hack (~$6.3B) are not a new incident:
# retrospectives, remediation, the hacker moving or selling coins, court and
# regulator follow-ups. Two such headlines in 6 h set venue_health to 'warn' on
# 2026-12-10 (staff-laptop rules "after $6.3B hack"). A headline that ALSO says
# halt/suspend/freeze/new/again stays a venue incident.
_KNOWN_INCIDENT = _rx(r"(\$\s?6\.3\d?\s?(?:b|bn|billion)\b|\b6\.3\d?\s?(?:b|bn|billion)\b|october hack|oct(?:ober)? 29|"
                      r"binance hack(?:er|ers)?\b|hack-linked|tied to (?:the )?binance hack|after (?:the |its |record )?"
                      r"(?:\$?6\.3\d?\s?(?:b|bn|billion) )?(?:crypto )?hack|"
                      # 2026-12-27: the WSJ report (Dec 25) on North Korean access to Binance
                      # staff computers over the past year - fixed, no losses - is a known story.
                      r"staff computers|employees?(?:'s|s'|\u2019s|s\u2019)? (?:computers|laptops|devices)|facestealer|"
                      r"employees (?:were )?hacked|before the (?:big |record )?heist)")
# A NEW incident is signalled by "again" or by new/another/second... next to an
# incident noun - not by "another" alone ("hack wallet sells another $38M ETH"
# is the old hacker moving coins).
# "New Binance hack details" / "latest hack report" is new COVERAGE of a known hack.
_COVERAGE = r"(?!\s+(?:details?|revelations?|reports?|findings|probe|claims|questions|timeline|analysis)\b)"
_NEW_INCIDENT = _rx(r"\bagain\b|\b(?:new|fresh|another|second|latest)\s+(?:\w+\s+)?"
                    r"(?:hack|breach|exploit|attack|incident|halt|outage|suspension|freeze|drain)\w*\b" + _COVERAGE)
# A headline about a hack in an EARLIER year ("Binance 2019 hack: ex-employee
# details ...") is a retrospective. 2026-12-14: four such headlines in 6 h set
# venue_health to 'warn'.
_YEAR = _rx(r"\b(20\d\d)\b")
# Recovery / remediation stories ("Binance recovers $20.51M in ETH and ARB frozen
# by Arbitrum following October hack", "Arbitrum breaks crypto's core rule again
# to recover stolen Binance funds") are good news about a PAST incident, even when
# they say "frozen", "stolen" or "again". 2026-12-22: two such headlines in 6 h set
# venue_health to 'warn'. They stay a venue incident if they also signal a NEW
# incident next to an incident word, or a withdrawal halt.
_RECOVERY = _rx(r"\b(recover(?:s|ed|ing|y)?|return(?:s|ed|ing)?|refund(?:s|ed|ing)?|reclaim\w*|"
                r"claw(?:s|ed|ing)? back|seiz(?:e|es|ed|ure)|forfeit\w*|unfr(?:eez\w*|oze\w*)|restitution)\b")
_NEW_INCIDENT_STRICT = _rx(r"\b(?:new|fresh|another|second|latest)\s+(?:\w+\s+)?"
                           r"(?:hack|breach|exploit|attack|incident|halt|outage|suspension|freeze|drain)\w*\b" + _COVERAGE + r"|"
                           r"\b(?:hack|breach|exploit|attack|halt|suspend|outage|drain|freez|froze)\w*\s+(?:\w+\s+){0,2}again\b|"
                           r"\bagain\s+(?:\w+\s+){0,1}(?:hack|breach|exploit|attack|halt|suspend|outage|drain|freez|froze)\w*")
_WITHDRAWAL_HALT = _rx(r"\b(?:halt|suspend|paus|freez|froze|stop|block|disrupt|delay)\w*\s+(?:\w+\s+){0,2}withdrawals?\b|"
                       r"\bwithdrawals?\s+(?:\w+\s+){0,2}(?:halt|suspend|paus|frozen|froze|stop|block|disrupt|delay)\w*")
# A third-party incident inside the self-custody Binance Wallet ("Binance Wallet
# suspends Relay after security incident", "... after third-party security
# incident") is not an exchange incident; nor is Binance WARNING users about a
# device flaw ("Binance warns iPhone users to update over d0wnp0ur iOS exploit").
# 2027-01-02: such headlines set venue_health to 'warn'. A withdrawal halt, or a
# new-incident word, keeps either a venue incident.
_WALLET_THIRD_PARTY = _rx(r"\bbinance (?:web3 )?wallet\b(?=.*\b(?:third[- ]party|relay|bridges?|partners?|dapps?|protocols?)\b)")
_DEVICE_ADVISORY = _rx(r"\bbinance (?:warns?|urges?|alerts?|advises?|tells)\b"
                       r"(?=.*\b(?:iphones?|ipads?|ios|android|apple|safari|chrome|browsers?|devices?)\b)"
                       r"(?=.*\b(?:updat\w*|patch\w*|exploit\w*|vulnerabilit\w*|flaws?)\b)")
# "Binance will suspend MUUB deposits, withdrawals and some conversions": a
# scheduled notice for ONE token (network upgrade, dividend, delisting) - not a
# venue incident, unless the token is a stablecoin the user holds.
_SINGLE_TOKEN_NOTICE = _rx(r"\bwill (?:temporarily )?(?:suspend|halt|pause)\b", cs=False)
_TOKEN_SYM = re.compile(r"\b([A-Z][A-Z0-9]{1,9})\b")
_NOT_A_TOKEN = {"BINANCE", "USDT", "USDC", "FDUSD", "USD", "ALL", "BNB", "UAE", "US", "EU", "FT"}

_STABLE_ENTITY = _rx(r"\b(tether|stablecoins?|depeg\w*|de-peg\w*|usdc|fdusd|first digital|usde|ethena|paxos)\b")
_STABLE_CS = _rx(r"\b(Circle|DAI|PYUSD)\b", cs=True)
_USDT_SOLO = _rx(r"(?<![/\w])usdt\b(?!\s*/)")
_STABLE_RISK = _rx(r"\b(freez\w*|froze|frozen|redemptions?|redeem\w*|reserves?|attestation|"
                   r"blacklist\w*|peg|mint(?:s|ed)?|burn(?:s|ed)?|supply|audit)\b")
_REG = _rx(r"\b(regulat\w*|lawsuits?|sues?|sued|court|judge|ban(?:s|ned)?|licen[cs]\w*|vara|adgm|"
           r"fsra|dfsa|mica|sanction\w*|enforcement|aml|kyc|compliance|fined|fines|penalt\w*|"
           r"probe|investigat\w*|crackdown|legislat\w*|lawmakers?|doj|ofac|fatf|"
           r"charged|indict\w*|prosecut\w*|subpoena\w*|(?:crypto|stablecoin|market structure|"
           r"genius|clarity) (?:act|bill))\b")
_REG_CS = _rx(r"\b(SEC|CFTC|SCA|FCA|DOJ|ESMA)\b", cs=True)
_MACRO = _rx(r"\b(fomc|federal reserve|powell|cpi|inflation|pce|ppi|interest rates?|"
             r"rate (?:cut|hike)s?|jobs report|nonfarm|non-farm|payrolls|unemployment|gdp|recession|"
             r"treasury yields?|bond yields?|tariffs?|ecb|bank of japan|boj|opec\+?|central bank|"
             r"stagflation|jackson hole|dot plot|yield curve|us dollar index|dxy)\b")
_MACRO_CS = _rx(r"\bFed\b", cs=True)
_UAE = _rx(r"\b(dubai financial market|abu dhabi securities exchange|"
           r"(?:uae|dubai|abu dhabi|gulf|gcc|emirati) (?:stocks?|shares|equit\w*|markets?|index|"
           r"indices|bourses?|benchmark)|dfmgi|fadgi|dfm general index|adx general index)\b")
# Bare "DFM"/"ADX" are ambiguous (ADX Energy on the ASX, the Acura ADX, the
# ADX trend indicator): count them only with a market/UAE context word and
# none of the known false friends.
_UAE_AMBIG = _rx(r"\b(DFM|ADX)\b", cs=True)
_UAE_CTX = _rx(r"\b(uae|dubai|abu dhabi|emirat\w*|gulf|gcc|aed|dirhams?|bourses?|stocks?|shares|"
               r"equit\w*|index|listings?|listed|ipo|trading|exchange|markets?|investors?|"
               r"securities|bonds?|sukuk)\b")
_UAE_NOT = _rx(r"\b(asx|adx energy|acura|macd|rsi|indicator|dmi|trend strength|warrant)\b")
# Bare "FAB" also means the FAB-3000 bomb, Farnborough airport, the FAB awards...
_FIN_CTX = _rx(r"\b(banks?|banking|lender|shares?|stocks?|rights|dividends?|profits?|earnings|bonds?|"
               r"sukuk|loans?|abu dhabi|uae|aed|dh ?\d|capital|investors?|shareholders?|results|"
               r"ratings?|fitch|moody'?s|q[1-4]|ipo|adx|egm|wealth|mortgages?|deal|acqui\w*|"
               r"stake|financ\w*|outlook)\b")
CONTEXT_REQUIRED = {"FAB": (_FIN_CTX, _rx(r"\bFAB[-\s]?\d", cs=True))}

_GULF_DIRECT = _rx(r"\b(fujairah|hormuz|houthis?)\b")
_GULF_ACT = _rx(r"\b(attack(?:s|ed|ing)?|missiles?|drone (?:attack|strike)s?|airstrikes?|air strikes?|"
                r"strikes? on|struck|explosions?|blasts?|intercept\w*|military|warships?|naval|"
                r"tankers? (?:seized|attacked|hit)|seiz(?:ed|ure)|blockade|ceasefire|war|"
                r"escalat\w*|retaliat\w*|shelling|bomb\w*)\b")
_GULF_GEO = _rx(r"\b(uae|emirat\w*|abu dhabi|dubai|gulf|iran\w*|saudi|oman\w*|qatar\w*|bahrain\w*|"
                r"kuwait\w*|red sea|yemen\w*|strait)\b")
_OFFER = _rx(r"\b(delist\w*|de-list\w*|tender offer|takeover|buyout|buy-out|merger|merge[sd]?|"
             r"acquisitions?|acquir(?:e|es|ed|ing)|offer to (?:buy|acquire)|mandatory offer|"
             r"rights issue|squeeze[- ]out|go(?:es|ing)? private|monitoring tag|"
             r"cease trading|removal of (?:spot )?trading)\b")

_OFFER_WORD = _rx(r"\b(offers?|bids?)\b")
_DEAL_WORDS = _rx(r"\b(shares|stake|minorit\w*|per share|shareholders?|unsolicited|hostile)\b")

# Ticker aliases beyond the watchlist's own ticker/name. (regex, case_sensitive)
EXTRA_ALIASES = {
    "BTCUSDT": [(r"\bbitcoin\b", False), (r"\bBTC\b", True)],
    "ETHUSDT": [(r"\bethereum\b", False), (r"\bEther\b", True), (r"\bETH\b", True)],
    "BNBUSDT": [(r"\bBNB\b", True)],
    "SOLUSDT": [(r"\bsolana\b", False), (r"\bSOL\b", True)],
    "XRPUSDT": [(r"\bXRP\b", True), (r"\bRipple\b", True)],
    "DOGEUSDT": [(r"\bdogecoin\b", False), (r"\bDOGE\b", True)],
    "LINKUSDT": [(r"\bchainlink\b", False), (r"\bLINK\b", True)],
    "AVAXUSDT": [(r"\bAvalanche\b(?!\s+of)", True), (r"\bAVAX\b", True)],
    "ADAUSDT": [(r"\bcardano\b", False), (r"\bADA\b", True)],
    "GRAMUSDT": [(r"\btoncoin\b", False), (r"\bTON\b", True), (r"\bGRAM\b", True)],
    "LTCUSDT": [(r"\blitecoin\b", False), (r"\bLTC\b", True)],
    "EMAAR": [(r"\bEmaar\b(?!\s+Dev)", False)],
    "EMAARDEV": [(r"\bEmaar Development\b", False), (r"\bEmaar Dev\b", False)],
    "EMIRATESNBD": [(r"\bEmirates NBD\b", False), (r"\bENBD\b", True)],
    "DIB": [(r"\bDubai Islamic Bank\b", False), (r"\bDIB\b", True)],
    "SALIK": [(r"\bSalik\b", False)],
    "DEWA": [(r"\bDEWA\b", True), (r"\bDubai Electricity\b", False)],
    "TALABAT": [(r"\btalabat\b", False)],
    "AIRARABIA": [(r"\bAir Arabia\b", False)],
    "ALDAR": [(r"\bAldar\b", False)],
    "FAB": [(r"\bFirst Abu Dhabi Bank\b", False), (r"\bFAB\b", True)],
    "ADCB": [(r"\bADCB\b", True), (r"\bAbu Dhabi Commercial Bank\b", False)],
    "IHC": [(r"\bIHC\b", True), (r"\bInternational Holding\b", False)],
    "EAND": [(r"(?<![\w&])e&(?![\w&])", False), (r"\bEtisalat\b", False),
             (r"\bEmirates Telecommunications?\b", False)],
    "ADNOCGAS": [(r"\bADNOC Gas\b", False)],
    "ADIB": [(r"\bADIB\b", True), (r"\bAbu Dhabi Islamic Bank\b", False)],
    "DU": [(r"\bEmirates Integrated Telecom\w*\b", False), (r"\bdu telecom\b", False)],
    "TECOM": [(r"\bTECOM\b", False)],
    "ADPORTS": [(r"\bAD Ports\b", False), (r"\bAbu Dhabi Ports\b", False)],
    "ADNOCDRILL": [(r"\bADNOC Drilling\b", False)],
}
_ALIAS_CACHE = {}


def _watch_entries(watchlist):
    """[(ticker, name, kind)] from a watchlist dict (crypto + uae_stocks)."""
    out = []
    wl = watchlist if isinstance(watchlist, dict) else {}
    for c in wl.get("crypto") or []:
        if isinstance(c, dict) and c.get("symbol"):
            out.append((str(c["symbol"]), str(c.get("name") or ""), "crypto"))
    for s in wl.get("uae_stocks") or []:
        if isinstance(s, dict) and s.get("ticker"):
            out.append((str(s["ticker"]), str(s.get("name") or ""), "uae"))
    return out


def _aliases(watchlist):
    key = json.dumps(_watch_entries(watchlist))
    hit = _ALIAS_CACHE.get(key)
    if hit is not None:
        return hit
    table = []
    for ticker, name, kind in _watch_entries(watchlist):
        pats = list(EXTRA_ALIASES.get(ticker, []))
        if kind == "uae" and len(ticker) >= 3:
            pats.append((rf"\b{re.escape(ticker)}\b", True))
        # a name added to the watchlist later: match its name, minus a parenthetical
        nm = re.sub(r"\(.*?\)", "", name).strip()
        if ticker not in EXTRA_ALIASES and len(nm) >= 5:
            pats.append((rf"\b{re.escape(nm)}\b", False))
        rx = [re.compile(p, 0 if cs else re.I) for p, cs in pats]
        if rx:
            table.append((ticker, kind, rx))
    _ALIAS_CACHE[key] = table
    return table


def tag_item(title, watchlist):
    """(tags, tickers) for a headline. Pure keyword rules; see module docstring."""
    t = title or ""
    tags = set()
    if _BINANCE.search(t) and (_VENUE_STRONG.search(t) or (_VENUE_WEAK.search(t)
                                                          and not _VENUE_ROUTINE.search(t))):
        follow_up = _KNOWN_INCIDENT.search(t) and not (
            (_VENUE_WEAK.search(t) and not _VENUE_ROUTINE.search(t)) or _NEW_INCIDENT.search(t))
        years = [int(y) for y in _YEAR.findall(t)]
        retrospective = bool(years) and max(years) < datetime.now(timezone.utc).year \
            and not _NEW_INCIDENT.search(t)
        syms = [m for m in _TOKEN_SYM.findall(t) if m not in _NOT_A_TOKEN]
        single_token = bool(_SINGLE_TOKEN_NOTICE.search(t)) and len(syms) == 1 \
            and not _VENUE_STRONG.search(t) and not re.search(r"\b(USDT|USDC|FDUSD)\b", t)
        recovery = bool(_RECOVERY.search(t)) and not _NEW_INCIDENT_STRICT.search(t) \
            and not _WITHDRAWAL_HALT.search(t)
        adjacent = bool(_WALLET_THIRD_PARTY.search(t) or _DEVICE_ADVISORY.search(t)) \
            and not _NEW_INCIDENT_STRICT.search(t) and not _WITHDRAWAL_HALT.search(t)
        if not (follow_up or retrospective or single_token or recovery or adjacent):
            tags.add("venue")
    if _STABLE_ENTITY.search(t) or _STABLE_CS.search(t) or (_USDT_SOLO.search(t) and _STABLE_RISK.search(t)):
        tags.add("stablecoin")
    if _REG.search(t) or _REG_CS.search(t):
        tags.add("regulation")
    if _MACRO.search(t) or _MACRO_CS.search(t):
        tags.add("macro_event")
    if _GULF_DIRECT.search(t) or (_GULF_ACT.search(t) and _GULF_GEO.search(t)):
        tags.add("gulf_security")
    if _OFFER.search(t):
        tags.add("offer_delisting")
    tickers, uae_hit = [], False
    for ticker, kind, rx in _aliases(watchlist):
        if any(r.search(t) for r in rx):
            need = CONTEXT_REQUIRED.get(ticker)
            if need:
                # the bare ticker needs a finance/UAE context word; the full
                # company name ("First Abu Dhabi Bank") needs none
                full = any(r.search(t) for r in rx if r.pattern != rf"\b{re.escape(ticker)}\b")
                if not full and (not need[0].search(t) or need[1].search(t)):
                    continue
            tickers.append(ticker)
            if kind == "uae":
                uae_hit = True
                tags.add("uae_market")
    if _UAE.search(t) or (_UAE_AMBIG.search(t) and _UAE_CTX.search(t) and not _UAE_NOT.search(t)):
        tags.add("uae_market")
    # a bare 'offer'/'bid' is a corporate action only for a UAE name or with deal words
    if _OFFER_WORD.search(t) and (uae_hit or _DEAL_WORDS.search(t)):
        tags.add("offer_delisting")
    return [x for x in TAGS if x in tags], sorted(set(tickers))


# --------------------------------------------------------------------- items

def build_item(raw, feed, tier, watchlist, now):
    """Final news.json item from a parsed raw entry."""
    text = raw["title"] + (f" [{raw['catalog']}]" if raw.get("catalog") else "")
    tags, tickers = tag_item(text, watchlist)
    it = {"id": item_id(raw["link"]), "title": raw["title"], "link": raw["link"],
          "source": raw.get("source") or feed, "source_tier": tier,
          "published_utc": raw.get("published_utc"), "tags": tags, "tickers": tickers,
          "feed": feed, "first_seen_utc": iso(now)}
    if raw.get("catalog"):
        it["catalog"] = raw["catalog"]
    return it


def _item_time(it):
    return parse_date(it.get("published_utc")) or parse_date(it.get("first_seen_utc"))


def merge_items(old_items, new_items, now, watchlist=None, keep_days=KEEP_DAYS, max_items=MAX_ITEMS):
    """Rolling window merge: dedupe by id (an existing entry keeps its
    first_seen_utc; a better source tier wins), drop anything older than
    `keep_days`, re-tag everything with the current rules, newest first."""
    lo = now - timedelta(days=keep_days)
    by_id = {}
    for it in list(old_items or []) + list(new_items or []):
        if not isinstance(it, dict) or not it.get("id") or not it.get("title"):
            continue
        cur = by_id.get(it["id"])
        if cur is None:
            by_id[it["id"]] = dict(it)
            continue
        if TIER_RANK.get(it.get("source_tier"), 9) < TIER_RANK.get(cur.get("source_tier"), 9):
            keep_first = cur.get("first_seen_utc")
            cur = dict(it)
            cur["first_seen_utc"] = keep_first or it.get("first_seen_utc")
            by_id[it["id"]] = cur
        elif not cur.get("published_utc") and it.get("published_utc"):
            cur["published_utc"] = it["published_utc"]
    out = []
    for it in by_id.values():
        t = _item_time(it)
        if t is None or t < lo:
            continue
        if watchlist is not None:
            text = it["title"] + (f" [{it['catalog']}]" if it.get("catalog") else "")
            it["tags"], it["tickers"] = tag_item(text, watchlist)
        out.append(it)
    out.sort(key=lambda i: (_item_time(i), i["id"]), reverse=True)
    return out[:max_items]


# --------------------------------------------------------------------- main

def fetch_feed(name, now, watchlist, getter=http_get):
    """(items, status) for one feed; never raises."""
    kind, url, tier, display = FEEDS[name]
    try:
        body = getter(url)
        if kind == "binance":
            raws = parse_binance_announcements(json.loads(body.decode("utf-8")))
        else:
            text = decode_body(body)
            if not re.search(r"<(?:rss|feed|rdf:RDF)\b", text[:4000], re.I):
                raise ValueError("not an RSS/Atom document (blocked or challenge page?)")
            raws = parse_rss(text, display or "Google News", use_publisher=(kind == "gnews"))
        items = [build_item(r, name, tier, watchlist, now) for r in raws]
        return items, {"ok": True, "count": len(items), "error": None}
    except Exception as e:  # noqa: BLE001
        return [], {"ok": False, "count": 0, "error": str(e)[:300]}


def load_watchlist(path=WATCHLIST_PATH):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def main(out_path=None, now=None, getter=http_get, watchlist_path=None):
    try:
        now = now or datetime.now(timezone.utc)
        out_path = Path(out_path or NEWS_PATH)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        watchlist = load_watchlist(watchlist_path or WATCHLIST_PATH)
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            prev = {}
        old = prev.get("items") if isinstance(prev, dict) and isinstance(prev.get("items"), list) else []
        new, status = [], {}
        names = list(FEEDS)
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(lambda n: fetch_feed(n, now, watchlist, getter), names))
        for name, (items, st) in zip(names, results):
            new.extend(items)
            status[name] = st
        items = merge_items(old, new, now, watchlist)
        doc = {"generated_at_utc": iso(now), "items": items, "feeds": status}
        tmp = str(out_path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, out_path)
        n_ok = sum(1 for s in status.values() if s["ok"])
        tagged = {t: sum(1 for i in items if t in i["tags"]) for t in TAGS}
        print(f"[news] {n_ok}/{len(status)} feeds ok, {len(items)} items in {KEEP_DAYS}d -> {out_path}")
        for name, st in status.items():
            print(f"  {'ok  ' if st['ok'] else 'FAIL'} {name:22s} {st['count']:3d}"
                  + (f"  {st['error']}" if st["error"] else ""))
        print("  tags: " + ", ".join(f"{k}={v}" for k, v in tagged.items()))
    except Exception as e:  # noqa: BLE001 - never fail the workflow over headlines
        print(f"[news] unexpected error: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The plain-language dashboard must never contradict the engine or the ledger."""
import json
import os
import re
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import build_dashboard as bd
import simple_view as sv

NOW = datetime(2027, 1, 2, 8, 0, tzinfo=timezone.utc)
CAL = {"events": [{"id": "land", "gate": "block_new_buys", "title": "Long technical title; more", "plain": "Dubai was hit"}]}
LAND = [{"id": "land", "gate": "block_new_buys", "title": "Long technical title; more"}]


def sig(ticker="TECOM", kind="stock", signal="BUY", ok=False, gates=(), **kw):
    return {"ticker": ticker, "name": ticker.title(), "kind": kind, "signal": signal, "status": "RATED", "buy_allowed": ok,
            "gates": list(gates), "last": 90.0, "sma50": 100.0, "currency": "USD" if kind == "crypto" else "AED", "score": 1,
            "reasons": ["50-day average sloping down"], "stop_suggest": 80.0, "target1": 110.0, **kw}


def book(*ins, **kw):
    return {"instructions": list(ins), **kw}


DEC = {"id": "2026-12-01-monthly", "issued_at": "2026-12-01", "title": "your December buy", "end_state": ["old step"],
       "requires_action": False, "confirmed_at": None}
JAN = {"id": "2027-01-01-monthly", "issued_at": "2027-01-01", "title": "your January buy", "end_state": ["ledger step"],
       "requires_action": True, "confirmed_at": None}


def page(signals=(), bk=None, brief=None, venue="ok", cal=None, now=NOW, usdt=0.9988, **sig_kw):
    top, body, data = sv.build({"signals": list(signals), "generated_at_utc": "2027-01-02T07:21:00+00:00",
                                "venue_health": {"status": venue, "usdt_usd_kraken": usdt}, **sig_kw},
                               {}, bk or {}, brief or {}, cal or {}, {}, now)
    return top + body


class TodoList(unittest.TestCase):
    def test_newest_open_instruction_is_shown(self):
        """2027-01-02: the page still showed December after January was issued."""
        h = page(bk=book(DEC, JAN))
        self.assertIn("your January buy", h)
        self.assertIn("ledger step", h)
        self.assertNotIn("old step", h)
        self.assertIn('data-key="2027-01-01-monthly"', h)
        self.assertIn('<h1 id="h1" data-todo>', h)

    def test_old_duplicate_field_is_ignored(self):
        h = page(bk=book(JAN, last_action={"action": "Do the Dec 1 list", "end_state": "STALE"}))
        self.assertNotIn("STALE", h)

    def test_plain_steps_win_over_ledger_text(self):
        h = page(bk=book({**JAN, "steps": [{"do": "Buy USDT", "note": "About $163"}]}))
        self.assertIn("Buy USDT", h)
        self.assertNotIn("ledger step", h)

    def test_confirmed_means_nothing_to_do(self):
        h = page(bk=book({**JAN, "confirmed_at": "2027-01-02"}))
        self.assertIn("Nothing to do today.", h)
        self.assertNotIn("ledger step", h)


class BinanceProblem(unittest.TestCase):
    """ADVISOR.md: on `alert`, or `unknown` without a clean search, no instruction
    may say deposit. The November list once told the user to deposit after a hack."""
    JAN = {**JAN, "steps": [{"do": "Buy 600 AED of USDT"}]}
    BRIEF = {"updated": "2027-01-02T07:00:00+00:00", "sub": "No rush: any day is fine"}
    BTC = sig("BTCUSDT", "crypto", "SELL")

    def test_no_buy_step_is_shown(self):
        for venue, usdt in (("alert", 1.0), ("unknown", 1.0), (None, 1.0), ("weird", None), ("ok", 0.99), ("warn", 0.99)):
            h = page([self.BTC], book(self.JAN), self.BRIEF, venue, usdt=usdt)
            for text in ("Buy 600 AED", "any day is fine", "goes ahead", "data-todo"):
                self.assertNotIn(text, h, (venue, usdt))
            self.assertIn("on hold", h)
            self.assertIn("I did it", h)          # may have bought before the problem

    def test_headlines(self):
        for venue, usdt, want in (("alert", 1.0, "Don&#x27;t send money to Binance today."), ("ok", 0.99, "Don&#x27;t send money to Binance today."),
                                  ("unknown", 1.0, "Wait: I couldn&#x27;t check Binance today.")):
            self.assertIn(f'<h1 id="h1">{want}</h1>', page(bk=book(self.JAN), venue=venue, usdt=usdt))

    def test_clean_search_by_hand_lifts_unknown_but_never_an_alert(self):
        checked = {"binance_checked": "2027-01-02T07:30:00+00:00"}
        self.assertIn("Buy 600 AED", page(bk=book(self.JAN), brief=checked, venue="unknown"))
        self.assertNotIn("Buy 600 AED", page(bk=book(self.JAN), brief=checked, venue="alert"))
        self.assertNotIn("Buy 600 AED", page(bk=book(self.JAN), brief=checked, venue="unknown", now=NOW + timedelta(hours=25)))

    def test_steps_that_move_money_out_stay_visible(self):
        out = {"id": "2027-01-02-move", "issued_at": "2027-01-02", "requires_action": True, "steps": [{"do": "Withdraw your USDT"}]}
        self.assertIn("Withdraw your USDT", page(bk=book(out), venue="alert"))


class Headline(unittest.TestCase):
    def test_exit_beats_the_monthly_buy_and_coins_are_converted(self):
        h = page([sig("SOLUSDT", "crypto", name="Solana")], book(JAN), portfolio=[{"ticker": "SOLUSDT", "stop_hit": True}])
        self.assertIn('<h1 id="h1">Convert your Solana to USDT.</h1>', h)
        self.assertIn("It fell to the safety price.", h)
        self.assertNotIn("Sell your", h)

    def test_allowed_coin_without_a_list_says_wait_for_it(self):
        h = page([sig("SOLUSDT", "crypto", ok=True, name="Solana")])
        self.assertIn("Solana passes the rules today. Wait for my list before you buy.", h)
        self.assertNotIn("Nothing to do", h)
        self.assertNotIn("Only the small monthly buy", h)


class Verdicts(unittest.TestCase):
    def test_words_follow_the_engine(self):
        cases = [(sig(ok=True), "Can buy"), (sig(gates=LAND), "Paused"), (sig(), "Wait for a dip"),
                 (sig(signal="HOLD"), "Watch"), (sig(signal="SELL"), "Not now"), (sig(signal="STRONG SELL"), "Avoid"),
                 (sig("BTCUSDT", "crypto", "SELL"), "Monthly buy only"),
                 (sig(signal="EVENT-PINNED", status="EVENT-PINNED"), "Takeover: skip"),
                 (sig(signal="INSUFFICIENT DATA", status="INSUFFICIENT DATA"), "No rating"),
                 (sig(signal="BUY", ok=True, status="STALE DATA"), "No rating")]
        for s, want in cases:
            self.assertEqual(sv.verdict(s)[0], want, s["signal"])

    def test_no_buy_word_unless_engine_allows_it(self):
        for signal in ("STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL"):
            for gates in ((), LAND):
                self.assertNotEqual(sv.verdict(sig(signal=signal, gates=gates))[1], "go")

    def test_monthly_coins_do_not_look_paused(self):
        self.assertEqual(sv.verdict(sig("ETHUSDT", "crypto", "SELL"))[1], "fixed")

    def test_pause_does_not_hide_a_bad_price(self):
        text = "Even without the pause, there is too little to gain"
        self.assertIn(text, " ".join(sv.why(sig(gates=LAND, rr=0.4), {})))
        self.assertNotIn(text, " ".join(sv.why(sig(gates=LAND, rr=1.6), {})))

    def test_sell_levels_only_for_an_allowed_buy(self):
        self.assertIn("Sell if it falls to", sv.asset_row(sig(ok=True), {}, None, False))
        self.assertNotIn("Sell if it falls to", sv.asset_row(sig(gates=LAND), {}, None, False))


class Answers(unittest.TestCase):
    def ask(self, signals, **kw):
        return sv.answers(signals, "ok", 0.9988, {"land": CAL["events"][0]}, **kw)

    def test_shared_pause_uses_plain_words(self):
        self.assertEqual(self.ask([sig("A", gates=LAND), sig("B", gates=LAND)])[2][1:], ("Paused", "wait", "Dubai was hit."))

    def test_one_companys_event_is_not_a_market_pause(self):
        self.assertEqual(self.ask([sig("A", gates=LAND), sig("B", signal="SELL")])[2][1], "Not yet")

    def test_no_broker_means_never_possible(self):
        q = self.ask([sig("TECOM", ok=True)], broker=False)[2]
        self.assertEqual(q[1:], ("Not yet", "wait", "You need a UAE broker account first. Tecom passes the rules today."))
        q = self.ask([sig("A", gates=LAND)], broker=False)[2]
        self.assertIn("New buys are also paused: Dubai was hit.", q[3])

    def test_price_shown_only_when_it_matters(self):
        self.assertNotIn("0.998", self.ask([])[0][3])
        self.assertIn("$0.990", sv.answers([], "peg", 0.99, {})[0][3])


class Questions(unittest.TestCase):
    Q = {"id": "q-2027-01-05-a", "text": "Yes or no?", "options": [{"value": "yes", "label": "Yes"}]}

    def test_section_and_link_go_when_there_are_none(self):
        h = page(bk=book(cash={"fill": {"as_of": "2026-10-19"}}))
        self.assertNotIn("Quick questions", h)
        self.assertNotIn('href="#questions"', h)
        self.assertNotIn('href="#news"', h)

    def test_same_day_questions_keep_separate_answers(self):
        h = page(bk=book(questions=[self.Q, {**self.Q, "id": "q-2027-01-05-b"}]))
        self.assertIn('data-q="q-2027-01-05-a"', h)
        self.assertIn('data-q="q-2027-01-05-b"', h)

    def test_repeated_or_empty_id_gets_no_buttons(self):
        h = page(bk=book(questions=[self.Q, self.Q, {**self.Q, "id": None}]))
        self.assertEqual(h.count("data-q="), 1)


class Charts(unittest.TestCase):
    def bars(self, n, hole_at=None):
        t, out = 1790000000, []
        for i in range(n):
            t += 86400 * (50 if i == hole_at else 1)
            out.append({"t": t, "c": 100.0 + i})
        return {"assets": {"X": {"bars": out}}}

    def test_last_average_is_the_engines(self):
        self.assertEqual(sv.chart_data([sig("X", sma50=53098.78)], self.bars(120))["a"]["X"][3], 53098.78)

    def test_missing_weeks_are_not_drawn_over(self):
        self.assertEqual(sv.chart_data([sig("X")], self.bars(150, 120))["a"], {})
        self.assertEqual(len(sv.chart_data([sig("X")], self.bars(150, 50))["a"]["X"][2]), 100)


class Brief(unittest.TestCase):
    BRIEF = {"updated": "2027-01-02T07:00:00+00:00", "sub": "Fresh line", "news": [{"title": "Fresh news", "text": "t", "link": "javascript:alert(1)"}],
             "dates": [{"when": "2027-01-01T00:00:00Z", "what": "Past"}, {"when": "2027-01-05T20:30:00Z", "what": "Future"}]}

    def test_news_expires_but_future_dates_stay(self):
        self.assertIn("Fresh news", page(brief=self.BRIEF))
        old = page(brief=self.BRIEF, now=NOW + timedelta(hours=37))
        self.assertNotIn("Fresh news", old)
        self.assertNotIn("Fresh line", old)
        self.assertNotIn("Fresh line", page(brief=self.BRIEF, now=NOW + timedelta(hours=20)))   # next day, old sentence
        self.assertIn("Written on Sat 2 January", page(brief=self.BRIEF))
        self.assertIn("Future", old)

    def test_past_dates_dropped_and_dubai_time_used(self):
        h = page(brief=self.BRIEF)
        self.assertNotIn(">Past<", h)
        self.assertIn("<b>6</b>Jan", h)           # 20:30 UTC on the 5th is 00:30 on the 6th in Dubai
        self.assertIn("Wednesday, 00:30 Dubai time", h)

    def test_only_https_links_and_escaped_text(self):
        h = page(brief=self.BRIEF, bk=book({**JAN, "title": "<img src=x>"}))
        self.assertNotIn("javascript:", h)
        self.assertNotIn("<img", h)


class WholePage(unittest.TestCase):
    def build(self, files):
        with tempfile.TemporaryDirectory() as d:
            for n, v in files.items():
                with open(os.path.join(d, n), "w") as f:
                    json.dump(v, f)
            out = os.path.join(d, "r", "p.html")
            with mock.patch.object(bd, "DATA", d), mock.patch.object(bd, "OUT", out):
                bd.main(NOW)
            with open(out, encoding="utf-8") as f:
                return f.read()

    def test_empty_data_still_builds(self):
        h = self.build({})
        self.assertIn("Nothing to do today.", h)
        self.assertIn("Not checked", h)
        self.assertNotIn("None seen", h)

    def test_chart_data_cannot_break_out_of_its_script(self):
        bars = [{"t": 1790000000 + i * 86400, "c": 100.0 + i} for i in range(120)]
        s = sig("X", "crypto", currency="</script><b>")
        h = self.build({"signals.json": {"signals": [s]}, "snapshot.json": {"assets": {"X": {"bars": bars}}}})
        raw = re.search(r'id="chart-data">(.*?)</script>', h, re.S).group(1)
        self.assertEqual(json.loads(raw)["a"]["X"][2][-1], 219.0)

    def test_bad_types_cost_a_section_not_the_page(self):
        h = self.build({"signals.json": {"signals": [sig()], "venue_health": {"status": "ok"}}, "calendar.json": {"events": [{"id": ["x"]}]},
                        "portfolio.json": {"monthly_plan": {"buckets": [{"name": ["a"], "aed": 5}]}, "instructions": [JAN]}})
        self.assertIn("your January buy", h)
        self.assertNotIn('id="plan"', h)

    def test_real_data_builds_with_every_section(self):
        out = os.path.join(tempfile.mkdtemp(), "p.html")
        with mock.patch.object(bd, "OUT", out):
            bd.main()
        with open(out, encoding="utf-8") as f:
            h = f.read()
        for anchor in ("todo", "wait", "plan", "prices", "words", "details"):
            self.assertIn(f'id="{anchor}"', h)
        self.assertEqual(h.count("<details"), h.count("</details>"))


if __name__ == "__main__":
    unittest.main()

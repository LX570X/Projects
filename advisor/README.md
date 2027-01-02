# Live Trading Advisor (UAE stocks + Binance crypto)

A daily helper that answers three questions in plain words: **what should I do
today, is there a problem at Binance, and is this a good time to buy?** It only advises. You
make every trade yourself.

**Open the dashboard:** https://claude.ai/artifact/E9P37uw1kWFyavyeeFhSZb
(opens with your own Claude account)

## How to use it

1. **Open the dashboard** and read the blue part at the top. If there is a to-do
   list, follow the steps and tap **I did it** or **I skipped it**.
2. **Look at the three answers** below it: any problem at Binance, buy extra
   crypto, buy UAE stocks.
3. **Ignore the rest unless you're curious.** Prices, dates and the meaning of
   each word are further down; the full tables are folded at the bottom.

You get a phone alert only when there is something to do: the monthly list on the
1st, a problem at Binance, or a price we planned for on something you own.

### The monthly plan

| Part | AED | What happens to it |
|---|---|---|
| UAE stocks | 400 | Stays in the bank until there is a UAE broker account |
| Bitcoin and Ethereum | 250 | Bought every month, whatever the price |
| Good chances | 250 | Stays as USDT until something passes the buying rules |
| Small bets | 100 | Stays as USDT until another coin looks strong |

### What the ratings mean

| On the page | Meaning |
|---|---|
| Can buy | Passes every rule today |
| Paused | The trend is up, but an event blocks new buys; the price may still be too high afterwards |
| Wait for a dip | Healthy, but too little to gain for the risk at this price |
| Monthly buy only | Bitcoin and Ethereum: just the small fixed buy |
| Watch / Not now / Avoid | Unclear / below its average / clearly falling |

The ratings are **not proven yet**. They describe the trend and help avoid bad
moments; they do not predict prices.

---

# How it works (technical)

A self-updating market advisor:

1. **`.github/workflows/market-data.yml`** runs on GitHub Actions (runners have
   full internet). It fetches daily OHLC history + live quotes for the
   watchlist, outside data and headlines, computes signals and commits the
   results back to this branch. It runs when the daily Claude session pushes
   `advisor/trigger.txt` (about **07:08 UTC once a day**) or on manual
   dispatch. Its cron entry is inert: GitHub only fires schedules from the
   default branch, and the job skips itself there.
2. **`fetch_data.py`** — multi-source fetcher with fallbacks.
   Crypto: Binance public data mirror → Binance.US → Kraken → CoinGecko.
   UAE stocks (ADX / DFM): Yahoo Finance chart API, auto-discovering the
   right symbol suffix per stock, plus the TradingView scanner for ADX names.
   UAE bars are merged into a persistent store (`data/uae_bars.json`) so
   settled bars (Fridays included) are never lost when the source rewrites
   them.
3. **`engine.py`** — pure-Python technical engine, rated on COMPLETED daily
   bars only (the unfinished bar feeds a provisional `signal_live`). The score
   (−100…+100) comes from the core terms — price vs the 50-day average, 20/50
   structure, 50-day slope, MACD momentum and fresh MACD crosses — mapped to
   STRONG BUY / BUY / HOLD / SELL / STRONG SELL with a 10-point hysteresis
   margin. RSI14 and Bollinger(20,2) no longer move the band; they become an
   `entry_hint`. Stops sit 1–3×ATR(14) below price (the tighter of 2×ATR and
   the 20-day swing low), target 1 is the nearest real overhead level (capped
   at 3×ATR), and `buy_allowed` needs reward/risk `rr` ≥ 1.5 and no event gate.
   Names under an offer are EVENT-PINNED (not rated). Overlays (`overlays.py`)
   add event gates from the calendar, a regime block, venue health and a
   shadow-only context score; `ledger.py` appends `signals_history.csv` and
   writes/resolves/scores `forecasts.jsonl`. Diffs against the previous run to
   emit `data/alerts.json`.
4. **The daily Claude session** (see `ADVISOR.md`) runs once a day: it reads
   the outputs, checks the venue and the news, writes typed context, the event
   calendar and probability forecasts, updates the dashboard artifact, and
   pushes phone notifications only when there is something to do.
5. **`.github/workflows/advisor-sentinel.yml` + `sentinel.py`** — an hourly
   light check (venue and stablecoin pegs, outside data, headlines) that does
   NOT run the engine. **It only runs once that workflow file is on the
   default branch (main)**; until then there are no hourly checks at all.

Data therefore refreshes when the daily session runs (~07:08 UTC). Nothing is
hourly unless the sentinel workflow has been copied to main.

**Ratings are unvalidated.** `data/eval.json` scores past ratings against what
prices did next; until its verdict for a market is "positive spread", treat a
band as a trend description, not a prediction. News can veto a buy but never
trigger one, and the context score is shadow-only.

## Outputs (committed by the workflows)

Daily (`market-data`):

- `data/snapshot.json` — raw prices + history per asset, stablecoin `pegs`,
  per-asset `data_health` (consecutive fetch failures)
- `data/uae_bars.json` — persistent settled daily bars for UAE names
- `data/symbol_map.json` — TradingView symbols re-resolved for names whose
  watchlist symbol stopped answering (e.g. EAND)
- `data/signals.json` — scored signals with reasons, levels, `status`,
  `buy_allowed`, event `gates`, shadow `score_ctx`; top-level `regime`,
  `venue_health`, `data_health`, `calendar_active`, `context`, `forecasts`
- `data/alerts.json` — material changes since the previous run (incl.
  `venue_health`, `data_health`, `event_gate` alerts)
- `data/external.json` + `data/external_history.csv` — outside data (Fear &
  Greed, OKX funding / open interest, stablecoin supply, Binance CEX assets,
  Kraken/Coinbase reference prices, DXY, US10Y, VIX, Brent, S&P 500, DFM/ADX
  indices, BTC dominance, real yield, BTC ETF flows) with d1/d7/d30 changes
- `data/news.json` — rolling 7 days of tagged headlines (Binance announcements,
  crypto newsrooms, Google News searches), each with a source tier
- `data/signals_history.csv` — one row per asset per run (the measurement record)
- `data/eval.json` — forward returns by band and market, hit rates, IC, verdict
- `data/forecasts.jsonl` — probability forecasts (session + automatic
  baselines), resolved and Brier-scored in place
- `data/alert_state.json` — push cooldowns and open venue alerts
- `reports/latest.md`, `reports/dashboard.html` — human-readable report

The page is built by `build_dashboard.py` (assembly and technical tables),
`simple_view.py` (the plain-language top) and `ui/page.css` + `ui/page.js`.
To preview it: `python3 advisor/build_dashboard.py`, then open
`advisor/reports/dashboard.html`. Tests: `cd advisor && python3 -m unittest`.

Hourly, once enabled (`advisor-sentinel`): `data/sentinel.json` (venue status,
newly flagged headlines, what was pushed) plus refreshed `external.json`,
`external_history.csv`, `news.json` and `alert_state.json`. It never writes
`signals.json` or `snapshot.json`.

Written by the daily session (inputs to the engine):

- `data/calendar.json` — scheduled events with gates (`block_new_buys`,
  `not_rated` with a pinned offer price, `info`)
- `data/context_signals.json` — typed, sourced, verified context items (no
  price recaps); feeds the shadow context score only
- `data/portfolio.json` — holdings, monthly plan, and the `instructions`
  ledger (what the user was told to do, and whether they confirmed it)
- `data/brief.json` — the news and dates shown on the dashboard, in plain words

## Measurement tools (run by hand or by the workflow)

- `evaluate.py` — daily workflow step: `signals_history.csv` → `eval.json`.
- `backfill_history.py` / `uae_store.py seed-git . advisor/data/uae_bars.json`
  — rebuild `signals_history.csv` and the UAE bar store from git history. The
  workflow's "Bootstrap history files" step runs both once, when the files are
  missing.
- `backtest.py [--engine PATH] [--out FILE]` — replay an engine version on the
  snapshot's completed bars (flips per 30 days, band spreads, IC, stop/target
  outcomes). A scoring change should not raise flips or lower the spread/IC
  beyond the bootstrap interval. `--long` adds BTC/ETH history since 2017
  (network; cache in `data/backtest_cache`).

## Enabling the hourly sentinel

Copy `.github/workflows/advisor-sentinel.yml` to the default branch (main) as
is. It checks out `claude/live-trading-advisor-pgvxab`, runs `sentinel.py`
and pushes only its small files back to that branch. Both workflows share the
concurrency group `advisor-data`, so they never commit at the same time.

## Phone alerts (optional)

Pushes go out only for a Binance venue alert (and its all-clear) and for a
stop/target hit on a holding you have confirmed. Messages never contain
amounts or balances. Without secrets, nothing is sent.

- **ntfy** (simplest): install the ntfy app, subscribe to a long random topic
  name (24+ characters, e.g. from a password generator — anyone who knows the
  name can read it), then add it as a repository secret: Settings → Secrets
  and variables → Actions → New repository secret, name `NTFY_TOPIC`, value
  the topic name.
- **Telegram**: create a bot with @BotFather, send it a message, read your
  chat id from `https://api.telegram.org/bot<token>/getUpdates`, then add the
  secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.

Either, both or neither may be set. The repository is public: keep these in
secrets only, never in files.

## Watchlist

Edit `watchlist.json` (crypto pairs + UAE stocks with Yahoo symbol
candidates; `offer_price` / `offer_close_utc` / `pinned_note` mark names under
a takeover or compulsory purchase) — the next run picks it up automatically.

## Disclaimer

Educational, rules-based technical screen — **not licensed financial
advice**. Execution happens manually in your own Binance / Al Ramz
accounts. Never risk money you cannot afford to lose.

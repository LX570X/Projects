"""One-off reachability probe for candidate outside-data hosts.

Runs from the GitHub Actions runner (market-data.yml calls it when present)
and writes advisor/data/probe.json so the results land in the data commit.
Never fails the workflow.
"""
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (advisor-probe)"}
URLS = {
    "binance_vision_ticker": "https://data-api.binance.vision/api/v3/ticker/price?symbol=USDCUSDT",
    "binance_api_ping": "https://api.binance.com/api/v3/ping",
    "binance_fapi_premium": "https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT",
    "binance_fapi_oi_hist": "https://fapi.binance.com/futures/data/openInterestHist?symbol=BTCUSDT&period=1d&limit=5",
    "binance_sys_status": "https://api.binance.com/sapi/v1/system/status",
    "binance_announcements": "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&pageNo=1&pageSize=5",
    "okx_funding": "https://www.okx.com/api/v5/public/funding-rate?instId=BTC-USDT-SWAP",
    "okx_oi": "https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId=BTC-USDT-SWAP",
    "bybit_funding": "https://api.bybit.com/v5/market/funding/history?category=linear&symbol=BTCUSDT&limit=3",
    "deribit_index": "https://www.deribit.com/api/v2/public/get_index_price?index_name=btc_usd",
    "kraken_usdt": "https://api.kraken.com/0/public/Ticker?pair=USDTZUSD",
    "kraken_btc": "https://api.kraken.com/0/public/Ticker?pair=XBTUSD",
    "coinbase_btc": "https://api.exchange.coinbase.com/products/BTC-USD/ticker",
    "fng": "https://api.alternative.me/fng/?limit=3",
    "coingecko_global": "https://api.coingecko.com/api/v3/global",
    "llama_stablecoins": "https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=1",
    "llama_cex_binance": "https://api.llama.fi/protocol/binance-cex",
    "yahoo_dxy": "https://query1.finance.yahoo.com/v8/finance/chart/DX-Y.NYB?range=5d&interval=1d",
    "yahoo_tnx": "https://query1.finance.yahoo.com/v8/finance/chart/%5ETNX?range=5d&interval=1d",
    "yahoo_vix": "https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX?range=5d&interval=1d",
    "yahoo_brent": "https://query1.finance.yahoo.com/v8/finance/chart/BZ%3DF?range=5d&interval=1d",
    "yahoo_spx": "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?range=5d&interval=1d",
    "yahoo_dfmgi": "https://query1.finance.yahoo.com/v8/finance/chart/DFMGI.AE?range=5d&interval=1d",
    "fred_dfii10": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10",
    "farside_btc": "https://farside.co.uk/btc/",
    "rss_coindesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "rss_cointelegraph": "https://cointelegraph.com/rss",
    "rss_theblock": "https://www.theblock.co/rss.xml",
    "rss_decrypt": "https://decrypt.co/feed",
    "rss_gnews_binance": "https://news.google.com/rss/search?q=Binance+when:1d&hl=en-AE&gl=AE&ceid=AE:en",
    "rss_gnews_uae": "https://news.google.com/rss/search?q=DFM+OR+ADX+OR+Emaar+when:1d&hl=en-AE&gl=AE&ceid=AE:en",
    "ntfy": "https://ntfy.sh/v1/health",
    "telegram": "https://api.telegram.org/",
}
TV_BODY = json.dumps({
    "symbols": {"tickers": ["DFM:DFMGI", "ADX:FADGI", "ADX:EAND", "DFM:EMAAR"], "query": {"types": []}},
    "columns": ["name", "description", "close", "change"],
}).encode()


def probe(name, url, data=None):
    t0 = time.time()
    try:
        req = urllib.request.Request(url, data=data, headers=dict(UA, **({"Content-Type": "application/json"} if data else {})))
        with urllib.request.urlopen(req, timeout=15) as r:
            body = r.read(400)
            return {"status": r.status, "ms": int((time.time() - t0) * 1000), "head": body.decode("utf-8", "replace")[:300]}
    except Exception as e:  # noqa: BLE001
        code = getattr(e, "code", None)
        return {"status": code, "ms": int((time.time() - t0) * 1000), "error": str(e)[:200]}


def main():
    out = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "results": {}}
    for name, url in URLS.items():
        out["results"][name] = dict(url=url, **probe(name, url))
    out["results"]["tradingview_index_eand"] = dict(url="https://scanner.tradingview.com/uae/scan (POST)",
                                                    **probe("tv", "https://scanner.tradingview.com/uae/scan", TV_BODY))
    path = Path(__file__).resolve().parent / "data" / "probe.json"
    path.write_text(json.dumps(out, indent=1))
    for k, v in out["results"].items():
        print(f"{k:28} {v.get('status')} {v.get('error', '')[:80]}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print("probe failed:", e)

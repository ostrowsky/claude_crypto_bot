"""Download of free outside series: network use, attention, news, margin longs (outside-sources-1225-spec.md). Public GET only.

  (from trader/) ../pyembed/python.exe -X utf8 outside_data.py coinmetrics|fresh|wiki|gdelt|bitfinex
Writes trader/runtime/outside/<source>/<SYMBOL>[_metric].json as {"YYYY-MM-DD": value}. A file that exists is not downloaded again.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FIRST, LAST = "2017-01-01", "2026-12-20"
CM = {"BTC": "btc", "ETH": "eth", "XRP": "xrp", "TRX": "trx", "DOGE": "doge", "ADA": "ada", "AVAX": "avaxc", "SHIB": "shib_eth", "LINK": "link", "LTC": "ltc", "BCH": "bch",
      "UNI": "uni", "ICP": "icp", "AAVE": "aave", "POL": "matic_eth", "UMA": "uma", "CRV": "crv", "SUSHI": "sushi", "COMP": "comp", "YFI": "yfi", "SNX": "snx", "LDO": "ldo",
      "1INCH": "1inch", "ALGO": "algo", "XLM": "xlm", "ETC": "etc", "PAXG": "paxg", "QNT": "qnt", "MANA": "mana", "ZRX": "zrx", "ZIL": "zil_eth", "BAT": "bat", "GLM": "gnt"}
# assets outside the bot's list, for the independent check (section 7)
FRESH = {**{a.upper(): a for a in ("ant bal btg cvc dash dcr dgb elf eos fun gas gno knc lend lpt mkr neo omg perp poly powr ren rep snt srm alpha ftt wnxm wtc xem xvg zec").split()},
         "BCHSV": "bsv", "LRC": "lrc_eth", "FLOW": "flow_native"}
CM_METRICS = ("AdrActCnt", "TxTfrCnt", "AdrBalCnt")
# every title an article has had: views are counted under the title of that day, so the titles are added up
WIKI = {"BTC": ["Bitcoin"], "ETH": ["Ethereum"], "BNB": ["Binance"], "XRP": ["Ripple_(payment_protocol)", "XRP_Ledger", "Ripple_Labs"],
        "SOL": ["Solana_(blockchain_platform)", "Solana_(blockchain)"], "TRX": ["Tron_(cryptocurrency)", "Tron_(blockchain)", "TRON_(cryptocurrency)"], "DOGE": ["Dogecoin"],
        "ADA": ["Cardano_(blockchain_platform)", "Cardano_(cryptocurrency_platform)", "Cardano_(platform)"], "AVAX": ["Avalanche_(blockchain_platform)"],
        "SHIB": ["Shiba_Inu_(cryptocurrency)"], "DOT": ["Polkadot_(cryptocurrency)", "Polkadot_(blockchain_platform)", "Polkadot_(blockchain)"],
        "LINK": ["Chainlink_(blockchain)", "Chainlink_(blockchain_oracle)"], "LTC": ["Litecoin"], "BCH": ["Bitcoin_Cash"], "UNI": ["Uniswap"], "ICP": ["Internet_Computer", "Dfinity"],
        "HBAR": ["Hashgraph", "Hedera_(distributed_ledger)"], "POL": ["Polygon_(blockchain)"], "SUI": ["Sui_(blockchain_platform)", "Sui_(blockchain)"],
        "YFI": ["Yearn.finance"], "ALGO": ["Algorand"], "ATOM": ["Cosmos_(network)", "Cosmos_(blockchain)"], "XLM": ["Stellar_(payment_network)"], "XTZ": ["Tezos"],
        "ETC": ["Ethereum_Classic"], "FIL": ["Filecoin"], "AXS": ["Axie_Infinity"], "SAND": ["The_Sandbox_(video_game)", "The_Sandbox"], "MANA": ["Decentraland"], "CHZ": ["Chiliz"],
        "APE": ["Bored_Ape"], "WLD": ["Worldcoin", "World_(blockchain)"], "BAT": ["Basic_Attention_Token"], "NEAR": ["NEAR_Protocol", "Near_Protocol"], "CELO": ["Celo"]}
NAME = {"BTC": "bitcoin", "ETH": "ethereum", "BNB": "binance coin", "XRP": "xrp", "SOL": "solana", "TRX": "tron", "DOGE": "dogecoin", "ADA": "cardano", "AVAX": "avalanche", "SHIB": "shiba inu",
        "DOT": "polkadot", "LINK": "chainlink", "LTC": "litecoin", "BCH": "bitcoin cash", "UNI": "uniswap", "NEAR": "near protocol", "ICP": "internet computer", "AAVE": "aave", "HBAR": "hedera",
        "ARB": "arbitrum", "OP": "optimism", "POL": "polygon", "SUI": "sui", "APT": "aptos", "STRK": "starknet", "ZRO": "layerzero", "ENA": "ethena", "SEI": "sei network", "METIS": "metis",
        "CRV": "curve finance", "SUSHI": "sushiswap", "COMP": "compound finance", "YFI": "yearn finance", "SNX": "synthetix", "LDO": "lido", "1INCH": "1inch", "DYDX": "dydx", "FET": "fetch.ai",
        "TAO": "bittensor", "INJ": "injective", "ATOM": "cosmos", "ALGO": "algorand", "XLM": "stellar", "XTZ": "tezos", "CELO": "celo", "ETC": "ethereum classic", "FIL": "filecoin",
        "EGLD": "multiversx", "PAXG": "pax gold", "QNT": "quant network", "RUNE": "thorchain", "CAKE": "pancakeswap", "GRT": "the graph", "AXS": "axie infinity", "SAND": "the sandbox",
        "MANA": "decentraland", "CHZ": "chiliz", "APE": "apecoin", "FLOKI": "floki", "WIF": "dogwifhat", "BONK": "bonk", "ILV": "illuvium", "AUDIO": "audius", "JASMY": "jasmycoin",
        "ACH": "alchemy pay", "CFX": "conflux", "ENS": "ethereum name service", "GMT": "stepn", "ORDI": "ordinals", "WLD": "worldcoin", "ZIL": "zilliqa", "KSM": "kusama",
        "BAT": "basic attention token", "BNT": "bancor", "GLM": "golem", "AR": "arweave", "TIA": "celestia", "RENDER": "render token"}
BFX = {"BTC": "BTCUSD", "ETH": "ETHUSD", "XRP": "XRPUSD", "ADA": "ADAUSD", "ALGO": "ALGUSD", "AVAX": "AVAX:USD", "BCH": "BCHN:USD", "DOGE": "DOGE:USD", "DOT": "DOTUSD", "ETC": "ETCUSD",
       "FIL": "FILUSD", "LINK": "LINK:USD", "LTC": "LTCUSD", "SHIB": "SHIB:USD", "SOL": "SOLUSD", "TRX": "TRXUSD", "UNI": "UNIUSD", "XLM": "XLMUSD", "XTZ": "XTZUSD"}


def folder(src: str) -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "outside" / src
    d.mkdir(parents=True, exist_ok=True)
    return d


def get(url: str, wait: float, tries: int = 8):
    """JSON of a public page, None when it does not exist. curl, because the embedded Python lacks a fresh root certificate."""
    for k in range(tries):
        time.sleep(wait * (1 + 2 * k))
        r = subprocess.run(["curl", "-s", "-m", "90", "-A", "research-client/1.0", "-w", "\n%{http_code}", url], capture_output=True)
        body, code = r.stdout.decode("utf-8", "replace").rsplit("\n", 1)
        if code == "404":
            return None
        if code == "200":
            try:
                return json.loads(body)
            except ValueError:
                pass
    raise RuntimeError(f"no answer: {url[:120]}")


def add(d: dict, day: str, v) -> None:
    d[day] = d.get(day, 0.) + float(v)


def coinmetrics(c: str) -> dict:
    out, url = {m: {} for m in CM_METRICS}, ("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?page_size=10000&frequency=1d&metrics=" + ",".join(CM_METRICS)
                                             + f"&assets={(CM | FRESH)[c]}&start_time={FIRST}&end_time={LAST}")
    while url:
        z = get(url, 1.)
        for r in z["data"]:
            for m in CM_METRICS:
                if r.get(m) is not None:
                    out[m][r["time"][:10]] = float(r[m])
        url = z.get("next_page_url")
    return {f"_{m}": v for m, v in out.items()}


def wiki(c: str) -> dict:
    out = {}
    for t in WIKI[c]:
        z = get("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
                f"{urllib.parse.quote(t, safe='')}/daily/{FIRST.replace('-', '')}/{LAST.replace('-', '')}", 1.)
        for r in (z or {}).get("items", []):
            add(out, f"{r['timestamp'][:4]}-{r['timestamp'][4:6]}-{r['timestamp'][6:8]}", r["views"])
    return {"": out}


def gdelt(c: str) -> dict:
    """Share of all monitored articles that name the coin next to a crypto word, per million."""
    q = f'"{NAME[c]}" (crypto OR cryptocurrency OR blockchain)'
    out = {}
    for y in range(int(FIRST[:4]), int(LAST[:4]) + 1, 3):
        z = get("https://api.gdeltproject.org/api/v2/doc/doc?mode=timelinevolraw&format=json&query=" + urllib.parse.quote(q)
                + f"&startdatetime={y}0101000000&enddatetime={min(y + 2, 2026)}{'1231' if y + 2 < 2026 else '1220'}235959", 7.)
        for r in (z.get("timeline") or [{"data": []}])[0]["data"]:
            if r.get("norm"):
                add(out, f"{r['date'][:4]}-{r['date'][4:6]}-{r['date'][6:8]}", 1e6 * r["value"] / r["norm"])
    return {"": out}


def bitfinex(c: str) -> dict:
    """Open margin longs in coins, last value of each UTC day (the hourly store starts in 2021)."""
    out = {}
    start = 1_483_228_800_000
    while True:
        z = get(f"https://api-pub.bitfinex.com/v2/stats1/pos.size:1h:t{BFX[c]}:long/hist?limit=10000&sort=1&start={start}", 6.)
        for t, v in z or []:
            out[time.strftime("%Y-%m-%d", time.gmtime(t / 1000))] = abs(float(v))
        if not z or len(z) < 10000:
            return {"": out}
        start = z[-1][0] + 1


SRC = {"coinmetrics": (coinmetrics, CM, "_AdrBalCnt"), "fresh": (coinmetrics, FRESH, "_AdrBalCnt"), "wiki": (wiki, WIKI, ""), "gdelt": (gdelt, NAME, ""), "bitfinex": (bitfinex, BFX, "")}


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 1 or a[0] not in SRC:
        print(__doc__)
        return 1
    fn, coins, last = SRC[a[0]]
    d = folder("coinmetrics" if a[0] == "fresh" else a[0])
    for c in coins:
        if (d / f"{c}USDT{last}.json").exists():
            continue
        try:
            z = fn(c)
        except RuntimeError as e:
            print(c, "FAILED", e, flush=True)
            continue
        for tail, v in z.items():
            (d / f"{c}USDT{tail}.json").write_text(json.dumps(v), encoding="utf-8")
        print(c, {k: (len(v), min(v, default="-"), max(v, default="-")) for k, v in z.items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

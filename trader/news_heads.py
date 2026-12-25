"""Headline counts per coin from three open post lists (outside-sources-1225-spec.md section 8). Public GET only.

  (from trader/) ../pyembed/python.exe -X utf8 news_heads.py download HOST | count
Writes trader/runtime/outside/heads/<host>.jsonl (id, time, address) and outside/{news,cause}/<SYMBOL>.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HOSTS = ("cryptoslate.com", "cryptopotato.com", "crypto.news")
WORDS = {k: v.split() for k, v in {
    "BTC": "bitcoin btc bitcoins", "ETH": "ethereum eth ethereums ether", "BNB": "bnb binance-coin", "XRP": "xrp ripple ripples", "SOL": "solana sol solanas", "TRX": "tron trx", "DOGE": "dogecoin doge dogecoins",
    "ADA": "cardano ada cardanos", "AVAX": "avalanche avax", "SHIB": "shiba shib", "DOT": "polkadot", "LINK": "chainlink chainlinks", "LTC": "litecoin ltc litecoins", "BCH": "bitcoin-cash bch", "UNI": "uniswap uniswaps",
    "NEAR": "near-protocol near-protocols", "ICP": "internet-computer icp dfinity", "AAVE": "aave aaves", "HBAR": "hedera hbar", "ARB": "arbitrum arb arbitrums", "OP": "optimism", "POL": "polygon matic polygons",
    "SUI": "sui", "APT": "aptos", "STRK": "starknet strk", "ZRO": "layerzero zro", "UMA": "uma", "ENA": "ethena ena", "SEI": "sei", "METIS": "metis", "CRV": "curve-finance curve-dao crv", "SUSHI": "sushiswap sushi",
    "COMP": "compound-finance compound-comp", "YFI": "yearn yfi", "SNX": "synthetix snx", "LDO": "lido ldo", "1INCH": "1inch", "DYDX": "dydx", "FET": "fetch-ai fet", "TAO": "bittensor tao", "INJ": "injective inj",
    "ATOM": "cosmos atom", "ALGO": "algorand algo", "XLM": "stellar xlm", "XTZ": "tezos xtz", "CELO": "celo", "ETC": "ethereum-classic", "FIL": "filecoin fil", "EGLD": "elrond egld multiversx", "PAXG": "paxg pax-gold",
    "QNT": "quant-network quant-qnt qnt", "RUNE": "thorchain", "CAKE": "pancakeswap", "GRT": "the-graph grt", "AXS": "axie axs", "SAND": "the-sandbox sandbox", "MANA": "decentraland", "CHZ": "chiliz chz",
    "APE": "apecoin", "FLOKI": "floki", "WIF": "dogwifhat wif", "BONK": "bonk", "ILV": "illuvium", "AUDIO": "audius", "JASMY": "jasmy jasmycoin", "ACH": "alchemy-pay", "CFX": "conflux", "ENS": "ethereum-name-service ens",
    "GMT": "stepn", "ORDI": "ordi", "WLD": "worldcoin wld", "BLUR": "blur", "ZRX": "zrx", "ZIL": "zilliqa zil", "KSM": "kusama ksm", "BAT": "basic-attention-token", "AMP": "amp-token", "BNT": "bancor bnt", "GLM": "golem",
    "FLUX": "runonflux", "AR": "arweave", "COTI": "coti", "CELR": "celer", "AXL": "axelar", "TIA": "celestia tia", "AEVO": "aevo", "RENDER": "render-token rndr render-network", "XAI": "xai-games", "C98": "coin98",
    "LQTY": "liquity", "DOGS": "dogs-token", "MEME": "memecoin-meme",
    "ANT": "aragon", "BAL": "balancer", "BTG": "bitcoin-gold", "CVC": "civic", "DASH": "dash", "DCR": "decred", "DGB": "digibyte", "ELF": "aelf", "EOS": "eos", "FUN": "funfair", "GNO": "gnosis", "KNC": "kyber",
    "LPT": "livepeer", "MKR": "maker makerdao mkr", "NEO": "neo", "OMG": "omg omisego", "PERP": "perpetual-protocol", "POLY": "polymath", "POWR": "power-ledger", "REN": "renvm ren-protocol", "REP": "augur", "SRM": "serum",
    "FTT": "ftt", "WNXM": "nexus-mutual", "WTC": "waltonchain", "XEM": "nem", "XVG": "verge", "ZEC": "zcash zec", "BCHSV": "bsv bitcoin-sv", "LRC": "loopring", "FLOW": "flow-blockchain", "ALPHA": "alpha-finance"}.items()}
EVENT = set("""launch launches launched launching mainnet testnet upgrade upgrades upgraded hard fork partner partners partnership partnered integrate integrates integration integrated list lists listed listing etf etfs adopt adopts adoption
acquire acquires acquired acquisition invest invests invested investment raises raised raise funding fund funds burn burns burned buyback buybacks approve approves approved approval sec lawsuit court judge settle settles settlement ruling
airdrop staking treasury reserve halving proposal vote governance grant grants license regulator files filing filed grayscale blackrock visa mastercard paypal support supports joins unveils introduces releases released release""".split())
PRICE = set("""price prices priced surge surges surged surging soar soars soared rally rallies rallied rallying jump jumps jumped plunge plunges plunged drop drops dropped dropping bull bulls bullish bear bears bearish analysis predict
prediction predictions predicts forecast percent high highs ath gain gains gainers gained pump pumps pumped dump dumps crash crashes crashed whale whales trader traders trading resistance breakout falls fall fell tumbles slump slumps
rises rise rose climbs outperforms rebound rebounds correction target targets skyrockets explodes spikes spike chart liquidations liquidated dip dips""".split())


def named(slug: str) -> set:
    s = f"-{slug}-"
    out = {c for c, w in WORDS.items() if any(f"-{x}-" in s for x in w)}
    for longer, short in (("BCH", "BTC"), ("BTG", "BTC"), ("BCHSV", "BTC"), ("ETC", "ETH"), ("ENS", "ETH")):
        if longer in out and short in out:
            t = s
            for x in WORDS[longer]:
                t = t.replace(f"-{x}-", "--")
            if not any(f"-{x}-" in t for x in WORDS[short]):
                out.discard(short)
    return out


def is_cause(slug: str) -> bool:
    w = set(slug.split("-"))
    return bool(w & EVENT) and not w & PRICE


def tally(posts, days: list) -> tuple:
    """(all, cause): {coin: {day: count}} with zeros on the archive days that have no mention."""
    a, b = ({c: dict.fromkeys(days, 0) for c in WORDS} for _ in range(2))
    seen = set()
    for host, i, t, slug in posts:
        d = t[:10]
        if (host, i) in seen or d not in a["BTC"]:
            continue
        seen.add((host, i))
        slug = re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")
        for c in named(slug):
            a[c][d] += 1
            b[c][d] += is_cause(slug)
    return a, b


def download(host: str) -> None:
    from outside_data import folder, get
    f = folder("heads") / f"{host}.jsonl"
    n, page = 0, 1
    if f.exists():
        n = sum(1 for _ in f.open(encoding="utf-8"))
        page = n // 100 + 1
    with f.open("a", encoding="utf-8") as out:
        while True:
            z = get(f"https://{host}/wp-json/wp/v2/posts?per_page=100&_fields=id,date_gmt,slug&orderby=id&order=asc&before=2026-12-21T00:00:00&page={page}", 1.5)
            for r in z or []:
                out.write(json.dumps([host, r["id"], r["date_gmt"], r["slug"]]) + "\n")
            out.flush()
            if not z or len(z) < 100:
                break
            if page % 50 == 0:
                print(host, page, z[-1]["date_gmt"], flush=True)
            page += 1
    print(host, "done", page, flush=True)


def count() -> None:
    import numpy as np
    from outside_data import folder
    posts = [json.loads(x) for h in HOSTS for x in (folder("heads") / f"{h}.jsonl").open(encoding="utf-8")]
    days = np.arange(np.datetime64(min(p[2] for p in posts)[:10]), np.datetime64("2026-12-21")).astype(str).tolist()
    a, b = tally(posts, days)
    for name, z in (("news", a), ("cause", b)):
        for c, v in z.items():
            (folder(name) / f"{c}USDT.json").write_text(json.dumps(v), encoding="utf-8")
    print(len(posts), days[0], sorted(((sum(v.values()), sum(b[c].values()), c) for c, v in a.items()), reverse=True))


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["download"] and len(a) == 2 and a[1] in HOSTS:
        download(a[1])
    elif a == ["count"]:
        count()
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

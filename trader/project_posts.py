"""Own posts of the projects before the alarms of 2020-21, a count without prices (project-posts-1229-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 project_posts.py collect   public feeds -> trader/runtime/project_posts/
  (from trader/) ../pyembed/python.exe -X utf8 project_posts.py           the count -> docs/audit/results/PROJECT_POSTS.json
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DAY, BACK = 86_400_000, 14
SINCE, UNTIL = "2019-11-01", "2022-01-01"
KINDS = (("listing", r"\b(now |gets? |been |officially )?list(ed|s|ing)\b.{0,60}\b(on|at)\b|\b(trading|available|live) on (coinbase|kraken|huobi|okex|kucoin|binance|bithumb|upbit|ftx|gate|crypto\.com|gemini|bitfinex)"),
         ("launch", r"main ?net|hard ?fork|\bupgrade|\blaunch(es|ed|ing)?\b|\b(is|are|goes|now) (now )?live\b|\breleas(e|ed|ing)\b"),
         ("money", r"\brais(e|ed|es)\b.{0,40}(\$|million|round)|\binvest(s|ed|ment)\b|buy-?back|\bburn(s|ed|ing|t)?\b|\bgrants?\b|\bfunding round"),
         ("partner", r"partner|collaborat|integrat|joins? forces|teams? up"),
         ("programme", r"staking|farming|\byield|airdrop|reward|giveaway|contest|competition|liquidity mining|\bama\b"))

# a strong event: named in the first 200 signs of the post, by words that a channel does not use every week
VENUE = r"(binance|coinbase|kraken|huobi|okex|kucoin|bithumb|upbit|ftx|gemini|bitfinex|bitstamp|crypto\.com|robinhood|revolut|bittrex|gate\.io)"
NET = r"(main ?net|hard ?fork|(network|protocol|major) upgrade|\b[2-9]\.0\b)"
DONE = r"(\blive\b|launch|releas|complet|activat|is here|arriv|success|\bgoes\b|rolled out|deployed)"
RARE = {"listing": rf"\b(list(ed|s|ing)|trading|available|added)\b.{{0,80}}\b{VENUE}\b|\b{VENUE}\b.{{0,40}}\b(lists|listing|listed|adds)\b",
        "launch": rf"{NET}.{{0,80}}{DONE}|{DONE}.{{0,80}}{NET}",
        "money": r"\brais(e|ed|es)\b.{0,40}(\$|million|round)|\bfunding round|\binvest(s|ed)\b.{0,30}(\$|million)|\$ ?\d+ ?(m|mm|million)\b.{0,60}\b(fund|investment)|\bbuy-?back|\b(token|coin) burn|\bburn(s|ed|ing) "}
DIGEST = r"last week in|digest|update report|recap|competition|tournament|giveaway|campaign|community update"
EXCHANGES = ("WRX", "FTT")        # their channels tell of other coins


def ms(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


# ------------------------------------------------------------------ pure parts
def parse(page: str) -> list:
    out = []
    for b in page.split('<div class="tgme_widget_message_wrap')[1:]:
        n, t = re.search(r'data-post="[^"/]+/(\d+)"', b), re.findall(r'<time datetime="([^"]+)"[^>]*class="time', b)
        if n and t:
            x = re.search(r'js-message_text"[^>]*>(.*?)</div>', b, re.S)
            x = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", " ", x.group(1))))).strip() if x else ""
            out.append((int(n.group(1)), int(datetime.fromisoformat(t[-1]).timestamp() * 1000), x))
    return out


def kind(t: str) -> str:
    return next((k for k, w in KINDS if re.search(w, t, re.I)), "talk")


def strong(t: str) -> bool:
    t = t[:200]
    return not re.search(DIGEST, t, re.I) and any(re.search(w, t, re.I) for w in RARE.values())


def has(p, close: int, days: int) -> bool:
    p = np.asarray(p)
    return bool(((p <= close) & (p >= close - days * DAY)).any())


def covered(p, close: int) -> bool:
    p = np.asarray(p)
    return bool(len(p) and p.min() <= close - BACK * DAY and has(p, close, 90))


def _cells(f, y, coin, w) -> float:
    """Success with minus without inside each coin, coins weighted by their flagged alarms."""
    n = int(coin.max()) + 1
    a, b = np.bincount(coin, w * f, n), np.bincount(coin, w * ~f, n)
    k = (a > 0) & (b > 0)
    if not k.any():
        return float("nan")
    d = np.bincount(coin, w * f * y, n)[k] / a[k] - np.bincount(coin, w * ~f * y, n)[k] / b[k]
    return float(100 * (d * a[k]).sum() / a[k].sum())


def inside(f, y, coin, month, boot: int = 1000, seed: int = 1229) -> dict:
    f, y, coin, month = np.asarray(f, bool), np.asarray(y, float), np.asarray(coin, int), np.asarray(month, int)
    g, m = np.random.default_rng(seed), np.unique(month)
    at = np.searchsorted(m, month)
    x = np.array([_cells(f, y, coin, np.bincount(g.integers(0, len(m), len(m)), minlength=len(m))[at].astype(float)) for _ in range(boot)])
    x = x[np.isfinite(x)]
    return {"diff": _cells(f, y, coin, np.ones(len(f))), "80": np.percentile(x, [10, 90]).round(2).tolist(), "p": float((x > 0).mean()), "n": int(f.sum()), "rest": int((~f).sum())}


def verdict(r: dict) -> str:
    if r["diff"] > 0 and r["p"] >= .8 and min(r["years"].values()) > 0 and r["luck"] >= .8 and r["n"] >= 100:
        return "WORTH A TEST BY MONEY"
    return "CLOSED" if r["80"][1] < 6 else "NOT DECIDED"


# ------------------------------------------------------------------ collection
def get(u: str) -> str:
    time.sleep(2)
    for a in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-reader"}), timeout=40) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise SystemExit(f"429 at {u}, stop")
            if a == 2:
                raise
        except OSError:
            if a == 2:
                raise
        time.sleep(10)
    return ""


def feed(ch: str) -> list:
    """All posts of a channel from SINCE to UNTIL; the first page is found by halving the post numbers."""
    top = parse(get(f"https://t.me/s/{ch}"))
    if not top:
        return []
    lo, hi, a, b = 1, top[-1][0] + 1, ms(SINCE), ms(UNTIL)
    while hi - lo > 20:
        k = (lo + hi) // 2
        p = parse(get(f"https://t.me/s/{ch}?before={k}"))
        if p and p[-1][1] >= b:
            hi = k
        else:
            lo = k
    got, k = {}, hi + 20
    while k > 1:
        p = parse(get(f"https://t.me/s/{ch}?before={k}"))
        if not p or p[0][0] >= k:
            break
        got.update({x[0]: x for x in p})
        k = p[0][0]
        if p[0][1] < a:
            break
    return [x for _, x in sorted(got.items()) if a <= x[1] < b]


def collect(root: Path) -> None:
    ch = json.loads((root / "channels.json").read_text(encoding="utf-8"))
    for s, v in ch.items():
        f = root / f"{s}.json"
        if f.exists():
            continue
        posts = [[x[0], x[1], x[2], c] for c in v["tg"] for x in feed(c)]
        rel = []
        for r in v["gh"]:
            q = subprocess.run(["gh", "api", "--paginate", f"repos/{r}/releases?per_page=100", "--jq", ".[]|[.published_at,.name//.tag_name]|@json"], capture_output=True, text=True, encoding="utf-8")
            if q.returncode:
                print(s, r, "github:", q.stderr.strip()[:80], flush=True)
                continue
            for x in map(json.loads, q.stdout.splitlines()):
                t = int(datetime.fromisoformat(x[0].replace("Z", "+00:00")).timestamp() * 1000)
                if ms(SINCE) <= t < ms(UNTIL):
                    rel.append([t, x[1], r])
        f.write_text(json.dumps({"posts": posts, "releases": rel}, ensure_ascii=False), encoding="utf-8")
        print(s, len(posts), "posts", len(rel), "releases", flush=True)


# ------------------------------------------------------------------ the count
def cases(text: str) -> list:
    return [(a, c, int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000)) for a, c, d in re.findall(r"^(ROSE|FAILED) (\S+) alarm (\S+ \S+)", text, re.M)]


def series(q: dict) -> dict:
    out = {"post": np.array([x[1] for x in q["posts"]], np.int64), "release": np.array([x[0] for x in q["releases"]], np.int64)}
    for k in [k for k, _ in KINDS]:
        out[k] = np.array([x[1] for x in q["posts"] if kind(x[2]) == k], np.int64)
    out["strong"] = np.array([x[1] for x in q["posts"] if strong(x[2])], np.int64)
    return out


def main() -> int:
    import experiment_p6_newdata as X
    root = X.DATA / "project_posts"
    if sys.argv[1:] == ["collect"]:
        collect(root)
        return 0
    import missed_rises as M
    import provenance as PV
    PV.require_clean()
    S = {s: series(json.loads((root / f"{s}.json").read_text(encoding="utf-8"))) for s in json.loads((root / "channels.json").read_text(encoding="utf-8")) if s not in EXCHANGES}
    empty = series({"posts": [], "releases": []})
    lines = [(k, d) for d in (14, 3) for k in ("strong", "listing", "launch", "money", "partner", "programme", "post", "release")]
    base = {k: "release" if k == "release" else "post" for k, _ in lines}
    # 1. the 80 cases
    Q = [(a, S.get(c, empty), t) for a, c, t in cases((X.DATA / "missed_rises" / "reading.txt").read_text(encoding="utf-8"))]
    first, g = {}, np.random.default_rng(1229)
    for k, d in lines:
        v = {a: np.array([has(s[k], t, d) for b, s, t in Q if b == a and covered(s[base[k]], t)], float) for a in ("ROSE", "FAILED")}
        x = [g.choice(v["ROSE"], len(v["ROSE"])).mean() - g.choice(v["FAILED"], len(v["FAILED"])).mean() for _ in range(2000)]
        first[f"{k} {d}d"] = {"rose": [int(v["ROSE"].sum()), len(v["ROSE"])], "failed": [int(v["FAILED"].sum()), len(v["FAILED"])], "80": (100 * np.percentile(x, [10, 90])).round(1).tolist()}
    # 2. all alarms of the covered coins
    D = M.E.load()
    A = M.collect(D)
    z, end = M.T.ms(M.T.START), M.E.at(M.LAST)
    k = (A["j"] >= M.E.at(M.FIRST)) & (A["j"] < end) & D["ok"][A["j"], A["coin"]] & (A["good"] >= 0) & (D["stop"][A["j"], A["coin"]] < end)
    names = [str(s)[:-4] for s in D["names"]]
    j, c, y = A["j"][k], A["coin"][k], A["good"][k].astype(float)
    t = z + (j.astype(np.int64) + 1) * M.P.BAR_MS
    every, second = (j, c, y, t), {}
    for q, d in lines[::-1]:         # the posts come last, so that the shifted histories below use their alarms
        j, c, y, t = every
        w = np.array([names[a] in S and covered(S[names[a]][base[q]], b) for a, b in zip(c, t)])
        j, c, y, t = j[w], c[w], y[w], t[w]
        year, month = D["year"][j], D["month"][j]
        f = np.array([has(S[names[a]][q], b, d) for a, b in zip(c, t)])
        r = inside(f, y, c, month)
        r["success"] = [round(100 * float(y[f].mean()), 1) if f.any() else None, round(100 * float(y[~f].mean()), 1) if (~f).any() else None]
        r["years"] = {int(v): _cells(f[year == v], y[year == v], c[year == v], np.ones(int((year == v).sum()))) for v in M.YEARS}
        second[f"{q} {d}d"] = r
    a0, span = ms("2020-01-01"), ms(UNTIL) - ms("2020-01-01")
    luck = []
    for s in g.integers(30, 336, 200) * DAY:
        moved = {n: a0 + (S[n]["strong"][S[n]["strong"] >= a0] - a0 + s) % span for n in S}
        luck.append(_cells(np.array([has(moved[names[a]], b, BACK) for a, b in zip(c, t)]), y, c, np.ones(len(y))))
    main_ = second["strong 14d"]
    main_["luck"] = float((np.array(luck) < main_["diff"]).mean())
    out = {"spec": "project-posts-1229-spec.md", "coins": len(S), "with_posts": sum(len(s["post"]) > 0 for s in S.values()), "covered_cases": sum(covered(s["post"], t) for _, s, t in Q), "alarms": len(y), "alarm_coins": len(set(c.tolist())), "success_pct": 100 * float(y.mean()),
           "cases": first, "alarms_lines": second, "luck_mean": float(np.mean(luck)), "verdict": verdict(main_), "provenance": PV.block()}
    (M.T.RES / "PROJECT_POSTS.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({q: v for q, v in out.items() if q not in ("provenance", "cases", "alarms_lines")}, indent=1))
    for n, r in first.items():
        print(f"{n:14s} rose {r['rose']} failed {r['failed']} diff80 {r['80']}")
    for n, r in second.items():
        print(f"{n:14s} n {r['n']:5d}/{r['rest']:5d} success {r['success']} inside {r['diff']:+6.2f} {r['80']} P {r['p']:.2f} years { {a: round(b, 1) for a, b in r['years'].items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

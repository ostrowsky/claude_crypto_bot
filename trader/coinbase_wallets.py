"""A token leaves the Coinbase wallets for the first time before Coinbase trades it; CAKE before a PancakeSwap sale (coinbase-wallets-0101-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 coinbase_wallets.py run
Reads trader/wallet_events.json and the bench, writes docs/audit/results/COINBASE_WALLETS.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dated_events as M          # noqa: E402

C, E, T, P, BPD = M.C, M.E, M.T, M.P, M.BPD
TABLE = HERE / "wallet_events.json"
RULES = (("COINBASE", "DATE"), ("COINBASE", "B"), ("CAKE", "DATE"))


def events() -> list:
    ms = lambda s: int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)       # noqa: E731
    return [{**e, "release": ms(e["release"]), "deadline": ms(e["deadline"])} for e in json.loads(TABLE.read_text(encoding="utf-8"))["events"]]


def part(kind: str, month: int):
    """month counts from January 2019."""
    if kind == "CAKE":
        return 2019 + month // 12
    return "lead" if month <= 31 else "2021 rest" if month <= 35 else "2022-23"


def judge(kind: str, t: dict) -> dict:
    s = M.score(t)
    if s["n"] < 5:
        return s
    w = [part(kind, int(m)) for m in t["month"]]
    s["parts"] = {str(q): [w.count(q), float(np.mean([v for v, k in zip(t["excess"], w) if k == q]))] for q in dict.fromkeys(w)}
    s["cut2"] = float(np.sort(t["excess"])[:-2].mean())
    return s


def passed(s: dict, luck: list) -> bool:
    return bool(s["n"] >= 5 and s["p"] >= M.LEVEL and s["net"] > 0 and s["cut2"] > 0 and sum(v > 0 for _, v in s["parts"].values()) >= 2 and sum(s["z"] > v for v in luck) >= M.ABOVE)


def before(D: dict, t: dict) -> float:
    """What the coin had gained over all coins in the 24 hours before the purchase; described, not judged."""
    v = [100 * (D["px"][j + 1, c] / D["px"][j + 1 - BPD, c] * P.KEEP - 1) - C.ordinary(D, j + 1 - BPD, j + 1) for j, c in zip(t["j"].astype(int), t["c"].astype(int))]
    return float(np.mean(v))


def run() -> None:
    import provenance as PV
    PV.require_clean()
    D, ev, cache = E.load(), events(), {}
    R = {(w, k, x): M.trades(D, [e for e in ev if e["kind"] == k], x, w, cache) for w in (0, *M.WEEKS) for k, x in RULES}
    S = {q: judge(q[1], t) for q, t in R.items()}
    luck = [max(S[w, *r]["z"] for r in RULES) for w in M.WEEKS]
    out, at = {}, lambda j: str(np.datetime64(int(T.ms(T.START) + (int(j) + 1) * P.BAR_MS), "ms"))[:16]
    for r in RULES:
        s, t, name = S[0, *r], R[0, *r], "|".join(r)
        out[name] = {**s, "above": sum(s["z"] > v for v in luck), "above_own": sum(s["z"] > S[w, *r]["z"] for w in M.WEEKS), "moved_mean": float(np.mean([S[w, *r]["excess"] for w in M.WEEKS])),
                     "verdict": "PASSED" if passed(s, luck) else "NOT_PASSED", "before_24h": before(D, t), "weeks": len({int(j) // M.WEEK for j in t["j"]}),
                     "trades": [[str(D["names"][int(c)]), at(j), int(x - j - 1) * 4, round(float(n), 2), round(float(e), 2)] for j, c, x, n, e in zip(t["j"], t["c"], t["x"], t["net"], t["excess"])]}
        k = np.array([str(D["names"][int(c)]) != "AXSUSDT" for c in t["c"]])
        out[name]["without_AXS"] = float(t["excess"][k].mean())
    (T.RES / "COINBASE_WALLETS.json").write_text(json.dumps({"spec": "coinbase-wallets-0101-spec.md", "luck": luck, "result": out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps({k: {a: b for a, b in v.items() if a != "trades"} for k, v in out.items()}, indent=1))
    for v in out.values():
        print(*v["trades"], sep="\n")


def main(argv=None) -> int:
    if list(sys.argv[1:] if argv is None else argv) == ["run"]:
        run()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

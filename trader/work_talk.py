"""Work of the developers and talk of the users before a coin rises (work-and-talk-1231-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 work_talk.py github|forum|reddit   weekly counts, public reading only; finished coins are kept
                                              work_talk.py choose                 2020-21, writes the choice and the description
                                              work_talk.py check                  2022-23, once
Links: trader/work_talk_links.json. Writes trader/runtime/work_talk/ and docs/audit/results/WORK_TALK.json. No price after 2023 is read.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import championship as C          # noqa: E402
import lone_riser as L            # noqa: E402
import start_partner as SP        # noqa: E402

E, T, P, TC, BPD = C.E, C.T, C.P, SP.TC, C.BPD
MONDAY, WEEKS, SPAN = "2019-07-01", 235, 7 * 86_400_000             # the last week ends with 2023
FAST, BASE, FLOOR, SHARE, COINS, ALL, SHIFTS = 2, 12, float(np.log(1.5)), .1, 20, 40, 20
FIRST, SECOND, EXITS, FORMS = (2020, 2021), (2022, 2023), ("B", "X8"), ("ANY", "CALM", "UNSEEN")
SOURCES = ("WORK", "USERS", "FORUM", "REDDIT")


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "work_talk"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ pure parts
def week(ms) -> int:
    return int((ms - T.ms(MONDAY)) // SPAN)


def bars() -> np.ndarray:
    """The bar at whose close each week may be used: the first 4h bar after it."""
    return ((T.ms(MONDAY) + (np.arange(WEEKS, dtype=np.int64) + 1) * SPAN - T.ms(T.START)) // P.BAR_MS).astype(int)


def growth(x) -> np.ndarray:
    """ln((mean of the last 2 weeks + 1) / (mean of the 12 before + 1)); NaN if the project is asleep, too new or unknown."""
    x = np.asarray(x, float)
    s, out = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.nan_to_num(x), 0)]), np.full(x.shape, np.nan)
    n = FAST + BASE
    fast, base = (s[n:] - s[n - FAST:-FAST]) / FAST, (s[n - FAST:-FAST] - s[:-n]) / BASE
    seen = np.cumsum(np.nan_to_num(x) > 0, 0) > 0
    out[n - 1:] = np.where((base >= 1) & seen[:len(x) - n + 1], np.log((fast + 1) / (base + 1)), np.nan)
    out[:, np.isnan(x).any(0)] = np.nan
    return out


def fire(g, ok) -> np.ndarray:
    v = np.where(ok & np.isfinite(g), g, -np.inf)
    n = np.isfinite(v).sum(1)
    rank = (-v).argsort(1, kind="stable").argsort(1, kind="stable")
    on = np.isfinite(v) & (rank < np.floor(SHARE * n + 1e-9)[:, None]) & (v >= FLOOR) & (n >= COINS)[:, None]
    out = on.copy()
    for k in (1, 2):
        out[k:] &= ~on[:-k]
    return out


def forms(g, ok, quiet, own) -> dict:
    s = fire(g, ok)
    with np.errstate(invalid="ignore"):
        return {"ANY": s, "CALM": s & np.asarray(quiet)[:, None], "UNSEEN": s & (own <= 0)}


def moved(x, seed: int) -> np.ndarray:
    """The counts of every coin since its first one, moved in a circle by 26 weeks or more."""
    y, rng = np.array(x), np.random.default_rng(seed)
    for i in range(x.shape[1]):
        k = np.flatnonzero(np.nan_to_num(x[:, i]) > 0)
        if len(k):
            n = len(x) - k[0]
            y[k[0]:, i] = np.roll(x[k[0]:, i], int(rng.integers(26, n - 25)) if n > 52 else n // 2)
    return y


def rank_link(g, v, ok, month) -> list:
    """Rank correlation inside the week, mean of months and t."""
    from scipy.stats import rankdata
    by = {}
    for w in range(len(g)):
        k = np.flatnonzero(ok[w] & np.isfinite(g[w]) & np.isfinite(v[w]))
        if len(k) >= COINS:
            by.setdefault(int(month[w]), []).append(np.corrcoef(rankdata(g[w, k]), rankdata(v[w, k]))[0, 1])
    x = np.array([np.nanmean(a) for a in by.values()])
    return [round(float(x.mean()), 4), round(float(x.mean() / x.std(ddof=1) * len(x) ** .5), 2), len(x)] if len(x) > 2 else [0., 0., len(x)]


def chosen(R: dict) -> dict:
    return {s: L.choose({n: r for n, r in R.items() if n.startswith(s + "|")}) for s in dict.fromkeys(n.split("|")[0] for n in R)}


def passed(r: dict, shift) -> bool:
    return bool(L.fine(r, 80) and sum(r["excess"] > v for v in shift) >= .8 * len(shift) and r["book_both"] > r["book_start"])


need = L.need


# ------------------------------------------------------------------ collection
def owner(url: str):
    m = re.match(r"https?://(?:www\.)?github\.com/([A-Za-z0-9-]+)", url or "")
    return m.group(1).lower() if m else None


def get(url: str, wait: float = 2.):
    time.sleep(wait)
    for k in range(4):
        r = subprocess.run(["curl", "-s", "-L", "-m", "60", "-A", "research-client/1.0", "-w", "\n%{http_code}", url], capture_output=True)
        body, code = r.stdout.decode("utf-8", "replace").rsplit("\n", 1)
        if code == "200":
            try:
                return json.loads(body)
            except ValueError:
                return None
        if code in ("401", "403", "404"):
            return None
        time.sleep(90 if code == "429" else 10)
    raise RuntimeError(f"no answer {code}: {url[:120]}")


def topics(site: str, ask=get) -> np.ndarray:
    """Topics opened a week in a Discourse forum."""
    seen, page = {}, 0
    while True:
        z = ask(f"{site}/latest.json?page={page}&order=created&no_definitions=true")
        t = (z or {}).get("topic_list", {}).get("topics", [])
        if not t or page > 1500:
            break
        if page and [x["id"] for x in t] == last:
            raise RuntimeError(f"{site} gives the same page again: give the address it redirects to")
        last = [x["id"] for x in t]
        seen |= {x["id"]: x["created_at"] for x in t}
        if min((x["created_at"] for x in t if not x.get("pinned")), default="9") < MONDAY:
            break
        page += 1
    out = np.zeros(WEEKS)
    for v in seen.values():
        w = week(datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp() * 1000)
        if 0 <= w < WEEKS:
            out[w] += 1
    return out


def github(who: str, kind: str) -> np.ndarray:
    """Pull requests or issues opened a week in the public repositories of an owner."""
    a, out = date.fromisoformat(MONDAY), []
    for lo in range(0, WEEKS, 47):
        q = " ".join(f'w{i}:search(type:ISSUE,query:"user:{who} is:{kind} created:{a + timedelta(7 * i)}..{a + timedelta(7 * i + 6)}"){{issueCount}}' for i in range(lo, min(lo + 47, WEEKS)))
        for k in range(6):
            r = subprocess.run(["gh", "api", "graphql", "-f", "query={" + q + "}"], capture_output=True, text=True, encoding="utf-8")
            z = json.loads(r.stdout or "{}")
            if r.returncode == 0 and z.get("data") and not z.get("errors"):
                break
            time.sleep(60 * (k + 1))
        else:
            raise RuntimeError(f"GitHub: {who}: {r.stderr[:200]}")
        out += [z["data"][f"w{i}"]["issueCount"] for i in range(lo, min(lo + 47, WEEKS))]
        time.sleep(1)
    return np.array(out, float)


def reddit(name: str, most: int = 400) -> np.ndarray:
    """Posts a week in a subreddit; a subreddit with more than `most` pages is left out (NaN)."""
    out, t = np.zeros(WEEKS), T.ms(MONDAY) // 1000
    end = (T.ms(MONDAY) + WEEKS * SPAN) // 1000
    for _ in range(most):
        z = get(f"https://api.pullpush.io/reddit/search/submission/?subreddit={name}&after={t}&before={end}&size=100&sort=asc&sort_type=created_utc", 4.)
        d = [int(float(x["created_utc"])) for x in (z or {}).get("data", [])]
        for x in d:
            if 0 <= week(x * 1000) < WEEKS:
                out[week(x * 1000)] += 1
        if len(d) < 90 and (not d or max(d) <= t):
            return out
        if not d:
            return out
        t = max(max(d), t + 1)
    return np.full(WEEKS, np.nan)


def links() -> dict:
    return json.loads((HERE / "work_talk_links.json").read_text(encoding="utf-8"))["coins"]


def collect(what: str) -> None:
    jobs = {"github": [(s, w, lambda x, k=k: github(x, k)) for s, k in (("WORK", "pr"), ("USERS", "issue")) for w in sorted({o for v in links().values() for o in v.get("github", [])})],
            "forum": [("FORUM", w, topics) for w in sorted({o for v in links().values() for o in v.get("forum", [])})],
            "reddit": [("REDDIT", w, reddit) for w in sorted({o for v in links().values() for o in v.get("reddit", [])})]}[what]
    for s, w, f in jobs:
        p = folder() / f"{s}_{re.sub(r'[^A-Za-z0-9]+', '_', w)}.json"
        if not p.exists():
            x = f(w)
            p.write_text(json.dumps([None if np.isnan(v) else v for v in x]), encoding="utf-8")
            print(time.strftime("%H:%M"), s, w, int(np.nansum(x)), flush=True)


def table(names) -> dict:
    """{source: weeks x coins}; NaN = the coin has no such place."""
    out, L_ = {}, links()
    for s, k in (("WORK", "github"), ("USERS", "github"), ("FORUM", "forum"), ("REDDIT", "reddit")):
        x = np.full((WEEKS, len(names)), np.nan)
        for i, n in enumerate(names):
            f = [folder() / f"{s}_{re.sub(r'[^A-Za-z0-9]+', '_', w)}.json" for w in L_.get(n[:-4], {}).get(k, [])]
            f = [json.loads(p.read_text(encoding="utf-8")) for p in f if p.exists()]
            if f:
                x[:, i] = np.array(f, float).sum(0)
        out[s] = x
    return out


# ------------------------------------------------------------------ steps
def bench() -> dict:
    D, start, quiet = L.history(0, False)
    names, j = [str(s) for s in D["names"].tolist()], bars()
    if not (j[-1] < E.N and j[0] < 0 or j[0] >= 0):
        raise SystemExit("the weeks do not fit the bench")
    k = (j >= 0) & (j < E.N)
    g, m, s = L.own_returns(D["c"], D["last"], D["ok"])
    own = np.full((WEEKS, len(names)), np.nan)
    own[k] = L._sum(g, 14 * BPD)[j[k]]
    ok, q = np.zeros(own.shape, bool), np.zeros(WEEKS, bool)
    ok[k], q[k] = D["ok"][j[k]], quiet[j[k]]
    return {"D": D, "start": start, "names": names, "j": j, "k": k, "own": own, "ok": ok, "quiet": q, "X": table(names)}


def spread(B: dict, m) -> np.ndarray:
    out = np.zeros(B["D"]["ok"].shape, bool)
    out[B["j"][B["k"]]] = m[B["k"]]
    return out


def describe(B: dict, g) -> dict:
    D, out = B["D"], {}
    y, month = np.zeros(WEEKS, int), np.zeros(WEEKS, int)
    y[B["k"]], month[B["k"]] = D["year"][B["j"][B["k"]]], D["month"][B["j"][B["k"]]]
    use = B["ok"] & np.isin(y, FIRST)[:, None]
    for name, days in (("before 14d", -14), ("next 7d", 7), ("next 14d", 14), ("next 28d", 28)):
        v = np.full(g.shape, np.nan)
        for w in np.flatnonzero(use.any(1)):
            a, b = B["j"][w] + 1, B["j"][w] + 1 + days * BPD
            with np.errstate(invalid="ignore", divide="ignore"):
                v[w] = D["px"][b] / D["px"][a] if days > 0 else D["px"][a] / D["px"][b] if b >= 0 else np.nan
        out[name] = rank_link(g, v, use, month)
    return out


def first() -> None:
    import provenance as PV
    B, R, look, cover, cache = bench(), {}, {}, {}, {}
    D = B["D"]
    for s in SOURCES:
        g = growth(B["X"][s])
        k = B["ok"] & np.isfinite(g)
        cover[s] = {"coins": int(k.any(0).sum()), "median a week": float(np.median(k.sum(1)[k.any(1)])) if k.any() else 0.}
        if cover[s]["coins"] < ALL:
            print(s, "dropped", cover[s], flush=True)
            continue
        look[s] = describe(B, g)
        print(s, cover[s], look[s], flush=True)
        for f, m in forms(g, B["ok"], B["quiet"], B["own"]).items():
            for x in EXITS:
                r = R[f"{s}|{f}|{x}"] = L.measure(D, TC.inside(D, spread(B, m), FIRST), x, FIRST, cache, spread(B, k))[0]
                print(time.strftime("%H:%M"), f"{s}|{f}|{x}", {a: (round(v, 2) if isinstance(v, float) else v) for a, v in r.items()}, flush=True)
    out = {"spec": "work-and-talk-1231-spec.md", "verdict": None, "chosen": chosen(R), "first": R, "description": look, "coverage": cover, "provenance": PV.block()}
    if not any(out["chosen"].values()):
        out["verdict"] = "NO_RULE"
    (folder() / "choice.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (T.RES / "WORK_TALK.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("chosen", out["chosen"])


def check() -> None:
    import provenance as PV
    q = json.loads((folder() / "choice.json").read_text(encoding="utf-8"))
    best, B, cache, out = need(q["chosen"]), bench(), {}, {}
    if "candidates" in json.loads((T.RES / "WORK_TALK.json").read_text(encoding="utf-8")):
        raise SystemExit("2022-23 was already opened")
    D = B["D"]
    st = C.play(D, TC.inside(D, B["start"], SECOND), "B", cache)
    for s, b in best.items():
        _, f, x = b.split("|")

        def signal(z):
            return TC.inside(D, spread(B, forms(growth(z), B["ok"], B["quiet"], B["own"])[f]), SECOND)
        k = B["ok"] & np.isfinite(growth(B["X"][s]))
        r, t = L.measure(D, signal(B["X"][s]), x, SECOND, cache, spread(B, k))
        one, two = SP.pool(D, [st], SECOND), SP.pool(D, [st, t], SECOND)
        r.update(book_start=sum(v["growth"] for v in one.values()), book_both=sum(v["growth"] for v in two.values()))
        shift = [TC.stats(D, C.play(D, signal(moved(B["X"][s], 100 + i)), x, cache), SECOND)["excess"] for i in range(SHIFTS)]
        out[b] = {"verdict": "PASSED" if passed(r, shift) else "NOT_PASSED", "check": r, "moved": shift, "sees": 1.683 * (r["80"][1] - r["80"][0]) / 2.563}
    q.update(candidates=out, start=TC.stats(D, st, SECOND), check_provenance=PV.block())
    q["verdict"] = {b: v["verdict"] for b, v in out.items()}
    (T.RES / "WORK_TALK.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = list(sys.argv[1:] if argv is None else argv)
    if a in (["github"], ["forum"], ["reddit"]):
        collect(a[0])
    elif a in (["choose"], ["check"]):
        PV.require_clean()
        first() if a == ["choose"] else check()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

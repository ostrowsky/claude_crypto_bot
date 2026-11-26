"""correlation_guard: who to let in and who to cut.
Pre-registered criteria: docs/specs/features/corr-guard-swap-1126-spec.md (written before this code).

  H1a / H1b  swap: a blocked candidate replaces the cluster member furthest below its entry,
             if the candidate is stronger on the day (margin 0 / +2 pp)
  H2         confirmed cluster: admit at cluster size 2 when every member is >= +1% in profit
  H3a / H3b  prune: no prune / prune the member with the lowest unrealized P&L
"""
from __future__ import annotations

import bisect
import collections
import io
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

THRESHOLD = 0.65
H1_ARMS = ("H1a", "H1b")
H1_MARGIN = {"H1a": 0.0, "H1b": 0.02}
H2_MIN_U = 0.01
H3_ARMS = ("H3a", "H3b")
CI_H1, CI_H2, CI_H3 = 0.975, 0.95, 0.975
TAIL_TOL = 0.10
MONTH_SHARE = 2 / 3
MIN_UNITS = 30
BOOT = 2000
SEED = 1126
SINCE, END = "2026-07-07", "2026-11-24"          # END exclusive: last day in the period is 11-23
CAP3_FROM = datetime(2026, 10, 17, tzinfo=timezone.utc)
CAP3_TO = datetime(2026, 11, 18, tzinfo=timezone.utc)   # exclusive
RHO_1H_CLOSED = 47
VALIDITY_MIN = 0.70
CROSS = 0.025
H1 = timedelta(hours=1)
M15 = timedelta(minutes=15)
RESULT = HERE.parent / "docs" / "audit" / "results" / "CORR_SWAP_1126.json"
# How long a counterfactual (swapped-in / admitted) position holds its cluster slot.
#   replay  -- until its replayed exit: the PRE-REGISTERED run.
#   median  -- POST-HOC SENSITIVITY (added after the run): the bot's median real hold for that tf;
#              the replay holds ~3x longer than the bot (median 7.7 h vs 2.5 h), inflating the cascade.
#   none    -- POST-HOC SENSITIVITY: no cascade at all (upper bound, the parents' p-only model).
OCCUPANCY = "replay"


# ----------------------------------------------------------------------------- pure rules ---

def in_cap3_window(d: datetime) -> bool:
    return CAP3_FROM <= d < CAP3_TO


def cap_at(d: datetime) -> int:
    return 3 if in_cap3_window(d) else 2


def rho_closes(bars1h, t: datetime, last_close: float, opens=None):
    """The bot's 48 klines at t: the 47 closed 1h bars before t, then the price now."""
    opens = opens if opens is not None else [b[0] for b in bars1h]
    j = bisect.bisect_right(opens, t - H1) - 1           # last bar with open <= t-1h is closed
    if j + 1 < RHO_1H_CLOSED:
        return None
    return [float(b[4]) for b in bars1h[j + 1 - RHO_1H_CLOSED: j + 1]] + [float(last_close)]


def pearson_closes(a, b) -> float:
    import correlation_guard as CG
    return CG._pearson(CG._log_returns(a), CG._log_returns(b))


def members(cand, open_syms, rho_fn, thr: float = THRESHOLD):
    """check_entry's own rule: open positions whose rho TO THE CANDIDATE is >= thr."""
    out = []
    for s in open_syms:
        if s == cand:
            continue
        r = rho_fn(cand, s)
        if r is not None and r >= thr:
            out.append(s)
    return out


def single_linkage(syms, rho_fn, thr: float = THRESHOLD):
    """prune_candidates' rule, through the bot's own Union-Find."""
    import correlation_guard as CG
    cache = CG.CorrelationCache()
    for i, a in enumerate(syms):
        for b in syms[i + 1:]:
            r = rho_fn(a, b)
            if r is not None:
                cache.set(a, b, r)
    cid = CG._union_find_clusters(list(syms), cache, thr)
    g = collections.defaultdict(list)
    for s, c in cid.items():
        g[c].append(s)
    return list(g.values())


def open_at(t, positions, removed, added):
    """positions: sym -> [(start, end)]; removed: sym -> until; added: sym -> until."""
    out = set()
    for s, wins in positions.items():
        if s in removed and t < removed[s]:
            continue
        if any(a <= t < b for a, b in wins):
            out.add(s)
    for s, until in added.items():
        if t < until:
            out.add(s)
    return out


def pick_victim(states):
    below = [x for x in states if x.get("u") is not None and x["u"] < 0]
    return min(below, key=lambda x: x["u"]) if below else None


def h1_swap(arm, r_c, r_v) -> bool:
    if r_c is None or r_v is None:
        return False
    return r_c - r_v >= H1_MARGIN[arm] - 1e-12


def h2_admit(n_logged, member_us) -> bool:
    return n_logged == 2 and bool(member_us) and all(u is not None and u >= H2_MIN_U - 1e-12 for u in member_us)


def prune_pick_bypnl(legs, min_bars: int, protect_pct: float):
    ok = [x for x in legs if x["age"] >= min_bars and x["u"] * 100 <= protect_pct]
    return min(ok, key=lambda x: x["u"]) if ok else None


def truncate_pnl(ep: float, close_t: float) -> float:
    return (close_t / ep - 1) * 100


def within(new: float, cur: float) -> bool:
    """new is no more than TAIL_TOL worse than cur (for negative values: deeper)."""
    return new >= cur - TAIL_TOL * abs(cur) - 1e-9


def _daily(by_day):
    return {d: sum(v) for d, v in by_day.items()}


def month_tail_share(cur_by_day, new_by_day) -> float:
    cd, nd = _daily(cur_by_day), _daily(new_by_day)
    months = collections.defaultdict(list)
    for d in sorted(set(cd) | set(nd)):
        months[d[:7]].append(d)
    if not months:
        return 1.0
    ok = sum(1 for ds in months.values()
             if within(min(nd.get(d, 0.0) for d in ds), min(cd.get(d, 0.0) for d in ds)))
    return ok / len(months)


def verdict(goal_pt, goal_lo, trade_lo, *, dd_cur, dd_new, worst_cur, worst_new, month_share, n_units) -> str:
    tail_bad = not within(dd_new, dd_cur) or not within(worst_new, worst_cur) or month_share < MONTH_SHARE - 1e-9
    if goal_pt <= 0 or trade_lo < -0.10 or tail_bad:
        return "refuted"
    if n_units < MIN_UNITS:
        return "inconclusive"
    if goal_pt >= 0.5 and goal_lo > 0:
        return "supported"
    return "inconclusive"


def is_relaxed(sym, tf, t, relaxed_events) -> bool:
    return any(e["sym"] == sym and e["tf"] == tf and t - timedelta(minutes=30) <= e["_dt"] <= t
               for e in relaxed_events)


def maxdd(seq):
    peak = dd = acc = 0.0
    for v in seq:
        acc += v
        peak = max(peak, acc)
        dd = min(dd, acc - peak)
    return dd


def tail_stats(by_day):
    days = sorted(by_day)
    daily = [sum(by_day[d]) for d in days]
    return (maxdd(daily), min(daily)) if daily else (0.0, 0.0)


# ------------------------------------------------------------------------------- data ---

def _dt(ts):
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def load_events():
    """One pass: entries (with price), exits, corr_prune, corr_cap_relaxed since SINCE."""
    import pipeline_replay_validator as RV
    entries, exits, prunes, relaxed = [], [], [], []
    keys = (b'"entry"', b'"exit"', b'"corr_prune"', b'"corr_cap_relaxed"')
    with io.open(RV.EVENTS, "rb") as fh:
        for raw in fh:
            if not any(k in raw for k in keys):
                continue
            try:
                e = json.loads(raw.decode("utf-8", "replace"))
            except Exception:
                continue
            ts = str(e.get("ts") or "")
            if ts < SINCE or not e.get("sym"):
                continue
            d = _dt(ts)
            if d is None:
                continue
            e["_dt"] = d
            ev = e.get("event")
            if ev == "entry" and isinstance(e.get("price"), (int, float)) and e["price"] > 0:
                entries.append(e)
            elif ev == "exit":
                exits.append(e)
            elif ev == "corr_prune":
                prunes.append(e)
            elif ev == "corr_cap_relaxed":
                relaxed.append(e)
    return entries, exits, prunes, relaxed


def pair_trades(entries, exits):
    """Each entry paired with the next exit of the same coin. Returns trade dicts."""
    ex_by = collections.defaultdict(list)
    for x in exits:
        ex_by[x["sym"]].append(x)
    for v in ex_by.values():
        v.sort(key=lambda x: x["_dt"])
    trades = []
    for i, e in enumerate(sorted(entries, key=lambda x: x["_dt"])):
        lst = ex_by.get(e["sym"], [])
        j = bisect.bisect_right([x["_dt"] for x in lst], e["_dt"])
        x = lst[j] if j < len(lst) else None
        trades.append({"id": i, "sym": e["sym"], "tf": str(e.get("tf") or ""), "t": e["_dt"],
                       "mode": e.get("mode") or e.get("signal_mode"), "k": e.get("trail_k"),
                       "price": float(e["price"]), "t_exit": x["_dt"] if x else None,
                       "pnl_real": x.get("pnl_pct") if x else None})
    return trades


class Market:
    """15m and 1h bars, closes before t, day opens, rho at t."""

    def __init__(self):
        import _backtest_trend_start_detector as TD
        import _backtest_continuation_signal as CS
        self.TD, self.CS = TD, CS
        self._15, self._1h, self._rho = {}, {}, {}

    def b15(self, s):
        if s not in self._15:
            b = self.TD.bars_15m(s)
            self._15[s] = (b, [x[0] for x in b], {x[0]: i for i, x in enumerate(b)})
        return self._15[s]

    def b1h(self, s):
        if s not in self._1h:
            b = self.CS.bars(s)
            self._1h[s] = (b, [x[0] for x in b])
        return self._1h[s]

    def close_before(self, s, t):
        b, opens, _ = self.b15(s)
        j = bisect.bisect_right(opens, t - M15) - 1
        return float(b[j][4]) if j >= 0 and t - b[j][0] <= timedelta(hours=2) else None

    def day_open(self, s, t):
        b, _, idx = self.b15(s)
        i = idx.get(t.replace(hour=0, minute=0, second=0, microsecond=0))
        return float(b[i][1]) if i is not None else None

    def day_ret(self, s, t):
        c, o = self.close_before(s, t), self.day_open(s, t)
        return c / o - 1 if c and o else None

    def rho(self, a, b, t):
        key = (min(a, b), max(a, b), t.replace(minute=t.minute // 15 * 15, second=0, microsecond=0))
        if key in self._rho:
            return self._rho[key]
        out = None
        ca, cb = self.close_before(a, t), self.close_before(b, t)
        if ca and cb:
            ba, oa = self.b1h(a)
            bb, ob = self.b1h(b)
            xa, xb = rho_closes(ba, t, ca, oa), rho_closes(bb, t, cb, ob)
            if xa and xb:
                out = pearson_closes(xa, xb)
        self._rho[key] = out
        return out


# ----------------------------------------------------------------------------- replay ---

class Replay:
    def __init__(self, cfg):
        import goal_validator as GV
        import indicators as I
        import numpy as np
        self.GV, self.I, self.np, self.cfg = GV, I, np, cfg
        self.cache = {}

    def series(self, sym, tf):
        if (sym, tf) not in self.cache:
            import _backtest_trend_start_detector as TD
            b = TD.load_bars(sym, tf) or []
            if b:
                np = self.np
                h = np.array([x[2] for x in b], float)
                lo = np.array([x[3] for x in b], float)
                c = np.array([x[4] for x in b], float)
                self.cache[(sym, tf)] = (b, c, self.I._atr(h, lo, c, self.cfg.ATR_PERIOD),
                                         {x[0]: i for i, x in enumerate(b)})
            else:
                self.cache[(sym, tf)] = None
        return self.cache[(sym, tf)]

    def trade(self, sym, tf, t, mode, k):
        """(entry_price, pnl_pct, exit_close_time, censored) or None -- the parents' replay."""
        GV = self.GV
        if tf not in GV.STEP:
            return None
        s = self.series(sym, tf)
        i = s[3].get(GV.bar_open(t, tf) - GV.STEP[tf]) if s else None
        if i is None:
            return None
        r = GV.live_trail(s[1], s[2], i, k, GV.trail_floor(mode, self.cfg), GV.MAX_BARS[tf])
        if not r:
            return None
        censored = r[0] < i + GV.MAX_BARS[tf] and r[0] == len(s[1]) - 1
        return float(s[1][i]), float(r[1]), s[0][r[0]][0] + GV.STEP[tf], censored


# --------------------------------------------------------------------------- engine ---

def boot_ci(values_fn, units, n_boot, ci, rnd):
    alpha = (1 - ci) / 2
    bs = sorted(values_fn(rnd.choices(units, k=len(units))) for _ in range(n_boot)) if units else [0.0] * n_boot
    return bs[int(alpha * n_boot)], bs[int((1 - alpha) * n_boot) - 1]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import config as cfg
    import goal_validator as GV
    import pipeline_replay_validator as RV
    import _backtest_corr_guard_goal as C

    end = _dt(END + "T00:00:00Z")
    cooldown_n = int(getattr(cfg, "COOLDOWN_BARS", 19))
    entries, exits, prunes, relaxed = load_events()
    trades = [x for x in pair_trades(entries, exits) if x["t"] < end]
    positions = collections.defaultdict(list)
    for x in trades:
        positions[x["sym"]].append((x["t"], x["t_exit"] or end + timedelta(days=2)))
    med_hold = {}
    for tf_ in ("15m", "1h"):
        hs = sorted(x["t_exit"] - x["t"] for x in trades if x["t_exit"] and x["tf"] == tf_)
        med_hold[tf_] = hs[len(hs) // 2] if hs else timedelta(hours=2)
    print("occupancy of counterfactual positions: %s (bot median real hold 15m %s, 1h %s)"
          % (OCCUPANCY, med_hold["15m"], med_hold["1h"]))
    prunes = [e for e in prunes if e["_dt"] < end]
    relaxed = [e for e in relaxed if e["_dt"] < end]

    spec = RV.ReplaySpec(frozenset({"correlation_guard"}), None,
                         lambda e, c: bool(e["_blocked_here"]) if c.get("_on") else False,
                         ("_on",), frozenset({"relax"}), "corr guard swap")
    blocks, seen = [], set()
    for e in RV._iter_rows(spec, SINCE):
        if not e["_blocked_here"] or e["_dt"] >= end:
            continue
        tf = str(e.get("tf") or "")
        key = (e["sym"], GV.bar_open(e["_dt"], tf if tf in GV.STEP else "15m"))
        if key in seen:
            continue
        seen.add(key)
        e["_bo"] = key[1]
        blocks.append(e)
    blocks.sort(key=lambda e: e["_dt"])
    import _backtest_corr_guard_compromise as CC
    p = C.p_after_guard(True)
    M, R = Market(), Replay(cfg)
    ks = sorted(float(x["k"]) for x in trades if isinstance(x["k"], (int, float)))
    K = ks[len(ks) // 2] if ks else 2.0
    print("period %s .. %s (exclusive): trades %d, guard-blocked bars %d, prunes %d, relaxed events %d, p = %.3f, K = %.2f"
          % (SINCE, END, len(trades), len(blocks), len(prunes), len(relaxed), p, K))

    # ---- replay every bot trade; pruned trades are truncated at the prune (actual behaviour)
    rep = {}
    cens = 0
    for x in trades:
        r = R.trade(x["sym"], x["tf"], x["t"], x["mode"], float(x["k"]) if isinstance(x["k"], (int, float)) else K)
        if r:
            rep[x["id"]] = {"ep": r[0], "pnl": r[1], "t_exit": r[2]}
            cens += r[3]
    by_sym_trades = collections.defaultdict(list)
    for x in trades:
        by_sym_trades[x["sym"]].append(x)

    def trade_open_at(sym, t):
        for x in by_sym_trades.get(sym, ()):
            if x["t"] <= t and (x["t_exit"] is None or t < x["t_exit"]):
                return x
        return None
    pruned_trunc = {}
    for pe in prunes:
        x = trade_open_at(pe["sym"], pe["_dt"])
        if x and x["id"] in rep:
            c = M.close_before(pe["sym"], pe["_dt"])
            if c:
                pruned_trunc[x["id"]] = truncate_pnl(rep[x["id"]]["ep"], c)
    cur = {i: (pruned_trunc.get(i, v["pnl"])) for i, v in rep.items()}
    tmap = {x["id"]: x for x in trades}
    cur_day = collections.defaultdict(list)
    for i, v in cur.items():
        cur_day[tmap[i]["t"].strftime("%Y-%m-%d")].append(v)
    cur_list = list(cur.values())
    dd_cur, worst_cur = tail_stats(cur_day)
    print("current: %d replayed trades (censored %d, prune-truncated %d), mean %+.3f%%, max drawdown %.1f, worst day %.1f"
          % (len(cur_list), cens, len(pruned_trunc), sum(cur_list) / len(cur_list), dd_cur, worst_cur))

    # ---- validity of the cluster reconstruction (TH-13)
    def state(sym, t):
        x = trade_open_at(sym, t)
        c = M.close_before(sym, t)
        u = c / x["price"] - 1 if (x and c) else None
        return {"sym": sym, "u": u, "r": M.day_ret(sym, t), "trade": x}
    reach, names_ok, nv = 0, 0, 0
    for e in blocks:
        n_log = CC.cluster_size(e.get("reason"))
        rf = lambda a, b, t=e["_dt"]: M.rho(a, b, t)
        mem = members(e["sym"], open_at(e["_dt"], positions, {}, {}), rf)
        nv += 1
        reach += len(mem) >= (cap_at(e["_dt"]) if n_log is None else min(n_log, cap_at(e["_dt"])))
        txt = str(e.get("reason") or "")
        logged = [w.strip(" .") for w in txt[txt.find("(") + 1: txt.find(")")].split(",")] if "(" in txt else []
        logged = [w for w in logged if w.endswith("USDT")]
        names_ok += bool(logged) and all(w in mem for w in logged)
    v_reach, v_names = reach / max(1, nv), names_ok / max(1, nv)
    valid = v_reach >= VALIDITY_MIN and v_names >= VALIDITY_MIN
    print("reconstruction validity: recomputed cluster reaches the cap %.1f%%, logged names all recomputed %.1f%% (n=%d) -> %s"
          % (100 * v_reach, 100 * v_names, nv, "OK" if valid else "INVALID"))

    W = GV.winner_days(SINCE)
    W = [w for w in W if w[0] < END]
    wset = {(w[1], w[0]) for w in W}
    results = {"spec": "corr-guard-swap-1126", "period": [SINCE, END], "p": p, "K": K,
               "n_trades": len(cur_list), "n_blocks": len(blocks), "n_prunes": len(prunes),
               "validity": {"reach_cap": v_reach, "names": v_names, "n": nv, "valid": valid},
               "current": {"mean": sum(cur_list) / len(cur_list), "max_dd": dd_cur, "worst_day": worst_cur},
               "winner_days": len(W), "arms": {}}

    # ---------------------------------------------------------------- H1 / H2 sequential path
    def run_path(arm):
        removed, added, cool = {}, {}, {}
        removed_trades = set()   # real trades that never happen on the counterfactual path
        swapped_out = set()      # real trades cut short by a swap (they DID enter)
        units = []            # (delta_sum, delta_n, [(day, delta)], kind)
        eligible = collections.defaultdict(int)     # (sym, day) -> eligible bars before crossing
        cross_of = {(w[1], w[0]): (w[2], w[3]) for w in W}
        stats = collections.Counter()
        victims_w = []
        ev = [("B", e["_dt"], e) for e in blocks] + [("E", x["t"], x) for x in trades if x["id"] in cur]
        ev.sort(key=lambda z: (z[1], z[0]))
        for kind, t, obj in ev:
            if kind == "E":
                x = obj
                s = x["sym"]
                if OCCUPANCY == "none":
                    continue
                if s in added and t < added[s]:
                    removed_trades.add(x["id"]); stats["removed_held_virtual"] += 1
                elif s in cool and t < cool[s] and not (s in removed and t < removed[s]):
                    removed_trades.add(x["id"]); stats["removed_cooldown"] += 1
                elif added or removed:
                    rf = lambda a, b, t=t: M.rho(a, b, t)
                    o_real = open_at(t, positions, {}, {}) - {s}
                    o_ovl = open_at(t, positions, removed, added) - {s}
                    if o_ovl != o_real:
                        cap = cap_at(t)
                        if len(members(s, o_ovl, rf)) >= cap and len(members(s, o_real, rf)) < cap:
                            removed_trades.add(x["id"]); stats["removed_cascade"] += 1
                if x["id"] in removed_trades:
                    d = x["t"].strftime("%Y-%m-%d")
                    units.append((-cur[x["id"]], -1, [(d, -cur[x["id"]])], "removed"))
                continue
            e = obj
            c, t = e["sym"], e["_dt"]
            if arm == "H2" and in_cap3_window(t):
                continue
            day = t.strftime("%Y-%m-%d")
            cw = cross_of.get((c, day))
            pre = cw is not None and cw[0] <= t < cw[1]
            if c in added and t < added[c]:
                if pre:
                    eligible[(c, day)] += 1   # in the 1-p world this bar would be tried again
                stats["busy"] += 1
                continue
            if c in cool and t < cool[c]:
                stats["cooldown"] += 1
                continue
            if trade_open_at(c, t) and not (c in removed and t < removed[c]):
                stats["already_held"] += 1
                continue
            rf = lambda a, b, t=t: M.rho(a, b, t)
            o_ovl = open_at(t, positions, removed, added) - {c}
            mem = members(c, o_ovl, rf)
            cap = cap_at(t)
            action, victim = None, None
            if OCCUPANCY != "none" and (added or removed) and len(mem) < cap and \
                    len(members(c, open_at(t, positions, {}, {}) - {c}, rf)) >= cap:
                action = "admit_overlay"     # blocked for real, free on the counterfactual path
            elif arm in H1_MARGIN:
                st = [state(m, t) for m in mem if m not in added]
                victim = pick_victim([x for x in st if x["trade"] is not None and x["trade"]["id"] in cur
                                      and x["trade"]["id"] not in removed_trades
                                      and x["trade"]["id"] not in swapped_out])
                if victim and h1_swap(arm, M.day_ret(c, t), victim["r"]):
                    action = "swap"
            elif arm == "H2":
                us = [state(m, t)["u"] for m in mem]
                if h2_admit(CC.cluster_size(e.get("reason")), us):
                    action = "admit_h2"
            if action is None:
                stats["kept_blocked"] += 1
                continue
            tf = str(e.get("tf") or "")
            mode = e.get("signal_mode") or e.get("mode")
            r = R.trade(c, tf, e["_bo"], mode, K)
            if not r:
                stats["no_replay"] += 1
                continue
            if action == "swap":
                vt = victim["trade"]
                vr = rep.get(vt["id"])
                vc = M.close_before(victim["sym"], t)
                if not vr or vr["t_exit"] <= t or not vc:
                    stats["victim_replay_over"] += 1
                    continue
                trunc = truncate_pnl(vr["ep"], vc)
                dv = trunc - cur[vt["id"]]
                vday = vt["t"].strftime("%Y-%m-%d")
                units.append((r[1] + dv, 1, [(day, r[1]), (vday, dv)], "swap"))
                swapped_out.add(vt["id"])      # its full trade is replaced by the truncated one above
                removed[victim["sym"]] = vt["t_exit"] or end
                step = GV.STEP.get(vt["tf"], M15)
                cool[victim["sym"]] = max(t + step * cooldown_n, cool.get(victim["sym"], t))
                if (victim["sym"], vday) in wset:
                    victims_w.append(dv)
            else:
                units.append((r[1], 1, [(day, r[1])], action))
            stats[action] += 1
            occ_end = r[2] if OCCUPANCY == "replay" else min(r[2], e["_bo"] + med_hold.get(tf, med_hold["15m"]))
            added[c] = occ_end
            cool[c] = occ_end + GV.STEP.get(tf, M15) * cooldown_n
            if pre:
                eligible[(c, day)] += 1
        return units, eligible, removed_trades, stats, victims_w

    def report(arm, ci, units, eligible, removed_trades, stats, victims_w=None):
        rnd = random.Random(SEED)
        n = len(W)
        # goal: gains on days with no current early entry; losses where every early entry was removed
        contrib, now = [], 0
        early = collections.defaultdict(list)
        for x in trades:
            if x["id"] in cur:
                early[(x["sym"], x["t"].strftime("%Y-%m-%d"))].append(x)
        for day, sym, op, dl in W:
            ee = [x for x in early.get((sym, day), ()) if op <= x["t"] < dl]
            if ee:
                now += 1
                lost = all(x["id"] in removed_trades for x in ee)
                contrib.append(-p if lost else 0.0)
            else:
                k = eligible.get((sym, day), 0)
                contrib.append(1 - (1 - p) ** k if k else 0.0)
        gpt = 100 * sum(contrib) / n
        print("  goal parts: expected days gained %.2f (over %d days with eligible bars), days lost %d (x p = %.2f)"
              % (sum(c for c in contrib if c > 0), sum(1 for c in contrib if c > 0),
                 sum(1 for c in contrib if c < 0), -sum(c for c in contrib if c < 0)))
        alpha = (1 - ci) / 2
        gb = sorted(100 * sum(rnd.choices(contrib, k=n)) / n for _ in range(BOOT))
        glo, ghi = gb[int(alpha * BOOT)], gb[int((1 - alpha) * BOOT) - 1]
        base_sum, base_n = sum(cur_list), len(cur_list)
        mean0 = base_sum / base_n

        def per_trade(cl, us):
            s0, n0 = sum(cl), len(cl)
            return (s0 + p * sum(u[0] for u in us)) / (n0 + p * sum(u[1] for u in us)) - s0 / n0
        tpt = per_trade(cur_list, units)
        tb = sorted(per_trade(rnd.choices(cur_list, k=base_n), rnd.choices(units, k=len(units)) if units else [])
                    for _ in range(BOOT))
        tlo, thi = tb[int(alpha * BOOT)], tb[int((1 - alpha) * BOOT) - 1]
        new_day = collections.defaultdict(list, {d: list(v) for d, v in cur_day.items()})
        for u in units:
            for d, dv in u[2]:
                new_day[d].append(p * dv)
        dd_new, worst_new = tail_stats(new_day)
        ms = month_tail_share(cur_day, new_day)
        v = verdict(gpt, glo, tlo, dd_cur=dd_cur, dd_new=dd_new, worst_cur=worst_cur, worst_new=worst_new,
                    month_share=ms, n_units=len(units)) if valid else "INVALID"
        kinds = collections.Counter(u[3] for u in units)
        added_pnl = [u[2][0][1] for u in units if u[3] != "removed"]
        print("\n%s: units %d %s | path stats %s" % (arm, len(units), dict(kinds), dict(stats)))
        if added_pnl:
            print("  added/swapped-in trades mean %+.3f%% (n=%d)" % (sum(added_pnl) / len(added_pnl), len(added_pnl)))
        print("  goal %.2f%% -> %.2f%%  delta %+.2f pp [%+.2f, %+.2f] (%.1f%%)" % (
            100 * now / n, 100 * now / n + gpt, gpt, glo, ghi, 100 * ci))
        print("  per trade combined-current %+.3f pp [%+.3f, %+.3f]" % (tpt, tlo, thi))
        print("  tail: max drawdown %.1f vs %.1f (%+.0f%%), worst day %.1f vs %.1f (%+.0f%%), months within 10%%: %.0f%%" % (
            dd_new, dd_cur, 100 * (dd_new / dd_cur - 1) if dd_cur else 0, worst_new, worst_cur,
            100 * (worst_new / worst_cur - 1) if worst_cur else 0, 100 * ms))
        if victims_w is not None:
            print("  victims on winner-days: %d, capture change on them %+.1f pp total" % (len(victims_w), sum(victims_w)))
        print("  VERDICT %s: %s" % (arm, v))
        results["arms"][arm] = {"units": len(units), "kinds": dict(kinds), "stats": dict(stats),
                                "goal": [gpt, glo, ghi], "goal_now": 100 * now / n,
                                "per_trade": [tpt, tlo, thi], "max_dd": [dd_new, dd_cur],
                                "worst_day": [worst_new, worst_cur], "month_share": ms,
                                "victims_winner_days": None if victims_w is None else [len(victims_w), sum(victims_w)],
                                "verdict": v}

    for arm in H1_ARMS:
        u, el, rt, stt, vw = run_path(arm)
        report(arm, CI_H1, u, el, rt, stt, vw)
    u, el, rt, stt, _ = run_path("H2")
    report("H2", CI_H2, u, el, rt, stt)

    # ---- H2 live check in the cap-3 window (realized pnl, CORR-CAP3 rule)
    real = [x for x in trades if in_cap3_window(x["t"]) and isinstance(x["pnl_real"], (int, float))]
    rel_kept, rel_drop, base = [], [], []
    for x in real:
        if is_relaxed(x["sym"], x["tf"], x["t"], relaxed):
            ev_ = [e for e in relaxed if e["sym"] == x["sym"] and e["tf"] == x["tf"]
                   and x["t"] - timedelta(minutes=30) <= e["_dt"] <= x["t"]]
            n_rel = int(ev_[-1].get("cluster_size") or 0)
            rf = lambda a, b, t=x["t"]: M.rho(a, b, t)
            mem = members(x["sym"], open_at(x["t"], positions, {}, {}) - {x["sym"]}, rf)
            us = [state(m, x["t"])["u"] for m in mem]
            (rel_kept if h2_admit(n_rel, us) else rel_drop).append(x)
        else:
            base.append(x)
    bd = collections.defaultdict(list)
    for x in base:
        bd[x["t"].strftime("%Y-%m-%d")].append(float(x["pnl_real"]))
    kd = collections.defaultdict(list, {d: list(v) for d, v in bd.items()})
    for x in rel_kept:
        kd[x["t"].strftime("%Y-%m-%d")].append(float(x["pnl_real"]))
    b_dd, b_w = tail_stats(bd)
    k_dd, k_w = tail_stats(kd)
    bl = [float(x["pnl_real"]) for x in base]
    kl = [float(x["pnl_real"]) for x in rel_kept]
    rnd = random.Random(SEED)
    pt = (sum(bl) + sum(kl)) / (len(bl) + len(kl)) - sum(bl) / len(bl) if kl else 0.0
    bs = sorted(((lambda b_, k_: (sum(b_) + sum(k_)) / (len(b_) + len(k_)) - sum(b_) / len(b_)))(
        rnd.choices(bl, k=len(bl)), rnd.choices(kl, k=len(kl))) for _ in range(BOOT)) if kl else [0.0] * BOOT
    lo = bs[int(0.025 * BOOT)]
    live_ok = bool(kl) and lo >= -0.10 and within(k_dd, b_dd) and within(k_w, b_w)
    dl = [float(x["pnl_real"]) for x in rel_drop]
    print("\nH2 live check, cap-3 window: relaxed trades %d -> H2 keeps %d (mean %+.3f%%), drops %d (mean %+.3f%%); rest %d (mean %+.3f%%)"
          % (len(kl) + len(dl), len(kl), sum(kl) / len(kl) if kl else 0, len(dl), sum(dl) / len(dl) if dl else 0,
             len(bl), sum(bl) / len(bl)))
    print("  per trade with kept - without %+.3f pp, lower 95%% %+.3f | max dd %.1f vs %.1f | worst day %.1f vs %.1f -> %s"
          % (pt, lo, k_dd, b_dd, k_w, b_w, "PASS" if live_ok else "FAIL"))
    results["H2_live_cap3"] = {"kept": len(kl), "dropped": len(dl), "kept_mean": sum(kl) / len(kl) if kl else None,
                               "dropped_mean": sum(dl) / len(dl) if dl else None, "per_trade": [pt, lo],
                               "max_dd": [k_dd, b_dd], "worst_day": [k_w, b_w], "pass": live_ok}
    if results["arms"]["H2"]["verdict"] == "supported" and not live_ok:
        results["arms"]["H2"]["verdict"] = "refuted (live check)"
        print("  H2 final: refuted by the live check")

    # ---------------------------------------------------------------------------- H3 prune
    min_bars = int(getattr(cfg, "CORR_PRUNE_MIN_BARS", 4))
    protect = float(getattr(cfg, "CORR_PRUNE_PROFIT_PROTECT_PCT", 2.0))
    for arm in H3_ARMS:
        units, stats = [], collections.Counter()
        for pe in prunes:
            t, v = pe["_dt"], pe["sym"]
            xv = trade_open_at(v, t)
            if not xv or xv["id"] not in pruned_trunc:
                stats["no_trade"] += 1
                continue
            restore = rep[xv["id"]]["pnl"] - pruned_trunc[xv["id"]]
            vday = xv["t"].strftime("%Y-%m-%d")
            if arm == "H3a":
                units.append((restore, 0, [(vday, restore)], (v, vday)))
                stats["restored"] += 1
                continue
            rf = lambda a, b, t=t: M.rho(a, b, t)
            opn = sorted(open_at(t, positions, {}, {}))
            grp = next((g for g in single_linkage(opn, rf) if v in g), [v])
            legs = []
            for s in grp:
                x = trade_open_at(s, t)
                c = M.close_before(s, t)
                if not x or not c or x["id"] not in rep:
                    continue
                step = GV.STEP.get(x["tf"], M15)
                legs.append({"sym": s, "u": c / x["price"] - 1, "age": int((t - x["t"]) / step), "trade": x, "c": c})
            pick = prune_pick_bypnl(legs, min_bars, protect)
            if not pick or pick["sym"] == v:
                stats["same_leg"] += 1
                continue
            xl = pick["trade"]
            if xl["id"] in pruned_trunc or rep[xl["id"]]["t_exit"] <= t:
                stats["other_over"] += 1
                continue
            cut = truncate_pnl(rep[xl["id"]]["ep"], pick["c"]) - cur[xl["id"]]
            lday = xl["t"].strftime("%Y-%m-%d")
            units.append((restore + cut, 0, [(vday, restore), (lday, cut)], (v, vday, pick["sym"], lday)))
            stats["switched"] += 1
        rnd = random.Random(SEED)

        def cap_delta(us):
            tot = 0.0
            for u in us:
                for (d, dv), key in zip(u[2], [(u[3][0], u[3][1])] + ([(u[3][2], u[3][3])] if len(u[3]) > 2 else [])):
                    if (key[0], key[1]) in wset:
                        tot += dv
            return tot
        cpt = cap_delta(units)
        alpha = (1 - CI_H3) / 2
        cb = sorted(cap_delta(rnd.choices(units, k=len(units))) for _ in range(BOOT)) if units else [0.0] * BOOT
        clo, chi = cb[int(alpha * BOOT)], cb[int((1 - alpha) * BOOT) - 1]
        n0 = len(cur_list)
        tpt = sum(u[0] for u in units) / n0
        tb = sorted(sum(u[0] for u in rnd.choices(units, k=len(units))) / n0 for _ in range(BOOT)) if units else [0.0] * BOOT
        tlo, thi = tb[int(alpha * BOOT)], tb[int((1 - alpha) * BOOT) - 1]
        new_day = collections.defaultdict(list, {d: list(vv) for d, vv in cur_day.items()})
        for u in units:
            for d, dv in u[2]:
                new_day[d].append(dv)
        dd_new, worst_new = tail_stats(new_day)
        ms = month_tail_share(cur_day, new_day)
        vv = verdict(cpt, clo, tlo, dd_cur=dd_cur, dd_new=dd_new, worst_cur=worst_cur, worst_new=worst_new,
                     month_share=ms, n_units=len(units)) if valid else "INVALID"
        print("\n%s: units %d, stats %s" % (arm, len(units), dict(stats)))
        print("  winner-day capture change %+.2f pp [%+.2f, %+.2f] (%.1f%%), all units sum %+.1f pp"
              % (cpt, clo, chi, 100 * CI_H3, sum(u[0] for u in units)))
        print("  per trade %+.4f pp [%+.4f, %+.4f]" % (tpt, tlo, thi))
        print("  tail: max drawdown %.1f vs %.1f, worst day %.1f vs %.1f, months within 10%%: %.0f%%"
              % (dd_new, dd_cur, worst_new, worst_cur, 100 * ms))
        print("  VERDICT %s: %s" % (arm, vv))
        results["arms"][arm] = {"units": len(units), "stats": dict(stats), "capture": [cpt, clo, chi],
                                "per_trade": [tpt, tlo, thi], "max_dd": [dd_new, dd_cur],
                                "worst_day": [worst_new, worst_cur], "month_share": ms, "verdict": vv}
    out = RESULT if OCCUPANCY == "replay" else RESULT.with_name("CORR_SWAP_1126_sens_%s.json" % OCCUPANCY)
    results["occupancy"] = OCCUPANCY
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("\nresults -> %s" % out)


if __name__ == "__main__":
    if "--occupancy" in sys.argv:
        OCCUPANCY = sys.argv[sys.argv.index("--occupancy") + 1]
        assert OCCUPANCY in ("replay", "median", "none"), OCCUPANCY
    main()

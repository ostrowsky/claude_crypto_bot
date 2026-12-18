"""Tests of the frozen P6 rule (p6-new-data-1218-spec.md sections 2-4, 8)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_core as P                                                     # noqa: E402


def seg(c, sd=0.03, atr=1.0, t0=0, o=None, l=None):
    """A segment with the indicators given, so that every number can be checked by hand."""
    c = np.asarray(c, float)
    n = len(c)
    o = np.r_[c[0], c[:-1]] if o is None else np.asarray(o, float)
    l = np.minimum(o, c) - .01 if l is None else np.asarray(l, float)
    s = dict(t=(np.arange(n) + t0) * P.BAR_MS, o=o, h=np.maximum(o, c) + .01, l=l, c=c, q=np.full(n, 1e6),
             sd=np.full(n, sd), atr=np.full(n, atr))
    s.update(P.swing(s["c"], s["sd"]))
    return s


def walk(n, seed=0, vol=.012):
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.normal(0, vol, n)))
    o = np.r_[c[0], c[:-1]]
    hi, lo = np.maximum(o, c) * (1 + abs(g.normal(0, vol / 3, n))), np.minimum(o, c) * (1 - abs(g.normal(0, vol / 3, n)))
    return dict(t=np.arange(n) * P.BAR_MS, o=o, h=hi, l=lo, c=c, q=np.full(n, 1e6))


class Indicators(unittest.TestCase):
    def test_sigma_is_the_std_of_60_daily_returns_and_known_only_after_the_close(self):
        b = walk(6 * 70)
        s = P.prepare(b)
        day = b["c"][5::6]
        self.assertTrue(np.isnan(s["sd"][6 * 61 - 2]))
        self.assertAlmostEqual(s["sd"][6 * 61 - 1], np.diff(np.log(day[:61])).std(ddof=1), 12)
        self.assertEqual(s["sd"][6 * 61 - 1], s["sd"][6 * 62 - 2])
        self.assertAlmostEqual(s["sd"][6 * 62 - 1], np.diff(np.log(day[1:62])).std(ddof=1), 12)

    def test_daily_close_follows_the_utc_clock_not_the_segment_start(self):
        b = walk(6 * 70)
        cut = {k: v[2:] for k, v in b.items()}
        a, c = P.prepare(b)["sd"], P.prepare(cut)["sd"]
        self.assertAlmostEqual(a[6 * 69 - 1], c[6 * 69 - 3], 12)

    def test_atr_is_wilder_14(self):
        b = walk(50)
        s = P.prepare(b)
        tr = [b["h"][0] - b["l"][0]] + [max(b["h"][i], b["c"][i - 1]) - min(b["l"][i], b["c"][i - 1]) for i in range(1, 50)]
        a = tr[0]
        for x in tr[1:]:
            a += (x - a) / 14
        self.assertAlmostEqual(s["atr"][-1], a, 10)


class Entry(unittest.TestCase):
    def base(self):
        """Fall from 110 to 100, flat, then one bar up 1.5%: drop 3.2 sd, gain 0.5 sd -> the turn setup at bar 60."""
        c = np.r_[np.full(45, 110.), np.full(15, 100.), 101.5, 102., 102.2, 102.4, np.full(6, 102.5)]
        l = c - 1.
        l[60:64] = [100.5, 101., 101.2, 101.4]
        return seg(c, l=l)

    def test_turn_setup_then_confirmation_three_bars_later(self):
        s = self.base()
        ev = P.entries(s)
        self.assertEqual(ev["watch"][0], 61)                             # fill of the watch: the bar after the setup
        self.assertEqual(ev["signal"], [64])                             # confirmed 12 hours later

    def test_not_confirmed_when_the_last_close_is_under_the_watch_price(self):
        s = self.base()
        s["c"][63] = 101.                                                # watch price is o[61] = 101.5
        self.assertEqual(P.entries(s)["signal"], [])
        self.assertEqual(P.entries(s)["expired"], [64])

    def test_not_confirmed_without_a_higher_low(self):
        s = self.base()
        s["l"][63] = 100.9                                               # low two bars earlier is 101
        self.assertEqual(P.entries(s)["signal"], [])

    def test_quiet_setup_needs_the_next_bar(self):
        """Gain 0.3 sd: too small for a turn (0.4), too wide a range for a base -- only the quiet setup is left."""
        c = np.r_[np.full(51, 110.), np.full(9, 100.), 100.9, 101., 101.3, np.full(4, 101.5)]
        l = c - 1.
        l[60:63] = [99.1, 99.5, 99.9]
        q, e = P.setups(seg(c, l=l))
        self.assertEqual((list(np.flatnonzero(q)), bool(e[60]), bool(e[61])), ([61], False, False))
        self.assertEqual(P.entries(seg(c, l=l))["watch"][0], 62)
        c[61] = 100.8                                                    # no higher close on the next bar
        self.assertFalse(P.setups(seg(c, l=l))[0][61])

    def test_future_bars_never_change_a_signal(self):
        b = walk(3000, 3)
        s = P.prepare(b)
        full = P.entries(s)["signal"]
        self.assertGreater(len(full), 10)
        for cut in (900, 1500, 2222):
            part = P.prepare({k: v[:cut] for k, v in b.items()})
            self.assertEqual(P.entries(part)["signal"], [i for i in full if i < cut])

    def test_the_open_of_the_fill_bar_is_enough(self):
        """Live the newest bar is only an open: its other fields must not matter."""
        b = walk(3000, 3)
        i = P.entries(P.prepare(b))["signal"][5]
        x = {k: v[:i + 1].copy() for k, v in b.items()}
        for k in "hlc":
            x[k][-1] = x["o"][-1]
        self.assertEqual(P.entries(P.prepare(x))["signal"][-1], i)


class Exit(unittest.TestCase):
    def test_four_atr_trail(self):
        c = np.r_[np.full(5, 100.), 101., 103., 99.5, 98.9, 98., 98.]
        r = P.exit_from(seg(c, sd=.12, atr=1.), 5)                       # peak 103 -> floor 99: 98.9 is the first below
        self.assertEqual((r["x"], r["why"]), (9, "trail"))

    def test_the_floor_starts_at_the_buy_price(self):
        c = np.r_[np.full(5, 100.), 97., 96.1, 95.9, 95., 95.]
        r = P.exit_from(seg(c, sd=.12, atr=1.), 5)
        self.assertEqual(r["x"], 8)

    def test_lock_keeps_85_percent_after_the_goal(self):
        c = np.r_[np.full(5, 100.), 110., 108.6, 108.4, 100.]            # goal 8% reached at 110 -> lock 108.5
        r = P.exit_from(seg(c, sd=.015, atr=10.), 5)
        self.assertEqual((r["x"], r["why"]), (8, "trail"))
        self.assertAlmostEqual(r["net"], 108.4 / 100 * P.KEEP - 1, 12)   # the fill is the open of bar 8 = close of bar 7

    def test_zone_sells_the_first_mature_close(self):
        c = np.r_[np.full(40, 100.), 100 * 1.005 ** np.arange(1, 60)]
        s = seg(c, sd=.03, atr=50.)
        r = P.exit_from(s, 45)
        low, j = s["low"][r["x"] - 1], r["x"] - 1
        self.assertEqual(r["why"], "zone")
        self.assertGreaterEqual(j - low, 24)
        self.assertGreaterEqual(np.log(c[j] / c[low]), .12 - 1e-9)       # 4 sd = 12% > 8%
        self.assertTrue(j - 1 - low < 24 or np.log(c[j - 1] / c[low]) < .12
                        or np.log(s["o"][45] / c[low]) > np.log(c[j - 1] / c[low]) / 3)

    def test_zone_needs_an_entry_in_the_first_third(self):
        c = np.r_[np.full(40, 100.), 100 * 1.005 ** np.arange(1, 60)]
        r = P.exit_from(seg(c, sd=.03, atr=500.), 80)                    # +20% above the low: never inside the third
        self.assertEqual(r["why"], "end")

    def test_open_trade_at_the_end(self):
        r = P.exit_from(seg(np.full(20, 100.)), 5)
        self.assertEqual((r["x"], r["why"]), (-1, "end"))


class Labels(unittest.TestCase):
    def test_rise_and_first_third(self):
        c = np.r_[np.full(10, 100.), 100 * 1.005 ** np.arange(1, 41), np.full(10, 90.)]
        s = seg(c, sd=.03)
        L = P.rises(s)
        self.assertEqual(len(L), 1)
        self.assertEqual((L[0]["t0"], L[0]["t1"]), (9, 49))
        self.assertEqual(L[0]["third"], 9 + 14)                          # 40/3 rounded up
        lab = P.labels(s)
        g = P.grade(s, lab, 15, {"x": 50, "net": .1})
        self.assertEqual((g["known"], g["early"]), (True, True))
        self.assertFalse(P.grade(s, lab, 30, {"x": 50, "net": .1})["early"])
        self.assertFalse(P.grade(s, lab, 57, {"x": -1, "net": np.nan})["known"])

    def test_controls_are_fixed_by_coin_and_time(self):
        a = P.draws("AAAUSDT", 123456)
        self.assertEqual(a, P.draws("AAAUSDT", 123456))
        self.assertNotEqual(a, P.draws("BBBUSDT", 123456))
        self.assertTrue(all(42 <= k <= 360 for k in a) and len(a) == 5)


class Table(unittest.TestCase):
    def test_rows_controls_and_open_trades(self):
        b = walk(4000, 5)
        rows = P.table("AAAUSDT", b, end_ms=int(b["t"][-1]))
        s = P.prepare(b)
        sig = P.entries(s)["signal"]
        self.assertEqual([r["t"] for r in rows], [int(b["t"][i]) for i in sig])
        r, i = rows[4], sig[4]
        self.assertAlmostEqual(r["net"], P.exit_from(s, i)["net"], 12)
        c = [P.exit_from(s, i + k)["net"] for k in P.draws("AAAUSDT", r["t"])]
        self.assertAlmostEqual(r["c_net"], np.mean(c), 12)
        self.assertAlmostEqual(r["turnover"], b["q"][i - 180:i].sum() / 30, 6)

    def test_trade_at_a_hole_is_closed_at_the_last_close_but_at_the_data_end_it_is_open(self):
        b = walk(4000, 5)
        s = P.prepare(b)
        i = next(i for i in P.entries(s)["signal"] if i > 1000 and P.exit_from(s, i)["x"] > i + 8)
        cut = {k: v[:i + 5] for k, v in b.items()}
        r = P.table("AAAUSDT", cut, end_ms=int(b["t"][-1]))[-1]
        self.assertEqual(r["why"], "cut")
        self.assertAlmostEqual(r["net"], b["c"][i + 4] / b["o"][i] * P.KEEP - 1, 12)
        r = P.table("AAAUSDT", cut, end_ms=int(cut["t"][-1]))[-1]
        self.assertEqual(r["why"], "open")
        self.assertTrue(np.isnan(r["net"]))

    def test_summary_uses_pairs_only(self):
        base = dict(sd=.03, full=False, c_full=0., turnover=1e6, why="trail", days=1., ahead=0.)
        rows = [dict(base, t=k * 31 * 86_400_000, coin="A", net=.02, known=True, early=True, c_net=.01, c_early=.2)
                for k in range(24)]
        rows += [dict(base, t=0, coin="B", net=np.nan, known=False, early=False, c_net=np.nan, c_early=np.nan)]
        r = P.summary(rows)
        self.assertAlmostEqual(r["early_diff"]["mean"], .8)
        self.assertAlmostEqual(r["net_diff"]["mean"], .01)
        self.assertEqual((r["n"], r["n_early"], r["n_net"]), (25, 24, 24))


class MonthControl(unittest.TestCase):
    def test_same_month_other_coin_fixed_by_the_hash(self):
        seg = {c: walk(2000, k) for k, c in enumerate(("AUSDT", "BUSDT", "CUSDT"))}
        end = int(seg["AUSDT"]["t"][-1])
        pool = P.month_pool(seg, end)
        rows = P.table("AUSDT", seg["AUSDT"], end)
        P.add_month_control(rows, pool)
        r = rows[3]
        got = P.month_draws("AUSDT", r["t"], pool)
        self.assertEqual(got, P.month_draws("AUSDT", r["t"], pool))
        self.assertEqual(len(got), 5)
        for k in got:
            self.assertNotEqual(pool["coin"][k], "AUSDT")
            self.assertEqual(P.months([pool["t"][k]])[0], P.months([r["t"]])[0])
        self.assertAlmostEqual(r["m_early"], np.mean([pool["early"][k] for k in got]), 12)
        self.assertAlmostEqual(r["m_net"], np.nanmean([pool["net"][k] for k in got]), 12)


class Power(unittest.TestCase):
    def test_need_grows_with_the_design_effect(self):
        g = np.random.default_rng(0)
        d = g.normal(.06, .4, 4000)
        month = np.repeat(np.arange(40), 100)
        a = P.need(d, month)
        b = P.need(d + np.repeat(g.normal(0, .1, 40), 100), month)
        self.assertGreater(b["n"], a["n"])
        self.assertAlmostEqual(a["simple"], ((1.959964 + .841621) * d.std(ddof=1) / (d.mean() / 2)) ** 2, delta=2)


class Load(unittest.TestCase):
    def test_four_hour_bars_need_twelve_quarters_and_holes_split(self):
        t = np.arange(16 * 5) * 900_000
        keep = np.ones(80, bool)
        keep[16:21] = False                                              # bar 1 has 11 quarters
        c = np.arange(80.) + 1
        b = P.to_4h(t[keep], c[keep], c[keep] + 1, c[keep] - 1, c[keep], c[keep])
        self.assertEqual(list(b["t"] // P.BAR_MS), [0, 2, 3, 4])
        self.assertEqual((b["o"][0], b["c"][0], b["h"][0], b["l"][0]), (1, 16, 17, 0))
        self.assertEqual([len(x["t"]) for x in P.split(b)], [1, 3])


if __name__ == "__main__":
    unittest.main()

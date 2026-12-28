"""Tests of docs/specs/features/task-ensemble-1228-spec.md section 6."""
import unittest

import numpy as np

import task_ensemble as E


def series(c, atr=1.):
    c = np.asarray(c, float)
    n = len(c)
    return {"t": np.arange(n, dtype=np.int64) * E.P.BAR_MS, "o": np.r_[c[0], c[:-1]], "c": c, "h": c, "l": c, "atr": np.full(n, atr), "sd": np.full(n, .02),
            "low": np.full(n, -1), "high": np.full(n, -1)}


class Tasks(unittest.TestCase):
    def test_no_data_after_2023(self):
        self.assertEqual(E.END, "2024-01-01")
        self.assertLess(max(E.YEARS), 2024)

    def test_held_coin_is_not_bought_again(self):
        m = np.zeros((10, 2), bool)
        m[[1, 2, 5], 0] = True
        m[2, 1] = True
        stop = np.full((10, 2), 9)
        stop[1, 0] = 5
        self.assertEqual(E.take(m, stop), [(1, 0), (2, 1), (5, 0)])

    def test_last_win_uses_closed_trades_only(self):
        # coin 0: a loss sold at bar 6; a signal at 5 does not know it, one at 6 does
        sig = [(1, 0), (5, 1), (6, 0)]
        k = E.last_win(sig, net=np.array([-5., 1., 2.]), stop=np.array([6, 9, 9]))
        self.assertEqual(k.tolist(), [True, True, False])
        k = E.last_win([(1, 0), (5, 0)], net=np.array([-5., 1.]), stop=np.array([6, 9]))
        self.assertEqual(k.tolist(), [True, True])

    def test_own20_uses_closed_trades_only(self):
        bar = np.arange(30)
        net, stop = np.full(30, -1.), np.full(30, 28)
        self.assertTrue(E.own20(bar, net, stop)[:28].all())
        self.assertFalse(E.own20(bar, net, stop)[28:].any())

    def test_mass(self):
        self.assertEqual(E.mass(np.array([0, 3, 5, 20, 20, 20])).tolist(), [False, False, True, True, True, True])

    def test_trails(self):
        c = np.r_[np.full(5, 100.), 101, 105, 110, 101.5, 90, 90, 90, 90]
        s = series(c)
        self.assertEqual(E.trail(s, 5, 8.), 9)              # 101.5 < 110 - 8
        self.assertEqual(E.trail(s, 5, 9.), 10)             # 101.5 holds, 90 does not
        up = series(np.linspace(100, 300, 700))
        self.assertEqual(E.trail(up, 5, 8.), 5 + E.MAX_BARS)

    def test_tight_after_a_large_profit(self):
        big = 100 * np.exp(8 * .02) + 1
        c = np.r_[np.full(5, 100.), 101, big, big - 5, big - 5, big - 5]
        s = series(c)
        self.assertEqual(E.tight(s, 5), 8)
        self.assertEqual(E.trail(s, 5, 8.), len(c) - 1)

    def test_cut3(self):
        s = series(np.r_[np.full(5, 100.), np.full(40, 99.9)])
        self.assertEqual(E.cut3(s, 5, 40), 5 + 18)
        self.assertEqual(E.cut3(s, 5, 10), 10)
        s = series(np.r_[np.full(5, 100.), np.full(40, 101.)])
        self.assertEqual(E.cut3(s, 5, 40), 40)

    def test_early12(self):
        s = series(np.r_[np.full(5, 100.), 99, 99, 98.5, np.full(40, 99.)])
        self.assertEqual(E.early12(s, 5, 40), 8)
        self.assertEqual(E.early12(s, 5, 7), 7)
        self.assertEqual(E.early12(series(np.r_[np.full(5, 100.), 90, 90, 99.5, np.full(40, 99.)]), 5, 40), 40)

    def test_h48_reads_past_closes_only(self):
        c = np.r_[np.full(15, 100.), 101, 102, 90, 103][:, None]
        self.assertEqual(np.flatnonzero(E.h48(c)[:, 0]).tolist(), [15, 18])

    def test_msell_needs_six_in_a_row(self):
        m = np.full(40, 1.)
        m[10:15] = -1
        m[20:30] = -1
        self.assertEqual(E.msell(m, 5, 38), 26)
        self.assertEqual(E.msell(m, 5, 12), 12)
        self.assertEqual(E.msell(np.full(40, np.nan), 5, 38), 38)

    def test_reentry_above_the_old_peak(self):
        c = np.r_[np.full(5, 100.), 110, 100, 100, 109, 111, 120, 120, 120]
        s = series(c)
        self.assertEqual(E.again(s, 5, 7), 10)              # 111 > 110 closes at bar 9, bought at the open of 10
        self.assertIsNone(E.again(series(np.r_[np.full(5, 100.), 110, np.full(250, 100.), 120, 120]), 5, 7))

    def test_book_costs_and_benchmark(self):
        px = np.full((20, 2), 100.)
        px[10:, 0] = 200.
        r = E.book(np.array([2]), np.array([0]), np.array([12]), np.array([1.]), px, np.zeros(20), 0, 20, slots=2)
        self.assertAlmostEqual(np.exp(r["growth"]), .5 + .5 * 2 * E.P.KEEP, 6)
        r = E.book(np.array([2, 2, 2]), np.array([0, 1, 1]), np.array([12, 12, 12]), np.array([3., 2., 1.]), px, np.zeros(20), 0, 20, slots=2)
        self.assertEqual(r["bought"], 2)
        flat = np.full((20, 1), 100.) * np.exp(np.arange(20) * .01)[:, None]
        r = E.book(np.array([2]), np.array([0]), np.array([12]), np.array([1.]), flat, np.r_[0, np.full(19, .01)], 0, 20, slots=1)
        self.assertAlmostEqual(r["growth"] - r["market"], np.log(E.P.KEEP), 4)

    def test_choice_needs_every_condition(self):
        ok = {"p": .85, "years": {2020: 1, 2021: 1, 2022: 1, 2023: -1}, "above": 4, "net": 1., "gain": 1.}
        self.assertTrue(E.passes(ok))
        for k, v in {"p": .7, "years": {2020: 1, 2021: 1, 2022: -1, 2023: -1}, "above": 3, "net": -1.}.items():
            self.assertFalse(E.passes({**ok, k: v}), k)
        self.assertEqual(E.choose({"a": ok, "b": {**ok, "gain": 2.}, "c": {**ok, "gain": 9., "p": .1}}), "b")
        self.assertIsNone(E.choose({"c": {**ok, "p": .1}}))

    def test_table_in_memory(self):
        o = np.full((E.N, 2), np.nan, np.float32)
        o[10:20] = [[100., 50.]]
        o[15:20, 0] = 110.
        D = E.unpack({"o": o, "core": 1, "bar": np.array([12, 12]), "coin": np.array([0, 1]), "net": np.array([4., 2.], np.float32), "early": np.array([1., 0.], np.float32),
                      "stop": np.array([16, 17]), "trail": np.array([True, False]), "src": np.array([1, 0], np.int8), "last": np.full((E.N, 2), 20)})
        np.testing.assert_allclose(D["money"][12], [1., -1.])
        self.assertEqual((int(D["stop"][12, 1]), int(D["stop"][13, 1]), int(D["ok"].sum())), (17, -1, 2))
        self.assertAlmostEqual(np.expm1(D["mlog"][15]), .05, 6)
        self.assertAlmostEqual(E.held(D, 13, 16), 5., 5)

    def test_market_stops_at_a_redenomination(self):
        # coin 1 is exchanged 1000 : 1 after a long gap: its holder has the last price of the old series, not a rise of 1000 times
        px = np.full((60, 2), 100.)
        px[40:, 1] = 100_000.
        last = np.full((60, 2), 60)
        last[:20, 1] = 20
        live = np.ones((60, 2), bool)
        live[20:40, 1] = False
        self.assertAlmostEqual(E.held({"px": px, "live": live, "last": last}, 10, 50), 0.)

    def test_left_out_year_has_no_influence(self):
        y = np.repeat([2020, 2021, 2022, 2023], 30)
        m = np.arange(120) // 3
        d = np.ones(120)
        a = E.gain(d, m, y, skip=2023)
        d[y == 2023] = -99
        self.assertEqual(a, E.gain(d, m, y, skip=2023))


if __name__ == "__main__":
    unittest.main()

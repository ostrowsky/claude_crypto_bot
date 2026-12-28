"""Tests of docs/specs/features/championship-1228-spec.md section 5."""
import unittest

import numpy as np

import championship as C

E = C.E


def panel(px, ok=None, last=None):
    c = np.asarray(px, float)
    n, k = c.shape
    o = np.vstack([c[:1], c[:-1]])
    return {"o": o, "c": c, "px": o, "atr": np.ones((n, k)), "sd": np.full((n, k), .02), "ok": np.ones((n, k), bool) if ok is None else ok, "live": np.isfinite(o),
            "last": np.full((n, k), n) if last is None else last, "stop": np.full((n, k), n - 1), "early": np.zeros((n, k)), "names": np.array([f"C{i}" for i in range(k)]), "core": k}


class Championship(unittest.TestCase):
    def test_only_before_2024(self):
        self.assertEqual(E.END, "2024-01-01")
        self.assertLess(max(C.YEARS), 2024)

    def test_held_coin_depends_on_the_exit(self):
        D = panel(np.full((60, 1), 100.))
        m = np.zeros((60, 1), bool)
        m[[5, 12, 20], 0] = True
        self.assertEqual(C.play(D, m, "H24", {})["j"].tolist(), [5, 12, 20])
        self.assertEqual(C.play(D, m, "T14", {})["j"].tolist(), [5])

    def test_confirmation_uses_closed_bars(self):
        c = np.full((20, 2), 100.)
        c[8, 0] = 101.
        c[9:, 1] = 101.                                             # rises one bar too late
        m = np.zeros((20, 2), bool)
        m[5] = True
        self.assertEqual(np.argwhere(C.confirmed(m, c)).tolist(), [[8, 0]])
        d = c.copy()
        d[9:] = 1.
        self.assertEqual(np.argwhere(C.confirmed(m, d)).tolist(), [[8, 0]])

    def test_fixed_holding_ends_with_the_series(self):
        D = panel(np.full((60, 1), 100.), last=np.full((60, 1), 30))
        self.assertEqual(C.sale(D, 5, 0, "H24"), [12])
        self.assertEqual(C.sale(D, 5, 0, "T7"), [29])

    def test_benchmark_same_moments_same_cost(self):
        c = np.full((40, 2), 100.)
        c[10:, 1] = 120.
        D = panel(c)
        m = np.zeros((40, 2), bool)
        m[5, 0] = True
        t = C.play(D, m, "H24", {})
        k = E.P.KEEP
        self.assertAlmostEqual(t["net"][0], 100 * (k - 1), 6)
        self.assertAlmostEqual(t["excess"][0], 100 * (k * 1. - k * 1.1), 6)

    def test_benchmark_is_zero_for_the_whole_bar(self):
        D = panel(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, .02, (60, 5)), 0)))
        m = np.zeros((60, 5), bool)
        m[7] = True
        self.assertAlmostEqual(C.play(D, m, "H24", {})["excess"].mean(), 0, 9)

    def test_quiet_only_at_the_start_of_a_day(self):
        n = 6 * 80
        D = panel(100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, .02, (n, 60)), 0)))
        m = C.quiet(D)
        j = np.unique(np.nonzero(m)[0])
        self.assertTrue(len(j) and ((j + 1) % 6 == 0).all())

    def test_crash_needs_half_of_the_coins(self):
        c = np.full((20, 60), 100.)
        c[10:, :30] = 89.
        self.assertEqual(np.unique(np.nonzero(C.crash(panel(c)))[0]).tolist(), [10])
        c[10:, 29] = 100.
        self.assertFalse(C.crash(panel(c)).any())

    def test_chance_of_being_the_best_sums_to_one(self):
        rng = np.random.default_rng(3)
        S, K = rng.normal(0, 1, (4, 48)), np.full((4, 48), 5.)
        b = C.best_share(S, K)
        self.assertAlmostEqual(b.sum(), 1, 9)
        S[2] += 50
        self.assertGreater(C.best_share(S, K)[2], .99)

    def good(self):
        return {"p": .9, "years": {2020: 1., 2021: 1., 2022: 1., 2023: -1.}, "net": 1., "cut": .1, "cut_live": 0., "book_years": {2020: 1., 2021: 1., 2022: 1., 2023: -1.}, "book": .1,
                "least": 30, "z": 2., "eligible": True}

    def test_every_condition_is_needed(self):
        self.assertTrue(C.wins(self.good(), [1, 1, 1, 1, 3], .1))
        for k, v in (("p", .79), ("years", {2020: 1., 2021: 1., 2022: -1., 2023: -1.}), ("net", -1.), ("cut", -.1), ("book_years", {2020: 1., 2021: 1., 2022: -1., 2023: -1.}),
                     ("book", -.1), ("least", 24), ("z", .5), ("eligible", False)):
            self.assertFalse(C.wins({**self.good(), k: v}, [1, 1, 1, 1, 3], .1), k)
        self.assertFalse(C.wins(self.good(), [1, 1, 1, 3, 3], .1))
        self.assertFalse(C.wins(self.good(), [1, 1, 1, 1, 3], -.1))

    def test_left_out_year_does_not_choose(self):
        # pair 1 is best on three years and pair 2 only on the left one
        years = np.repeat([2020, 2021, 2022, 2023], 12)
        rng = np.random.default_rng(4)
        S = rng.normal(0, .1, (3, 48))
        S[1] += 5
        S[2, years == 2023] += 100
        r = C.left_out(S, np.full((3, 48), 5.), years, 0, np.array([False, True, True]))
        self.assertEqual(r["chosen"][2023], 1)


if __name__ == "__main__":
    unittest.main()

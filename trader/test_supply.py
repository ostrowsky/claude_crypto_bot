"""Tests of docs/specs/features/supply-0101-spec.md section 4."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import supply as S          # noqa: E402


def steady(rate, n=40):
    return 1000. * (1 + rate) ** np.arange(n)[:, None]


def trades(net, excess, month):
    month = np.asarray(month)
    return {"j": np.arange(len(month)), "c": np.arange(len(month)), "net": np.asarray(net, float), "excess": np.asarray(excess, float), "month": month, "year": 1970 + month // 12}


class Week(unittest.TestCase):
    def test_median_of_three_past_days_and_seven_days_of_patience(self):
        d = np.full((40, 1), np.nan)
        d[:21, 0] = 100.
        d[13, 0] = 9e9                                     # a one-day error is not seen
        w = S.weekly(d)                                    # day 0 is a Sunday
        self.assertEqual(np.datetime64(S.DAY0).astype("datetime64[D]").item().weekday(), 6)
        self.assertEqual(w[2, 0], 100.)
        self.assertEqual(w[3, 0], 100.)
        self.assertTrue(np.isnan(w[4, 0]))                 # the last value is eight days old
        e = d.copy()
        e[15:] = 7.
        self.assertEqual(S.weekly(e)[2, 0], w[2, 0])       # nothing after the day is used

    def test_known_two_days_later(self):
        j = S.week_of_bar()
        t = S.T.ms(S.T.START) + (np.arange(len(j)) + 1) * S.P.BAR_MS       # the open at which one buys
        k = j >= 0
        end = S.T.ms(S.DAY0) + (j[k] * 7 + 1) * 86_400_000                  # the Sunday is over
        late = t[k] - end
        self.assertGreaterEqual(int(late.min()), 86_400_000)
        self.assertLess(int(late.max()), 8 * 86_400_000)


class Numbers(unittest.TestCase):
    def test_issue(self):
        q = S.numbers(steady(.01))
        self.assertAlmostEqual(q["i4"][30, 0], 100 * (1.01 ** 4 - 1), 6)
        self.assertAlmostEqual(q["i12"][30, 0], 100 * (1.01 ** 12 - 1), 6)
        self.assertTrue(np.isnan(q["i4"][15, 0]) and np.isfinite(q["i4"][16, 0]))

    def test_a_jump_or_a_fall_is_flagged_for_sixteen_weeks(self):
        x = steady(.01)
        x[20:] *= 1.5
        self.assertEqual(S.numbers(x)["bad"][:, 0].nonzero()[0].tolist(), list(range(20, 36)))
        x = steady(0.)
        x[20:] *= .97
        self.assertTrue(S.numbers(x)["fall"][20, 0] and not S.numbers(x)["bad"][20, 0])

    def test_the_filter_leaves_the_unknown_alone(self):
        x = np.hstack([steady(.01), steady(.001), steady(.01), np.full((40, 1), np.nan)])
        x[20:, 2] *= 1.5
        self.assertEqual(S.heavy(S.numbers(x))[30].tolist(), [True, False, False, False])


class Slow(unittest.TestCase):
    def test_an_issue_that_halves(self):
        r = np.where(np.arange(60) < 30, .01, .002)
        x = 1000 * np.cumprod(1 + r)[:, None]
        e = np.flatnonzero(S.slowed(S.numbers(x))[:, 0])
        self.assertEqual(len(e), 1)                        # once in twelve weeks
        self.assertTrue(30 < e[0] <= 34, e)

    def test_steady_dead_and_single_steps_are_not_events(self):
        self.assertFalse(S.slowed(S.numbers(steady(.01, 60))).any())
        x = steady(.01, 60)
        x[30:] = x[30]                                     # the source stops: no news, not a slowdown
        self.assertFalse(S.slowed(S.numbers(x))[34:].any())
        y = np.where(np.arange(60) < 25, 1000., 1100.)[:, None]
        self.assertFalse(S.slowed(S.numbers(y)).any())


class Play(unittest.TestCase):
    def test_trades_carry_their_month(self):
        old, S.C.play = S.C.play, lambda D, m, name, cache: {"j": np.array([1., 2.]), "net": np.zeros(2)}
        try:
            t = S.play({"month": np.array([600, 601, 612]), "year": np.array([2020, 2020, 2021])}, None, {})
        finally:
            S.C.play = old
        self.assertEqual((t["month"].tolist(), t["year"].tolist()), ([601, 612], [2020, 2021]))


class Judge(unittest.TestCase):
    M = np.repeat(np.arange(600, 648), 10)

    def test_filter(self):
        r = np.random.default_rng(1)
        bad = r.random(480) < .2
        ex = r.normal(1, 1, 480) - 6 * bad
        a, k = trades(ex + 1, ex, self.M), trades(ex[~bad] + 1, ex[~bad], self.M[~bad])
        s = S.judge_filter(a, k, ex[bad])
        self.assertTrue(S.passed(s, [0.] * 100), s)
        self.assertFalse(S.passed(s, [9.] * 21 + [0.] * 79))
        k["net"] -= 9
        self.assertFalse(S.passed(S.judge_filter(a, k, ex[bad]), [0.] * 100))

    def test_three_skipped_trades_cannot_carry_it(self):
        r = np.random.default_rng(1)
        ex = r.normal(1, .1, 480)
        bad = np.zeros(480, bool)
        bad[:60] = True
        ex[:57] += .3
        ex[57:60] = -60.
        s = S.judge_filter(trades(ex, ex, self.M), trades(ex[~bad], ex[~bad], self.M[~bad]), ex[bad])
        self.assertGreater(s["gain"], 0)
        self.assertLess(s["cut3"], 0)
        self.assertFalse(S.passed(s, [-9.] * 100))

    def test_event(self):
        r = np.random.default_rng(2)
        ex = r.normal(1, 2, 120)
        m = np.repeat(np.arange(600, 648), 3)[:120] + 0
        s = S.judge_event(trades(ex, ex, m))
        self.assertTrue(S.passed(s, [0.] * 100), s)
        ex[np.argsort(ex)[:-3]] -= 2
        self.assertFalse(S.passed(S.judge_event(trades(ex, ex, m)), [-9.] * 100))


class Swap(unittest.TestCase):
    def test_partners_are_of_the_same_age_and_covered(self):
        first = np.array([0, 1, 2, 3, 100, 101, 102, 103, 5])
        cover = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0], bool)
        q = S.swap(first, cover, 7, groups=2)
        self.assertEqual(sorted(q[:4].tolist()), [0, 1, 2, 3])
        self.assertEqual(sorted(q[4:8].tolist()), [4, 5, 6, 7])
        self.assertEqual(q[8], 8)
        self.assertTrue(any((S.swap(first, cover, i, 2) != np.arange(9)).any() for i in range(5)))


if __name__ == "__main__":
    unittest.main()

"""Tests of work_talk.py (work-and-talk-1231-spec.md), written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import work_talk as M  # noqa: E402

K = 30


def counts(seed=0, k=K, level=20):
    return np.random.default_rng(seed).poisson(level, (M.WEEKS, k)).astype(float)


class Number(unittest.TestCase):
    def test_growth(self):
        x = np.full((M.WEEKS, 1), 10.)
        x[50:52] = 40
        g = M.growth(x)
        self.assertAlmostEqual(g[51, 0], np.log(41 / 11))
        self.assertAlmostEqual(g[49, 0], 0)

    def test_later_counts_do_not_matter(self):
        a, b = counts(), counts()
        b[100:] = 500
        np.testing.assert_array_equal(M.growth(a)[:100], M.growth(b)[:100])

    def test_new_and_sleeping_projects_are_not_covered(self):
        x = np.full((M.WEEKS, 3), 5.)
        x[:40, 0] = 0
        x[:, 1] = .5
        x[:, 2] = np.nan
        g = M.growth(x)
        self.assertTrue(np.isnan(g[52, 0]))
        self.assertTrue(np.isfinite(g[53, 0]))
        self.assertTrue(np.isnan(g[:, 1:]).all())

    def test_week_is_known_after_it_closed(self):
        j, w = M.bars(), 3
        self.assertGreaterEqual(M.T.ms(M.T.START) + j[w] * M.P.BAR_MS, M.T.ms(M.MONDAY) + (w + 1) * 7 * 86_400_000)
        self.assertEqual(j[w + 1] - j[w], 42)
        for d, c in (("2022-05-08", 0), ("2022-05-09", 1)):         # a Sunday and the Monday after it
            self.assertEqual(M.week(M.T.ms(d)) - M.week(M.T.ms("2022-05-02")), c)


class Rule(unittest.TestCase):
    def setUp(self):
        self.g, self.ok = np.random.default_rng(1).normal(0, .1, (60, K)), np.ones((60, K), bool)

    def test_highest_tenth_and_floor(self):
        self.g[30, :4] = 1, .9, .8, .3
        s = M.fire(self.g, self.ok)
        self.assertEqual(np.flatnonzero(s[30]).tolist(), [0, 1, 2])
        self.g[40, :5] = 1, .9, .8, .7, .6
        self.assertEqual(M.fire(self.g, self.ok)[40].sum(), 3)

    def test_needs_twenty_coins(self):
        self.g[30, 0] = 1
        self.ok[30, 19:] = False
        self.assertFalse(M.fire(self.g, self.ok)[30].any())

    def test_first_in_three_weeks(self):
        self.g[[30, 31, 33, 36], 0] = 1
        self.assertEqual(np.flatnonzero(M.fire(self.g, self.ok)[:, 0]).tolist(), [30, 36])

    def test_forms_only_remove(self):
        self.g[30, :3], self.g[36, :3] = 1, 1
        quiet, own = np.zeros(60, bool), np.zeros((60, K))
        quiet[36], own[:, 1] = True, .2
        r = M.forms(self.g, self.ok, quiet, own)
        self.assertEqual(r["ANY"].sum(), 6)
        self.assertEqual((r["CALM"].sum(), r["CALM"][36].sum()), (3, 3))
        self.assertEqual(r["UNSEEN"].sum(), 4)
        self.assertFalse(r["UNSEEN"][:, 1].any())


class Shift(unittest.TestCase):
    def test_values_kept_dates_lost(self):
        x = counts()
        x[:50, 0], x[:, 1] = 0, np.nan
        y = M.moved(x, 3)
        self.assertEqual(sorted(y[50:, 0]), sorted(x[50:, 0]))
        self.assertTrue((y[:50, 0] == 0).all() and np.isnan(y[:, 1]).all())
        self.assertFalse((y[50:, 0] == x[50:, 0]).all())


class Link(unittest.TestCase):
    def test_planted_and_noise(self):
        rng = np.random.default_rng(5)
        g, month = rng.normal(0, 1, (100, 40)), np.repeat(np.arange(24), 5)[:100]
        a = M.rank_link(g, g + rng.normal(0, 3, g.shape), np.ones(g.shape, bool), month)
        b = M.rank_link(g, rng.normal(0, 3, g.shape), np.ones(g.shape, bool), month)
        self.assertGreater(a[1], 4)
        self.assertLess(abs(b[1]), 3)


GOOD = {"least": 30, "net": 1., "years": {2020: 1., 2021: .5}, "p": .9, "above": 95, "cut": .5, "random_cut": .1, "edge": 2., "excess": 1., "book_both": .5, "book_start": .4}


class Verdicts(unittest.TestCase):
    def test_one_per_source(self):
        r = {"WORK|ANY|B": GOOD, "WORK|CALM|B": {**GOOD, "edge": 3.}, "FORUM|ANY|X8": GOOD, "USERS|ANY|B": {**GOOD, "p": .7}}
        self.assertEqual(M.chosen(r), {"WORK": "WORK|CALM|B", "FORUM": "FORUM|ANY|X8", "USERS": None})

    def test_check(self):
        low = [0.] * 16 + [2.] * 4
        self.assertTrue(M.passed(GOOD, low))
        self.assertFalse(M.passed(GOOD, [0.] * 15 + [2.] * 5))
        for k, v in {"net": -.1, "years": {2022: 1., 2023: -.1}, "p": .79, "above": 79, "cut": 0., "book_both": .3}.items():
            self.assertFalse(M.passed({**GOOD, k: v}, low), k)

    def test_no_check_without_a_choice(self):
        with self.assertRaises(SystemExit):
            M.need({"WORK": None})


class Collect(unittest.TestCase):
    def test_owner(self):
        self.assertEqual(M.owner("https://github.com/near/nearcore"), "near")
        self.assertEqual(M.owner("https://github.com/Starkware-Libs/"), "starkware-libs")
        self.assertIsNone(M.owner("https://gitlab.com/x/y"))

    def test_forum_to_the_last_topic(self):
        page = {0: [{"id": 9, "created_at": "2022-05-09T01:00:00.000Z", "pinned": True}, {"id": 5, "created_at": "2022-05-08T23:00:00.000Z"}],
                1: [{"id": 9, "created_at": "2022-05-09T01:00:00.000Z"}, {"id": 4, "created_at": "2022-05-03T00:00:00.000Z"}], 2: []}
        ask = lambda u: {"topic_list": {"topics": page[int(u.split("page=")[1].split("&")[0])]}}  # noqa: E731
        x = M.topics("https://f.org", ask)
        w = M.week(M.T.ms("2022-05-02"))
        self.assertEqual((x[w], x[w + 1], x.sum()), (2, 1, 3))

    def test_forum_that_repeats_its_first_page_is_an_error_not_a_count(self):
        one = [{"id": i, "created_at": f"2023-07-{i:02d}T10:00:00.000Z"} for i in range(1, 6)]
        n = []
        with self.assertRaisesRegex(RuntimeError, "same page"):
            M.topics("https://f.org", lambda u: n.append(u) or {"topic_list": {"topics": one}})
        self.assertEqual(len(n), 2)


if __name__ == "__main__":
    unittest.main()

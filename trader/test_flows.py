"""Tests of flows.py from exchange-flows-1222-spec.md (written before the code)."""
import unittest

import numpy as np

import flows as F

BIG = 10_000


def z(rows):
    """rows: (week, token, from, to, amount); index 0 is a burn address"""
    r = np.array(sorted(rows), float)
    return {"week": r[:, 0].astype(int), "tok": r[:, 1].astype(int), "src": r[:, 2].astype(int), "dst": r[:, 3].astype(int), "amt": r[:, 4]}


def exchange(a, first=0, tokens=5, base=1000):
    """An address with 60 counterparties in token 0 and a touch of the other tokens."""
    return [(first, 0, base + i, a, 1) for i in range(60)] + [(first, k, base, a, 1) for k in range(1, tokens)]


NO = np.zeros(BIG, bool)


class TestExchanges(unittest.TestCase):
    def test_needs_peers_and_two_tokens_and_no_code(self):
        q = z(exchange(5, 3) + exchange(6, 3, tokens=1) + exchange(7, 3))
        code = NO.copy()
        code[7] = True
        w = F.exchange_from(q, BIG, code)
        self.assertEqual(w[5], 3)
        self.assertEqual(w[6], F.NEVER)
        self.assertEqual(w[7], F.NEVER)

    def test_the_second_token_sets_the_date(self):
        q = z(exchange(5, 3, tokens=1) + [(9, 4, 1000, 5, 1)])
        self.assertEqual(F.exchange_from(q, BIG, NO)[5], 9)

    def test_peers_must_come_within_four_weeks(self):
        q = z([(w, 0, 1000 + 10 * w + i, 5, 1) for w in range(0, 60, 6) for i in range(6)] + [(0, k, 1000, 5, 1) for k in range(1, 5)])
        self.assertEqual(F.exchange_from(q, BIG, NO)[5], F.NEVER)


class TestFlow(unittest.TestCase):
    def flow(self, rows, weeks=12):
        q = z(rows)
        return F.net_in(q, F.exchange_from(q, BIG, NO), BIG, 1, 5, weeks)

    def test_in_minus_out_without_internal_and_mint(self):
        f = self.flow(exchange(5) + exchange(6, base=2000) + [(4, 0, 3000, 5, 70), (4, 0, 5, 3001, 100), (4, 0, 5, 6, 999), (4, 0, 0, 5, 555)])
        self.assertEqual(f[0, 4], -30)
        self.assertEqual(f[0, 5], 0)

    def test_nothing_counts_before_it_is_an_exchange(self):
        f = self.flow([(1, 0, 3000, 5, 70)] + exchange(5, 3))
        self.assertEqual(f[0, 1], 0)

    def test_transfers_of_the_unfinished_last_week_are_left_out(self):
        f = self.flow(exchange(5) + [(4, 0, 3000, 5, 70), (12, 0, 3000, 5, 70)], weeks=12)
        self.assertEqual((f.shape[1], f[0, 4]), (12, 70))

    def test_satellite(self):
        # 8 gets tokens from an exchange (still an outflow), later sends them back: from then on it is a satellite
        f = self.flow(exchange(5) + [(2, 0, 5, 8, 100), (4, 0, 8, 5, 100), (6, 0, 5, 8, 50)])
        self.assertEqual([f[0, k] for k in (2, 4, 6)], [-100, 0, 0])
        # with one outside counterparty it is an ordinary user
        f = self.flow(exchange(5) + [(2, 0, 5, 8, 100), (3, 0, 8, 9, 1), (4, 0, 8, 5, 99)])
        self.assertEqual([f[0, k] for k in (2, 4)], [-100, 99])


class TestScore(unittest.TestCase):
    def test_score_uses_the_past_only(self):
        r = np.random.default_rng(1).normal(size=(1, 60))
        a = F.score(r)
        r2 = r.copy()
        r2[0, 41:] = 1e6
        np.testing.assert_allclose(F.score(r2)[0, :41], a[0, :41])
        self.assertAlmostEqual(a[0, 40], -r[0, 40] / r[0, 14:40].std(ddof=1))
        self.assertTrue(np.isnan(a[0, 11]) and np.isfinite(a[0, 12]))

    def test_weeks_before_the_token_are_not_zero_flows(self):
        r = np.random.default_rng(1).normal(size=(1, 60))
        r[0, :30] = np.nan
        self.assertTrue(np.isnan(F.score(r)[0, 41]))
        self.assertTrue(np.isfinite(F.score(r)[0, 42]))

    def test_selected_is_the_best_third_of_the_week(self):
        week = np.r_[np.zeros(9, int), np.ones(8, int)]
        s = np.r_[np.arange(9.), np.arange(8.)]
        sel, ok = F.select(week, s)
        self.assertEqual(np.flatnonzero(sel).tolist(), [6, 7, 8])
        self.assertEqual(ok.sum(), 9)                                     # the week with 8 tokens is left out

    def test_entry_is_four_hours_after_the_week(self):
        self.assertEqual(F.entry_ms(10), 11 * 7 * 86_400_000 + 4 * 3_600_000)


class TestGateAndVerdict(unittest.TestCase):
    def test_detectable_effect(self):
        r = np.random.default_rng(2)
        week = np.repeat(np.arange(100), 30)
        d = F.detectable(week, r.normal(0, 10, 3000), 500)
        self.assertAlmostEqual(d, 2.8 * 10 * (1 / 1000 + 1 / 2000) ** .5, delta=.12)

    def test_gate(self):
        self.assertEqual(F.gate(1.9), "OPEN")
        self.assertEqual(F.gate(2.1), "STOP")

    def test_verdict_needs_all(self):
        good = {"diff_lo": .1, "matched": .1, "basket": .1, "years": [1, -1, 1]}
        self.assertEqual(F.verdict(good), "PASSED")
        for k, v in (("diff_lo", -.1), ("matched", -.1), ("basket", -.1), ("years", [1, -1, -1])):
            self.assertEqual(F.verdict({**good, k: v}), "NOT_PASSED")


if __name__ == "__main__":
    unittest.main()

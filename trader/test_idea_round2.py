"""Tests of docs/specs/features/idea-review-1229-spec.md section 9."""
import unittest
from datetime import datetime, timezone

import numpy as np

import idea_round2 as R

H = 3_600_000


def ms(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def notice(title, text, release="2022-05-01 03:00"):
    return {"title": title, "text": text, "release": ms(release)}


class Read(unittest.TestCase):
    def test_every_coin_gets_its_own_time(self):
        b = notice("Binance Will Support the Horizen (ZEN) & Qtum (QTUM) Network Upgrades",
                   "Upgrade at 920,000 , or at approximately 2022-05-05 03:00 (UTC). Deposits and withdrawals of ZEN will be suspended starting from 2022-05-04 22:00 (UTC). "
                   "Deposits and withdrawals of QTUM will be suspended starting from 2022-05-09 00:00 (UTC).")
        self.assertEqual(R.read(b), [("ZEN", ms("2022-05-04 22:00")), ("QTUM", ms("2022-05-09 00:00"))])

    def test_one_time_holds_for_all_and_several_unclear_ones_for_none(self):
        t = "Binance Will Support the A (AAA) & B (BBB) Network Upgrades"
        one = notice(t, "Deposits and withdrawals will be suspended from 2022/05/04 10:00 AM (UTC).")
        self.assertEqual([x[1] for x in R.read(one)], [ms("2022-05-04 10:00")] * 2)
        two = notice(t, "Deposits will be suspended from 2022-05-04 10:00. Others will be suspended from 2022-05-06 10:00.")
        self.assertEqual(R.read(two), [])

    def test_clock_of_twelve_hours(self):
        self.assertEqual([R.clock(*a) for a in ((6, "PM"), (12, "PM"), (12, "AM"), (0, "AM"), (22, "PM"), (9, ""))], [18, 12, 0, 0, 22, 9])

    def test_what_is_left_out(self):
        s = "Deposits and withdrawals of AAA will be suspended from 2022-05-04 10:00 (UTC)."
        self.assertEqual(len(R.read(notice("Binance Will Support the A (AAA) Network Upgrade", s))), 1)
        self.assertEqual(R.read(notice("Binance Will Support the A (AAA) Hard Fork and Distribute New B (BBB)", s)), [])
        self.assertEqual(R.read(notice("Binance Will Support the A (AAA) Network Upgrade", s + " Note: This announcement was updated on 2022-05-02")), [])
        self.assertEqual(R.read(notice("Binance Will Support the A (AAA) Network Upgrade", "suspended before block 5, about 2022-05-04")), [])
        self.assertEqual(R.read(notice("Binance Will Support the Bitcoin (BTC) Network Upgrade", s)), [])


class Trade(unittest.TestCase):
    def test_bars(self):
        z = R.T.ms(R.T.START)
        e, x = R.bars(z + 40 * H - 4 * 60_000, z + 100 * H + 1)      # four minutes before an open is too late for it
        self.assertEqual((e, x), (11, 25))
        self.assertEqual(R.bars(z + 40 * H - 5 * 60_000, z + 100 * H)[0], 10)
        self.assertIsNone(R.bars(z + 40 * H - 5 * 60_000, z + 63 * H))  # 23 hours
        self.assertIsNotNone(R.bars(z + 40 * H - 5 * 60_000, z + 64 * H))

    def test_no_bar_after_the_last_and_the_held_coin_is_not_bought_again(self):
        n, k = 60, 30
        px = np.ones((n, k))
        px[20:, 0] = 1.1
        D = {"px": px, "ok": np.ones((n, k), bool), "last": np.full((n, k), n), "names": np.array([f"C{i}USDT" for i in range(k)])}
        z = R.T.ms(R.T.START)
        ev = [("C0", z + 40 * H - 6 * 60_000, z + 100 * H), ("C0", z + 60 * H - 6 * 60_000, z + 120 * H), ("C1", z + 40 * H - 6 * 60_000, z + 900 * H), ("NONE", z + 40 * H, z + 100 * H)]
        near = np.random.default_rng(0).random((3, n, k))
        t = R.play(D, ev, near)
        self.assertEqual(t["j"].tolist(), [9])
        self.assertAlmostEqual(t["net"][0], 100 * (1.1 * R.P.KEEP - 1), 9)
        self.assertAlmostEqual(t["near"][0], 100 * .1 * R.P.KEEP, 9)
        self.assertAlmostEqual(t["excess"][0], 100 * (.1 * R.P.KEEP) * (k - 1) / k, 9)

    def test_neighbours(self):
        F = np.tile(np.arange(40.)[None, None], (3, 5, 1))
        ok = np.ones((5, 40), bool)
        ok[2, 11] = False
        v = R.neighbours(F, ok, 2, 10, 4)
        self.assertEqual(sorted(v.tolist()), [8, 9, 12, 13])

    def test_features_do_not_read_the_future(self):
        rng = np.random.default_rng(1)
        c, q = 100 * np.exp(np.cumsum(rng.normal(0, .02, (400, 30)), 0)), rng.random((400, 30)) * 1e6
        last = np.full(c.shape, 400)
        a = R.features(c, last, q)
        c2, q2 = c.copy(), q.copy()
        c2[301:] *= 3
        q2[301:] *= 9
        b = R.features(c2, last, q2)
        np.testing.assert_allclose(a[:, 300], b[:, 300])
        self.assertTrue(np.isfinite(a[:, 300]).all())


class Judge(unittest.TestCase):
    def good(self):
        rng = np.random.default_rng(2)
        n = 180
        y = np.repeat([2021, 2022, 2023], 60)
        return {"j": np.arange(n), "year": y, "month": (y - 2020) * 12 + np.tile(np.arange(60) // 5, 3), "coin": np.arange(n) % 30,
                "net": 3 + rng.normal(0, 1, n), "excess": 3 + rng.normal(0, 1, n), "near": 3 + rng.normal(0, 1, n), "start": np.zeros(n, bool)}

    def test_good_passes_and_every_single_failure_fails(self):
        shifts = [dict(excess=0., z=.5)] * 5
        r = R.judge(self.good(), shifts, [1., 1., 1., 1., 1.])
        self.assertTrue(r["passed"], r)
        def change(**kw):
            return {**self.good(), **kw}
        g = self.good()
        self.assertFalse(R.judge(change(net=g["net"] - 5), shifts, [1.] * 5)["passed"])
        self.assertFalse(R.judge(change(near=g["near"] - 3.2), shifts, [1.] * 5)["passed"])
        self.assertFalse(R.judge(change(start=np.ones(180, bool)), shifts, [1.] * 5)["passed"])
        self.assertFalse(R.judge(g, [dict(excess=9., z=.5)] * 5, [1.] * 5)["passed"])
        self.assertFalse(R.judge(g, shifts, [1e3] * 5)["passed"])
        self.assertFalse(R.judge(g, [dict(excess=0., z=1e3)] * 5, [1.] * 5)["passed"])
        bad = g["excess"].copy()
        bad[g["year"] == 2022] -= 4
        self.assertFalse(R.judge(change(excess=bad), shifts, [1.] * 5)["passed"])

    def test_three_coins_must_not_make_it(self):
        g = self.good()
        ex = np.where(g["coin"] < 3, 60., -.5) + 0.
        self.assertFalse(R.judge({**g, "excess": ex}, [dict(excess=0., z=0.)] * 5, [0.] * 5)["checks"]["without three coins"])


if __name__ == "__main__":
    unittest.main()

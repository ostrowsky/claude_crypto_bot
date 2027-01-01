"""Tests of docs/specs/features/supply-look-0101-spec.md."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import supply_look as L          # noqa: E402

S = L.S


class Weeks(unittest.TestCase):
    def test_the_second_table_also_begins_on_a_sunday_and_waits_a_day(self):
        self.assertEqual(np.datetime64(L.DAY0).astype("datetime64[D]").item().weekday(), 6)
        n = L.E.at("2024-03-01")
        j = S.week_of_bar(n, L.DAY0)
        t = S.T.ms(S.T.START) + (np.arange(n) + 1) * S.P.BAR_MS
        k = j >= 0
        late = t[k] - (S.T.ms(L.DAY0) + (j[k] * 7 + 1) * S.DAY)
        self.assertTrue(late.min() >= S.DAY and late.max() < 8 * S.DAY)

    def test_the_table_reaches_the_last_bar(self):
        self.assertEqual(S.T.ms(L.DAY0) + L.DAYS * S.DAY, S.T.ms("2026-12-27"))


class Identity(unittest.TestCase):
    def test_the_asset_with_the_same_price_is_taken(self):
        price = np.column_stack([np.full(10, 5.), np.full(10, 1.)])
        sup = np.column_stack([np.full(10, 7.), np.full(10, 9.)])
        op = np.full((10, 2), 1.)
        op[3, 0], op[4, 0] = 2., np.nan
        out, who = L.choose(["AAAUSDT", "BBBUSDT"], ["aaa", "aaa_new"], price, op, sup)
        self.assertEqual(who, {"AAAUSDT": "aaa_new"})
        self.assertTrue(np.isnan(out[3, 0]) and out[4, 0] == 9. and out[5, 0] == 9.)
        self.assertTrue(np.isnan(out[:, 1]).all())


    def test_a_coin_that_agrees_now_and_then_is_another_coin(self):
        op = np.full((10, 1), 1.)
        op[:6] = 3.
        out, who = L.choose(["AAAUSDT"], ["aaa"], np.full((10, 1), 1.), op, np.full((10, 1), 7.))
        self.assertTrue(np.isnan(out).all() and not who)


class Bench(unittest.TestCase):
    def setUp(self):
        n = 40
        self.o = np.column_stack([np.linspace(1, 2, n), np.full(n, 1.)])
        net = np.full((n, 2), 1., np.float32)
        net[-1] = np.nan
        self.V = {"net": net, "stop": np.minimum(np.arange(n)[:, None] + 4, n - 1) + np.zeros((1, 2), int), "early": net * 0}
        self.z = {"names": np.array(["A", "B"]), "o": self.o, "last": np.full((n, 2), n)}

    def test_trades_follow_the_stop_and_the_opens(self):
        D = L.bench(self.V, ["A", "B"], self.z)
        hit = np.zeros((40, 2), bool)
        hit[3:9, 0] = True
        t = S.play(D, hit, {})
        self.assertEqual(t["j"].tolist(), [3, 7])                       # a held coin is not bought again
        self.assertAlmostEqual(t["net"][0], 100 * (self.o[7, 0] / self.o[4, 0] * S.P.KEEP - 1))
        self.assertAlmostEqual(t["excess"][0], t["net"][0] - 100 * ((self.o[7] / self.o[4]).mean() * S.P.KEEP - 1))

    def test_empty_bars_after_the_last_candle_are_cut(self):
        add = lambda v, e: np.concatenate([v, np.full((6, 2), e, v.dtype)])       # noqa: E731
        V = {"net": add(self.V["net"], np.nan), "stop": add(self.V["stop"], -1), "early": add(self.V["early"], np.nan)}
        self.assertEqual(len(L.bench(V, ["A", "B"], self.z)["ok"]), 40)
        V["net"][42] = 1
        with self.assertRaises(SystemExit):
            L.bench(V, ["A", "B"], self.z)

    def test_other_coins_are_refused(self):
        with self.assertRaises(SystemExit):
            L.bench(self.V, ["B", "A"], self.z)


class Judge(unittest.TestCase):
    def case(self, by_year):
        r, m = np.random.default_rng(1), np.repeat(np.arange(648, 684), 20)
        y, bad = 1970 + m // 12, r.random(len(m)) < .4
        ex = r.normal(1, 1, len(m)) - np.where(bad, np.array(by_year)[y - 2024], 0)
        t = lambda k: {"excess": ex[k], "net": ex[k] + 1, "month": m[k], "year": y[k]}        # noqa: E731
        return t(np.ones(len(m), bool)), t(~bad), ex[bad]

    def test_two_years_of_three_and_eighty_of_a_hundred(self):
        a = self.case((3, 3, -1))
        self.assertEqual(L.judge(*a, [0.] * 100)["verdict"], "PASSED")
        self.assertEqual(L.judge(*a, [0.] * 79 + [9.] * 21)["verdict"], "NOT_PASSED")
        self.assertEqual(L.judge(*self.case((9, -1, -1)), [-9.] * 100)["verdict"], "NOT_PASSED")

    def test_once(self):
        self.assertIsNone(L.refuse(False))
        self.assertTrue(L.refuse(True))

    def test_the_registered_numbers(self):
        self.assertEqual((L.MAIN, L.SECOND, L.NEED, S.LEVEL, S.ABOVE, S.DRAWS, L.YEARS), (.05, 2., 2, .8, 80, 100, (2024, 2025, 2026)))


if __name__ == "__main__":
    unittest.main()

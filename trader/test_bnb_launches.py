"""Tests of docs/specs/features/bnb-launches-look-0101-spec.md section 4."""
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bnb_launches as L          # noqa: E402

M = L.M


def ms(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def trades(gain, seed=0, n=24, sd=1.):
    r = np.random.default_rng(seed)
    q = np.arange(n)
    month = np.where(q < 12, q // 2, np.where(q < 18, 6 + (q - 12), 12 + (q - 18)))      # 12 in 2024 H1, 6 in H2, 6 in 2025
    return {"j": q * 10, "net": gain + r.normal(0, sd, n), "excess": gain + r.normal(0, sd, n), "month": month, "year": 2024 + month // 12}


class Parts(unittest.TestCase):
    def test_three_parts(self):
        self.assertEqual([L.part(m) for m in (0, 5, 6, 11, 12, 23, 24, 35)], ["2024H1", "2024H1", "2024H2", "2024H2"] + ["2025-26"] * 4)


class Judge(unittest.TestCase):
    def test_a_clear_gain_passes(self):
        s = L.judge(trades(1.5), [L.judge(trades(0., i + 1), [])["z"] for i in range(50)])
        self.assertEqual(s["verdict"], "PASSED", s)

    def test_the_same_gain_on_moved_dates_does_not(self):
        s = L.judge(trades(1.5), [L.judge(trades(1.6, i + 1), [])["z"] for i in range(50)])
        self.assertEqual(s["verdict"], "NOT_PASSED")

    def test_one_trade_cannot_carry_it(self):
        t = trades(0., sd=.01)
        t["excess"] -= .1
        t["excess"][3] = 40.
        s = L.judge(t, [-9.] * 50)
        self.assertGreater(s["excess"], 0)
        self.assertLess(s["cut1"], 0)
        self.assertEqual(s["verdict"], "NOT_PASSED")

    def test_two_parts_of_three(self):
        t = trades(3., sd=.1)
        t["excess"][t["month"] >= 12] -= 4
        self.assertEqual(L.judge(t, [-9.] * 50)["verdict"], "PASSED")
        t["excess"][(t["month"] >= 6) & (t["month"] < 12)] -= 4
        self.assertEqual(L.judge(t, [-9.] * 50)["verdict"], "NOT_PASSED")

    def test_a_loss_after_costs_does_not_pass(self):
        t = trades(1.5)
        t["net"] -= 5
        self.assertEqual(L.judge(t, [-9.] * 50)["verdict"], "NOT_PASSED")

    def test_forty_of_fifty(self):
        self.assertEqual(L.judge(trades(1.5), [-9.] * 40 + [99.] * 10)["verdict"], "PASSED")
        self.assertEqual(L.judge(trades(1.5), [-9.] * 39 + [99.] * 11)["verdict"], "NOT_PASSED")


class Window(unittest.TestCase):
    def test_the_years_are_put_back(self):
        old = M.YEARS
        with self.assertRaises(RuntimeError):
            with L.years():
                self.assertEqual(M.YEARS, (2024, 2025, 2026))
                raise RuntimeError
        self.assertEqual(M.YEARS, old)

    def test_one_look(self):
        self.assertTrue(L.refuse(True, True))
        self.assertTrue(L.refuse(False, False))
        self.assertIsNone(L.refuse(False, True))


class Table(unittest.TestCase):
    def test_table(self):
        T = json.loads(L.TABLE.read_text(encoding="utf-8"))["events"]
        self.assertEqual(len(T), 30)
        self.assertEqual(len({e["code"] for e in T}), 30)
        for e in T:
            self.assertEqual(e["coin"], "BNB")
            self.assertIn("Launchpool", e["title"])
            self.assertTrue("2024" <= e["release"][:4] <= "2026")
            self.assertTrue(0 < ms(e["deadline"]) - ms(e["release"]) < 15 * 86_400_000, e)

    def test_how_many_can_be_bought(self):
        self.assertEqual(L.buyable(), {"2024H1": 12, "2024H2": 7, "2025-26": 6})


if __name__ == "__main__":
    unittest.main()

"""Tests of docs/specs/features/lending-borrow-0101-spec.md."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lending as L          # noqa: E402

E, T, P = L.E, L.S.T, L.S.P


class Events(unittest.TestCase):
    def test_bought_at_the_first_open_an_hour_after_the_reading(self):
        for read, want in (("2021-03-05 00:16", "2021-03-05 04:00"), ("2021-03-04 22:59", "2021-03-05 00:00"), ("2021-03-04 23:01", "2021-03-05 04:00")):
            t = T.ms(T.START) + (L.bar(read) + 1) * P.BAR_MS
            self.assertEqual(str(np.datetime64(t, "ms"))[:16].replace("T", " "), want)

    def test_the_future_column_is_never_passed_on(self):
        r = [{"trigger": "rate>=20%", "coin": c, "read_at_utc": "2021-03-05 00:16", "returned_7d_pct_of_day_quantity": "50"} for c in ("ZRX", "BNB", "NONE")]
        self.assertEqual(L.events(r, "RATE", ["ZRXUSDT", "BNBUSDT"]), [(L.bar("2021-03-05 00:16"), 0)])

    def test_moved_dates_keep_the_coin(self):
        j = E.at("2020-02-01")
        self.assertEqual(L.moved([(j, 3)], 60), [(j + 360, 3)])
        self.assertEqual(L.moved([(j, 3)], -60), [])                    # before the window


class Judge(unittest.TestCase):
    def t(self, mean):
        m = np.repeat(np.arange(600, 648), 3)
        x = np.random.default_rng(3).normal(mean, 2, len(m))
        return {"net": x, "excess": x, "month": m, "year": 1970 + m // 12}

    def test_a_purchase_must_earn(self):
        self.assertEqual(L.judge("RATE", self.t(1), [0.] * 100)["verdict"], "PASSED")
        self.assertEqual(L.judge("RATE", self.t(1), [0.] * 79 + [9.] * 21)["verdict"], "NOT_PASSED")
        self.assertEqual(L.judge("RATE", self.t(-1), [-9.] * 100)["verdict"], "NOT_PASSED")

    def test_a_warning_must_fall(self):
        s = L.judge("RISE", self.t(-1), [0.] * 100)
        json.dumps(s)                                                  # can be written down
        self.assertEqual(s["verdict"], "PASSED")
        self.assertLess(s["excess"], 0)
        self.assertEqual(L.judge("RISE", self.t(-1), [-9.] * 21 + [0.] * 79)["verdict"], "NOT_PASSED")
        self.assertEqual(L.judge("RISE", self.t(1), [9.] * 100)["verdict"], "NOT_PASSED")


if __name__ == "__main__":
    unittest.main()

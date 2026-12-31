"""Tests of docs/specs/features/dated-events-0101-spec.md section 4."""
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dated_events as M          # noqa: E402

H = 3_600_000


def ms(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def world(n=6 * 7 * 60, k=12):
    """Flat prices; every coin eligible at every bar."""
    px = np.ones((n, k))
    m = np.arange(n) // 180
    return {"px": px, "o": px, "c": px, "ok": np.ones((n, k), bool), "last": np.full((n, k), n), "names": np.array([f"C{i}USDT" for i in range(k)]),
            "month": m + (2019 - 1970) * 12, "year": 2019 + m // 12}


class Bars(unittest.TestCase):
    z = M.T.ms(M.T.START)

    def test_five_minutes_before_an_open(self):
        self.assertEqual(M.bars(self.z + 40 * H - 5 * 60_000, self.z + 100 * H), (10, 25))
        self.assertEqual(M.bars(self.z + 40 * H - 4 * 60_000, self.z + 100 * H), (11, 25))

    def test_the_sale_is_not_after_the_deadline(self):
        self.assertEqual(M.bars(self.z, self.z + 100 * H - 1)[1], 24)
        self.assertEqual(M.bars(self.z, self.z + 100 * H)[1], 25)

    def test_twelve_hours_at_least(self):
        self.assertIsNone(M.bars(self.z + 40 * H - 5 * 60_000, self.z + 51 * H))
        self.assertIsNotNone(M.bars(self.z + 40 * H - 5 * 60_000, self.z + 52 * H))


class Fed(unittest.TestCase):
    def test_summer_and_winter_of_new_york(self):
        self.assertEqual(M.statement("2022-07-27"), ms("2022-07-27 18:00"))
        self.assertEqual(M.statement("2022-12-14"), ms("2022-12-14 19:00"))
        self.assertEqual(M.statement("2021-03-17"), ms("2021-03-17 18:00"))      # summer time since March 14
        self.assertEqual(M.statement("2019-10-30"), ms("2019-10-30 18:00"))      # until November 3
        self.assertEqual(M.statement("2023-11-01"), ms("2023-11-01 18:00"))      # until November 5

    def test_a_day_before_and_right_after(self):
        e, x, b = M.fed_bars(ms("2022-07-27 18:00"))
        t = lambda i: M.T.ms(M.T.START) + i * M.P.BAR_MS                         # noqa: E731
        self.assertEqual([t(e), t(x), t(b)], [ms("2022-07-26 16:00"), ms("2022-07-27 16:00"), ms("2022-07-27 20:00")])

    def test_scheduled_meetings_only(self):
        self.assertEqual(len(M.MEETINGS), 39)                                    # eight a year, 2020 lost one
        self.assertNotIn("2020-03-18", M.MEETINGS)
        self.assertEqual({datetime.fromisoformat(d).weekday() for d in M.MEETINGS} - {2, 3}, set())


class Trades(unittest.TestCase):
    def ev(self, *v):
        z = M.T.ms(M.T.START)
        return [{"kind": "HOLD", "coin": c, "release": z + a * H - 6 * 60_000, "deadline": z + b * H} for c, a, b in v]

    def test_who_is_bought(self):
        D = world()
        D["ok"][9, 2] = False
        t = M.trades(D, self.ev(("C0", 40, 100), ("C0", 60, 120), ("C1", 40, 100), ("C2", 40, 100), ("NONE", 40, 100)), "DATE", 0, {})
        self.assertEqual(sorted(zip(t["j"].tolist(), t["c"].tolist())), [(9, 0), (9, 1)])
        self.assertEqual(t["x"].tolist(), [25, 25])

    def test_excess_over_all_coins(self):
        D = world()
        D["px"][20:, 0] = 1.1
        t = M.trades(D, self.ev(("C0", 40, 100)), "DATE", 0, {})
        self.assertAlmostEqual(t["net"][0], 100 * (1.1 * M.P.KEEP - 1), 9)
        self.assertAlmostEqual(t["excess"][0], 100 * .1 * M.P.KEEP * 11 / 12, 9)

    def test_a_moved_calendar_keeps_weekday_and_length(self):
        D = world()
        a, b = (M.trades(D, self.ev(("C0", 40, 100)), "DATE", w, {}) for w in (0, 3))
        self.assertEqual(int(b["j"][0] - a["j"][0]), 3 * 7 * 6)
        self.assertEqual(int(b["x"][0] - b["j"][0]), int(a["x"][0] - a["j"][0]))
        self.assertEqual(len(M.WEEKS), 50)
        self.assertNotIn(0, M.WEEKS)
        self.assertEqual(min(abs(w) for w in M.WEEKS), 2)

    def test_no_trade_outside_the_bench(self):
        D = world(n=60)
        self.assertEqual(len(M.trades(D, self.ev(("C0", 40, 300)), "DATE", 0, {})["j"]), 0)
        self.assertEqual(len(M.trades(D, self.ev(("C0", 40, 100)), "DATE", -4, {})["j"]), 0)


    def test_a_calendar_moved_out_of_the_years_is_left_out(self):
        D = world()                                                              # its first month becomes December 2018
        D["month"], D["year"] = D["month"] - 1, np.where(D["month"] == D["month"][0], 2018, 2019)
        ev = self.ev(("C0", 40, 100), ("C1", 40 + 180 * 4, 100 + 180 * 4))
        t = M.trades(D, ev, "DATE", 0, {})
        self.assertEqual(t["c"].tolist(), [1])
        self.assertGreaterEqual(int(t["month"].min()), 0)
        F = world(n=6 * 7 * 200)
        F["year"][:] = 2018
        self.assertEqual(M.fed(F, "DATE", 0, {}), {})
        F["year"][:] = 2024
        self.assertEqual(M.fed(F, "DATE", 0, {}), {})


class Judge(unittest.TestCase):
    def one(self, gain, seed=0, n=100):
        r = np.random.default_rng(seed)
        j = np.arange(n) * 100
        return {"j": j, "net": gain + r.normal(0, 1, n), "excess": gain + r.normal(0, 1, n), "year": 2019 + np.arange(n) // 20, "month": np.arange(n) * 60 // n}

    def test_a_gain_at_the_real_dates_passes(self):
        s = M.score(self.one(1.))
        self.assertTrue(M.passed(s, [M.score(self.one(0., i + 1))["z"] for i in range(50)]), s)

    def test_the_same_gain_at_every_date_does_not(self):
        s = M.score(self.one(1.))
        self.assertFalse(M.passed(s, [M.score(self.one(1.1, i + 1))["z"] for i in range(50)]))

    def test_three_trades_cannot_carry_it(self):
        t = self.one(-.05)
        t["excess"][[5, 45, 85]] = 60.
        s = M.score(t)
        self.assertGreater(s["excess"], 0)
        self.assertFalse(M.passed(s, [-9.] * 50))

    def test_years(self):
        t = self.one(1.)
        t["excess"][t["year"] == 2020] -= 3
        self.assertTrue(M.passed(M.score(t), [-9.] * 50))
        t["excess"][t["year"] == 2022] -= 3
        self.assertFalse(M.passed(M.score(t), [-9.] * 50))
        few = {k: v[::4] for k, v in self.one(1.).items()}                       # five trades a year
        self.assertFalse(M.passed(M.score(few), [-9.] * 50))

    def test_forty_of_fifty(self):
        s = M.score(self.one(1.))
        self.assertTrue(M.passed(s, [-9.] * 40 + [99.] * 10))
        self.assertFalse(M.passed(s, [-9.] * 39 + [99.] * 11))


class Table(unittest.TestCase):
    def test_table(self):
        T = json.loads(M.TABLE.read_text(encoding="utf-8"))["events"]
        self.assertEqual(len(T), len({(e["coin"], e["deadline"]) for e in T}))
        for e in T:
            self.assertIn(e["kind"], ("HOLD", "SWAP"))
            self.assertNotIn(e["coin"], ("BTC", "ETH", "BETH", "BUSD", "TUSD", "FDUSD", "USDT", "USDC"))
            self.assertGreater(ms(e["deadline"]), ms(e["release"]), e)
            self.assertTrue("2019" <= e["release"][:4] <= "2023", e)
            self.assertTrue(e["code"])


if __name__ == "__main__":
    unittest.main()

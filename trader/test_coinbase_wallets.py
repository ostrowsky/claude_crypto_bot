"""Tests of docs/specs/features/coinbase-wallets-0101-spec.md section 4."""
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import coinbase_wallets as W          # noqa: E402

M = W.M


def ms(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def trades(gain, seed=0, n=40, sd=1.):
    """Twelve in June-August 2021, twelve to the end of 2021, the rest in 2022."""
    r = np.random.default_rng(seed)
    q = np.arange(n)
    month = np.where(q < 12, 29 + q % 3, np.where(q < 24, 32 + q % 4, 36 + q % 12))
    return {"j": q * 10, "net": gain + r.normal(0, sd, n), "excess": gain + r.normal(0, sd, n), "month": month, "year": 2019 + month // 12}


class Parts(unittest.TestCase):
    def test_parts(self):
        self.assertEqual([W.part("COINBASE", m) for m in (28, 29, 31, 32, 35, 36, 59)], ["lead"] * 3 + ["2021 rest"] * 2 + ["2022-23"] * 2)
        self.assertEqual([W.part("CAKE", m) for m in (26, 36, 59)], [2021, 2022, 2023])


class Judge(unittest.TestCase):
    def test_a_clear_gain_passes_and_moved_dates_stop_it(self):
        s = W.judge("COINBASE", trades(1.5))
        self.assertTrue(W.passed(s, [W.judge("COINBASE", trades(0., i + 1))["z"] for i in range(50)]), s)
        self.assertFalse(W.passed(s, [W.judge("COINBASE", trades(1.7, i + 1))["z"] for i in range(50)]))

    def test_two_trades_cannot_carry_it(self):
        t = trades(-.1, sd=.01)
        t["excess"][[3, 30]] = 40.
        s = W.judge("COINBASE", t)
        self.assertGreater(s["excess"], 0)
        self.assertLess(s["cut2"], 0)
        self.assertFalse(W.passed(s, [-9.] * 50))

    def test_two_parts_of_three(self):
        t = trades(3., sd=.1)
        t["excess"][:12] -= 4
        self.assertTrue(W.passed(W.judge("COINBASE", t), [-9.] * 50))
        t["excess"][12:24] -= 4
        self.assertFalse(W.passed(W.judge("COINBASE", t), [-9.] * 50))

    def test_a_loss_after_costs(self):
        t = trades(1.5)
        t["net"] -= 5
        self.assertFalse(W.passed(W.judge("COINBASE", t), [-9.] * 50))

    def test_forty_of_fifty(self):
        s = W.judge("COINBASE", trades(1.5))
        self.assertTrue(W.passed(s, [-9.] * 40 + [99.] * 10))
        self.assertFalse(W.passed(s, [-9.] * 39 + [99.] * 11))


class Table(unittest.TestCase):
    E = json.loads(W.TABLE.read_text(encoding="utf-8"))["events"]

    def test_coinbase(self):
        C = [e for e in self.E if e["kind"] == "COINBASE"]
        self.assertEqual(len({e["coin"] for e in C}), len(C))
        self.assertTrue({"ELF", "MC"} <= {e["coin"] for e in C})                  # false alarms are bought too
        self.assertFalse({"CTSI", "KNC", "OCEAN", "LIT"} & {e["coin"] for e in C})      # already trading there: a reader sees it
        for e in C:
            self.assertTrue("2021" <= e["release"][:4] <= "2023")
            a, b = ms(e["release"]), ms(e["deadline"])
            self.assertTrue(0 < b - a <= 14 * 86_400_000, e)
            if e["opened"] and b - a < 14 * 86_400_000 - 60_000:
                self.assertTrue(300_000 <= b - ms(e["opened"]) < 300_000 + 4 * 3_600_000, e)      # the sale needs no knowledge of the future
        self.assertEqual([e["coin"] for e in C if M.bars(ms(e["release"]), ms(e["deadline"])) is None], ["BLZ"])      # 8 h: not bought by the 12 h rule

    def test_cake(self):
        C = [e for e in self.E if e["kind"] == "CAKE"]
        self.assertEqual({e["coin"] for e in C}, {"CAKE"})
        for e in C:
            self.assertTrue(0 < ms(e["deadline"]) - ms(e["release"]) < 31 * 86_400_000)
            self.assertLess(e["deadline"], "2024")


if __name__ == "__main__":
    unittest.main()

"""Tests of files/multiday_notice.py (multiday-notice-1230-spec.md), written before the code."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import multiday_notice as M  # noqa: E402
import trend_signals as T  # noqa: E402

BAR = M.C.BAR_MS
T0 = 1_700_006_400_000


def bars(own, n=300, turnover=5e6):
    out = {}
    for i in range(40):
        g = np.r_[np.zeros(n - len(own)), own] if i == 0 else np.zeros(n)
        c = np.exp(g)
        out[f"C{i}USDT"] = ({"t": T0 + np.arange(n, dtype=np.int64) * BAR, "o": c, "h": c, "l": c, "c": c, "q": np.full(n, turnover / 6)}, None)
    return out


UP = np.linspace(0, .2655, 43)[1:]                                  # passes +30% exactly at the last bar
LAST = T0 + 299 * BAR


class Base(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = mock.patch.object(M, "FOLDER", Path(d.name))
        p.start()
        self.addCleanup(p.stop)
        self.core = [f"C{i}USDT" for i in range(1, 40)]

    def state(self):
        return json.loads((M.FOLDER / "notices.json").read_text(encoding="utf-8"))

    def deliver(self, fail=False, now=LAST + BAR + 60_000):
        got = []

        async def send(x):
            if fail:
                raise RuntimeError("no network")
            got.append(x)
        asyncio.run(M.deliver(send, now))
        return got


class Update(Base):
    def test_one_notice_then_a_pause(self):
        b = bars(UP)
        new = M.update(b, self.core, LAST)
        self.assertEqual([e["coin"] for e in new], ["C0USDT"])
        self.assertAlmostEqual(new[0]["rise"], 100 * (np.exp(.2655) - 1), 1)
        self.assertEqual(new[0]["ms"], LAST + BAR)
        self.assertEqual(M.update(b, self.core, LAST), [])
        self.assertEqual(len(self.state()["pending"]), 1)

    def test_first_run_does_not_repeat_an_old_rise(self):
        own = np.linspace(0, .28 * 1.5, 64)[1:]                     # the rule held 20 bars ago already
        self.assertEqual(M.update(bars(own), self.core, LAST), [])
        self.assertIn("C0USDT", self.state()["seen"])

    def test_small_or_stale_coin(self):
        b = bars(UP)
        b["C0USDT"][0]["q"][:] = 1000.
        self.assertEqual(M.update(b, self.core, LAST), [])
        b = bars(UP)
        b["C0USDT"] = ({k: v[:-1] for k, v in b["C0USDT"][0].items()}, None)
        self.assertEqual(M.update(b, self.core, LAST), [])

    def test_market_wave_is_not_a_notice(self):
        b = bars(UP)
        for s in self.core:
            b[s] = b["C0USDT"]
        self.assertEqual(M.update(b, self.core, LAST), [])


class Deliver(Base):
    def test_once_and_after_a_failure(self):
        M.update(bars(UP), self.core, LAST)
        self.assertEqual(self.deliver(fail=True), [])
        got = self.deliver()
        self.assertEqual(len(got), 1)
        self.assertIn("C0USDT", got[0])
        self.assertEqual(self.deliver(), [])

    def test_old_one_is_dropped(self):
        M.update(bars(UP), self.core, LAST)
        self.assertEqual(self.deliver(now=LAST + BAR + 13 * 3_600_000), [])
        self.assertEqual(self.state()["pending"], [])

    def test_switch(self):
        M.update(bars(UP), self.core, LAST)
        with mock.patch.object(M.config, "MULTIDAY_NOTICE_ENABLED", False):
            self.assertEqual(self.deliver(), [])

    def test_no_file(self):
        self.assertEqual(self.deliver(), [])


class Text(unittest.TestCase):
    e = {"coin": "STRKUSDT", "rise": 31.2, "price": .0504, "median": -4., "ms": LAST + BAR}

    def test_words(self):
        t = M.text([self.e, {**self.e, "coin": "ZECUSDT"}])
        for w in ("STRKUSDT", "ZECUSDT", "+31%", "0.0504", "−4%", "Не сигнал", "2020–2023", "43 из 100", "62 из 100"):
            self.assertIn(w, t)
        self.assertLess(len(M.text([self.e] * 20)), 4000)

    def test_numbers_are_those_of_the_study(self):
        r = json.loads((HERE.parent / "docs/audit/results/MULTIDAY_NOTICE.json").read_text(encoding="utf-8"))
        h = M.HISTORY
        self.assertEqual((h["n"], h["up"], h["median"], h["worse"], h["fall_first"]),
                         (r["n"], round(r["up"]), round(r["median"], 1), round(-r["difference"], 1), round(r["minus10_first"])))


class Wiring(Base):
    def test_an_error_never_stops_the_signals(self):
        with mock.patch.object(M, "update", side_effect=ValueError("x")):
            T.notices({}, [], 0)
        with mock.patch.object(M, "update") as u, mock.patch.object(T.config, "MULTIDAY_NOTICE_ENABLED", False):
            T.notices({}, [], 0)
            u.assert_not_called()

    def test_rule_equals_the_research_copy(self):
        a, b = ((HERE.parent / x).read_text(encoding="utf-8") for x in ("files/multiday_notice.py", "trader/multiday_notice.py"))
        cut = lambda s: s[s.index("def candidates("):s.index("def first_level(") if "def first_level(" in s else s.index("# --- state")].strip()      # noqa: E731
        self.assertEqual(cut(a), cut(b))


if __name__ == "__main__":
    unittest.main()

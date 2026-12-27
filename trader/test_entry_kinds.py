"""entry-kinds-1227-spec.md section 5."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entry_kinds as K           # noqa: E402


def signals(spring=(0, 0, 0, 0), autumn=(0, 0, 0, 0), seed=1, n=4000, net=0.):
    g = np.random.default_rng(seed)
    t = np.sort(g.integers(K.ms("2026-03-01"), K.ms("2026-12-18"), n))
    k = g.integers(0, 4, n)
    m = g.normal(0, 8, n) + np.where(t < K.ms(K.SPLIT), np.array(spring, float)[k], np.array(autumn, float)[k])
    return {"t": t, "kind": np.array(list("abcd"))[k], "money": m, "net": m * 0 + net}


class T(unittest.TestCase):
    def test_planted_kind_passes(self):
        r = K.judge(signals((2, -1, -1, -1), (2, -1, -1, -1), net=.1))
        self.assertEqual(r["chosen"], ["a"])
        self.assertEqual(r["verdict"], "SHADOW_WORTH")
        self.assertEqual(K.judge(signals((2, -1, -1, -1), (2, -1, -1, -1), net=-.1))["verdict"], "PART")

    def test_kind_good_only_in_spring_fails(self):
        self.assertEqual(K.judge(signals((2, -1, -1, -1), (-1, 0, 0, 0)))["verdict"], "NOT_PASSED")

    def test_nothing_chosen(self):
        r = K.judge(signals((-3, -3, -3, -3)))
        self.assertEqual((r["chosen"], r["verdict"]), ([], "NOT_PASSED"))

    def test_equal_kinds_rarely_pass(self):
        n = sum(K.judge(signals(seed=s, n=1500, net=.1), mixes=100)["verdict"] == "SHADOW_WORTH" for s in range(60))
        self.assertLessEqual(n, 20)

    def test_mixing_keeps_the_numbers(self):
        s = signals()
        month = K.P.months(s["t"])
        x = K.mixed(s["kind"], month, np.random.default_rng(1))
        self.assertFalse((x == s["kind"]).all())
        for m in np.unique(month):
            self.assertEqual(sorted(x[month == m]), sorted(s["kind"][month == m]))

    def test_rare_kind_is_left_out(self):
        s = signals()
        s["kind"] = s["kind"].astype("U4")
        s["kind"][:200] = "rare"                                   # spring only
        self.assertEqual(K.common(s), ["a", "b", "c", "d"])


if __name__ == "__main__":
    unittest.main()

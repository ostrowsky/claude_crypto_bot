"""AS: long BTC, short an equal-weight alt basket (altshort-as-1218-spec.md §4). Written before altshort.py."""
import unittest

import numpy as np

from test_hype_short import panel, zero_cost

BTC = 0


def flat(D=120, S=60):
    p = panel(D=D, S=S)
    p.close[:] = 100.0
    return p


class TestAltShort(unittest.TestCase):
    def test_weights(self):
        import altshort as A
        p = panel()
        r = A.run(p, BTC, "EQ", zero_cost, start=60)
        w = r["weights"][0]
        self.assertAlmostEqual(w["long"], 0.5, places=9)
        self.assertAlmostEqual(w["short"], 0.5, places=9)
        self.assertEqual(w["n_short"], 59)                                  # BTC is not shorted
        b = A.run(p, BTC, "BETA", zero_cost, start=60)["weights"][-1]
        self.assertAlmostEqual(b["long"] + b["short"], 1.0, places=9)
        self.assertAlmostEqual(b["long"], b["beta"] / (1 + b["beta"]), places=9)

    def test_spread_and_common_move(self):
        import altshort as A
        p = flat()
        p.close[61:, BTC] = 110.0
        r = A.run(p, BTC, "EQ", zero_cost, start=60, end=63)
        self.assertAlmostEqual(r["final_equity"], 1.05, places=9)
        p.close[61:] = 110.0
        self.assertAlmostEqual(A.run(p, BTC, "EQ", zero_cost, start=60, end=63)["final_equity"], 1.0, places=9)

    def test_funding_signs(self):
        import altshort as A
        p = flat()
        p.fund[61, 1:] = 0.01
        self.assertAlmostEqual(A.run(p, BTC, "EQ", zero_cost, start=60, end=62)["final_equity"], 1.005, places=9)
        p = flat()
        p.fund[61, BTC] = 0.01
        self.assertAlmostEqual(A.run(p, BTC, "EQ", zero_cost, start=60, end=62)["final_equity"], 0.995, places=9)

    def test_no_future(self):
        import altshort as A
        p, q = panel(), panel()
        q.close[90:] *= 3
        for k in ("EQ", "BETA"):
            a, b = (A.run(x, BTC, k, zero_cost, start=40)["series"][:49] for x in (p, q))
            self.assertEqual(a, b)

    def test_runs_as_a_script(self):
        import subprocess, sys, altshort as A
        r = subprocess.run([sys.executable, "-B", A.__file__], capture_output=True, cwd=str(A.HERE.parent))
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_reads_the_main_checkout_store(self):
        import altshort as A
        self.assertEqual(A.MAIN_RUNTIME.as_posix(), "D:/Projects/claude_crypto_bot/trader/runtime")

    def test_costs_and_conservation(self):
        import altshort as A
        p = panel()
        a = A.run(p, BTC, "EQ", zero_cost, start=60)
        b = A.run(p, BTC, "EQ", lambda c, i: 0.001, start=60)
        self.assertLess(b["final_equity"], a["final_equity"])
        self.assertTrue(b["conservation_ok"])


if __name__ == "__main__":
    unittest.main()

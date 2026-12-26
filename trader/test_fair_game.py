"""shuffle-defect-1226-spec.md section 4, written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fair_game as F            # noqa: E402

N = 720


def bars(seed, m=0.):
    g = np.random.default_rng(seed)
    e = g.normal(0, .02, N + 1)
    r = m + np.diff(e)                                              # every move is undone by the next bar
    c = 10 * np.exp(np.cumsum(r))
    o = np.r_[10., c[:-1]]
    return {"t": (1000 + np.arange(N)) * F.P.BAR_MS, "o": o, "c": c, "h": np.maximum(o, c) * 1.01, "l": np.minimum(o, c) * .98, "q": np.arange(N) + 1.}


ZERO = (1000, np.zeros(N))


def logret(b):
    return np.diff(np.log(np.r_[b["o"][0], b["c"]]))


class TestFair(unittest.TestCase):
    def test_real_untouched_and_repeatable(self):
        import gpt_models as G
        b = bars(1)
        self.assertIs(G.shuffle(b, 0), b)
        x, y, z = F.fair(b, 1001, ZERO), F.fair(b, 1001, ZERO), F.fair(b, 1002, ZERO)
        np.testing.assert_array_equal(x["c"], y["c"])
        self.assertFalse(np.allclose(x["c"], z["c"]))
        np.testing.assert_array_equal(x["q"], b["q"])

    def test_zero_expected_return(self):
        b, m = bars(2, .01), (1000, np.full(N, .01))
        R = np.concatenate([np.expm1(logret(F.fair(b, 1001 + w, m))) for w in range(300)])
        self.assertLess(abs(R.mean()), 4 * R.std() / len(R) ** .5)

    def test_halves_do_not_correlate(self):
        g = np.random.default_rng(3)

        def corr(make):
            A = []
            for s in range(400):
                r = logret(make(bars(s)))[:360]
                h = g.permutation(360)
                A.append((r[h[:180]].sum(), r[h[180:]].sum()))
            return np.corrcoef(np.array(A).T)[0, 1]
        self.assertLess(corr(lambda b: b), -.5)
        self.assertLess(abs(corr(lambda b: F.fair(b, 1001, ZERO))), .15)

    def test_size_and_wicks(self):
        b = bars(4)
        x = F.fair(b, 1001, ZERO)
        self.assertGreater(np.corrcoef(np.abs(logret(b)), np.abs(logret(x)))[0, 1], .99)
        self.assertTrue((x["h"] >= np.maximum(x["o"], x["c"])).all() and (x["l"] <= np.minimum(x["o"], x["c"])).all())
        np.testing.assert_allclose(x["o"][1:], x["c"][:-1])

    def test_market_sign_is_common(self):
        m = (1000, np.random.default_rng(5).normal(0, .05, N))
        r = []
        for s in (6, 7):
            b = bars(s)
            b["c"] = 10 * np.exp(np.cumsum(logret(b) * .1 + m[1]))
            b["o"] = np.r_[10., b["c"][:-1]]
            b["h"], b["l"] = np.maximum(b["o"], b["c"]), np.minimum(b["o"], b["c"])
            r.append(logret(F.fair(b, 1001, m)))
        self.assertGreater(np.corrcoef(r)[0, 1], .95)


if __name__ == "__main__":
    unittest.main()

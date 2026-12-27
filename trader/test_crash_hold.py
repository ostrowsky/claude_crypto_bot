"""crash-hold-1227-spec.md section 6."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crash_hold as C            # noqa: E402

M15 = 900_000                    # one 15m bar, ms


def raw(days=200, seed=1):
    n = days * 96
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, .004, n)))
    o = np.r_[100., c[:-1]]
    return {"t": 1_600_000_000_000 // 14_400_000 * 14_400_000 + np.arange(n) * M15, "o": o, "c": c, "h": np.maximum(o, c) * 1.001, "l": np.minimum(o, c) * .999, "v": np.full(n, 1e4)}


class T(unittest.TestCase):
    def test_bars_open_at_the_purchase(self):
        x = raw()
        at = int(x["t"][150 * 96 + 7])
        b, e = C.bars_from(x, at)
        self.assertEqual(b["o"][e], x["o"][150 * 96 + 7])
        self.assertEqual(b["c"][e], x["c"][150 * 96 + 7 + 15])
        self.assertEqual(b["c"][e - 1], x["c"][150 * 96 + 6])

    def test_24_hours_open_to_open(self):
        x = raw()
        i = 150 * 96 + 7
        r = C.results(x, int(x["t"][i]))
        self.assertAlmostEqual(r["h24"], 100 * (x["o"][i + 96] / x["o"][i] * C.P.KEEP - 1))
        self.assertIsNone(C.results(x, int(x["t"][20 * 96])))      # too young for the exits
        self.assertIsNone(C.results(x, int(x["t"][-1]) + M15))      # not trading

    def test_features_know_nothing_later(self):
        x = raw()
        i = 150 * 96 + 7
        y = {k: v.copy() for k, v in x.items()}
        for k in ("o", "h", "l", "c"):
            y[k][i + 1:] *= 2
        a, b = C.results(x, int(x["t"][i])), C.results(y, int(x["t"][i]))
        for k in C.FEATURES:
            self.assertEqual(a[k], b[k])
        self.assertNotEqual(a["h24"], b["h24"])

    def test_family(self):
        r, month = np.random.default_rng(2), np.repeat(np.arange(15), 3)
        z = r.normal(0, 1, (45, 24))
        _, rank = C.family(z, month)
        self.assertLess((rank >= .8).sum(), 3)
        z[:, 5] += 1.5
        t, rank = C.family(z, month)
        self.assertEqual(int(np.argmax(t)), 5)
        self.assertGreater(rank[5], .95)

    def test_decision(self):
        r = {"p_net": .8, "p_excess": .8, "p_vs_24h": .8, "net_without_two": .1, "years_up": 2, "years": 3}
        self.assertEqual(C.verdict(r), "HOLD_WORTH")
        for k, v in {"p_net": .7, "p_excess": .7, "p_vs_24h": .7, "net_without_two": -.1, "years_up": 1}.items():
            self.assertEqual(C.verdict({**r, k: v}), "NOT_PASSED", k)

    def test_most_fallen_third(self):
        rows = [{"fall": -.01 * i, "h24": float(i)} for i in range(10)]
        self.assertEqual(C.most_fallen(rows, "h24"), 8.)

    def test_answers_of_the_look(self):
        r = {"events": 8, "p_net": .8, "p_excess": .8, "net_without_best": .1, "net_panic_cost": .1, "p_third": .7}
        self.assertEqual(C.answers(r), {"SIGNAL": True, "THIRD": False})
        self.assertEqual(C.answers({**r, "events": 7})["SIGNAL"], "TOO_FEW")
        for k in ("p_net", "p_excess", "net_without_best", "net_panic_cost"):
            self.assertFalse(C.answers({**r, k: -.1})["SIGNAL"], k)


if __name__ == "__main__":
    unittest.main()

"""outside-sources-1225-spec.md section 5, written before the code."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import outside as O               # noqa: E402
import outside_data as D          # noqa: E402


class TestFeature(unittest.TestCase):
    def test_no_later_day_and_scale_free(self):
        x = np.random.default_rng(1).lognormal(5, .3, 400)
        y = x.copy()
        y[301:] *= 50
        for kind in ("flow", "stock"):
            a, b = O.feature(x, kind), O.feature(y, kind)
            np.testing.assert_array_equal(a[:301], b[:301])
            self.assertTrue(np.isfinite(a[200:300]).all())
            np.testing.assert_allclose(O.feature(7 * x, kind)[200:], a[200:], atol=1e-4)

    def test_a_burst_is_high_and_gaps_stay_missing(self):
        x = np.random.default_rng(2).lognormal(5, .1, 300)
        x[250:253] *= 5
        self.assertGreater(O.feature(x, "flow")[252], 5)
        x[200] = np.nan
        z = O.feature(x, "flow")
        self.assertTrue(np.isnan(z[200]))
        self.assertTrue(np.isfinite(z[240]))

    def test_delay(self):
        z = np.arange(10.)[:, None]
        np.testing.assert_array_equal(O.delay(z, 0)[:, 0], z[:, 0])
        self.assertTrue(np.isnan(O.delay(z, 1)[0, 0]))
        self.assertEqual(O.delay(z, 1)[5, 0], 4)
        self.assertEqual({k: O.LAG[k] for k in O.SOURCES}, {"ADDR": 1, "XFER": 1, "HOLD": 1, "WIKI": 1, "NEWS": 0, "CAUSE": 0, "LONG": 0})


class TestSignal(unittest.TestCase):
    def test_residual_is_unrelated_to_price(self):
        g = np.random.default_rng(3)
        p = [g.normal(size=(50, 30)) for _ in range(3)]
        z = 2 * p[0] - p[1] + g.normal(size=(50, 30))
        z[4, :5] = np.nan
        r = O.ahead(z, p)
        for d in (0, 4, 30):
            k = np.isfinite(r[d])
            self.assertLess(abs(np.corrcoef(r[d][k], p[0][d][k])[0, 1]), 1e-9)
        self.assertTrue(np.isnan(r[4, :5]).all())

    def test_top_share_threshold_first_day_and_cover(self):
        f = np.tile(np.linspace(-1, 1, 20), (4, 1))
        f[1, 3], f[1, 4], f[1, 5] = 3, 2.5, 2
        f[2, 3] = 3
        s = O.fire(f)
        self.assertEqual(np.argwhere(s).tolist(), [[1, 3], [1, 4]])
        f[1, :10] = np.nan
        f[1, 11] = 9
        self.assertFalse(O.fire(f)[1].any())

    def test_false_history_moves_days_only(self):
        z = np.random.default_rng(4).normal(size=(900, 3))
        z[:200, 1] = np.nan
        y = O.false_history(z, 5)
        for c in range(3):
            a, b = z[:, c][np.isfinite(z[:, c])], y[:, c][np.isfinite(y[:, c])]
            np.testing.assert_allclose(np.sort(a), np.sort(b))
            np.testing.assert_array_equal(np.isfinite(z[:, c]), np.isfinite(y[:, c]))
            self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(O.false_history(z, 0), z)

    def test_planted_source_passes_and_noise_does_not(self):
        g = np.random.default_rng(6)
        days, coins = 1500, 30
        z = g.normal(size=(days, coins))
        n = days * 6
        net = g.normal(0, 8, (n, coins))
        net[5::6] += 4 * z
        T = {"net_B": net, "early": (net > 6).astype(float), "x_B": np.arange(n)[:, None] + 7 + np.zeros((1, coins), int), "month": np.arange(n) // 180, "year": 2018 + np.arange(n) // 2190}
        real, bad = O.judge(T, z), [O.judge(T, O.false_history(z, w)) for w in range(1, 6)]
        self.assertTrue(O.passes(real, bad, 150, .6))
        self.assertGreater(real["money"], 4)
        self.assertFalse(O.passes(bad[0], [real] * 5, 150, .6))
        self.assertLessEqual(real["n"], 2 * days)

    def test_second_look_refused(self):
        self.assertIsNotNone(O.blocked({"finalists": ["WIKI|RAW"]}, True))
        self.assertIsNotNone(O.blocked({"finalists": []}, False))
        self.assertIsNotNone(O.blocked(None, False))
        self.assertIsNone(O.blocked({"finalists": ["WIKI|RAW"]}, False))


class TestFresh(unittest.TestCase):
    def test_verdict_words(self):
        r = {"n": 90, "net": .5, "p_money": .9, "p_early": .5, "money": 1., "early": 1.}
        low, high = {"money": 0., "early": 0.}, {"money": 2., "early": 0.}
        self.assertEqual(O.fresh_verdict(r, [low] * 4 + [high]), "CONFIRMED")
        self.assertEqual(O.fresh_verdict({**r, "p_early": .8}, [low] * 5), "CONFIRMED_FULL")
        for bad in ({"n": 39}, {"net": -.1}, {"p_money": .79}):
            self.assertEqual(O.fresh_verdict({**r, **bad}, [low] * 5), "NOT_CONFIRMED")
        self.assertEqual(O.fresh_verdict(r, [low] * 3 + [high] * 2), "NOT_CONFIRMED")
        self.assertEqual(O.fresh_verdict(None, [low] * 5), "NOT_CONFIRMED")


class TestDownload(unittest.TestCase):
    def test_titles_are_added_and_missing_page_is_skipped(self):
        pages = iter([{"items": [{"timestamp": "2020010100", "views": 5}]}, None, {"items": [{"timestamp": "2020010100", "views": 7}, {"timestamp": "2020010200", "views": 1}]}])
        with mock.patch.object(D, "get", lambda *a, **k: next(pages)):
            self.assertEqual(D.wiki("XRP"), {"": {"2020-01-01": 12., "2020-01-02": 1.}})

    def test_unknown_source_refused(self):
        self.assertEqual(D.main(["nothing"]), 1)

    def test_maps_name_only_watchlist_coins(self):
        import json
        W = {s[:-4] for s in json.loads((Path(D.__file__).parents[1] / "files/watchlist.json").read_text(encoding="utf-8"))}
        for m in (D.CM, D.WIKI, D.NAME, D.BFX):
            self.assertLessEqual(set(m), W)
        self.assertEqual(len(D.FRESH), 35)
        self.assertFalse(set(D.FRESH) & W)


if __name__ == "__main__":
    unittest.main()

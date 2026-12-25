"""rules-revision-1225-spec.md section 6, written before the code."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p6_core as P               # noqa: E402
import rule_mix as R              # noqa: E402

H4 = P.BAR_MS


def bars(c, seed=0):
    c = np.asarray(c, float)
    o = np.r_[c[0], c[:-1]]
    z = np.random.default_rng(seed).random((3, len(c)))
    return {"t": np.arange(len(c), dtype=np.int64) * H4, "o": o, "h": np.maximum(o, c) * (1 + .004 * z[0]), "l": np.minimum(o, c) * (1 - .004 * z[1]), "c": c, "q": 1 + 3 * z[2]}


def noisy(n=1500, seed=1, step=.012):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, step, n)))


class TestCoin(unittest.TestCase):
    def test_no_look_ahead(self):
        c = noisy()
        d = c.copy()
        d[1201:] *= np.linspace(1.3, 2, 299)
        f = np.random.default_rng(3).normal(0, 1e-4, 1500)
        a, b = (R.own(P.prepare(bars(x)), f) for x in (c, d))
        self.assertEqual(set(a), set(R.OWN_TRIG) | set(R.OWN_STATE) | set(R.RAW))
        for k in a:
            np.testing.assert_array_equal(a[k][:1201], b[k][:1201], err_msg=k)
        self.assertGreaterEqual(sum(a[k].any() for k in R.OWN_TRIG), len(R.OWN_TRIG) - 3)

    def test_vector_exits_match_a_plain_loop(self):
        s = P.prepare(bars(noisy(900, 5)))
        ma = P._prior(np.r_[s["c"], 1.], 60, np.mean)[1:]
        for name in ("SD15", "SD25", "MA10", "LOCK"):
            x, net = R.exits(s, name)
            for j in range(420, 880, 23):
                e, px = j + 1, s["o"][j + 1]
                pk, fl, got = px, -1., -1
                for i in range(e, len(s["c"]) - 1):
                    v = s["c"][i]
                    pk = max(pk, v)
                    if name.startswith("SD"):
                        out = v < pk * math.exp(-float(name[2:]) / 10 * s["sd"][j])
                    elif name == "MA10":
                        out = v < ma[i] or v < pk * math.exp(-3 * s["sd"][j])
                    else:
                        fl = max(fl, pk - 3 * s["atr"][i])
                        if math.log(pk / px) >= max(math.log(1.06), 3 * s["sd"][j]):
                            fl = max(fl, px + .9 * (pk - px))
                        out = v < fl
                    if out:
                        got = i + 1
                        break
                end = s["o"][got] if got > 0 else s["c"][-1]
                self.assertEqual(x[j], got if got > 0 else len(s["c"]) - 1, (name, j))
                self.assertAlmostEqual(net[j], 100 * (end / px * P.KEEP - 1), places=3)

    def test_start_labels_on_a_hand_made_path(self):
        lg = np.zeros(120)
        lg[:20] = np.linspace(.1, 0, 20)
        lg[19:60] = np.linspace(0, .40, 41)
        lg[60:] = np.linspace(.35, 0, 60)
        c = 100 * np.exp(lg)
        s = {"c": c, "o": np.r_[c[0], c[:-1]], "sd": np.full(120, .02)}
        known, early, peak = R.starts(s, 2.5, 24, math.log(1.08), 4.)
        self.assertTrue(early[21])
        self.assertEqual(peak[21], 59)
        self.assertFalse(early[40])
        self.assertFalse(early[10])
        self.assertTrue(known[30])


    def test_funding_joins_both_stores_and_is_already_settled(self):
        t = np.array([T0, T0 + H4], np.int64)
        f = R.funding("BTCUSDT", np.r_[t - 700 * 86_400_000, t])
        self.assertTrue(np.isfinite(f).all())


T0 = R.ms("2023-06-01")


class TestTable(unittest.TestCase):
    def test_market_states_use_the_same_bar_only(self):
        r = np.random.default_rng(0)
        D = {k: r.normal(size=(80, 25)) for k in R.RAW}
        a = R.states(D, 3)
        E = {k: v.copy() for k, v in D.items()}
        for v in E.values():
            v[51:] = -v[51:] + 1
        b = R.states(E, 3)
        for k in a:
            np.testing.assert_array_equal(a[k][:51], b[k][:51], err_msg=k)
        self.assertTrue((a["BRHI"][:, 0] ^ a["BRLO"][:, 0]).all())

    def test_first_bar_only(self):
        x = np.array([[0, 1, 1, 0, 1]], bool).T
        self.assertEqual(R.first(x)[:, 0].tolist(), [False, True, False, False, True])

    def test_within_the_previous_three_days(self):
        x = np.zeros((40, 1), bool)
        x[5] = True
        self.assertEqual(np.flatnonzero(R.recent(x)[:, 0]).tolist(), list(range(6, 24)))

    def test_cap_liquid_first_one_position(self):
        S = np.zeros((18, 4), bool)
        S[0, [0, 1, 3]] = S[7, 0] = S[8, 1] = S[13, 0] = True
        stop = np.full((18, 4), 10)
        stop[13] = 16
        turn = np.array([[1., 2, 9, 3]] * 18)
        self.assertEqual(R.pick(S, stop, turn, 0), [(0, 3), (0, 1), (7, 0), (13, 0)])
        self.assertEqual(R.pick(S, stop, turn, 6), [(7, 0), (13, 0)][:1] + [(8, 1), (13, 0)])

    def test_difference(self):
        V = np.array([[1., 3., np.nan], [0., 0., 6.]])
        m = R.bar_mean(V)
        np.testing.assert_allclose(R.minus(V, m, [(0, 1), (1, 2)]), [1., 4.])


class TestChoice(unittest.TestCase):
    ok = {"n": 200, "net": 1., "p_early": .9, "p_money": .9, "early": 5., "money": 1., "years": 5, "z": 2.}

    def test_qualification(self):
        low = [{"early": 1., "money": .1}] * 4 + [{"early": 9., "money": 9.}]
        self.assertTrue(R.qualifies(self.ok, low, 150, 4))
        for k, v in (("n", 149), ("net", 0.), ("p_early", .79), ("p_money", .79), ("years", 3)):
            self.assertFalse(R.qualifies({**self.ok, k: v}, low, 150, 4), k)
        self.assertFalse(R.qualifies(self.ok, low[:3] + low[-1:] * 2, 150, 4))

    def test_finalists_have_different_triggers(self):
        t = {"A|x||B": 3., "A|y||B": 2.9, "C|||B": 2., "D|||B": 1., "E|||B": .5}
        self.assertEqual(R.finalists(t), ["A|x||B", "C|||B", "D|||B"])
        self.assertEqual(R.finalists({}), [])

    def test_persistence(self):
        a = {str(i): {"n": 200, "money": i} for i in range(100)}
        self.assertAlmostEqual(R.persistence(a, a)["rank_correlation"], 1)
        r = R.persistence(a, {k: {"n": 200, "money": -v["money"]} for k, v in a.items()})
        self.assertAlmostEqual(r["rank_correlation"], -1)
        self.assertEqual((r["top5pct_first"], r["top5pct_second"]), (97, -97))

    def test_look_opens_once(self):
        self.assertIn("choice", R.blocked(None, False))
        self.assertIn("STOP", R.blocked({"finalists": []}, False))
        self.assertIn("already", R.blocked({"finalists": ["A"]}, True))
        self.assertIsNone(R.blocked({"finalists": ["A"]}, False))

    def test_windows(self):
        self.assertEqual(R.WINDOWS["choose"], ("2024-01-01", range(2018, 2024)))
        self.assertEqual(R.WINDOWS["look"], ("2026-01-01", range(2024, 2026)))


if __name__ == "__main__":
    unittest.main()

"""rule-revision-1225-spec.md section 6. Skipped where numba is not installed (the bot's embedded Python)."""
import unittest

import numpy as np

try:
    import numba                  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numba is not installed")

import p6_core as P
import p6_depth as D
import rule_lab as L


def raw(coins=24, n=2600, seed=1):
    z, out = np.random.default_rng(seed), {}
    mk = z.normal(0, .008, n)
    for i in range(coins):
        r = mk + z.normal(0, .012, n)
        c = 100 * np.exp(np.cumsum(r))
        o = np.r_[100, c[:-1]] * np.exp(z.normal(0, .0005, n))
        h, l = np.maximum(o, c) * np.exp(abs(z.normal(0, .004, n))), np.minimum(o, c) * np.exp(-abs(z.normal(0, .004, n)))
        q = np.exp(z.normal(10, .6, n) + 1.5 * (abs(np.arange(n) % 300 - 150) < 5))
        t = 1577836800000 + P.BAR_MS * np.arange(n)
        out["BTCUSDT" if i == 0 else f"C{i:02d}USDT"] = np.c_[t, o, h, l, c, q, q, q * z.uniform(.4, .6, n)][(i % 5) * 40:]
    return out


PAN = L.panel(raw())
BASE = L.base(PAN)
with np.errstate(all="ignore"):
    FL = L.flags(PAN, BASE)


def seg(s):
    v = np.flatnonzero(np.isfinite(PAN["c"][:, s]))
    return v[0], P.prepare({"t": PAN["t"][v]} | {k: PAN[k][v, s] for k in "ohlcq"})


class Parity(unittest.TestCase):
    def test_indicators_and_p6(self):
        for s in (0, 3, 11):
            a, g = seg(s)
            np.testing.assert_allclose(BASE["sd"][a:, s], g["sd"])
            np.testing.assert_allclose(BASE["atr"][a:, s], g["atr"])
            low = np.where(BASE["low"][a:, s] >= 0, BASE["low"][a:, s] - a, -1)
            np.testing.assert_array_equal(low, g["low"])
            e = [x - 1 for x in P.entries(g)["signal"] if x < len(g["c"]) and np.isfinite(g["sd"][x - 1])]
            self.assertEqual(np.flatnonzero(FL[0]["P6"][a:, s]).tolist(), e)
            self.assertGreater(len(e), 0)

    def test_gpt_b(self):
        import gpt_models as G
        for s in (1, 7):
            a, g = seg(s)
            want = [x - 1 for x in G.b_signals(g, P.entries(g)["signal"])]
            self.assertEqual(np.flatnonzero(FL[0]["G_B"][a:, s]).tolist(), want)

    def test_exit_b_and_good(self):
        E = L.events(PAN)
        for s in (2, 9):
            a, g = seg(s)
            lab = P.labels(g)
            for i in np.flatnonzero(E["C"] == s)[::9]:
                e = E["J"][i] + 1 - a
                r = D.exit_b(g, int(e))
                net = r["net"] if r["x"] > 0 else r["last"]
                self.assertAlmostEqual(E["net"][i, 2], net, places=9)
                self.assertEqual(bool(E["early"][i]), P.grade(g, {**lab, "first": -1, "known": 10 ** 9}, int(e), {"x": r["x"], "net": net})["early"])


class Good(unittest.TestCase):
    def test_hand_made(self):
        c = np.r_[np.full(3, 100.), np.geomspace(100, 200, 31)[1:], np.full(6, 180.)][:, None]
        R, J = np.array([[0, 2, 32]]), np.array([5, 5, 20])          # rise 100 -> 200 from bar 2 to bar 32
        net = np.log(2) * .5
        g, e = L._good(J, np.zeros(3, int), np.zeros((3, 1), int), np.array([[np.expm1(net) + .001], [np.expm1(net) - .001], [.9]]), c, c, np.full(c.shape, .02), R)
        self.assertEqual((g[:, 0].tolist(), e.tolist()), ([True, False, False], [True, True, False]))


class Causal(unittest.TestCase):
    def test_no_look_ahead(self):
        cut = 2000
        q = {k: (v[:cut].copy() if isinstance(v, np.ndarray) and len(v) == len(PAN["t"]) else v) for k, v in PAN.items()}
        with np.errstate(all="ignore"):
            F, X, _ = L.flags(q, L.base(q))
        for k in F:
            np.testing.assert_array_equal(F[k][:cut - 1], FL[0][k][:cut - 1], err_msg=k)
        for k in X:
            np.testing.assert_array_equal(X[k][:cut - 1], FL[1][k][:cut - 1], err_msg=k)

    def test_every_trigger_fires(self):
        for k in L.TRIGGERS:
            self.assertGreater(FL[0][k].sum(), 0, k)

    def test_exits_use_closed_bars(self):
        E = L.events(PAN)
        p = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in PAN.items()}
        for k in "ohlc":
            p[k][2100:] *= 1.3
        b = L.base(p)
        i = np.flatnonzero((E["J"] < 1900) & (E["xb"].max(1) < 2100))
        last = np.full(p["c"].shape[1], len(p["t"]) - 1)
        xb, net = L.exits(E["J"][i], E["C"][i], *(p[k] for k in "ohlc"), b["lg"], b["atr"], b["sd"], b["low"], b["high"], L.rmin(p["c"], 30, 1),
                          L.mean(p["c"], 60), last)
        np.testing.assert_array_equal(xb, E["xb"][i])
        np.testing.assert_allclose(net, E["net"][i])


class Worlds(unittest.TestCase):
    def test_shuffle(self):
        w = L.shuffle(PAN, 3)
        s, u = 0, 5
        v = np.isfinite(PAN["c"][:, s])
        self.assertAlmostEqual(w["c"][v, s][-1] / PAN["c"][v, s][-1], 1, places=9)
        blk = (PAN["t"] // P.BAR_MS) // L.BLOCK
        k = blk == blk[1000]
        self.assertEqual(sorted(w["q"][k, s]), sorted(PAN["q"][k, s]))
        src = [np.searchsorted(np.sort(PAN["q"][k, x]), w["q"][k, x]) for x in (s, u)]
        org = [np.argsort(PAN["q"][k, x])[r] for x, r in zip((s, u), src)]
        np.testing.assert_array_equal(org[0], org[1])
        self.assertFalse(np.array_equal(w["q"][k, s], PAN["q"][k, s]))
        self.assertIs(L.shuffle(PAN, 0), PAN)

    def test_gap(self):
        r = raw(1, 1500)["BTCUSDT"]
        p = L.panel({"BTCUSDT": np.delete(r, np.r_[600:605], 0)})
        self.assertEqual(p["c"].shape[1], 1)
        self.assertEqual(p["c"][602, 0], p["c"][599, 0])
        self.assertEqual(L.panel({"BTCUSDT": np.delete(r, np.r_[700:740], 0)})["c"].shape[1], 2)


class Walk(unittest.TestCase):
    def go(self, bar, col, xb, bits=None, need=0):
        n = len(bar)
        st = np.zeros((1, 3, 4))
        L.walk(np.arange(n), np.array([need]), np.zeros(n, np.int64) if bits is None else np.array(bits), np.array(bar), np.array(col), np.array(bar) // 6,
               np.zeros(n, np.int64), np.arange(n) % 2, np.array(xb)[:, None], np.full((n, 1), .1), np.ones((n, 1), bool), 4, 2, st)
        return st[0, 0]

    def test_cap_and_position(self):
        self.assertEqual(self.go([0, 0, 0, 7], [0, 1, 2, 3], [9, 9, 9, 9])[0], 3)          # two a day, in the given order
        self.assertEqual(self.go([0, 7, 13], [0, 0, 0], [9, 20, 20])[0], 2)                # one position a coin
        self.assertEqual(self.go([0, 7, 13], [0, 1, 2], [9, 9, 9], bits=[1, 3, 2], need=3)[0], 1)


class Check(unittest.TestCase):
    def test_picks_match_walk_and_control_leaves_the_coin_out(self):
        E, cat = L.events(PAN), [c for c in L.catalogue() if c[0] == "DON5" and not c[1]]
        E["win"][:] = 0
        S = PAN["c"].shape[1]
        st = np.zeros((7, 3, 4))
        L.walk(E["F"]["DON5"], np.zeros(1, np.int64), E["bits"], E["J"], E["C"], E["day"], E["win"], E["mon"], E["xb"], E["net"], E["good"], S, int(E["mon"].max()) + 1, st)
        i = L.picks(E, cat[1], np.ones(len(E["J"]), bool))
        self.assertEqual(len(i), st[1, 0, 0])
        self.assertAlmostEqual(E["net"][i, 1].mean(), st[1, 0, 1])
        self.assertAlmostEqual(L.month_t(E["net"][i, 1], E["mon"][i]), st[1, 0, 2], places=6)
        may = np.zeros(PAN["c"].shape, bool)
        k = E["C"][i[-30]]
        may[:, [k, (k + 1) % S]] = True
        m = L.same_moment(PAN, BASE, E, i[-30:-29], 1, may)
        a, g = seg((k + 1) % S)
        e, x = E["J"][i[-30]] + 1 - a, g["c"][E["J"][i[-30]] + 1 - a:]
        dd = np.log(np.maximum.accumulate(np.r_[g["o"][e], x])[1:] / x) > 3 * g["sd"][e - 1]
        j = e + int(np.argmax(dd))
        want = (g["o"][j + 1] if dd[:-1].any() else g["c"][-1]) / g["o"][e] * P.KEEP - 1
        self.assertAlmostEqual(m[0, 0], want)


    def test_check_leaves_seen_coins_out(self):
        E, seen = L.events(PAN), set(PAN["sym"][:12])
        old, L.FLOOR = L.FLOOR, 0.
        try:
            r = L.check(PAN, E, BASE, seen, ("DON5", (), "TR3"))
            self.assertGreater(r["all"]["n"], 20)
            use = np.array([PAN["sym"][s] not in seen for s in E["C"]])
            self.assertTrue(all(E["C"][L.picks(E, ("DON5", (), "TR3"), use)] >= 12))
        finally:
            L.FLOOR = old


class Judge(unittest.TestCase):
    def test_trial(self):
        A = np.zeros((11, 2, 3, 4))
        A[:, :, :, 0] = 200
        A[1:, :, :, 1], A[1:, :, :, 3] = np.linspace(-.01, .01, 10)[:, None, None], np.linspace(.01, .05, 10)[:, None, None]
        A[0, 0, :, 1:] = (.02, 2., .06)
        A[0, 1, :, 1:] = (.02, .5, .06)
        self.assertEqual(L.trial(A, 0, 0).tolist(), [True, False])
        A[0, 0, :, 3] = .02
        self.assertFalse(L.trial(A, 0, 0)[0])


if __name__ == "__main__":
    unittest.main()

"""Tests of docs/specs/features/strict-floor-1228-spec.md."""
import unittest

import numpy as np

import strict_floor as S


class Strict(unittest.TestCase):
    def test_table_keeps_liquid_pairs_only(self):
        D = {k: np.zeros((6, 2), np.float32) for k in ("net", "early")}
        D["stop"] = np.full((6, 2), 5, np.int32)
        O = {"bar": np.array([1, 2]), "coin": np.array([0, 0]), "turn": np.array([2e6, 9e5]), "net": np.array([3., 4.]), "early": np.array([1., 0.]), "stop": np.array([4, 5]), "names": ["A"]}
        V, liquid = S.table(D, O)
        self.assertEqual(V["net"].shape, (6, 3))
        self.assertEqual(liquid.tolist(), [True, False])
        self.assertEqual(float(V["net"][1, 2]), 3.)
        self.assertTrue(np.isnan(V["net"][2, 2]))
        self.assertEqual(V["stop"][:3, 2].tolist(), [-1, 4, -1])

    def test_strict_is_never_looser(self):
        z = np.random.default_rng(1).random((600 * 6, 5))
        a, b = S.floor(z, 1.5), S.floor(z, .75)
        k = np.isfinite(a)
        self.assertEqual(len(a), len(z))
        self.assertTrue(k.any() and (b[k] >= a[k]).all())

    def test_every_condition_is_needed(self):
        ok = {"gain": {"gain": .3, "p": .85, "years": {2024: 1., 2025: 1., 2026: -1.}}, "strict": {"p": .9, "net": .5}}
        fair = [0., .1, .2, .25, .9]
        self.assertTrue(S.passes(ok, fair))
        self.assertFalse(S.passes(ok, [0., .1, .2, .4, .9]))
        self.assertFalse(S.passes({**ok, "strict": {"p": .7, "net": .5}}, fair))
        self.assertFalse(S.passes({**ok, "strict": {"p": .9, "net": -.1}}, fair))
        self.assertFalse(S.passes({**ok, "gain": {**ok["gain"], "p": .79}}, fair))
        self.assertFalse(S.passes({**ok, "gain": {**ok["gain"], "years": {2024: 1., 2025: -1., 2026: -1.}}}, fair))

    def test_one_look_after_the_controls(self):
        self.assertIsNone(S.refuse(False, 5))
        self.assertIn("already", S.refuse(True, 5))
        self.assertIn("fair", S.refuse(False, 4))


if __name__ == "__main__":
    unittest.main()

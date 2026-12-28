"""Tests of docs/specs/features/all-spot-coins-1228-spec.md section 2."""
import unittest

import trend_all_coins as A


class Groups(unittest.TestCase):
    def test_every_turnover_is_in_exactly_one_group(self):
        for v in (0., 5e4, 1e5, 5e5, 1e6, 7e8):
            self.assertEqual(sum(lo <= v < hi for lo, hi in A.GROUPS.values()), 1, v)

    def test_every_condition_is_needed(self):
        ok = {"p": .85, "net": .5, "years": {y: [1, 0, 1 if y < 2024 else -1] for y in range(2020, 2027)}}
        self.assertTrue(A.admitted(ok))
        self.assertFalse(A.admitted({**ok, "p": .79}))
        self.assertFalse(A.admitted({**ok, "net": .29}))
        self.assertFalse(A.admitted({**ok, "years": {y: [1, 0, 1 if y < 2023 else -1] for y in range(2020, 2027)}}))


if __name__ == "__main__":
    unittest.main()

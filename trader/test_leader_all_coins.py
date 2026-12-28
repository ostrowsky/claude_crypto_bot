"""Tests of docs/specs/features/all-spot-coins-1228-spec.md section 3."""
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

import leader_all_coins as L


class Messages(unittest.TestCase):
    def test_eight_closed_bars_among_the_first_three(self):
        R = np.zeros((6, 20))
        R[0, 5:] = .10
        self.assertEqual(L.messages(R), [(12, 0)])
        R[0, 9] = .01
        self.assertEqual(L.messages(R), [(17, 0)])

    def test_three_a_day_and_a_missing_candle_is_not_a_leader(self):
        R = np.full((6, 20), .2)
        R[5] = np.nan
        self.assertEqual(len(L.messages(R)), 3)
        self.assertNotIn(5, [i for _, i in L.messages(R)])


class Import(unittest.TestCase):
    def test_script_finds_its_neighbours_with_the_embedded_python(self):
        f = Path(__file__).resolve().parent / "trend_all_coins.py"
        r = subprocess.run([sys.executable, "-c", f"import runpy; runpy.run_path(r'{f}', run_name='x')"], capture_output=True, text=True, cwd=str(f.parent.parent))
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()

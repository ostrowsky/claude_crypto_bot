"""RSI-divergence hold on fresh data (weak-exits-fresh-1209-spec.md)."""
import unittest
from pathlib import Path

import _backtest_weak_exits_fresh as F

ROOT = Path(__file__).resolve().parent.parent


class TestFresh(unittest.TestCase):
    def test_rule_is_the_fixed_one(self):
        self.assertEqual(F.RULE, ("rsi_divergence", 0.5))
        self.assertTrue(F.selected({"cat": "rsi_divergence", "profit": 0.5}))
        self.assertFalse(F.selected({"cat": "rsi_divergence", "profit": 0.49}))
        self.assertFalse(F.selected({"cat": "ema_weakness", "profit": 2.0}))
        self.assertFalse(F.selected(None))

    def test_fresh_slice_starts_after_the_split_result(self):
        self.assertEqual(F.FRESH_FROM, "2026-10-06")
        self.assertTrue(F.in_fresh("2026-10-06"))
        self.assertFalse(F.in_fresh("2026-10-05"))

    def test_projection(self):
        self.assertEqual(F.projected_days(3, 47, 40), (40 - 3) / (3 / 47))
        self.assertIsNone(F.projected_days(0, 47, 40))
        self.assertEqual(F.projected_days(50, 47, 40), 0.0)

    def test_documented(self):
        self.assertIn("weak-exits-fresh-1209",
                      (ROOT / "docs/specs/features/weak-exits-fresh-1209-spec.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

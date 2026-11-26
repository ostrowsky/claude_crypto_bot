"""Forced exits carry their real reason; bull-day guard threshold wired (forced-exit-label-1126-spec.md).
Written from the spec before the code."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIL_WORDS = ("atr", "трейл", "trail")


def config_literal(name):
    """The value written in config.py (other test modules patch config at import)."""
    tree = ast.parse((HERE / "config.py").read_text(encoding="utf-8"))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name) and t.id == name:
                return ast.literal_eval(node.value)
    raise KeyError(name)


class _Flag:
    def __init__(self, **kv):
        self.kv, self.old = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = getattr(config, k, None)
            setattr(config, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(config, k, v)


def pos(stop=1.001):
    return SimpleNamespace(trail_stop=stop, forced_exit_kind="", forced_exit_stop=0.0, forced_exit_detail="")


class TestForcedExit(unittest.TestCase):
    def test_flag_in_config(self):
        self.assertIs(config_literal("FORCED_EXIT_LABEL_ENABLED"), True)

    def test_prune_text(self):
        import forced_exit as F
        p = pos()
        F.mark(p, "corr_prune", "corr_cluster_prune: cluster 1 size 6->2, ranker_final=-1.110, pnl=1.89%")
        self.assertEqual((p.forced_exit_kind, p.forced_exit_stop), ("corr_prune", 1.001))
        with _Flag(FORCED_EXIT_LABEL_ENABLED=True):
            tg, lg = F.exit_texts(p)
        self.assertTrue(lg.startswith("corr_guard prune"))
        self.assertIn("6->2", tg)
        for w in TRAIL_WORDS:
            self.assertNotIn(w, tg.lower())
            self.assertNotIn(w, lg.lower())

    def test_rotation_text(self):
        import forced_exit as F
        p = pos()
        F.mark(p, "rotation", "место для SEIUSDT: weak EV -0.55")
        with _Flag(FORCED_EXIT_LABEL_ENABLED=True):
            tg, lg = F.exit_texts(p)
        self.assertTrue(lg.startswith("portfolio rotation"))
        for w in TRAIL_WORDS:
            self.assertNotIn(w, (tg + lg).lower())

    def test_trail_words_in_detail_are_stripped(self):
        import forced_exit as F
        p = pos()
        F.mark(p, "rotation", "weak leg below ATR trail")
        with _Flag(FORCED_EXIT_LABEL_ENABLED=True):
            tg, lg = F.exit_texts(p)
        for w in TRAIL_WORDS:
            self.assertNotIn(w, (tg + lg).lower())

    def test_telegram_text_is_markdown_safe(self):
        import re
        import forced_exit as F
        for kind, detail in (("corr_prune", "corr_cluster_prune: cluster 1 size 6->2, ranker_final=-1.110"),
                             ("rotation", "evict `X` *now* weak_leg")):
            p = pos()
            F.mark(p, kind, detail)
            with _Flag(FORCED_EXIT_LABEL_ENABLED=True):
                tg, _ = F.exit_texts(p)
            self.assertEqual(tg.count("`") % 2, 0)
            outside = re.sub(r"`[^`]*`", "", tg)
            self.assertNotIn("_", outside)
            self.assertNotIn("*", outside)

    def test_none_when_off_unmarked_or_ratcheted(self):
        import forced_exit as F
        p = pos()
        with _Flag(FORCED_EXIT_LABEL_ENABLED=True):
            self.assertIsNone(F.exit_texts(p))                  # never marked
        F.mark(p, "corr_prune", "x")
        with _Flag(FORCED_EXIT_LABEL_ENABLED=False):
            self.assertIsNone(F.exit_texts(p))                  # flag off -> old ATR text
        p.trail_stop = 1.05                                     # the trail moved above the forced stop
        with _Flag(FORCED_EXIT_LABEL_ENABLED=True):
            self.assertIsNone(F.exit_texts(p))

    def test_unknown_kind_rejected(self):
        import forced_exit as F
        with self.assertRaises(ValueError):
            F.mark(pos(), "something", "x")


class TestWiring(unittest.TestCase):
    src = (HERE / "monitor.py").read_text(encoding="utf-8")

    def test_position_fields_persisted(self):
        for f in ("forced_exit_kind", "forced_exit_stop", "forced_exit_detail"):
            self.assertIn(f + ":", self.src)                    # dataclass field
            self.assertIn('"%s": ' % f, self.src)               # _pos_to_dict
            self.assertIn('d.get("%s"' % f, self.src)           # _pos_from_dict

    def test_monitor_uses_it(self):
        self.assertIn("forced_exit.exit_texts(pos)", self.src)
        self.assertIn('forced_exit.mark(_prune_pos, "corr_prune"', self.src)
        self.assertIn('forced_exit.mark(_weak_pos, "rotation"', self.src)


class TestReaders(unittest.TestCase):
    def test_ex1_classes(self):
        import _backtest_ex1_realized_potential as EX1
        self.assertEqual(EX1.classify_exit_reason("corr_guard prune: corr_cluster_prune: cluster 1 size 6->2"), "corr_prune")
        self.assertEqual(EX1.classify_exit_reason("portfolio rotation: место для SEIUSDT"), "rotation")
        self.assertEqual(EX1.classify_exit_reason("ATR-трейл пробит (стоп 0.0356756)"), "atr_trail")
        self.assertEqual(EX1.classify_exit_reason("время удержания истекло"), "time_max_hold")

    def test_incident_analyst(self):
        import incident_analyst as IA
        self.assertEqual(IA.exit_class("corr_guard prune: cluster 1 size 6->2"), "corr prune")
        self.assertEqual(IA.exit_class("portfolio rotation: место для X"), "portfolio rotation")
        self.assertEqual(IA.exit_class("ATR-трейл пробит (стоп 1)"), "ATR trail")


class TestBullThreshold(unittest.TestCase):
    def test_flags_follow_the_bots_bull_flag(self):
        import correlation_guard as CG
        with _Flag(_bull_day_active=True):
            self.assertEqual(CG.get_bull_bear_flags({}), (True, False))
        with _Flag(_bull_day_active=False):
            self.assertEqual(CG.get_bull_bear_flags({}), (False, False))

    def test_live_value_unchanged(self):
        self.assertEqual(config_literal("CORR_GUARD_THRESHOLD_BULL"), config_literal("CORR_GUARD_THRESHOLD"))
        self.assertEqual(config_literal("CORR_GUARD_THRESHOLD"), 0.65)

    def test_documented(self):
        txt = (ROOT / "docs/specs/features/forced-exit-label-1126-spec.md").read_text(encoding="utf-8")
        self.assertIn("forced-exit-label-1126", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)

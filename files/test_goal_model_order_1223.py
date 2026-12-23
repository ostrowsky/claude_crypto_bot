"""The nightly goal model is trained before the long steps (goal-model-order-1223-spec.md, written before the change)."""
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import daily_learning as D  # noqa: E402


class TestOrder(unittest.TestCase):
    def cycle(self, goal=None, **kw):
        calls, seen = [], {}

        def step(name, result=None):
            def f(*a, **k):
                calls.append(name)
                return dict(result or {"status": "ok", "step": name})
            return f

        async def collect(session):
            return {"top20": []}

        def report(c, t, model):
            seen.update(model)
            return "report"

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(sys.modules, {"model_health": mock.MagicMock(), "artifact_freshness": mock.MagicMock(render=lambda x: "")}), \
                mock.patch.multiple(D, collect_today_snapshot=collect, refresh_label_store=lambda: {}, resolve_and_train=lambda t: {},
                                    retrain_top_gainer_model=step("top_gainer"), retrain_ml_signal_model=step("ml_signal"),
                                    retrain_ml_goal_shadow=step("goal", goal), retrain_ml_candidate_ranker=step("ranker"),
                                    refresh_rl_memory=step("rl_memory"), build_progress_report=report,
                                    save_progress=lambda *a: calls.append("saved"), REPORT_DIR=Path(d)):
            asyncio.run(D.run_full_cycle(send_telegram=False, **kw))
        return calls, seen

    def test_goal_model_comes_before_the_long_steps(self):
        self.assertEqual(self.cycle()[0], ["top_gainer", "ml_signal", "goal", "ranker", "rl_memory", "saved"])

    def test_failed_goal_model_stops_nothing_and_is_reported(self):
        calls, seen = self.cycle(goal={"status": "error"})
        self.assertEqual(calls[-3:], ["ranker", "rl_memory", "saved"])
        self.assertEqual(seen["ml_goal_shadow"], {"status": "error"})

    def test_results_keep_their_keys(self):
        seen = self.cycle()[1]
        for key, name in (("ml_signal_model", "ml_signal"), ("ml_goal_shadow", "goal"), ("ml_candidate_ranker", "ranker"), ("rl_memory", "rl_memory")):
            self.assertEqual(seen[key]["step"], name)

    def test_no_retrain_trains_nothing(self):
        self.assertEqual(self.cycle(retrain_model=False)[0], ["saved"])


if __name__ == "__main__":
    unittest.main()

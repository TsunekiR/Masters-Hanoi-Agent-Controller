from pathlib import Path
import unittest

from src.agent import ScriptedAgent
from src.environment import SymbolicEnvironment
from src.experiment import KNOWN_HANOI3_PLAN
from src.ff_planner import reference_state_records
from src.metrics import batch_summary_record, episode_summary_record
from src.pddl_loader import load_task
from src.metrics import reference_progress_record
from src.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]


class ReferenceProgressTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = load_task(ROOT / "pddls/domain/hanoi.pddl", ROOT / "pddls/problem/hanoi-3.pddl")
        self.reference = reference_state_records(self.task, KNOWN_HANOI3_PLAN)

    def summary(self, moves: list[str]) -> dict:
        result = run_episode(SymbolicEnvironment(self.task), ScriptedAgent(moves))
        return episode_summary_record(
            result, self.task, experiment_id="test", run_id="test", condition="test",
            ff_reference_plan=KNOWN_HANOI3_PLAN, ff_reference_states=self.reference,
        )

    def test_detour_reaches_reference_state_and_retreat_keeps_highest(self) -> None:
        summary = self.summary(["[1, 0, 1]", "[1, 1, 2]", "", "bad output", "[1, 2, 0]"])
        self.assertFalse(summary["success"])
        self.assertEqual(summary["ff_reference_state_count"], 7)
        self.assertEqual(summary["furthest_ff_reference_state_reached"], 1)
        self.assertAlmostEqual(summary["normalized_ff_reference_state_progress"], 1 / 7)

    def test_initial_only_and_successful_runs_and_batch_average(self) -> None:
        stopped = self.summary([])
        success = self.summary(list(KNOWN_HANOI3_PLAN))
        self.assertEqual(stopped["furthest_ff_reference_state_reached"], 0)
        self.assertEqual(success["furthest_ff_reference_state_reached"], 7)
        self.assertEqual(success["normalized_ff_reference_state_progress"], 1)
        batch = batch_summary_record([stopped, success], batch_run_id="test")
        self.assertEqual(batch["ff_reference_state_count"], 7)
        self.assertEqual(batch["averages"]["furthest_ff_reference_state_reached"], 3.5)
        self.assertEqual(batch["averages"]["normalized_ff_reference_state_progress"], 0.5)

    def test_missing_reference_is_unknown_and_fact_order_does_not_matter(self) -> None:
        self.assertTrue(all(value is None for value in reference_progress_record([], None).values()))
        state = list(reversed(self.reference[3]["state_after"]))
        progress = reference_progress_record([state], self.reference)
        self.assertEqual(progress["furthest_ff_reference_state_reached"], 3)


if __name__ == "__main__":
    unittest.main()

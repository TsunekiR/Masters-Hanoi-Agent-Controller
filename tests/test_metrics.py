from pathlib import Path
import tempfile
import unittest

from src.agent import ScriptedAgent
from src.environment import SymbolicEnvironment
from src.logging_utils import trajectory_records, write_json, write_jsonl
from src.metrics import episode_summary_record
from src.metrics import (
    episode_metrics,
    load_summary_metrics,
    load_trajectory_metrics,
    summary_metrics,
    trajectory_metrics,
)
from src.pddl_loader import load_task
from src.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


class MetricsTests(unittest.TestCase):
    def test_episode_metrics(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["bad output", "(move d2 d3 peg2)", "(move d1 d2 peg3)"]),
            max_turns=3,
        )

        metrics = episode_metrics(result)

        self.assertFalse(metrics["episode_success"])
        self.assertEqual(metrics["total_turns"], 3)
        self.assertEqual(metrics["executed_actions"], 1)
        self.assertEqual(metrics["invalid_actions"], 1)
        self.assertEqual(metrics["syntax_errors"], 1)
        self.assertEqual(metrics["action_validity_rate"], 0.5)
        self.assertAlmostEqual(metrics["syntax_error_rate"], 1 / 3)
        self.assertEqual(metrics["executed_trajectory_length"], 1)

    def test_summary_and_trajectory_metrics_match_core_counts(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["bad output", "(move d2 d3 peg2)", "(move d1 d2 peg3)"]),
            max_turns=3,
        )
        summary = episode_summary_record(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
        )
        trajectory = trajectory_records(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
        )

        self.assertEqual(summary_metrics(summary)["action_validity_rate"], 0.5)
        self.assertEqual(trajectory_metrics(trajectory)["action_validity_rate"], 0.5)
        self.assertEqual(trajectory_metrics(trajectory)["syntax_errors"], 1)

    def test_loads_metrics_from_saved_files(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(SymbolicEnvironment(task), ScriptedAgent(["(move d1 d2 peg3)"]))
        summary = episode_summary_record(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
        )
        trajectory = trajectory_records(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            summary_path = Path(tmpdir) / "summary.json"
            trajectory_path = Path(tmpdir) / "trajectory.jsonl"
            write_json(summary_path, summary)
            write_jsonl(trajectory_path, trajectory)

            self.assertEqual(load_summary_metrics(summary_path)["executed_actions"], 1)
            self.assertEqual(load_trajectory_metrics(trajectory_path)["executed_actions"], 1)


if __name__ == "__main__":
    unittest.main()

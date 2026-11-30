import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from src.experiment import run_experiments


ROOT = Path(__file__).resolve().parents[1]


class ExperimentExecutionTests(unittest.TestCase):
    def settings(self, output: Path):
        return SimpleNamespace(
            agent="scripted", disks=3, num_runs=2, max_turns=None,
            use_known_hanoi3_plan=True, plan_file=None,
            domain_path=ROOT / "pddls/domain/hanoi.pddl",
            problems_dir=ROOT / "pddls/problem", no_ff_reference=True,
            enforce_ff_plan=False, reveal_ff_correction=False,
            enforce_goal_distance=False, goal_distance_feedback=False,
            model=None, prompt_mode="full_natural_language",
            experiment_id="test", run_id="batch", condition="symbolic_validator",
            trajectory_out=output / "trajectory.jsonl", moves_out=None,
            summary_out=output / "summary.json",
        )

    def test_batch_runs_without_cli_or_console_output_and_persists_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                events = list(run_experiments(self.settings(output)))
            self.assertEqual(console.getvalue(), "")
            self.assertEqual([event["kind"] for event in events], ["run", "run", "batch"])
            self.assertEqual([event["run_id"] for event in events[:2]], ["batch-001", "batch-002"])
            for event in events[:2]:
                self.assertTrue(event["result"].success)
                self.assertEqual(event["result"].total_turns, 7)
                summary = json.loads(event["summary_out"].read_text())
                self.assertEqual(summary, event["summary"])
                self.assertTrue(event["moves_out"].exists())
                self.assertTrue(event["trajectory_out"].exists())
            batch = json.loads(events[-1]["summary_out"].read_text())
            self.assertEqual(batch["success_rate"], 1)
            self.assertEqual(batch["run_ids"], ["batch-001", "batch-002"])

    def test_invalid_conditions_fail_before_creating_output_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            settings = self.settings(output)
            settings.enforce_goal_distance = settings.goal_distance_feedback = True
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                list(run_experiments(settings))
            self.assertEqual(list(output.iterdir()), [])

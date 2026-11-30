import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.action_parser import parse_action
from src.agent import ScriptedAgent
from src.environment import SymbolicEnvironment
from src.metrics import batch_summary_record, episode_summary_record
from src.models import StepError
from src.pddl_loader import load_task
from src.prompts import render_full_natural_language_feedback_prompt
from src.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]


class MoveEnforcementTests(unittest.TestCase):
    def environment(self, **flags):
        return SymbolicEnvironment(load_task(
            ROOT / "pddls/domain/hanoi.pddl", ROOT / "pddls/problem/hanoi-3.pddl",
        ), **flags)

    def move(self, env, text):
        return env.step(parse_action(text, current_state=env.state).key)

    def test_no_undo_rejects_reversal_but_allows_same_disk_to_third_peg(self):
        env = self.environment(enforce_no_undo=True)
        self.assertTrue(self.move(env, "[1, 0, 2]").valid)
        state = env.state
        rejected = self.move(env, "[1, 2, 0]")
        self.assertEqual(rejected.error, StepError.IMMEDIATE_UNDO)
        self.assertEqual(env.state, state)
        self.assertEqual(env.step_count, 1)
        self.assertEqual(rejected.proposed_distance_to_goal, 7)
        self.assertEqual(rejected.distance_to_goal_after, 6)
        self.assertIsNone(rejected.goal_distance_change)
        self.assertTrue(self.move(env, "[1, 2, 1]").valid)

    def test_no_repeat_rejects_both_destinations_until_another_disk_executes(self):
        env = self.environment(enforce_no_repeat_disk=True)
        self.assertTrue(self.move(env, "[1, 0, 2]").valid)
        for text in ("[1, 2, 1]", "[1, 2, 0]", "[1, 2, 1]"):
            self.assertEqual(self.move(env, text).error, StepError.REPEATED_DISK)
        self.assertEqual(env.step_count, 1)
        self.assertTrue(self.move(env, "[2, 0, 1]").valid)
        self.assertTrue(self.move(env, "[1, 2, 1]").valid)

    def test_rejected_and_malformed_attempts_do_not_clear_executed_history(self):
        env = self.environment(enforce_no_undo=True)
        result = run_episode(env, ScriptedAgent([
            "[1, 0, 2]", "bad", "", "[3, 0, 2]", "[1, 2, 0]", "[1, 2, 0]",
        ]), max_turns=6)
        summary = episode_summary_record(result, env.task, experiment_id="test", run_id="test", condition="no-undo")
        self.assertEqual(result.total_turns, 6)
        self.assertEqual(result.executed_actions, 1)
        self.assertEqual(summary["immediate_undo_rejections"], 2)
        self.assertEqual(summary["repeated_disk_rejections"], 0)
        self.assertEqual(summary["invalid_domain_actions"], 1)
        self.assertEqual(summary["syntax_errors"], 1)
        self.assertEqual(summary["empty_responses"], 1)
        self.assertEqual(batch_summary_record([summary], batch_run_id="test")["averages"]["immediate_undo_rejections"], 2)
        self.assertEqual(result.turns[-1].state_before, result.turns[-1].state_after)

    def test_reset_clears_history_and_combined_flags_prioritize_undo(self):
        env = self.environment(enforce_no_undo=True, enforce_no_repeat_disk=True)
        self.move(env, "[1, 0, 2]")
        self.assertEqual(self.move(env, "[1, 2, 0]").error, StepError.IMMEDIATE_UNDO)
        self.assertEqual(self.move(env, "[1, 2, 1]").error, StepError.REPEATED_DISK)
        env.reset()
        self.assertEqual(env.step_count, 0)
        self.assertTrue(self.move(env, "[1, 0, 2]").valid)

    def test_domain_errors_take_precedence_over_history_and_feedback_explains_rejection(self):
        for flag, expected, phrase in (
            ("enforce_no_undo", StepError.IMMEDIATE_UNDO, "undo your last executed move"),
            ("enforce_no_repeat_disk", StepError.REPEATED_DISK, "same disk as your last executed move"),
        ):
            with self.subTest(flag=flag):
                env = self.environment(**{flag: True})
                self.move(env, "[1, 0, 2]")
                self.assertEqual(self.move(env, "[1, 2, 2]").error, StepError.UNKNOWN_ACTION)
                parsed = parse_action("[1, 2, 0]", current_state=env.state)
                rejected = env.step(parsed.key)
                self.assertEqual(rejected.error, expected)
                feedback = render_full_natural_language_feedback_prompt(
                    previous_action_text=parsed.raw_text, parsed_action=parsed, step_result=rejected,
                    current_state=env.state, goal=env.goal_facts,
                )
                self.assertIn(phrase, feedback)
                self.assertIn("state has not changed", feedback)

    def test_default_allows_reversal_and_guards_can_combine_with_distance_feedback(self):
        env = self.environment()
        self.move(env, "[1, 0, 2]")
        self.assertTrue(self.move(env, "[1, 2, 0]").valid)
        env = self.environment(enforce_no_undo=True, goal_distance_feedback=True)
        self.move(env, "[1, 0, 2]")
        self.assertEqual(self.move(env, "[1, 2, 0]").error, StepError.IMMEDIATE_UNDO)
        self.assertTrue(self.move(env, "[2, 0, 1]").goal_distance_feedback)

    def test_random_cli_flags_are_recorded_and_rejections_are_separate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for flag, field, error in (
                ("--enforce-no-undo", "immediate_undo_rejections", "IMMEDIATE_UNDO"),
                ("--enforce-no-repeat-disk", "repeated_disk_rejections", "REPEATED_DISK"),
            ):
                with self.subTest(flag=flag):
                    output = Path(tmpdir) / field
                    output.mkdir()
                    completed = subprocess.run([
                        sys.executable, "-m", "src.experiment_cli", "--agent", "random", "--seed", "42",
                        "--num-runs", "2", "--max-turns", "60", "--no-ff-reference", flag,
                        "--trajectory-out", str(output / "trajectory.jsonl"),
                        "--summary-out", str(output / "summary.json"),
                    ], cwd=ROOT, capture_output=True, text=True)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    key = flag.removeprefix("--").replace("-", "_")
                    batch = json.loads((output / "summary-batch.json").read_text())
                    self.assertTrue(batch[key])
                    self.assertTrue(batch["model_config"][key])
                    self.assertGreater(batch["averages"][field], 0)
                    for number in (1, 2):
                        summary = json.loads((output / f"summary-{number}.json").read_text())
                        rows = [json.loads(line) for line in (output / f"trajectory-{number}.jsonl").read_text().splitlines()]
                        moves = [json.loads(line) for line in (output / f"trajectory-{number}-moves.jsonl").read_text().splitlines()]
                        self.assertTrue(summary[key])
                        self.assertEqual(summary["invalid_domain_actions"], 0)
                        self.assertEqual(summary[field], sum(row["error_type"] == error for row in rows))
                        self.assertEqual([r["error_type"] for r in moves], [r["error_type"] for r in rows])
                        for row in rows:
                            if row["error_type"] == error:
                                self.assertFalse(row["action_valid"])
                                self.assertEqual(row["board_before"], row["board_after"])

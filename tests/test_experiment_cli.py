import sys
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from src.experiment import (
    _default_max_turns,
    _default_summary_out,
    _default_trajectory_out,
    _numbered_path,
    _run_id_for_index,
)
from src.experiment_cli import _display_text, _print_provider_debug
from src.models import EpisodeResult, TerminationReason, TurnRecord

FF_HANOI3_OUTPUT = """
ff: found legal plan as follows

step    0: MOVE D1 D2 PEG3
        1: MOVE D2 D3 PEG2
        2: MOVE D1 PEG3 D2
        3: MOVE D3 PEG1 PEG3
        4: MOVE D1 D2 PEG1
        5: MOVE D2 PEG2 D3
        6: MOVE D1 PEG1 D2
"""


class ExperimentCLITests(unittest.TestCase):
    def test_cli_displays_guidance_and_logs_distance_without_distance_assistance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            completed = subprocess.run([
                sys.executable, "-m", "src.experiment_cli",
                "--use-known-hanoi3-plan", "--no-ff-reference", "--max-turns", "1",
                "--prompt-mode", "natural_language_guidance", "--show", "feedback",
                "--trajectory-out", str(root / "trajectory.jsonl"),
                "--summary-out", str(root / "summary.json"),
            ], text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            initial, feedback = completed.stdout.split("ENVIRONMENT FEEDBACK AFTER TURN 0:")
            for prompt in (initial, feedback):
                self.assertIn("For 3 disks, disk 1 cycles left:", prompt)
                self.assertNotIn("Next move number", prompt)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["initial_distance_to_goal"], 7)
            self.assertEqual(summary["final_distance_to_goal"], 6)
            self.assertFalse(summary["enforce_goal_distance"])
            self.assertFalse(summary["goal_distance_feedback"])

    def test_cli_displays_natural_language_algorithm_in_initial_and_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            completed = subprocess.run([
                sys.executable, "-m", "src.experiment_cli",
                "--use-known-hanoi3-plan", "--no-ff-reference", "--max-turns", "1",
                "--prompt-mode", "natural_language_algorithm", "--show", "feedback",
                "--trajectory-out", str(root / "trajectory.jsonl"),
                "--summary-out", str(root / "summary.json"),
            ], text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            initial, feedback = completed.stdout.split("ENVIRONMENT FEEDBACK AFTER TURN 0:")
            self.assertIn("Next move number: 1 (odd).", initial)
            self.assertIn("Next move number: 2 (even).", feedback)
            self.assertIn("0 -> 2 -> 1 -> 0", initial)
            self.assertIn("0 -> 2 -> 1 -> 0", feedback)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["initial_distance_to_goal"], 7)
            self.assertEqual(summary["final_distance_to_goal"], 6)
            self.assertIsNone(summary["success_at_turn_budgets"]["1x"]["success"])
            trajectory = [json.loads(line) for line in (root / "trajectory.jsonl").read_text().splitlines()]
            self.assertEqual(trajectory[0]["next_solution_move_number"], 2)

    def test_distance_feedback_cli_executes_farther_moves_and_records_condition(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plan = root / "plan.txt"
            plan.write_text("[1, 0, 2]\n[1, 2, 0]\n[1, 0, 1]\n", encoding="utf-8")
            completed = subprocess.run([
                sys.executable, "-m", "src.experiment_cli",
                "--plan-file", str(plan), "--no-ff-reference", "--goal-distance-feedback",
                "--num-runs", "2", "--max-turns", "3", "--show", "both",
                "--trajectory-out", str(root / "trajectory.jsonl"),
                "--summary-out", str(root / "summary.json"),
            ], text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            for text in ("closer to the goal", "farther from the goal", "kept the distance to the goal unchanged"):
                self.assertIn(text, completed.stdout)
            summary = json.loads((root / "summary-1.json").read_text())
            self.assertTrue(summary["goal_distance_feedback"])
            self.assertFalse(summary["enforce_goal_distance"])
            self.assertTrue(summary["model_config"]["goal_distance_feedback"])
            self.assertEqual(summary["executed_actions"], 3)
            self.assertEqual(summary["invalid_actions"], 0)
            self.assertEqual(summary["distance_increasing_moves"], 1)
            batch = json.loads((root / "summary-batch.json").read_text())
            self.assertTrue(batch["goal_distance_feedback"])
            self.assertEqual(batch["averages"]["distance_increasing_moves"], 1)

    def test_goal_distance_condition_writes_logs_and_batch_metrics_without_ff(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plan = root / "plan.txt"
            plan.write_text("[1, 0, 1]\n[1, 1, 0]\n[1, 0, 2]\n[1, 2, 0]\n", encoding="utf-8")
            completed = subprocess.run([
                sys.executable, "-m", "src.experiment_cli",
                "--plan-file", str(plan), "--no-ff-reference", "--enforce-goal-distance",
                "--num-runs", "2", "--max-turns", "4", "--show", "both",
                "--trajectory-out", str(root / "trajectory.jsonl"),
                "--summary-out", str(root / "summary.json"),
            ], text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("rejected because it would move the board farther from the solution", completed.stdout)
            summary = json.loads((root / "summary-1.json").read_text())
            self.assertTrue(summary["enforce_goal_distance"])
            self.assertTrue(summary["model_config"]["enforce_goal_distance"])
            self.assertEqual(summary["distance_increase_rejections"], 1)
            self.assertEqual(summary["equal_distance_moves"], 2)
            self.assertEqual(summary["final_distance_to_goal"], 6)
            self.assertEqual(summary["invalid_domain_actions"], 0)
            moves = [json.loads(line) for line in (root / "trajectory-1-moves.jsonl").read_text().splitlines()]
            self.assertEqual(moves[-1]["error_type"], "DISTANCE_INCREASE")
            self.assertEqual(moves[-1]["distance_to_goal_before"], moves[-1]["distance_to_goal_after"])
            batch = json.loads((root / "summary-batch.json").read_text())
            self.assertTrue(batch["enforce_goal_distance"])
            self.assertEqual(batch["averages"]["distance_increase_rejections"], 1)

    def test_cli_rejects_combined_distance_and_ff_enforcement(self) -> None:
        completed = subprocess.run([
            sys.executable, "-m", "src.experiment_cli",
            "--enforce-goal-distance", "--enforce-ff-plan",
        ], text=True, capture_output=True, check=False)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("cannot be combined", completed.stderr)

    def test_cli_can_display_each_feedback_tip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for mode, tip in (
                ("avoid_repeat_disk", "Avoid moving the same disk"),
                ("disk1_cycle", "one peg to the left"),
            ):
                with self.subTest(mode=mode):
                    completed = subprocess.run([
                        sys.executable, "-m", "src.experiment_cli",
                        "--use-known-hanoi3-plan", "--no-ff-reference", "--max-turns", "1",
                        "--feedback-mode", mode, "--show", "feedback",
                        "--trajectory-out", str(Path(tmpdir) / f"{mode}.jsonl"),
                        "--summary-out", str(Path(tmpdir) / f"{mode}.json"),
                    ], text=True, capture_output=True, check=False)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    initial, feedback = completed.stdout.split("ENVIRONMENT FEEDBACK AFTER TURN 0:")
                    self.assertNotIn("Tip:", initial)
                    self.assertIn(tip, feedback)

    def test_display_text_makes_empty_outputs_visible(self) -> None:
        self.assertEqual(_display_text(""), "<EMPTY RESPONSE>")
        self.assertEqual(_display_text(None), "<NO RESPONSE>")
        self.assertEqual(_display_text("(move d1 d2 peg3)"), "(move d1 d2 peg3)")

    def test_default_max_turns_is_four_times_hanoi_optimal_length(self) -> None:
        self.assertEqual(_default_max_turns(3), 28)
        self.assertEqual(_default_max_turns(4), 60)
        self.assertEqual(_default_max_turns(5), 124)

    def test_default_log_paths_are_based_on_run_id(self) -> None:
        self.assertEqual(_default_trajectory_out("run-a"), Path("results/runs/run-a.jsonl"))
        self.assertEqual(_default_summary_out("run-a"), Path("results/summaries/run-a.json"))

    def test_batch_run_ids_and_numbered_paths(self) -> None:
        self.assertEqual(_run_id_for_index("run-a", 0, 1), "run-a")
        self.assertEqual(_run_id_for_index("run-a", 0, 3), "run-a-001")
        self.assertEqual(_run_id_for_index("run-a", 2, 3), "run-a-003")
        self.assertEqual(_run_id_for_index("run-a", 42, 50), "run-a-043")
        self.assertEqual(_numbered_path(Path("results/runs/custom.jsonl"), 2), Path("results/runs/custom-2.jsonl"))

    def test_cli_writes_logs_for_known_hanoi3_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trajectory_path = Path(tmpdir) / "runs" / "trajectory.jsonl"
            moves_path = Path(tmpdir) / "runs" / "trajectory-moves.jsonl"
            summary_path = Path(tmpdir) / "summaries" / "summary.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--use-known-hanoi3-plan",
                    "--trajectory-out",
                    str(trajectory_path),
                    "--summary-out",
                    str(summary_path),
                    "--run-id",
                    "test-run",
                    "--max-output-tokens",
                    "32",
                    "--no-ff-reference",
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("SUCCESS: True", completed.stdout)
            self.assertIn(f"MOVES LOG: {moves_path}", completed.stdout)
            trajectory = [
                json.loads(line)
                for line in trajectory_path.read_text(encoding="utf-8").splitlines()
            ]
            moves = [
                json.loads(line)
                for line in moves_path.read_text(encoding="utf-8").splitlines()
            ]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(len(trajectory), 7)
            self.assertEqual(len(moves), 7)
            self.assertEqual(
                moves[0],
                {
                    "action_valid": True,
                    "error_type": "NONE",
                    "ff_expected_action": None,
                    "ff_expected_move": None,
                    "move": "(move d1 d2 peg3)",
                    "board_before": "peg1: 3 bottom, 2, 1 top\npeg2: empty\npeg3: empty",
                    "board_after": "peg1: 3 bottom, 2 top\npeg2: empty\npeg3: 1 bottom/top",
                    "parsed_action": "(move d1 d2 peg3)",
                    "syntax_valid": True,
                    "turn_index": 0,
                    "distance_to_goal_before": 7,
                    "proposed_distance_to_goal": 6,
                    "distance_to_goal_after": 6,
                    "goal_distance_change": "CLOSER",
                    "next_solution_move_number": 2,
                },
            )
            self.assertEqual(trajectory[-1]["termination_reason"], "GOAL_REACHED")
            self.assertTrue(trajectory[-1]["goal_reached"])
            self.assertEqual(trajectory[0]["problem"], "hanoi-3")
            self.assertTrue(summary["success"])
            self.assertEqual(summary["executed_actions"], 7)
            self.assertEqual(summary["run_id"], "test-run")
            self.assertEqual(summary["model_config"], {})

    def test_cli_uses_run_id_for_default_log_paths(self) -> None:
        run_id = "test-default-paths"
        trajectory_path = Path("results") / "runs" / f"{run_id}.jsonl"
        moves_path = Path("results") / "runs" / f"{run_id}-moves.jsonl"
        summary_path = Path("results") / "summaries" / f"{run_id}.json"
        for path in (trajectory_path, moves_path, summary_path):
            path.unlink(missing_ok=True)

        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--use-known-hanoi3-plan",
                    "--run-id",
                    run_id,
                    "--no-ff-reference",
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn(f"TRAJECTORY LOG: results/runs/{run_id}.jsonl", completed.stdout)
            self.assertIn(f"MOVES LOG: results/runs/{run_id}-moves.jsonl", completed.stdout)
            self.assertIn(f"SUMMARY LOG: results/summaries/{run_id}.json", completed.stdout)
            self.assertTrue(trajectory_path.exists())
            self.assertTrue(moves_path.exists())
            self.assertTrue(summary_path.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["run_id"], run_id)
        finally:
            for path in (trajectory_path, moves_path, summary_path):
                path.unlink(missing_ok=True)

    def test_cli_can_run_multiple_numbered_runs_with_separate_default_logs(self) -> None:
        base_run_id = "test-batch"
        paths = []
        for index in ("001", "002"):
            paths.extend(
                [
                    Path("results") / "runs" / f"{base_run_id}-{index}.jsonl",
                    Path("results") / "runs" / f"{base_run_id}-{index}-moves.jsonl",
                    Path("results") / "summaries" / f"{base_run_id}-{index}.json",
                ]
            )
        batch_summary_path = Path("results") / "summaries" / f"{base_run_id}-batch.json"
        paths.append(batch_summary_path)
        for path in paths:
            path.unlink(missing_ok=True)

        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--use-known-hanoi3-plan",
                    "--run-id",
                    base_run_id,
                    "--num-runs",
                    "2",
                    "--no-ff-reference",
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("RUN ID: test-batch-001", completed.stdout)
            self.assertIn("RUN ID: test-batch-002", completed.stdout)
            self.assertIn("TRAJECTORY LOG: results/runs/test-batch-001.jsonl", completed.stdout)
            self.assertIn("TRAJECTORY LOG: results/runs/test-batch-002.jsonl", completed.stdout)
            self.assertIn("BATCH SUMMARY LOG: results/summaries/test-batch-batch.json", completed.stdout)

            for index in ("001", "002"):
                trajectory_path = Path("results") / "runs" / f"{base_run_id}-{index}.jsonl"
                moves_path = Path("results") / "runs" / f"{base_run_id}-{index}-moves.jsonl"
                summary_path = Path("results") / "summaries" / f"{base_run_id}-{index}.json"
                self.assertTrue(trajectory_path.exists())
                self.assertTrue(moves_path.exists())
                self.assertTrue(summary_path.exists())
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                self.assertEqual(summary["run_id"], f"{base_run_id}-{index}")
                self.assertTrue(summary["success"])
            self.assertTrue(batch_summary_path.exists())
            batch_summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
            self.assertEqual(batch_summary["batch_run_id"], base_run_id)
            self.assertEqual(batch_summary["run_ids"], ["test-batch-001", "test-batch-002"])
            self.assertEqual(batch_summary["num_runs"], 2)
            self.assertEqual(batch_summary["successful_runs"], 2)
            self.assertEqual(batch_summary["success_rate"], 1.0)
            self.assertEqual(batch_summary["averages"]["total_turns"], 7)
            self.assertEqual(batch_summary["averages"]["executed_actions"], 7)
        finally:
            for path in paths:
                path.unlink(missing_ok=True)

    def test_cli_rejects_non_positive_num_runs(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.experiment_cli",
                "--disks",
                "3",
                "--use-known-hanoi3-plan",
                "--num-runs",
                "0",
                "--no-ff-reference",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("--num-runs must be at least 1", completed.stderr)

    def test_cli_generates_missing_ff_reference_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            ff_bin = tmpdir_path / "ff"
            reference_dir = tmpdir_path / "reference"
            trajectory_path = tmpdir_path / "runs" / "trajectory.jsonl"
            summary_path = tmpdir_path / "summaries" / "summary.json"
            ff_bin.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                f"{FF_HANOI3_OUTPUT}"
                "EOF\n",
                encoding="utf-8",
            )
            ff_bin.chmod(0o755)

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--use-known-hanoi3-plan",
                    "--ff-bin",
                    str(ff_bin),
                    "--reference-dir",
                    str(reference_dir),
                    "--trajectory-out",
                    str(trajectory_path),
                    "--summary-out",
                    str(summary_path),
                    "--run-id",
                    "test-run",
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue((reference_dir / "ff-hanoi-3.plan").exists())
            self.assertTrue((reference_dir / "ff-hanoi-3.raw.txt").exists())
            self.assertTrue((reference_dir / "ff-hanoi-3.json").exists())
            trajectory = [
                json.loads(line)
                for line in trajectory_path.read_text(encoding="utf-8").splitlines()
            ]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(trajectory[0]["ff_reference_plan_length"], 7)
            self.assertTrue(all("matches_ff_next_action" not in record for record in trajectory))
            self.assertTrue(all("normalized_trajectory_position" not in record for record in trajectory))
            self.assertEqual(summary["ff_reference_plan_length"], 7)
            self.assertEqual(summary["ff_reference_state_count"], 7)
            self.assertEqual(summary["furthest_ff_reference_state_reached"], 7)
            self.assertEqual(summary["normalized_ff_reference_state_progress"], 1.0)
            self.assertEqual(summary["trajectory_reference_plan_efficiency_ratio"], 1)

    def test_cli_can_enforce_hidden_ff_reference_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            ff_bin = tmpdir_path / "ff"
            reference_dir = tmpdir_path / "reference"
            plan_path = tmpdir_path / "plan.txt"
            trajectory_path = tmpdir_path / "trajectory.jsonl"
            moves_path = tmpdir_path / "trajectory-moves.jsonl"
            summary_path = tmpdir_path / "summary.json"
            ff_bin.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                f"{FF_HANOI3_OUTPUT}"
                "EOF\n",
                encoding="utf-8",
            )
            ff_bin.chmod(0o755)
            plan_path.write_text("(move d1 d2 peg2)\n", encoding="utf-8")

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--plan-file",
                    str(plan_path),
                    "--max-turns",
                    "1",
                    "--ff-bin",
                    str(ff_bin),
                    "--reference-dir",
                    str(reference_dir),
                    "--enforce-ff-plan",
                    "--trajectory-out",
                    str(trajectory_path),
                    "--summary-out",
                    str(summary_path),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(moves_path.exists())
            trajectory = [
                json.loads(line)
                for line in trajectory_path.read_text(encoding="utf-8").splitlines()
            ]
            moves = [
                json.loads(line)
                for line in moves_path.read_text(encoding="utf-8").splitlines()
            ]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(trajectory[0]["error_type"], "FF_PLAN_MISMATCH")
            self.assertFalse(trajectory[0]["action_valid"])
            self.assertFalse(trajectory[0]["matches_ff_next_action"])
            self.assertIsNone(trajectory[0]["ff_expected_action"])
            self.assertIsNone(trajectory[0]["ff_expected_move"])
            self.assertEqual(moves[0]["error_type"], "FF_PLAN_MISMATCH")
            self.assertIsNone(moves[0]["ff_expected_action"])
            self.assertIsNone(moves[0]["ff_expected_move"])
            self.assertEqual(summary["executed_actions"], 0)
            self.assertEqual(summary["invalid_actions"], 1)

    def test_cli_can_reveal_ff_correction_when_enforced_move_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            ff_bin = tmpdir_path / "ff"
            reference_dir = tmpdir_path / "reference"
            plan_path = tmpdir_path / "plan.txt"
            trajectory_path = tmpdir_path / "trajectory.jsonl"
            moves_path = tmpdir_path / "trajectory-moves.jsonl"
            summary_path = tmpdir_path / "summary.json"
            ff_bin.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                f"{FF_HANOI3_OUTPUT}"
                "EOF\n",
                encoding="utf-8",
            )
            ff_bin.chmod(0o755)
            plan_path.write_text("(move d1 d2 peg2)\n", encoding="utf-8")

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--plan-file",
                    str(plan_path),
                    "--max-turns",
                    "1",
                    "--ff-bin",
                    str(ff_bin),
                    "--reference-dir",
                    str(reference_dir),
                    "--enforce-ff-plan",
                    "--reveal-ff-correction",
                    "--trajectory-out",
                    str(trajectory_path),
                    "--summary-out",
                    str(summary_path),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            trajectory = [
                json.loads(line)
                for line in trajectory_path.read_text(encoding="utf-8").splitlines()
            ]
            moves = [
                json.loads(line)
                for line in moves_path.read_text(encoding="utf-8").splitlines()
            ]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(trajectory[0]["error_type"], "FF_PLAN_MISMATCH")
            self.assertEqual(trajectory[0]["ff_expected_action"], "(move d1 d2 peg3)")
            self.assertEqual(trajectory[0]["ff_expected_move"], "[1, 0, 2]")
            self.assertEqual(moves[0]["ff_expected_action"], "(move d1 d2 peg3)")
            self.assertEqual(moves[0]["ff_expected_move"], "[1, 0, 2]")
            self.assertEqual(summary["invalid_actions"], 1)

    def test_cli_rejects_ff_enforcement_without_reference_plan(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.experiment_cli",
                "--disks",
                "3",
                "--use-known-hanoi3-plan",
                "--no-ff-reference",
                "--enforce-ff-plan",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("--enforce-ff-plan requires an FF reference plan", completed.stderr)

    def test_cli_rejects_ff_correction_without_enforcement(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.experiment_cli",
                "--disks",
                "3",
                "--use-known-hanoi3-plan",
                "--reveal-ff-correction",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("--reveal-ff-correction requires --enforce-ff-plan", completed.stderr)

    def test_openai_cli_help_includes_reasoning_effort(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.experiment_cli",
                "--help",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--reasoning-effort", completed.stdout)
        self.assertIn("--show", completed.stdout)
        self.assertIn("--debug-openai", completed.stdout)
        self.assertIn("--enforce-ff-plan", completed.stdout)
        self.assertIn("--reveal-ff-correction", completed.stdout)
        self.assertIn("--num-runs", completed.stdout)
        self.assertIn("--prompt-mode", completed.stdout)

    def test_provider_debug_prints_metadata(self) -> None:
        turn = TurnRecord(
            turn_index=0,
            raw_response="",
            parsed_action=None,
            step_result=None,
            state_before=frozenset(),
            state_after=frozenset(),
            goal_reached=False,
            provider_metadata={"provider": "openai", "status": "incomplete"},
        )
        result = EpisodeResult(
            success=False,
            termination_reason=TerminationReason.MAX_TURNS_REACHED,
            turns=(turn,),
            total_turns=1,
            executed_actions=0,
            invalid_actions=0,
            syntax_errors=1,
        )
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stream:
            import contextlib

            with contextlib.redirect_stdout(stream):
                _print_provider_debug(result)
            stream.seek(0)
            output = stream.read()

        self.assertIn("PROVIDER DEBUG TURN 0:", output)
        self.assertIn('"status": "incomplete"', output)

    def test_cli_writes_logs_for_plan_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            plan_path = tmpdir_path / "plan.txt"
            trajectory_path = tmpdir_path / "trajectory.jsonl"
            moves_path = tmpdir_path / "moves.jsonl"
            summary_path = tmpdir_path / "summary.json"
            plan_path.write_text(
                "# comments are ignored\n"
                "bad output\n"
                "(move d1 d2 peg3)\n",
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    "src/experiment_cli.py",
                    "--disks",
                    "3",
                    "--plan-file",
                    str(plan_path),
                    "--max-turns",
                    "2",
                    "--no-ff-reference",
                    "--trajectory-out",
                    str(trajectory_path),
                    "--moves-out",
                    str(moves_path),
                    "--summary-out",
                    str(summary_path),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            trajectory = [
                json.loads(line)
                for line in trajectory_path.read_text(encoding="utf-8").splitlines()
            ]
            moves = [
                json.loads(line)
                for line in moves_path.read_text(encoding="utf-8").splitlines()
            ]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(trajectory[0]["error_type"], "SYNTAX_ERROR")
            self.assertEqual(moves[0]["move"], "bad output")
            self.assertFalse(moves[0]["syntax_valid"])
            self.assertFalse(moves[0]["action_valid"])
            self.assertEqual(moves[1]["parsed_action"], "(move d1 d2 peg3)")
            self.assertTrue(moves[1]["action_valid"])
            self.assertEqual(summary["syntax_errors"], 1)
            self.assertEqual(summary["executed_actions"], 1)

    def test_cli_defaults_max_turns_to_four_times_optimal_length(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            plan_path = tmpdir_path / "plan.txt"
            trajectory_path = tmpdir_path / "trajectory.jsonl"
            summary_path = tmpdir_path / "summary.json"
            plan_path.write_text("\n".join(["bad output"] * 40), encoding="utf-8")

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--plan-file",
                    str(plan_path),
                    "--no-ff-reference",
                    "--trajectory-out",
                    str(trajectory_path),
                    "--summary-out",
                    str(summary_path),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("MAX TURNS: 28", completed.stdout)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            trajectory = [
                json.loads(line)
                for line in trajectory_path.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(summary["termination_reason"], "MAX_TURNS_REACHED")
            self.assertEqual(summary["total_turns"], 28)
            self.assertEqual(len(trajectory), 28)

    def test_cli_explicit_max_turns_overrides_default_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            plan_path = tmpdir_path / "plan.txt"
            summary_path = tmpdir_path / "summary.json"
            plan_path.write_text("\n".join(["bad output"] * 40), encoding="utf-8")

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--plan-file",
                    str(plan_path),
                    "--max-turns",
                    "5",
                    "--no-ff-reference",
                    "--trajectory-out",
                    str(tmpdir_path / "trajectory.jsonl"),
                    "--summary-out",
                    str(summary_path),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("MAX TURNS: 5", completed.stdout)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["total_turns"], 5)

    def test_cli_can_show_agent_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--use-known-hanoi3-plan",
                    "--max-turns",
                    "1",
                    "--no-ff-reference",
                    "--show",
                    "agent-output",
                    "--trajectory-out",
                    str(Path(tmpdir) / "trajectory.jsonl"),
                    "--summary-out",
                    str(Path(tmpdir) / "summary.json"),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("AGENT OUTPUT TURN 0:", completed.stdout)
            self.assertIn("(move d1 d2 peg3)", completed.stdout)
            self.assertNotIn("ENVIRONMENT FEEDBACK AFTER TURN", completed.stdout)
            self.assertNotIn("INITIAL PROMPT:", completed.stdout)

    def test_cli_can_show_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--use-known-hanoi3-plan",
                    "--max-turns",
                    "1",
                    "--no-ff-reference",
                    "--show",
                    "feedback",
                    "--trajectory-out",
                    str(Path(tmpdir) / "trajectory.jsonl"),
                    "--summary-out",
                    str(Path(tmpdir) / "summary.json"),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("INITIAL PROMPT:", completed.stdout)
            self.assertIn("Current configuration:", completed.stdout)
            self.assertIn("[disk id, from peg, to peg]", completed.stdout)
            self.assertIn("ENVIRONMENT FEEDBACK AFTER TURN 0:", completed.stdout)
            self.assertIn("Result: VALID", completed.stdout)
            self.assertIn("Current configuration:", completed.stdout)
            self.assertNotIn("AGENT OUTPUT TURN", completed.stdout)

    def test_cli_can_show_both_agent_output_and_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--use-known-hanoi3-plan",
                    "--max-turns",
                    "1",
                    "--no-ff-reference",
                    "--show",
                    "both",
                    "--trajectory-out",
                    str(Path(tmpdir) / "trajectory.jsonl"),
                    "--summary-out",
                    str(Path(tmpdir) / "summary.json"),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("INITIAL PROMPT:", completed.stdout)
            self.assertIn("AGENT OUTPUT TURN 0:", completed.stdout)
            self.assertIn("ENVIRONMENT FEEDBACK AFTER TURN 0:", completed.stdout)

    def test_cli_show_feedback_prints_selected_initial_prompt_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.experiment_cli",
                    "--disks",
                    "3",
                    "--use-known-hanoi3-plan",
                    "--max-turns",
                    "1",
                    "--no-ff-reference",
                    "--show",
                    "feedback",
                    "--trajectory-out",
                    str(Path(tmpdir) / "trajectory.jsonl"),
                    "--summary-out",
                    str(Path(tmpdir) / "summary.json"),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("INITIAL PROMPT:", completed.stdout)
            self.assertIn("Current configuration:", completed.stdout)
            self.assertIn("[disk id, from peg, to peg]", completed.stdout)

    def test_scripted_cli_requires_a_plan_source(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.experiment_cli",
                "--agent",
                "scripted",
                "--disks",
                "3",
                "--no-ff-reference",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Provide --plan-file or --use-known-hanoi3-plan", completed.stderr)


if __name__ == "__main__":
    unittest.main()

import sys
from pathlib import Path
import json
import subprocess
import tempfile
import unittest

from src.control_experiment import (
    render_control_prompt,
    translate_study_native_plan,
    validate_complete_plan,
    validate_study_native_plan,
)
from src.pddl_loader import load_task


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


KNOWN_HANOI3_PLAN = """(move d1 d2 peg3)
(move d2 d3 peg2)
(move d1 peg3 d2)
(move d3 peg1 peg3)
(move d1 d2 peg1)
(move d2 peg2 d3)
(move d1 peg1 d2)"""

KNOWN_HANOI3_NATIVE_PLAN = (
    "moves = [[1, 0, 2], [2, 0, 1], [1, 2, 1], [3, 0, 2], "
    "[1, 1, 0], [2, 1, 2], [1, 0, 2]]"
)


class ControlExperimentTests(unittest.TestCase):
    def test_empty_control_answers_are_not_syntax_errors(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        for validate in (validate_complete_plan, validate_study_native_plan):
            for answer in ("", " \n "):
                with self.subTest(validator=validate.__name__, answer=answer):
                    result = validate(answer, task)
                    self.assertEqual(result["termination_reason"], "EMPTY_RESPONSE")
                    self.assertEqual(result["empty_responses"], 1)
                    self.assertEqual(result["syntax_errors"], 0)
                    self.assertEqual(result["executed_actions"], 0)

    def test_valid_complete_plan_succeeds_without_feedback_loop(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)

        validation = validate_complete_plan(KNOWN_HANOI3_PLAN, task)

        self.assertTrue(validation["success"])
        self.assertEqual(validation["termination_reason"], "GOAL_REACHED")
        self.assertEqual(validation["lines_returned"], 7)
        self.assertEqual(validation["validated_lines"], 7)
        self.assertEqual(validation["executed_actions"], 7)
        self.assertEqual(validation["invalid_actions"], 0)
        self.assertEqual(validation["syntax_errors"], 0)

    def test_invalid_complete_plan_stops_at_first_invalid_action(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)

        validation = validate_complete_plan(
            "(move d2 d3 peg2)\n(move d1 d2 peg3)",
            task,
        )

        self.assertFalse(validation["success"])
        self.assertEqual(validation["termination_reason"], "INVALID_PRECONDITION")
        self.assertEqual(validation["validated_lines"], 1)
        self.assertEqual(validation["failure_index"], 0)
        self.assertEqual(validation["invalid_actions"], 1)

    def test_study_native_prompt_uses_numeric_move_list(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)

        prompt = render_control_prompt(
            task=task,
            domain_path=DOMAIN,
            problem_path=PROBLEM_3,
            prompt_mode="study_native",
        )

        self.assertIn("moves = [[disk id, from peg, to peg], ...]", prompt)
        self.assertIn("Peg 0: 3 (bottom), ..., 2, 1 (top)", prompt)
        self.assertIn("A larger disk may not be placed on top of a smaller disk.", prompt)
        self.assertNotIn("(move DISC FROM TO)", prompt)

    def test_study_native_plan_translates_to_validator_actions(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)

        translated = translate_study_native_plan(
            "moves = [[1, 0, 2], [2, 0, 1], [1, 2, 1]]",
            task,
        )

        self.assertEqual(
            translated,
            "(move d1 d2 peg3)\n(move d2 d3 peg2)\n(move d1 peg3 d2)",
        )

    def test_study_native_plan_validates_after_translation(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)

        validation = validate_study_native_plan(
            "moves = [[1, 0, 2], [2, 0, 1], [1, 2, 1], [3, 0, 2], [1, 1, 0], [2, 1, 2], [1, 0, 2]]",
            task,
        )

        self.assertTrue(validation["success"])
        self.assertEqual(validation["executed_actions"], 7)

    def test_native_illegal_moves_are_domain_errors_and_preserve_valid_prefix(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        for text, expected_executed, failure_index, expected_error in (
            ("moves = [[3, 0, 2]]", 0, 0, "INVALID_PRECONDITION"),
            ("moves = [[1, 0, 2], [2, 0, 2], [1, 2, 1]]", 1, 1, "UNKNOWN_ACTION"),
        ):
            with self.subTest(text=text):
                result = validate_study_native_plan(text, task)
                self.assertEqual(result["termination_reason"], expected_error)
                self.assertEqual(result["executed_actions"], expected_executed)
                self.assertEqual(result["failure_index"], failure_index)
                self.assertEqual(result["invalid_actions"], 1)
                self.assertEqual(result["syntax_errors"], 0)
                rejected = result["steps"][-1]
                self.assertTrue(rejected["syntax_valid"])
                self.assertEqual(rejected["state_before"], rejected["state_after"])
                self.assertEqual(result["final_state"], rejected["state_after"])

    def test_malformed_native_plans_report_syntax_errors_without_crashing(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        for text in ("moves = [broken", "moves = [[1, 0]]", "42", "moves = [[True, 0, 2]]"):
            with self.subTest(text=text):
                result = validate_study_native_plan(text, task)
                self.assertEqual(result["termination_reason"], "SYNTAX_ERROR")
                self.assertEqual(result["syntax_errors"], 1)
                self.assertEqual(result["invalid_actions"], 0)
                self.assertEqual(result["executed_actions"], 0)
                self.assertTrue(result["final_state"])
                self.assertEqual(result["steps"][0]["state_before"], result["final_state"])

    def test_empty_move_list_is_an_unfinished_plan_not_an_empty_response(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = validate_study_native_plan("moves = []", task)
        self.assertEqual(result["termination_reason"], "PLAN_ENDED_BEFORE_GOAL")
        self.assertEqual(result["validated_lines"], 0)
        self.assertEqual(result["empty_responses"], 0)
        self.assertEqual(result["syntax_errors"], 0)

    def test_native_translation_uses_symbolic_legality_checks(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        with self.assertRaisesRegex(ValueError, "UNKNOWN_ACTION"):
            translate_study_native_plan("moves = [[1, 0, 2], [2, 0, 2]]", task)

    def test_control_cli_file_mode_writes_separate_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            plan_path = tmpdir_path / "plan.txt"
            summary_path = tmpdir_path / "control" / "summary.json"
            plan_path.write_text(KNOWN_HANOI3_NATIVE_PLAN, encoding="utf-8")

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.control_cli",
                    "--agent",
                    "file",
                    "--plan-file",
                    str(plan_path),
                    "--disks",
                    "3",
                    "--summary-out",
                    str(summary_path),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("CONTROL EXPERIMENT FINISHED", completed.stdout)
            self.assertIn("SUCCESS: True", completed.stdout)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["condition"], "one_shot_no_feedback")
            self.assertEqual(summary["model"], "file")
            self.assertTrue(summary["success"])
            self.assertEqual(summary["executed_actions"], 7)
            self.assertIn("validation_steps", summary)


if __name__ == "__main__":
    unittest.main()

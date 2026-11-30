import sys
from pathlib import Path
import json
import subprocess
import tempfile
import unittest

from src.ff_planner import (
    ensure_ff_reference_plan, ff_reference_plan, hanoi_optimal_length,
    parse_ff_plan, reference_state_records,
)
from src.pddl_loader import load_task


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


FF_HANOI3_OUTPUT = """
ff: found legal plan as follows

step    0: MOVE D1 D2 PEG3
step    1: MOVE D2 D3 PEG2
step    2: MOVE D1 PEG3 D2
step    3: MOVE D3 PEG1 PEG3
step    4: MOVE D1 D2 PEG1
step    5: MOVE D2 PEG2 D3
step    6: MOVE D1 PEG1 D2
"""


class FFPlannerTests(unittest.TestCase):
    def test_reference_states_include_initial_board_and_each_valid_transition(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        actions = parse_ff_plan(FF_HANOI3_OUTPUT)
        states = reference_state_records(task, actions)

        self.assertEqual(len(states), 8)
        self.assertEqual(states[0]["board_after"], "peg1: 3 bottom, 2, 1 top\npeg2: empty\npeg3: empty")
        self.assertIsNone(states[0]["action"])
        self.assertFalse(states[0]["goal_reached"])
        for index, state in enumerate(states[1:], start=1):
            self.assertEqual(state["state_index"], index)
            self.assertEqual(state["action"], actions[index - 1])
            self.assertEqual(state["board_before"], states[index - 1]["board_after"])
            self.assertEqual(state["state_before"], states[index - 1]["state_after"])
        self.assertTrue(states[-1]["goal_reached"])
        self.assertEqual(states[-1]["board_after"], "peg1: empty\npeg2: empty\npeg3: 3 bottom, 2, 1 top")
        with self.assertRaises(ValueError):
            reference_state_records(task, ("(move d2 d3 peg2)",))
        with self.assertRaises(ValueError):
            reference_state_records(task, actions[:1])

    def test_cached_plan_backfills_states_without_ff(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan_path = Path(tmpdir) / "ff-hanoi-3.plan"
            actions = parse_ff_plan(FF_HANOI3_OUTPUT)
            plan_path.write_text("\n".join(actions), encoding="utf-8")
            returned = ensure_ff_reference_plan(
                ff_bin="nonexistent-ff", domain_path=DOMAIN, problem_path=PROBLEM_3,
                reference_dir=tmpdir, problem_name="hanoi-3",
            )
            self.assertEqual(returned, actions)
            states = [json.loads(line) for line in (Path(tmpdir) / "ff-hanoi-3.states.jsonl").read_text().splitlines()]
            self.assertEqual(len(states), 8)
            self.assertTrue(states[-1]["goal_reached"])

    def test_parse_ff_plan(self) -> None:
        actions = parse_ff_plan(FF_HANOI3_OUTPUT)

        self.assertEqual(
            actions,
            (
                "(move d1 d2 peg3)",
                "(move d2 d3 peg2)",
                "(move d1 peg3 d2)",
                "(move d3 peg1 peg3)",
                "(move d1 d2 peg1)",
                "(move d2 peg2 d3)",
                "(move d1 peg1 d2)",
            ),
        )

    def test_hanoi_optimal_length(self) -> None:
        self.assertEqual(hanoi_optimal_length(3), 7)
        self.assertEqual(hanoi_optimal_length(4), 15)

    def test_ff_reference_plan_validates_fake_ff_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ff_bin = Path(tmpdir) / "ff"
            ff_bin.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                f"{FF_HANOI3_OUTPUT}"
                "EOF\n",
                encoding="utf-8",
            )
            ff_bin.chmod(0o755)

            reference = ff_reference_plan(
                ff_bin=ff_bin,
                domain_path=DOMAIN,
                problem_path=PROBLEM_3,
            )

            self.assertTrue(reference["validation_success"])
            self.assertEqual(reference["plan_length"], 7)
            self.assertEqual(reference["optimal_length"], 7)
            self.assertTrue(reference["is_optimal"])

    def test_ff_cli_writes_reference_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            ff_bin = tmpdir_path / "ff"
            raw_out = tmpdir_path / "ff.raw.txt"
            plan_out = tmpdir_path / "ff.plan"
            summary_out = tmpdir_path / "ff.json"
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
                    "src.ff_cli",
                    "--ff-bin",
                    str(ff_bin),
                    "--disks",
                    "3",
                    "--raw-out",
                    str(raw_out),
                    "--plan-out",
                    str(plan_out),
                    "--summary-out",
                    str(summary_out),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("FF REFERENCE PLAN FINISHED", completed.stdout)
            self.assertIn("(move d1 d2 peg3)", plan_out.read_text(encoding="utf-8"))
            summary = json.loads(summary_out.read_text(encoding="utf-8"))
            self.assertTrue(summary["validation_success"])
            self.assertTrue(summary["is_optimal"])
            states = [json.loads(line) for line in plan_out.with_suffix(".states.jsonl").read_text().splitlines()]
            self.assertEqual(len(states), 8)
            self.assertTrue(states[-1]["goal_reached"])


if __name__ == "__main__":
    unittest.main()

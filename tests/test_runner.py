from pathlib import Path
import unittest

from src.agent import ScriptedAgent
from src.environment import SymbolicEnvironment
from src.models import ActionParseError, Fact, StepError, TerminationReason
from src.pddl_loader import load_task
from src.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


def env() -> SymbolicEnvironment:
    return SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))


class RunnerTests(unittest.TestCase):
    def test_scripted_hanoi_3_episode_succeeds(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(
                [
                    "(move d1 d2 peg3)",
                    "(move d2 d3 peg2)",
                    "(move d1 peg3 d2)",
                    "(move d3 peg1 peg3)",
                    "(move d1 d2 peg1)",
                    "(move d2 peg2 d3)",
                    "(move d1 peg1 d2)",
                ]
            ),
        )

        self.assertTrue(result.success)
        self.assertEqual(result.termination_reason, TerminationReason.GOAL_REACHED)
        self.assertEqual(result.total_turns, 7)
        self.assertEqual(result.executed_actions, 7)
        self.assertEqual(result.invalid_actions, 0)
        self.assertEqual(result.syntax_errors, 0)
        self.assertTrue(result.turns[-1].goal_reached)

    def test_native_numeric_hanoi_3_episode_succeeds(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(
                [
                    "[1, 0, 2]",
                    "[2, 0, 1]",
                    "[1, 2, 1]",
                    "[3, 0, 2]",
                    "[1, 1, 0]",
                    "[2, 1, 2]",
                    "[1, 0, 2]",
                ]
            ),
        )

        self.assertTrue(result.success)
        self.assertEqual(result.executed_actions, 7)
        self.assertEqual(result.turns[0].parsed_action.key, ("move", ("d1", "d2", "peg3")))
        self.assertEqual(result.turns[-1].parsed_action.key, ("move", ("d1", "peg1", "d2")))

    def test_invalid_action_is_rejected_and_episode_continues(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(
                [
                    "(move d2 d3 peg2)",
                    "(move d1 d2 peg3)",
                    "(move d2 d3 peg2)",
                    "(move d1 peg3 d2)",
                    "(move d3 peg1 peg3)",
                    "(move d1 d2 peg1)",
                    "(move d2 peg2 d3)",
                    "(move d1 peg1 d2)",
                ]
            ),
        )

        self.assertTrue(result.success)
        self.assertEqual(result.total_turns, 8)
        self.assertEqual(result.executed_actions, 7)
        self.assertEqual(result.invalid_actions, 1)
        self.assertEqual(result.turns[0].step_result.error, StepError.INVALID_PRECONDITION)
        self.assertEqual(result.turns[0].state_before, result.turns[0].state_after)

    def test_ff_enforcement_rejects_valid_move_that_is_not_next_reference_action(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(
                [
                    "(move d1 d2 peg2)",
                    "(move d1 d2 peg3)",
                ]
            ),
            max_turns=2,
            ff_reference_plan=("(move d1 d2 peg3)",),
            enforce_ff_plan=True,
        )

        self.assertFalse(result.success)
        self.assertEqual(result.executed_actions, 1)
        self.assertEqual(result.invalid_actions, 1)
        self.assertEqual(result.turns[0].step_result.error, StepError.FF_PLAN_MISMATCH)
        self.assertIsNone(result.turns[0].step_result.ff_expected_action)
        self.assertIsNone(result.turns[0].step_result.ff_expected_move)
        self.assertEqual(result.turns[0].state_before, result.turns[0].state_after)
        self.assertTrue(result.turns[1].step_result.valid)

    def test_ff_enforcement_can_reveal_correct_reference_move_on_mismatch(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(["(move d1 d2 peg2)"]),
            max_turns=1,
            ff_reference_plan=("(move d1 d2 peg3)",),
            enforce_ff_plan=True,
            reveal_ff_correction=True,
        )

        self.assertEqual(result.invalid_actions, 1)
        self.assertEqual(result.turns[0].step_result.error, StepError.FF_PLAN_MISMATCH)
        self.assertEqual(result.turns[0].step_result.ff_expected_action, "(move d1 d2 peg3)")
        self.assertEqual(result.turns[0].step_result.ff_expected_move, "[1, 0, 2]")

    def test_ff_reference_without_enforcement_does_not_reject_alternate_valid_move(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(["(move d1 d2 peg2)"]),
            max_turns=1,
            ff_reference_plan=("(move d1 d2 peg3)",),
            enforce_ff_plan=False,
        )

        self.assertEqual(result.executed_actions, 1)
        self.assertEqual(result.invalid_actions, 0)
        self.assertTrue(result.turns[0].step_result.valid)

    def test_repeated_invalid_action_from_same_state_is_recorded(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(
                [
                    "(move d2 d3 peg2)",
                    "(move d2 d3 peg2)",
                ]
            ),
            max_turns=2,
        )

        self.assertFalse(result.turns[0].repeated_invalid_action)
        self.assertTrue(result.turns[1].repeated_invalid_action)

    def test_syntax_error_is_recorded_without_changing_state(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(
                [
                    "I will move d1 to peg3",
                    "(move d1 d2 peg3)",
                ]
            ),
            max_turns=2,
        )

        self.assertFalse(result.success)
        self.assertEqual(result.termination_reason, TerminationReason.MAX_TURNS_REACHED)
        self.assertEqual(result.syntax_errors, 1)
        self.assertEqual(result.invalid_actions, 0)
        self.assertEqual(result.executed_actions, 1)
        self.assertEqual(result.turns[0].parsed_action.error, ActionParseError.SYNTAX_ERROR)
        self.assertEqual(result.turns[0].state_before, result.turns[0].state_after)

    def test_agent_stopped_when_script_runs_out(self) -> None:
        result = run_episode(env(), ScriptedAgent(["(move d1 d2 peg3)"]))

        self.assertFalse(result.success)
        self.assertEqual(result.termination_reason, TerminationReason.AGENT_STOPPED)
        self.assertEqual(result.total_turns, 1)
        self.assertEqual(result.executed_actions, 1)

    def test_max_turns_termination(self) -> None:
        result = run_episode(
            env(),
            ScriptedAgent(["(move d1 d2 peg3)", "(move d1 peg3 d2)", "(move d1 d2 peg3)"]),
            max_turns=2,
        )

        self.assertFalse(result.success)
        self.assertEqual(result.termination_reason, TerminationReason.MAX_TURNS_REACHED)
        self.assertEqual(result.total_turns, 2)

    def test_runner_records_authoritative_state_after_each_turn(self) -> None:
        result = run_episode(env(), ScriptedAgent(["(move d1 d2 peg3)"]))

        self.assertIn(Fact("on", ("d1", "peg3")), result.turns[0].state_after)


if __name__ == "__main__":
    unittest.main()

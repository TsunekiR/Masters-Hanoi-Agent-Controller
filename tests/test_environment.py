from pathlib import Path
import unittest

from src.action_parser import parse_action
from src.environment import SymbolicEnvironment
from src.models import Fact, StepError
from src.pddl_loader import load_task


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


class SymbolicEnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))

    def test_initial_state_and_goal(self) -> None:
        self.assertIn(Fact("on", ("d3", "peg1")), self.env.state)
        self.assertIn(Fact("on", ("d3", "peg3")), self.env.goal_facts)
        self.assertFalse(self.env.is_goal_reached())

    def test_known_valid_action_is_applied(self) -> None:
        result = self.env.step(("move", ("d1", "d2", "peg3")))

        self.assertTrue(result.valid)
        self.assertEqual(result.error, StepError.NONE)
        self.assertIn(Fact("on", ("d1", "peg3")), self.env.state)
        self.assertIn(Fact("clear", ("d2",)), self.env.state)
        self.assertNotIn(Fact("on", ("d1", "d2")), self.env.state)
        self.assertNotIn(Fact("clear", ("peg3",)), self.env.state)
        self.assertEqual(self.env.step_count, 1)

    def test_invalid_action_does_not_change_state_or_step_count(self) -> None:
        before = self.env.state
        result = self.env.step(("move", ("d2", "d3", "peg2")))

        self.assertFalse(result.valid)
        self.assertTrue(result.action_found)
        self.assertEqual(result.error, StepError.INVALID_PRECONDITION)
        self.assertEqual(self.env.state, before)
        self.assertEqual(result.state_after, before)
        self.assertEqual(self.env.step_count, 0)

    def test_unknown_action_is_rejected(self) -> None:
        before = self.env.state
        result = self.env.step(("fly", ("d1", "d2", "peg3")))

        self.assertFalse(result.valid)
        self.assertFalse(result.action_found)
        self.assertEqual(result.error, StepError.UNKNOWN_ACTION)
        self.assertEqual(self.env.state, before)

    def test_reset_restores_initial_state(self) -> None:
        initial = self.env.state
        self.env.step(("move", ("d1", "d2", "peg3")))

        self.env.reset()

        self.assertEqual(self.env.state, initial)
        self.assertEqual(self.env.step_count, 0)

    def test_rendering_is_deterministic(self) -> None:
        self.assertEqual(self.env.render_state(), self.env.render_state())
        self.assertLess(self.env.render_state().find("(clear d1)"), self.env.render_state().find("(on d1 d2)"))

    def test_complete_hanoi_3_solution_reaches_goal(self) -> None:
        plan = [
            "(move d1 d2 peg3)",
            "(move d2 d3 peg2)",
            "(move d1 peg3 d2)",
            "(move d3 peg1 peg3)",
            "(move d1 d2 peg1)",
            "(move d2 peg2 d3)",
            "(move d1 peg1 d2)",
        ]

        for action_text in plan:
            result = self.env.step(parse_action(action_text).key)
            self.assertTrue(result.valid, action_text)

        self.assertTrue(self.env.is_goal_reached())
        self.assertEqual(self.env.step_count, 7)


if __name__ == "__main__":
    unittest.main()

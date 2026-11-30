import unittest

from src.action_parser import parse_action
from src.models import ActionParseError
from src.pddl_loader import load_task
from src.environment import SymbolicEnvironment


from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


class ActionParserTests(unittest.TestCase):
    def test_parses_grounded_action(self) -> None:
        parsed = parse_action("(move d1 d2 peg3)")

        self.assertEqual(parsed.error, ActionParseError.NONE)
        self.assertEqual(parsed.key, ("move", ("d1", "d2", "peg3")))

    def test_normalizes_case_and_whitespace(self) -> None:
        parsed = parse_action("  (MOVE   D1   D2   PEG3)  ")

        self.assertEqual(parsed.key, ("move", ("d1", "d2", "peg3")))

    def test_rejects_explanation_text(self) -> None:
        parsed = parse_action("I will move d1: (move d1 d2 peg3)")

        self.assertEqual(parsed.error, ActionParseError.SYNTAX_ERROR)
        self.assertIsNone(parsed.key)

    def test_rejects_missing_parentheses(self) -> None:
        parsed = parse_action("move d1 d2 peg3")

        self.assertEqual(parsed.error, ActionParseError.SYNTAX_ERROR)

    def test_parses_native_numeric_move_with_current_state(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))

        parsed = parse_action("[1, 0, 2]", current_state=env.state)

        self.assertEqual(parsed.error, ActionParseError.NONE)
        self.assertEqual(parsed.key, ("move", ("d1", "d2", "peg3")))

    def test_parses_native_text_move_with_current_state(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))

        parsed = parse_action("disk 1 from peg 0 to peg 2", current_state=env.state)

        self.assertEqual(parsed.error, ActionParseError.NONE)
        self.assertEqual(parsed.key, ("move", ("d1", "d2", "peg3")))

    def test_rejects_native_move_without_current_state(self) -> None:
        parsed = parse_action("[1, 0, 2]")

        self.assertEqual(parsed.error, ActionParseError.SYNTAX_ERROR)


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
import unittest

from src.action_parser import parse_action
from src.environment import SymbolicEnvironment
from src.models import StepError, StepResult
from src.pddl_loader import load_task
from src.prompts import (
    render_full_natural_language_feedback_prompt,
    render_full_natural_language_initial_prompt,
    render_stack_state,
    render_study_native_control_prompt,
)


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


class PromptTests(unittest.TestCase):
    def test_full_natural_language_initial_prompt_uses_stack_state_and_native_move(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))

        prompt = render_full_natural_language_initial_prompt(
            current_state=env.state,
            goal=env.goal_facts,
        )

        self.assertIn("The environment is the authoritative source of truth.", prompt)
        self.assertIn("Current configuration:\npeg1: 3 bottom, 2, 1 top", prompt)
        self.assertIn("Goal configuration:\npeg1: empty\npeg2: empty\npeg3: 3 bottom, 2, 1 top", prompt)
        self.assertNotIn("d1", prompt)
        self.assertNotIn("d2", prompt)
        self.assertNotIn("d3", prompt)
        self.assertIn("[disk id, from peg, to peg]", prompt)
        self.assertIn("peg1 = 0", prompt)
        self.assertIn("Only the top disk of a stack can be moved.", prompt)
        self.assertNotIn("## PDDL DOMAIN", prompt)
        self.assertNotIn("(move DISC FROM TO)", prompt)
        self.assertNotIn("(support", prompt)

    def test_full_natural_language_feedback_prompt_uses_stack_state_and_feedback(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))
        parsed = parse_action("[1, 0, 2]", current_state=env.state)
        result = env.step(parsed.key)

        prompt = render_full_natural_language_feedback_prompt(
            previous_action_text=parsed.raw_text,
            parsed_action=parsed,
            step_result=result,
            current_state=env.state,
            goal=env.goal_facts,
        )

        self.assertIn("Previous move:\n[1, 0, 2]", prompt)
        self.assertIn("Result: VALID", prompt)
        self.assertIn("Error type: NONE", prompt)
        self.assertIn("The proposed action was executed successfully.", prompt)
        self.assertIn("Current configuration:\npeg1: 3 bottom, 2 top", prompt)
        self.assertIn("Goal configuration:\npeg1: empty\npeg2: empty\npeg3: 3 bottom, 2, 1 top", prompt)
        self.assertIn("[disk id, from peg, to peg]", prompt)
        self.assertNotIn("(move DISC FROM TO)", prompt)

    def test_invalid_feedback_does_not_reveal_missing_precondition(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))
        parsed = parse_action("[2, 0, 1]", current_state=env.state)
        result = env.step(parsed.key)

        prompt = render_full_natural_language_feedback_prompt(
            previous_action_text=parsed.raw_text,
            parsed_action=parsed,
            step_result=result,
            current_state=env.state,
            goal=env.goal_facts,
        )

        self.assertIn("Result: INVALID", prompt)
        self.assertIn("Error type: INVALID_PRECONDITION", prompt)
        self.assertIn("The proposed action was not executed.", prompt)
        self.assertNotIn("clear d2", prompt.split("The proposed action was not executed.", 1)[0])

    def test_syntax_feedback_uses_syntax_error_type(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))
        parsed = parse_action("I will move d1")
        result = StepResult(
            action=None,
            action_found=False,
            valid=False,
            error=StepError.UNKNOWN_ACTION,
            state_before=env.state,
            state_after=env.state,
            step_count=env.step_count,
            goal_reached=False,
        )

        prompt = render_full_natural_language_feedback_prompt(
            previous_action_text=parsed.raw_text,
            parsed_action=parsed,
            step_result=result,
            current_state=env.state,
            goal=env.goal_facts,
        )

        self.assertIn("Error type: SYNTAX_ERROR", prompt)
        self.assertIn("not a single syntactically valid grounded action", prompt)

    def test_feedback_prompt_warns_after_repeated_invalid_action(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))
        parsed = parse_action("[2, 0, 1]", current_state=env.state)
        result = env.step(parsed.key)

        prompt = render_full_natural_language_feedback_prompt(
            previous_action_text=parsed.raw_text,
            parsed_action=parsed,
            step_result=result,
            current_state=env.state,
            goal=env.goal_facts,
            repeated_invalid_action=True,
        )

        self.assertIn("You repeated the same invalid action", prompt)
        self.assertIn("Choose a different action.", prompt)

    def test_feedback_prompt_reports_hidden_ff_plan_mismatch_without_revealing_move(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))
        parsed = parse_action("[1, 0, 1]", current_state=env.state)
        result = StepResult(
            action=env.actions[parsed.key],
            action_found=True,
            valid=False,
            error=StepError.FF_PLAN_MISMATCH,
            state_before=env.state,
            state_after=env.state,
            step_count=env.step_count,
            goal_reached=False,
        )

        prompt = render_full_natural_language_feedback_prompt(
            previous_action_text=parsed.raw_text,
            parsed_action=parsed,
            step_result=result,
            current_state=env.state,
            goal=env.goal_facts,
        )

        self.assertIn("Error type: FF_PLAN_MISMATCH", prompt)
        self.assertIn("not the next move in the hidden FF reference plan", prompt)
        self.assertNotIn("[1, 0, 2]", prompt)
        self.assertNotIn("(move d1 d2 peg3)", prompt)

    def test_feedback_prompt_can_reveal_ff_correction(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))
        parsed = parse_action("[1, 0, 1]", current_state=env.state)
        result = StepResult(
            action=env.actions[parsed.key],
            action_found=True,
            valid=False,
            error=StepError.FF_PLAN_MISMATCH,
            state_before=env.state,
            state_after=env.state,
            step_count=env.step_count,
            goal_reached=False,
            ff_expected_action="(move d1 d2 peg3)",
            ff_expected_move="[1, 0, 2]",
        )

        prompt = render_full_natural_language_feedback_prompt(
            previous_action_text=parsed.raw_text,
            parsed_action=parsed,
            step_result=result,
            current_state=env.state,
            goal=env.goal_facts,
        )

        self.assertIn("The correct next move is: [1, 0, 2].", prompt)
        self.assertNotIn("hidden FF reference plan", prompt)

    def test_study_native_control_prompt_uses_numeric_complete_plan_format(self) -> None:
        prompt = render_study_native_control_prompt(num_disks=3)

        self.assertIn("moves = [[disk id, from peg, to peg], ...]", prompt)
        self.assertIn("Peg 0: 3 (bottom), ..., 2, 1 (top)", prompt)
        self.assertIn("A larger disk may not be placed on top of a smaller disk.", prompt)
        self.assertNotIn("(move DISC FROM TO)", prompt)

    def test_render_stack_state_from_facts(self) -> None:
        env = SymbolicEnvironment(load_task(DOMAIN, PROBLEM_3))

        stacks = render_stack_state(env.state)

        self.assertEqual(
            stacks,
            "peg1: d3 bottom, d2, d1 top\npeg2: empty\npeg3: empty",
        )


if __name__ == "__main__":
    unittest.main()

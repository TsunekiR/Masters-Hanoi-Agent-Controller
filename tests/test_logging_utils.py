import json
from pathlib import Path
import tempfile
import unittest

from src.agent import ScriptedAgent
from src.environment import SymbolicEnvironment
from src.logging_utils import move_records, trajectory_records, write_json, write_jsonl
from src.metrics import batch_summary_record, episode_summary_record
from src.models import EpisodeResult, TurnRecord
from src.pddl_loader import load_task
from src.runner import run_episode
from src.metrics import episode_metrics, summary_metrics, trajectory_metrics
from src.prompts import render_full_natural_language_feedback_prompt


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


class LoggingUtilsTests(unittest.TestCase):
    def test_empty_responses_are_separate_from_syntax_and_domain_errors(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["", " \n ", "bad output", "(move d2 d3 peg2)", "[1, 0, 2]"]),
            max_turns=5,
        )
        kwargs = dict(experiment_id="exp-1", run_id="run-1", condition="symbolic_validator")
        summary = episode_summary_record(result, task, **kwargs)
        records = trajectory_records(result, task, **kwargs)

        self.assertEqual(result.total_turns, 5)
        self.assertEqual(result.executed_actions, 1)
        self.assertEqual(result.invalid_actions, 1)
        for metrics in (summary, episode_metrics(result), summary_metrics(summary), trajectory_metrics(records)):
            self.assertEqual(metrics["syntax_errors"], 1)
            self.assertEqual(metrics["empty_responses"], 2)
        self.assertEqual(summary_metrics(summary)["empty_response_rate"], 0.4)
        self.assertEqual(trajectory_metrics(records)["syntax_error_rate"], 0.2)
        self.assertEqual([r["error_type"] for r in records[:3]],
                         ["EMPTY_RESPONSE", "EMPTY_RESPONSE", "SYNTAX_ERROR"])
        self.assertEqual(move_records(records)[0]["error_type"], "EMPTY_RESPONSE")
        for move in move_records(records)[:4]:
            self.assertEqual(move["board_before"], move["board_after"])
        self.assertEqual(records[0]["state_before"], records[0]["state_after"])
        self.assertEqual(batch_summary_record([summary], batch_run_id="batch")["averages"]["empty_responses"], 2)
        turn = result.turns[0]
        feedback = render_full_natural_language_feedback_prompt(
            previous_action_text="", parsed_action=turn.parsed_action,
            step_result=turn.step_result, current_state=turn.state_after,
            goal=SymbolicEnvironment(task).goal_facts,
        )
        self.assertIn("Error type: EMPTY_RESPONSE", feedback)
        self.assertIn("The response was empty.", feedback)

    def test_trajectory_records_include_attempted_action_fields(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["bad output", "(move d2 d3 peg2)", "(move d1 d2 peg3)"]),
            max_turns=3,
        )

        records = trajectory_records(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            model_config={"reasoning_effort": "low", "max_output_tokens": 64},
            problem="hanoi-3",
        )

        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["error_type"], "SYNTAX_ERROR")
        self.assertFalse(records[0]["syntax_valid"])
        self.assertEqual(records[0]["state_before"], records[0]["state_after"])
        self.assertEqual(records[1]["error_type"], "INVALID_PRECONDITION")
        self.assertTrue(records[1]["syntax_valid"])
        self.assertFalse(records[1]["action_valid"])
        self.assertFalse(records[1]["repeated_invalid_action"])
        self.assertEqual(records[2]["parsed_action"], "(move d1 d2 peg3)")
        self.assertTrue(records[2]["action_valid"])
        self.assertEqual(records[2]["termination_reason"], "MAX_TURNS_REACHED")
        self.assertEqual(records[2]["num_disks"], 3)
        self.assertEqual(records[2]["model_config"]["reasoning_effort"], "low")

    def test_unrestricted_records_omit_count_based_progress_fields(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        reference_plan = (
            "(move d1 d2 peg3)",
            "(move d2 d3 peg2)",
        )
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["(move d1 d2 peg3)", "(move d3 peg1 peg2)"]),
            max_turns=2,
        )

        records = trajectory_records(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
            ff_reference_plan=reference_plan,
        )
        summary = episode_summary_record(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
            ff_reference_plan=reference_plan,
        )

        self.assertEqual(records[0]["ff_reference_plan_length"], 2)
        for record in records:
            self.assertNotIn("matches_ff_next_action", record)
            self.assertNotIn("normalized_trajectory_position", record)
        self.assertEqual(summary["ff_reference_plan_length"], 2)
        self.assertEqual(summary["trajectory_reference_plan_efficiency_ratio"], 0.5)

    def test_ff_enforced_records_compare_against_the_same_action_after_rejection(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        plan = ("(move d1 d2 peg3)", "(move d2 d3 peg2)")
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent([plan[0], "(move d1 peg3 peg1)", "bad output", plan[1]]),
            max_turns=4, ff_reference_plan=plan, enforce_ff_plan=True,
        )
        records = trajectory_records(
            result, task, experiment_id="test", run_id="test", condition="ff",
            ff_reference_plan=plan, enforce_ff_plan=True,
        )
        self.assertEqual([r["matches_ff_next_action"] for r in records], [True, False, False, True])
        for record in records:
            self.assertNotIn("normalized_trajectory_position", record)


    def test_move_records_include_boards_before_and_after_attempts(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["bad output", "(move d1 d2 peg3)"]),
            max_turns=2,
        )
        trajectory = trajectory_records(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
        )

        moves = move_records(trajectory)

        self.assertEqual(
            moves,
            [
                {
                    "turn_index": 0,
                    "move": "bad output",
                    "distance_to_goal_before": 7,
                    "proposed_distance_to_goal": None,
                    "distance_to_goal_after": 7,
                    "goal_distance_change": None,
                    "next_solution_move_number": 1,
                    "parsed_action": None,
                    "syntax_valid": False,
                    "action_valid": False,
                    "error_type": "SYNTAX_ERROR",
                    "ff_expected_action": None,
                    "ff_expected_move": None,
                    "board_before": "peg1: 3 bottom, 2, 1 top\npeg2: empty\npeg3: empty",
                    "board_after": "peg1: 3 bottom, 2, 1 top\npeg2: empty\npeg3: empty",
                },
                {
                    "turn_index": 1,
                    "move": "(move d1 d2 peg3)",
                    "distance_to_goal_before": 7,
                    "proposed_distance_to_goal": 6,
                    "distance_to_goal_after": 6,
                    "goal_distance_change": "CLOSER",
                    "next_solution_move_number": 2,
                    "parsed_action": "(move d1 d2 peg3)",
                    "syntax_valid": True,
                    "action_valid": True,
                    "error_type": "NONE",
                    "ff_expected_action": None,
                    "ff_expected_move": None,
                    "board_before": "peg1: 3 bottom, 2, 1 top\npeg2: empty\npeg3: empty",
                    "board_after": "peg1: 3 bottom, 2 top\npeg2: empty\npeg3: 1 bottom/top",
                },
            ],
        )

    def test_episode_summary_record(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(SymbolicEnvironment(task), ScriptedAgent(["(move d1 d2 peg3)"]))

        summary = episode_summary_record(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            model_config={"reasoning_effort": "low"},
            problem="hanoi-3",
        )

        self.assertFalse(summary["success"])
        self.assertEqual(summary["termination_reason"], "AGENT_STOPPED")
        self.assertEqual(summary["executed_actions"], 1)
        self.assertIsNone(summary["success_at_turn_budgets"]["1x"]["success"])
        self.assertEqual(summary["invalid_actions"], 0)
        self.assertEqual(summary["invalid_domain_actions"], 0)
        self.assertEqual(summary["ff_plan_mismatches"], 0)
        self.assertEqual(summary["num_disks"], 3)
        self.assertEqual(summary["model_config"]["reasoning_effort"], "low")
        self.assertIsNone(summary["input_tokens"])
        self.assertIsNone(summary["output_tokens"])
        self.assertIsNone(summary["total_tokens"])

    def test_writes_jsonl_and_summary_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "runs" / "trajectory.jsonl"
            summary_path = Path(tmpdir) / "summaries" / "summary.json"
            write_jsonl(jsonl_path, [{"turn_index": 0}, {"turn_index": 1}])
            write_json(summary_path, {"success": True})

            lines = jsonl_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line)["turn_index"] for line in lines], [0, 1])
            self.assertTrue(json.loads(summary_path.read_text(encoding="utf-8"))["success"])

    def test_turn_records_include_provider_metadata_and_tokens(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(SymbolicEnvironment(task), ScriptedAgent(["(move d1 d2 peg3)"]))
        turn = result.turns[0]
        turn_with_metadata = TurnRecord(
            turn_index=turn.turn_index,
            raw_response=turn.raw_response,
            parsed_action=turn.parsed_action,
            step_result=turn.step_result,
            state_before=turn.state_before,
            state_after=turn.state_after,
            goal_reached=turn.goal_reached,
            provider_metadata={
                "provider": "openai",
                "response_id": "resp-test",
                "status": "completed",
                "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
            },
        )
        result_with_metadata = EpisodeResult(
            success=result.success,
            termination_reason=result.termination_reason,
            turns=(turn_with_metadata,),
            total_turns=1,
            executed_actions=1,
            invalid_actions=0,
            syntax_errors=0,
        )

        records = trajectory_records(
            result_with_metadata,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
        )

        self.assertEqual(records[0]["provider_metadata"]["response_id"], "resp-test")
        self.assertEqual(records[0]["input_tokens"], 10)
        self.assertEqual(records[0]["output_tokens"], 3)
        self.assertEqual(records[0]["total_tokens"], 13)

    def test_episode_summary_aggregates_provider_tokens(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["(move d1 d2 peg3)", "(move d2 d3 peg2)"]),
            max_turns=2,
        )
        turns = []
        for turn, usage in zip(
            result.turns,
            (
                {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
                {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
            ),
            strict=True,
        ):
            turns.append(
                TurnRecord(
                    turn_index=turn.turn_index,
                    raw_response=turn.raw_response,
                    parsed_action=turn.parsed_action,
                    step_result=turn.step_result,
                    state_before=turn.state_before,
                    state_after=turn.state_after,
                    goal_reached=turn.goal_reached,
                    repeated_invalid_action=turn.repeated_invalid_action,
                    provider_metadata={"provider": "openai", "usage": usage},
                )
            )
        result_with_metadata = EpisodeResult(
            success=result.success,
            termination_reason=result.termination_reason,
            turns=tuple(turns),
            total_turns=result.total_turns,
            executed_actions=result.executed_actions,
            invalid_actions=result.invalid_actions,
            syntax_errors=result.syntax_errors,
        )

        summary = episode_summary_record(
            result_with_metadata,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
        )

        self.assertEqual(summary["input_tokens"], 30)
        self.assertEqual(summary["output_tokens"], 8)
        self.assertEqual(summary["total_tokens"], 38)

    def test_episode_summary_splits_domain_invalid_actions_from_ff_mismatches(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        domain_invalid_result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["(move d2 d3 peg2)"]),
            max_turns=1,
        )
        ff_mismatch_result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["(move d1 d2 peg2)"]),
            max_turns=1,
            ff_reference_plan=("(move d1 d2 peg3)",),
            enforce_ff_plan=True,
        )

        domain_summary = episode_summary_record(
            domain_invalid_result,
            task,
            experiment_id="exp-1",
            run_id="domain-invalid",
            condition="symbolic_validator",
            problem="hanoi-3",
        )
        ff_summary = episode_summary_record(
            ff_mismatch_result,
            task,
            experiment_id="exp-1",
            run_id="ff-mismatch",
            condition="symbolic_validator",
            problem="hanoi-3",
            ff_reference_plan=("(move d1 d2 peg3)",),
        )

        self.assertEqual(domain_summary["invalid_actions"], 1)
        self.assertEqual(domain_summary["invalid_domain_actions"], 1)
        self.assertEqual(domain_summary["ff_plan_mismatches"], 0)
        self.assertEqual(ff_summary["invalid_actions"], 1)
        self.assertEqual(ff_summary["invalid_domain_actions"], 0)
        self.assertEqual(ff_summary["ff_plan_mismatches"], 1)

    def test_episode_summary_does_not_count_non_move_unknown_action_as_domain_invalid_move(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["(jump d1 d2 peg3)"]),
            max_turns=1,
        )

        summary = episode_summary_record(
            result,
            task,
            experiment_id="exp-1",
            run_id="unknown-action",
            condition="symbolic_validator",
            problem="hanoi-3",
        )

        self.assertEqual(summary["invalid_actions"], 1)
        self.assertEqual(summary["invalid_domain_actions"], 0)
        self.assertEqual(summary["ff_plan_mismatches"], 0)

    def test_batch_summary_averages_run_summaries(self) -> None:
        summaries = [
            {
                "experiment_id": "exp-1",
                "run_id": "batch-001",
                "condition": "symbolic_validator",
                "domain": "hanoi",
                "problem": "hanoi-3",
                "num_disks": 3,
                "model": "gpt-test",
                "model_config": {"reasoning_effort": "minimal"},
                "success": True,
                "total_turns": 7,
                "executed_actions": 7,
                "invalid_actions": 0,
                "invalid_domain_actions": 0,
                "ff_plan_mismatches": 0,
                "syntax_errors": 0,
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
                "trajectory_reference_plan_efficiency_ratio": 1.0,
            },
            {
                "experiment_id": "exp-1",
                "run_id": "batch-002",
                "condition": "symbolic_validator",
                "domain": "hanoi",
                "problem": "hanoi-3",
                "num_disks": 3,
                "model": "gpt-test",
                "model_config": {"reasoning_effort": "minimal"},
                "success": False,
                "total_turns": 14,
                "executed_actions": 6,
                "invalid_actions": 3,
                "invalid_domain_actions": 2,
                "ff_plan_mismatches": 1,
                "syntax_errors": 1,
                "input_tokens": 200,
                "output_tokens": 40,
                "total_tokens": 240,
                "trajectory_reference_plan_efficiency_ratio": None,
            },
        ]

        batch = batch_summary_record(summaries, batch_run_id="batch")

        self.assertEqual(batch["batch_run_id"], "batch")
        self.assertEqual(batch["run_ids"], ["batch-001", "batch-002"])
        self.assertEqual(batch["num_runs"], 2)
        self.assertEqual(batch["successful_runs"], 1)
        self.assertEqual(batch["success_rate"], 0.5)
        self.assertEqual(batch["averages"]["total_turns"], 10.5)
        self.assertEqual(batch["averages"]["total_turns_successful_runs"], 7)
        self.assertEqual(batch["averages"]["executed_actions"], 6.5)
        self.assertEqual(batch["averages"]["invalid_actions"], 1.5)
        self.assertEqual(batch["averages"]["invalid_domain_actions"], 1.0)
        self.assertEqual(batch["averages"]["ff_plan_mismatches"], 0.5)
        self.assertEqual(batch["averages"]["syntax_errors"], 0.5)
        self.assertEqual(batch["averages"]["input_tokens"], 150)
        self.assertEqual(batch["averages"]["output_tokens"], 30)
        self.assertEqual(batch["averages"]["total_tokens"], 180)
        self.assertEqual(batch["averages"]["trajectory_reference_plan_efficiency_ratio"], 1.0)

        no_successes = batch_summary_record([summaries[1]], batch_run_id="no-successes")
        self.assertIsNone(no_successes["averages"]["total_turns_successful_runs"])
        all_successes = batch_summary_record(
            [summaries[0], {**summaries[0], "run_id": "batch-003", "total_turns": 9}],
            batch_run_id="all-successes",
        )
        self.assertEqual(all_successes["averages"]["total_turns_successful_runs"], 8)

    def test_trajectory_records_include_repeated_invalid_action_flag(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        result = run_episode(
            SymbolicEnvironment(task),
            ScriptedAgent(["(move d2 d3 peg2)", "(move d2 d3 peg2)"]),
            max_turns=2,
        )

        records = trajectory_records(
            result,
            task,
            experiment_id="exp-1",
            run_id="run-1",
            condition="symbolic_validator",
            problem="hanoi-3",
        )

        self.assertFalse(records[0]["repeated_invalid_action"])
        self.assertTrue(records[1]["repeated_invalid_action"])


if __name__ == "__main__":
    unittest.main()

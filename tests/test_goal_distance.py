from pathlib import Path
import unittest

from src.action_parser import parse_action
from src.agent import ScriptedAgent
from src.environment import SymbolicEnvironment
from src.experiment import KNOWN_HANOI3_PLAN
from src.logging_utils import move_records, trajectory_records
from src.metrics import batch_summary_record, episode_summary_record
from src.models import StepError
from src.pddl_loader import load_task
from src.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls/domain/hanoi.pddl"


class GoalDistanceTests(unittest.TestCase):
    def test_default_tracking_logs_every_turn_without_distance_assistance(self) -> None:
        task = load_task(DOMAIN, ROOT / "pddls/problem/hanoi-3.pddl")
        env = SymbolicEnvironment(task)
        result = run_episode(env, ScriptedAgent([
            "[1, 0, 2]", "[1, 2, 0]", "[1, 0, 1]", "[3, 0, 2]", "", "bad",
        ]), max_turns=6)
        kwargs = dict(experiment_id="test", run_id="test", condition="baseline")
        records = trajectory_records(result, task, **kwargs)
        for rows in (records, move_records(records)):
            self.assertEqual([r["distance_to_goal_before"] for r in rows], [7, 6, 7, 7, 7, 7])
            self.assertEqual([r["distance_to_goal_after"] for r in rows], [6, 7, 7, 7, 7, 7])
            self.assertEqual([r["proposed_distance_to_goal"] for r in rows], [6, 7, 7, None, None, None])
            self.assertEqual([r["goal_distance_change"] for r in rows],
                             ["CLOSER", "FARTHER", "UNCHANGED", None, None, None])
        self.assertFalse(env.enforce_goal_distance)
        self.assertFalse(env.goal_distance_feedback)
        self.assertTrue(all(not turn.step_result.goal_distance_feedback for turn in result.turns))
        summary = episode_summary_record(result, task, **kwargs)
        self.assertEqual(summary["distance_increasing_moves"], 1)
        self.assertEqual(summary["initial_distance_to_goal"], 7)
        self.assertEqual(summary["final_distance_to_goal"], 7)

    def test_ff_rejections_log_actual_and_legal_proposed_distances(self) -> None:
        task = load_task(DOMAIN, ROOT / "pddls/problem/hanoi-3.pddl")
        result = run_episode(SymbolicEnvironment(task), ScriptedAgent([
            "[1, 0, 1]", "[3, 0, 2]", "[1, 0, 2]",
        ]), max_turns=3, enforce_ff_plan=True, ff_reference_plan=KNOWN_HANOI3_PLAN)
        records = move_records(trajectory_records(
            result, task, experiment_id="test", run_id="test", condition="ff",
        ))
        self.assertEqual([r["distance_to_goal_after"] for r in records], [7, 7, 6])
        self.assertEqual([r["proposed_distance_to_goal"] for r in records], [7, None, 6])
        self.assertEqual([r["error_type"] for r in records], ["FF_PLAN_MISMATCH", "FF_PLAN_MISMATCH", "NONE"])

    def test_feedback_only_mode_logs_executed_regressions_and_batch_counts(self) -> None:
        task = load_task(DOMAIN, ROOT / "pddls/problem/hanoi-3.pddl")
        env = SymbolicEnvironment(task, goal_distance_feedback=True)
        result = run_episode(env, ScriptedAgent([
            "[1, 0, 2]", "[1, 2, 0]", "[1, 0, 1]", "[3, 0, 2]", "", "bad", "[1, 1, 2]",
        ]), max_turns=7)
        kwargs = dict(experiment_id="test", run_id="test", condition="distance-feedback")
        records = trajectory_records(result, task, **kwargs)
        moves = move_records(records)
        self.assertEqual([r["goal_distance_change"] for r in moves],
                         ["CLOSER", "FARTHER", "UNCHANGED", None, None, None, "CLOSER"])
        self.assertEqual(moves[1]["error_type"], "NONE")
        self.assertTrue(moves[1]["action_valid"])
        self.assertNotEqual(moves[1]["board_before"], moves[1]["board_after"])
        self.assertEqual(env.step_count, 4)
        summary = episode_summary_record(result, task, **kwargs)
        self.assertEqual(summary["distance_reducing_moves"], 2)
        self.assertEqual(summary["distance_increasing_moves"], 1)
        self.assertEqual(summary["equal_distance_moves"], 1)
        self.assertEqual(summary["distance_increase_rejections"], 0)
        self.assertEqual(summary["invalid_domain_actions"], 1)
        self.assertEqual(summary["final_distance_to_goal"], 6)
        self.assertEqual(batch_summary_record([summary], batch_run_id="test")["averages"]["distance_increasing_moves"], 1)
        with self.assertRaises(ValueError):
            SymbolicEnvironment(task, goal_distance_feedback=True, enforce_goal_distance=True)
        with self.assertRaises(ValueError):
            run_episode(env, ScriptedAgent([]), enforce_ff_plan=True)

    def environment(self, disks=3, enabled=True):
        task = load_task(DOMAIN, ROOT / f"pddls/problem/hanoi-{disks}.pddl")
        return SymbolicEnvironment(task, enforce_goal_distance=enabled)

    def move(self, env, text):
        return env.step(parse_action(text, current_state=env.state).key)

    def test_exact_lookup_covers_all_boards_and_matches_optimal_length(self) -> None:
        for disks in (3, 4, 5):
            with self.subTest(disks=disks):
                env = self.environment(disks)
                self.assertEqual(env.distance_to_goal, 2**disks - 1)
                self.assertEqual(len(env._goal_distances), 3**disks)
                for state, distance in env._goal_distances.items():
                    if distance == 0:
                        self.assertTrue(env.goal_facts <= state)
                    else:
                        neighbors = [
                            frozenset((state - action.delete_effects) | action.add_effects)
                            for action in env.actions.values()
                            if action.preconditions <= state and not action.negative_preconditions & state
                        ]
                        self.assertTrue(any(env.distance_for(neighbor) == distance - 1 for neighbor in neighbors))
                        self.assertTrue(all(abs(env.distance_for(neighbor) - distance) <= 1 for neighbor in neighbors))

    def test_equal_distance_allowed_in_both_directions_but_increase_rejected(self) -> None:
        env = self.environment()
        sideways = self.move(env, "[1, 0, 1]")
        self.assertTrue(sideways.valid)
        self.assertEqual(sideways.distance_to_goal_before, 7)
        self.assertEqual(sideways.proposed_distance_to_goal, 7)
        self.assertEqual(sideways.distance_to_goal_after, 7)
        self.assertTrue(self.move(env, "[1, 1, 0]").valid)
        self.assertTrue(self.move(env, "[1, 0, 2]").valid)
        before, count = env.state, env.step_count
        rejected = self.move(env, "[1, 2, 0]")
        self.assertEqual(rejected.error, StepError.DISTANCE_INCREASE)
        self.assertFalse(rejected.valid)
        self.assertEqual(rejected.distance_to_goal_before, 6)
        self.assertEqual(rejected.proposed_distance_to_goal, 7)
        self.assertEqual(rejected.distance_to_goal_after, 6)
        self.assertEqual(env.state, before)
        self.assertEqual(env.step_count, count)
        illegal = self.move(env, "[3, 0, 1]")
        self.assertEqual(illegal.error, StepError.INVALID_PRECONDITION)
        self.assertIsNone(illegal.proposed_distance_to_goal)
        env.reset()
        self.assertEqual(env.distance_to_goal, 7)

    def test_optimal_reference_moves_reduce_distance_and_reach_zero(self) -> None:
        env = self.environment()
        for index, action in enumerate(KNOWN_HANOI3_PLAN):
            result = self.move(env, action)
            self.assertTrue(result.valid)
            self.assertEqual(result.distance_to_goal_before, 7 - index)
            self.assertEqual(result.distance_to_goal_after, 6 - index)
        self.assertTrue(env.is_goal_reached())

    def test_disabled_guard_still_accepts_regression(self) -> None:
        env = self.environment(enabled=False)
        self.move(env, "[1, 0, 2]")
        self.assertTrue(self.move(env, "[1, 2, 0]").valid)
        self.assertEqual(env.distance_to_goal, 7)

    def test_logs_separate_proposed_and_actual_distance_and_rejection_types(self) -> None:
        env = self.environment()
        result = run_episode(env, ScriptedAgent([
            "[1, 0, 1]", "[1, 1, 0]", "[1, 0, 2]", "[1, 2, 0]", "[3, 0, 1]", "", "bad",
        ]), max_turns=7)
        kwargs = dict(experiment_id="test", run_id="test", condition="distance")
        records = trajectory_records(result, env.task, **kwargs)
        summary = episode_summary_record(result, env.task, **kwargs)
        moves = move_records(records)
        self.assertEqual(moves[3]["error_type"], "DISTANCE_INCREASE")
        self.assertEqual(moves[3]["proposed_distance_to_goal"], 7)
        self.assertEqual(moves[3]["distance_to_goal_after"], 6)
        self.assertEqual(moves[3]["board_before"], moves[3]["board_after"])
        self.assertEqual(moves[5]["distance_to_goal_after"], 6)
        self.assertEqual(summary["distance_increase_rejections"], 1)
        self.assertEqual(summary["invalid_domain_actions"], 1)
        self.assertEqual(summary["ff_plan_mismatches"], 0)
        self.assertEqual(summary["equal_distance_moves"], 2)
        self.assertEqual(summary["distance_reducing_moves"], 1)
        self.assertEqual(summary["initial_distance_to_goal"], 7)
        self.assertEqual(summary["final_distance_to_goal"], 6)
        batch = batch_summary_record([summary], batch_run_id="test")
        self.assertEqual(batch["averages"]["distance_increase_rejections"], 1)

    def test_ff_plan_enforcement_is_a_separate_condition(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            run_episode(self.environment(), ScriptedAgent([]), enforce_ff_plan=True)


if __name__ == "__main__":
    unittest.main()

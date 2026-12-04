import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.action_parser import parse_action
from src.agent import RandomAgent
from src.environment import SymbolicEnvironment
from src.experiment import run_experiments
from src.experiment_cli import build_parser
from src.models import Fact, GroundAction, Observation, StepError, StepResult
from src.pddl_loader import load_task
from src.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]


class RandomAgentTests(unittest.TestCase):
    def test_undo_filter_keeps_onward_move_and_survives_rejection(self):
        env = self.environment()
        first = env.step(parse_action("(move d1 d2 peg2)").key)
        self.assertTrue(first.valid)
        agent = RandomAgent(env.actions.values(), avoid_undo_moves=True)
        observation = Observation(1, 1, env.state, env.goal_facts, first)
        with patch.object(agent._random, "choice", side_effect=lambda moves: moves[0]) as choose:
            agent.next_action(observation)
            expected = {
                action.key for action in env.actions.values()
                if action.preconditions <= env.state and not action.negative_preconditions & env.state
                and frozenset((env.state - action.delete_effects) | action.add_effects) != first.state_before
            }
            self.assertEqual({a.key for a in choose.call_args.args[0]}, expected)
            self.assertIn(parse_action("(move d1 peg2 peg3)").key, expected)
            rejected = env.step(None)
            agent.next_action(Observation(2, 1, env.state, env.goal_facts, rejected))
            self.assertEqual({a.key for a in choose.call_args.args[0]}, expected)
        undo = env.actions[parse_action("(move d1 peg2 d2)").key]
        blocked = RandomAgent([undo], avoid_undo_moves=True)
        with patch.object(blocked._random, "choice") as choose:
            self.assertIsNone(blocked.next_action(observation))
            choose.assert_not_called()

    def test_undo_filter_uses_no_turns_for_reversals_with_or_without_distance_filters(self):
        for distance in (False, True):
            for seed in range(10):
                env = SymbolicEnvironment(load_task(
                    ROOT / "pddls/domain/hanoi.pddl", ROOT / "pddls/problem/hanoi-3.pddl",
                ), enforce_goal_distance=distance)
                agent = RandomAgent(env.actions.values(), seed=seed, avoid_undo_moves=True,
                                    avoid_rejected_distance_moves=distance)
                episode = run_episode(env, agent, max_turns=100)
                previous_board = None
                for turn in episode.turns:
                    result = turn.step_result
                    proposed = frozenset((turn.state_before - result.action.delete_effects)
                                         | result.action.add_effects)
                    self.assertNotEqual(proposed, previous_board)
                    if result.valid:
                        previous_board = turn.state_before
                if not distance:
                    self.assertEqual(episode.total_turns, episode.executed_actions)
                    self.assertEqual(episode.invalid_actions, 0)

    def test_undo_filter_cli_validation_and_saved_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            settings = build_parser().parse_args([
                "--agent", "random", "--avoid-undo-moves", "--enforce-goal-distance",
                "--avoid-rejected-distance-moves", "--seed", "42", "--num-runs", "2",
                "--no-ff-reference", "--trajectory-out", str(output / "turns.jsonl"),
                "--summary-out", str(output / "summary.json"),
            ])
            snapshots = []
            for _ in range(2):
                list(run_experiments(settings))
                snapshots.append({p.name: p.read_text() for p in output.iterdir()})
            self.assertEqual(*snapshots)
            for path in output.glob("summary*.json"):
                summary = json.loads(path.read_text())
                self.assertTrue(summary["avoid_undo_moves"])
                self.assertFalse(summary["enforce_no_undo"])
                self.assertTrue(summary["model_config"]["avoid_undo_moves"])
                self.assertIn("excluding_undo_moves", summary["model_config"]["selection_policy"])
            for path in output.glob("turns-*.jsonl"):
                if path.stem.endswith("-moves"):
                    continue
                for line in path.read_text().splitlines():
                    self.assertTrue(json.loads(line)["model_config"]["avoid_undo_moves"])
            settings.agent = "openai"
            with self.assertRaisesRegex(ValueError, "--avoid-undo-moves requires --agent random"):
                list(run_experiments(settings))

    def test_distance_rejection_is_remembered_only_for_its_board_and_run(self):
        env = self.environment()
        action = next(a for a in env.actions.values() if a.preconditions <= env.state
                      and not a.negative_preconditions & env.state)
        rejection = StepResult(action, True, False, StepError.DISTANCE_INCREASE,
                               env.state, env.state, 0, False)
        agent = RandomAgent([action], avoid_rejected_distance_moves=True)
        self.assertIsNone(agent.next_action(Observation(1, 0, env.state, env.goal_facts, rejection)))
        self.assertIsNone(agent.next_action(Observation(2, 0, env.state, env.goal_facts)))
        other_board = env.state | {Fact("test_marker", ())}
        self.assertEqual(agent.next_action(Observation(3, 0, other_board, env.goal_facts)), action.to_pddl())
        fresh = RandomAgent([action], avoid_rejected_distance_moves=True)
        self.assertEqual(fresh.next_action(Observation(0, 0, env.state, env.goal_facts)), action.to_pddl())
        baseline = RandomAgent([action])
        self.assertEqual(baseline.next_action(Observation(1, 0, env.state, env.goal_facts, rejection)), action.to_pddl())
        other_rejection = StepResult(action, True, False, StepError.IMMEDIATE_UNDO,
                                     env.state, env.state, 0, False)
        self.assertEqual(fresh.next_action(Observation(1, 0, env.state, env.goal_facts, other_rejection)), action.to_pddl())

    def test_distance_enforced_walk_never_repeats_a_rejected_board_action(self):
        for seed in range(10):
            task = load_task(ROOT / "pddls/domain/hanoi.pddl", ROOT / "pddls/problem/hanoi-3.pddl")
            env = SymbolicEnvironment(task, enforce_goal_distance=True)
            agent = RandomAgent(env.actions.values(), seed=seed, avoid_rejected_distance_moves=True)
            episode = run_episode(env, agent, max_turns=100)
            rejected = set()
            for turn in episode.turns:
                result = turn.step_result
                self.assertIsNotNone(result)
                pair = (result.state_before, result.action.key)
                self.assertNotIn(pair, rejected)
                if result.error == StepError.DISTANCE_INCREASE:
                    rejected.add(pair)
            self.assertTrue(episode.success)

    def environment(self):
        return SymbolicEnvironment(load_task(
            ROOT / "pddls/domain/hanoi.pddl", ROOT / "pddls/problem/hanoi-3.pddl",
        ))

    def test_choice_receives_all_and_only_legal_actions_on_every_board(self):
        env = self.environment()
        agent = RandomAgent(env.actions.values(), seed=42)
        for state in env._goal_distances:
            expected = {
                action.key for action in env.actions.values()
                if action.preconditions <= state and not action.negative_preconditions & state
            }
            observation = Observation(0, 0, state, env.goal_facts)
            with patch.object(agent._random, "choice", side_effect=lambda legal: legal[0]) as choose:
                response = agent.next_action(observation)
                candidates = choose.call_args.args[0]
            self.assertEqual({action.key for action in candidates}, expected)
            self.assertEqual(len(candidates), len(expected))
            self.assertIn(parse_action(response).key, expected)

    def test_negative_preconditions_and_no_legal_move(self):
        clear = Fact("clear", ("d1",))
        blocked = Fact("blocked", ("d1",))
        action = GroundAction("move", ("d1", "peg1", "peg2"),
                              frozenset([clear]), frozenset([blocked]), frozenset(), frozenset())
        agent = RandomAgent([action], seed=1)
        self.assertEqual(agent.next_action(Observation(0, 0, frozenset([clear]), frozenset())), action.to_pddl())
        self.assertIsNone(agent.next_action(Observation(0, 0, frozenset([clear, blocked]), frozenset())))
        self.assertIsNone(agent.next_action(Observation(0, 0, frozenset(), frozenset())))

    def test_seed_reproduces_walk_independently_of_action_input_order(self):
        first, second = self.environment(), self.environment()
        a = run_episode(first, RandomAgent(first.actions.values(), seed=17), max_turns=100)
        b = run_episode(second, RandomAgent(reversed(tuple(second.actions.values())), seed=17), max_turns=100)
        self.assertEqual([t.raw_response for t in a.turns], [t.raw_response for t in b.turns])
        self.assertEqual(a.executed_actions, a.total_turns)
        self.assertEqual((a.invalid_actions, a.syntax_errors, a.empty_responses), (0, 0, 0))

    def test_cli_batch_is_reproducible_and_logs_seeds_distances_and_no_token_usage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshots = []
            for repetition in range(2):
                output = Path(tmpdir) / str(repetition)
                output.mkdir()
                completed = subprocess.run([
                    sys.executable, "-m", "src.experiment_cli", "--agent", "random",
                    "--seed", "42", "--num-runs", "3", "--max-turns", "100",
                    "--no-ff-reference", "--show", "both", "--run-id", "random-test",
                    "--trajectory-out", str(output / "trajectory.jsonl"),
                    "--summary-out", str(output / "summary.json"),
                ], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                snapshots.append({p.name: p.read_text() for p in output.iterdir()})
                batch = json.loads((output / "summary-batch.json").read_text())
                self.assertEqual(batch["model"], "random")
                self.assertEqual(batch["random_seeds"], [42, 43, 44])
                self.assertEqual(batch["model_config"]["selection_policy"], "uniform_legal_moves")
                for number, seed in enumerate([42, 43, 44], start=1):
                    summary = json.loads((output / f"summary-{number}.json").read_text())
                    rows = [json.loads(line) for line in (output / f"trajectory-{number}.jsonl").read_text().splitlines()]
                    self.assertEqual(summary["random_seed"], seed)
                    self.assertEqual(summary["run_id"], f"random-test-{number:03d}")
                    self.assertEqual(summary["invalid_domain_actions"], 0)
                    self.assertEqual(summary["initial_distance_to_goal"], 7)
                    self.assertIsNone(summary["total_tokens"])
                    self.assertTrue(all(row["action_valid"] for row in rows))
                    self.assertTrue(all(isinstance(row["distance_to_goal_after"], int) for row in rows))
            self.assertEqual(snapshots[0], snapshots[1])

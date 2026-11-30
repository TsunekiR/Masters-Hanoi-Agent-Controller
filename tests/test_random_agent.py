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
from src.models import Fact, GroundAction, Observation
from src.pddl_loader import load_task
from src.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]


class RandomAgentTests(unittest.TestCase):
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

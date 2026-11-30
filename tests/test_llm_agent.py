from pathlib import Path
from types import SimpleNamespace
import unittest

from src.environment import SymbolicEnvironment
from src.llm_agent import OpenAIChatAgent
from src.models import Observation
from src.pddl_loader import load_task
from src.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"


class FakeResponses:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            id="resp-test",
            status="completed",
            output_text=self.outputs.pop(0),
            incomplete_details=None,
            usage=SimpleNamespace(input_tokens=10, output_tokens=3, total_tokens=13),
            output=[{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        )


class FakeClient:
    def __init__(self, outputs: list[str]) -> None:
        self.responses = FakeResponses(outputs)


class OpenAIChatAgentTests(unittest.TestCase):
    def test_guidance_repeats_hint_without_distance_counter_and_supports_memory(self) -> None:
        for disks in (3, 4):
            for memory in (False, True):
                with self.subTest(disks=disks, memory=memory):
                    problem = ROOT / f"pddls/problem/hanoi-{disks}.pddl"
                    task = load_task(DOMAIN, problem)
                    destination = 2 if disks == 3 else 1
                    client = FakeClient([f"[1, 0, {destination}]", f"[1, {destination}, 0]"])
                    agent = OpenAIChatAgent(
                        domain_path=DOMAIN, problem_path=problem, client=client,
                        prompt_mode="natural_language_guidance", include_recent_valid_moves=memory,
                    )
                    env = SymbolicEnvironment(task)
                    result = run_episode(env, agent, max_turns=2)
                    self.assertEqual(result.executed_actions, 2)
                    self.assertEqual(env.distance_to_goal, 2**disks - 1)
                    self.assertFalse(agent.requires_goal_distance)
                    self.assertEqual(agent.model_config["prompt_mode"], "natural_language_guidance")
                    self.assertNotIn("algorithm_move_counter", agent.model_config)
                    for request in client.responses.requests:
                        prompt = request["input"]
                        self.assertIn("alternates moving disk 1 with doing the legal move", prompt)
                        self.assertIn(f"For {disks} disks, disk 1 cycles {'left' if disks == 3 else 'right'}:", prompt)
                        self.assertIn("0 -> 2 -> 1 -> 0" if disks == 3 else "0 -> 1 -> 2 -> 0", prompt)
                        self.assertNotIn("Next move number", prompt)
                        self.assertNotIn("Distance-based solution position", prompt)
                        self.assertNotIn("Follow this Tower of Hanoi algorithm", prompt)
                    self.assertEqual(
                        "Last three valid executed moves" in client.responses.requests[1]["input"], memory,
                    )

    def test_algorithm_move_number_tracks_distance_through_detours_and_regressions(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        client = FakeClient([
            "[1, 0, 1]", "[1, 1, 2]", "[1, 2, 0]", "[1, 0, 2]", "[2, 0, 1]",
        ])
        agent = OpenAIChatAgent(
            domain_path=DOMAIN, problem_path=PROBLEM_3, client=client,
            prompt_mode="natural_language_algorithm",
        )
        env = SymbolicEnvironment(task)
        result = run_episode(env, agent, max_turns=5)
        self.assertEqual(result.executed_actions, 5)
        self.assertFalse(env.enforce_goal_distance)
        self.assertFalse(env.goal_distance_feedback)
        for request, number in zip(client.responses.requests, (1, 1, 2, 1, 2), strict=True):
            parity = "odd" if number % 2 else "even"
            self.assertIn(f"Next move number: {number} ({parity}).", request["input"])
            self.assertNotIn("Count successfully executed moves", request["input"])
            self.assertNotIn("This move took the board farther", request["input"])
        self.assertEqual([turn.step_result.next_solution_move_number for turn in result.turns], [1, 2, 1, 2, 3])
        self.assertEqual(agent.model_config["algorithm_move_counter"], "goal_distance")

    def test_natural_language_algorithm_direction_and_retry_move_number(self) -> None:
        for disks in (3, 4):
            with self.subTest(disks=disks):
                problem = ROOT / f"pddls/problem/hanoi-{disks}.pddl"
                task = load_task(DOMAIN, problem)
                valid_moves = (
                    ["[1, 0, 2]", "[2, 0, 1]", "[1, 2, 1]"] if disks == 3 else
                    ["[1, 0, 1]", "[2, 0, 2]", "[1, 1, 2]"]
                )
                client = FakeClient([valid_moves[0], "[3, 0, 2]", "", *valid_moves[1:]])
                agent = OpenAIChatAgent(
                    domain_path=DOMAIN, problem_path=problem, client=client,
                    prompt_mode="natural_language_algorithm",
                )
                result = run_episode(SymbolicEnvironment(task), agent, max_turns=5)
                self.assertEqual(result.executed_actions, 3)
                for request, next_move in zip(client.responses.requests, (1, 2, 2, 2, 3), strict=True):
                    prompt = request["input"]
                    self.assertIn(f"Next move number: {next_move} ({'odd' if next_move % 2 else 'even'}).", prompt)
                    self.assertIn("one peg to the left" if disks == 3 else "one peg to the right", prompt)
                    self.assertIn("0 -> 2 -> 1 -> 0" if disks == 3 else "0 -> 1 -> 2 -> 0", prompt)
                    self.assertIn("Make the only legal move between these two pegs.", prompt)
                    self.assertIn("[disk id, from peg, to peg]", prompt)
                    self.assertNotIn("def tower_of_hanoi", prompt)
                self.assertEqual(agent.model_config["prompt_mode"], "natural_language_algorithm")

    def test_distance_feedback_reports_all_outcomes_without_rejecting_legal_moves(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        for mode in ("full_natural_language", "recursive_code"):
            with self.subTest(mode=mode):
                client = FakeClient([
                    "[1, 0, 2]", "[1, 2, 0]", "[1, 0, 1]", "[3, 0, 2]", "", "bad", "[1, 1, 2]",
                ])
                agent = OpenAIChatAgent(
                    domain_path=DOMAIN, problem_path=PROBLEM_3, client=client, prompt_mode=mode,
                    include_recent_valid_moves=True,
                )
                env = SymbolicEnvironment(task, goal_distance_feedback=True)
                result = run_episode(env, agent, max_turns=7)
                self.assertEqual(result.executed_actions, 4)
                self.assertTrue(result.turns[1].step_result.valid)
                self.assertEqual(result.turns[1].step_result.distance_to_goal_after, 7)
                self.assertIn("This move brought the board closer to the goal.", client.responses.requests[1]["input"])
                self.assertIn("This move took the board farther from the goal.", client.responses.requests[2]["input"])
                self.assertIn("This move kept the distance to the goal unchanged.", client.responses.requests[3]["input"])
                for index in (4, 5, 6):
                    prompt = client.responses.requests[index]["input"]
                    self.assertNotIn("This move kept the distance", prompt)
                    self.assertIn("The environment state has not changed.", prompt)
                for request in client.responses.requests:
                    self.assertNotIn("distance_to_goal", request["input"])
                    self.assertNotIn("correct next move", request["input"])

    def test_distance_rejection_feedback_explains_reason_and_preserves_history(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        client = FakeClient(["[1, 0, 2]", "[1, 2, 0]", "[2, 0, 1]"])
        agent = OpenAIChatAgent(
            domain_path=DOMAIN, problem_path=PROBLEM_3, client=client,
            include_recent_valid_moves=True,
        )
        result = run_episode(SymbolicEnvironment(task, enforce_goal_distance=True), agent, max_turns=3)
        prompt = client.responses.requests[2]["input"]
        self.assertIn("Error type: DISTANCE_INCREASE", prompt)
        self.assertIn("rejected because it would move the board farther from the solution", prompt)
        self.assertIn("The environment state has not changed.", prompt)
        self.assertNotIn("correct next move", prompt)
        self.assertNotIn("distance_to_goal", prompt)
        history = prompt.split("Last three valid executed moves (oldest to newest):\n")[1].split("\n\nRules:")[0].strip()
        self.assertEqual(history, "[1, 0, 2]")
        self.assertEqual(result.executed_actions, 2)

    def test_feedback_variants_keep_initial_prompt_and_supply_selected_tip(self) -> None:
        for disks in (3, 4):
            problem = ROOT / f"pddls/problem/hanoi-{disks}.pddl"
            task = load_task(DOMAIN, problem)
            initial_prompts = []
            for mode in ("baseline", "avoid_repeat_disk", "disk1_cycle"):
                with self.subTest(disks=disks, mode=mode):
                    client = FakeClient(["", "[1, 0, 2]"])
                    agent = OpenAIChatAgent(
                        domain_path=DOMAIN, problem_path=problem, client=client,
                        feedback_mode=mode,
                    )
                    run_episode(SymbolicEnvironment(task), agent, max_turns=2)
                    initial_prompts.append(client.responses.requests[0]["input"])
                    feedback = client.responses.requests[1]["input"]
                    self.assertIn("Error type: EMPTY_RESPONSE", feedback)
                    self.assertIn("[disk id, from peg, to peg]", feedback)
                    if mode == "baseline":
                        self.assertNotIn("Tip:", feedback)
                    elif mode == "avoid_repeat_disk":
                        self.assertIn("Avoid moving the same disk on two consecutive valid moves if possible.", feedback)
                        self.assertNotIn("every other successfully executed move", feedback)
                    else:
                        self.assertIn("every other successfully executed move, starting with move 1", feedback)
                        self.assertIn("one peg to the left" if disks == 3 else "one peg to the right", feedback)
                        self.assertIn("0 -> 2 -> 1 -> 0" if disks == 3 else "0 -> 1 -> 2 -> 0", feedback)
                    self.assertEqual(agent.model_config["feedback_mode"], mode)
            self.assertTrue(all(prompt == initial_prompts[0] for prompt in initial_prompts))

    def test_optional_history_keeps_last_three_executed_moves_across_rejected_turns(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        for mode in ("full_natural_language", "recursive_code"):
            with self.subTest(mode=mode):
                client = FakeClient([
                    "[1, 0, 2]", "[3, 0, 1]", "", "[2, 0, 1]",
                    "[1, 2, 1]", "[3, 0, 2]", "[1, 1, 0]",
                ])
                agent = OpenAIChatAgent(
                    domain_path=DOMAIN, problem_path=PROBLEM_3, client=client,
                    prompt_mode=mode, include_recent_valid_moves=True,
                )
                run_episode(SymbolicEnvironment(task), agent, max_turns=7)

                heading = "Last three valid executed moves (oldest to newest):\n"
                self.assertNotIn(heading, client.responses.requests[0]["input"])
                for index in (1, 2, 3):
                    history = client.responses.requests[index]["input"].split(heading)[1].split("\n\nRules:")[0].strip()
                    self.assertEqual(history, "[1, 0, 2]")
                history = client.responses.requests[6]["input"].split(heading)[1].split("\n\nRules:")[0].strip()
                self.assertEqual(history, "[2, 0, 1]\n[1, 2, 1]\n[3, 0, 2]")
                self.assertTrue(agent.model_config["include_recent_valid_moves"])

    def test_null_provider_output_counts_as_empty_turn_and_episode_continues(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        client = FakeClient([None, "[1, 0, 2]"])
        agent = OpenAIChatAgent(domain_path=DOMAIN, problem_path=PROBLEM_3, client=client)

        result = run_episode(SymbolicEnvironment(task), agent, max_turns=2)

        self.assertEqual(result.total_turns, 2)
        self.assertEqual(result.empty_responses, 1)
        self.assertEqual(result.syntax_errors, 0)
        self.assertEqual(result.executed_actions, 1)
        self.assertEqual(result.turns[0].raw_response, "")
        self.assertIsNotNone(result.turns[0].provider_metadata)
        self.assertIn("Error type: EMPTY_RESPONSE", client.responses.requests[1]["input"])

    def test_recursive_code_is_included_in_initial_and_feedback_requests(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        client = FakeClient(["[1, 0, 2]", "[2, 0, 1]"])
        agent = OpenAIChatAgent(
            domain_path=DOMAIN,
            problem_path=PROBLEM_3,
            prompt_mode="recursive_code",
            client=client,
        )

        result = run_episode(SymbolicEnvironment(task), agent, max_turns=2)

        self.assertEqual(result.executed_actions, 2)
        code = (ROOT / "src" / "resources" / "hanoi.py").read_text(encoding="utf-8").strip()
        for request in client.responses.requests:
            self.assertIn(code, request["input"])
            self.assertIn("# Step 2: Move the nth (largest) disk", request["input"])
            self.assertIn("tower_of_hanoi(3, 0, 2, 1)", request["input"])
            self.assertIn("[disk id, from peg, to peg]", request["input"])
        feedback = client.responses.requests[1]["input"]
        self.assertIn("Previous move:\n[1, 0, 2]", feedback)
        self.assertIn("peg1: 3 bottom, 2 top", feedback)
        self.assertEqual(agent.model_config["prompt_mode"], "recursive_code")

    def test_agent_calls_responses_api_with_initial_prompt(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        env = SymbolicEnvironment(task)
        client = FakeClient(["(move d1 d2 peg3)"])
        agent = OpenAIChatAgent(
            domain_path=DOMAIN,
            problem_path=PROBLEM_3,
            model="gpt-test",
            reasoning_effort="low",
            max_output_tokens=12,
            client=client,
        )
        observation = Observation(
            turn_index=0,
            executed_step_index=0,
            current_state=env.state,
            goal=env.goal_facts,
        )

        action = agent.next_action(observation)

        self.assertEqual(action, "(move d1 d2 peg3)")
        self.assertEqual(client.responses.requests[0]["model"], "gpt-test")
        self.assertEqual(client.responses.requests[0]["max_output_tokens"], 12)
        self.assertEqual(client.responses.requests[0]["reasoning"], {"effort": "low"})
        self.assertEqual(agent.model_config["reasoning_effort"], "low")
        self.assertIn("Current configuration:\npeg1: 3 bottom, 2, 1 top", client.responses.requests[0]["input"])
        self.assertIn("[disk id, from peg, to peg]", client.responses.requests[0]["input"])
        self.assertNotIn("## PDDL DOMAIN", client.responses.requests[0]["input"])
        self.assertNotIn("def tower_of_hanoi", client.responses.requests[0]["input"])
        self.assertEqual(agent.last_metadata["response_id"], "resp-test")
        self.assertEqual(agent.last_metadata["status"], "completed")
        self.assertEqual(agent.last_metadata["usage"]["input_tokens"], 10)

    def test_agent_can_use_full_natural_language_prompt(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        env = SymbolicEnvironment(task)
        client = FakeClient(["[1, 0, 2]"])
        agent = OpenAIChatAgent(
            domain_path=DOMAIN,
            problem_path=PROBLEM_3,
            prompt_mode="full_natural_language",
            task=task,
            client=client,
        )
        observation = Observation(
            turn_index=0,
            executed_step_index=0,
            current_state=env.state,
            goal=env.goal_facts,
        )

        agent.next_action(observation)

        prompt = client.responses.requests[0]["input"]
        self.assertIn("Current configuration:\npeg1: 3 bottom, 2, 1 top", prompt)
        self.assertIn("[disk id, from peg, to peg]", prompt)
        self.assertNotIn("## PDDL DOMAIN", prompt)
        self.assertNotIn("(move DISC FROM TO)", prompt)
        self.assertEqual(agent.model_config["prompt_mode"], "full_natural_language")

    def test_agent_uses_feedback_prompt_on_subsequent_turn(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        env = SymbolicEnvironment(task)
        client = FakeClient(["(move d1 d2 peg3)", "(move d2 d3 peg2)"])
        agent = OpenAIChatAgent(domain_path=DOMAIN, problem_path=PROBLEM_3, client=client)

        result = run_episode(env, agent, max_turns=2)

        self.assertEqual(result.total_turns, 2)
        self.assertEqual(result.turns[0].provider_metadata["usage"]["total_tokens"], 13)
        self.assertIn("Previous move:\n(move d1 d2 peg3)", client.responses.requests[1]["input"])
        self.assertIn("Result: VALID", client.responses.requests[1]["input"])
        self.assertNotIn("Last three valid executed moves", client.responses.requests[1]["input"])

    def test_agent_feedback_prompt_warns_after_repeated_invalid_action(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        env = SymbolicEnvironment(task)
        client = FakeClient(
            [
                "(move d2 d3 peg2)",
                "(move d2 d3 peg2)",
                "(move d1 d2 peg3)",
            ]
        )
        agent = OpenAIChatAgent(domain_path=DOMAIN, problem_path=PROBLEM_3, client=client)

        result = run_episode(env, agent, max_turns=3)

        self.assertTrue(result.turns[1].repeated_invalid_action)
        self.assertIn("You repeated the same invalid action", client.responses.requests[2]["input"])
        self.assertIn("Choose a different action.", client.responses.requests[2]["input"])


if __name__ == "__main__":
    unittest.main()

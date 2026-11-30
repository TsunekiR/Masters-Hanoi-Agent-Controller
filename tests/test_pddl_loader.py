from pathlib import Path
import unittest

from src.models import Fact
from src.pddl_loader import grounded_actions, goal, initial_state, load_task, num_disks, objects


ROOT = Path(__file__).resolve().parents[1]
DOMAIN = ROOT / "pddls" / "domain" / "hanoi.pddl"
PROBLEM_3 = ROOT / "pddls" / "problem" / "hanoi-3.pddl"
PROBLEM_8 = ROOT / "pddls" / "problem" / "hanoi-8.pddl"


class PDDLLoaderTests(unittest.TestCase):
    def test_loads_hanoi_task_with_pddlpy(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)

        self.assertIn(":strips", task.requirements())
        self.assertEqual({"clear", "on", "smaller"}, task.predicates())
        self.assertEqual(["move"], sorted(task.operators()))
        self.assertEqual(6, len(task.worldobjects()))

    def test_normalizes_hanoi_3_state_and_goal(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)

        self.assertEqual(num_disks(task), 3)
        self.assertIn(Fact("clear", ("d1",)), initial_state(task))
        self.assertIn(Fact("on", ("d3", "peg1")), initial_state(task))
        self.assertEqual(
            {
                Fact("on", ("d3", "peg3")),
                Fact("on", ("d2", "d3")),
                Fact("on", ("d1", "d2")),
            },
            set(goal(task)),
        )

    def test_loads_larger_problem_metadata(self) -> None:
        task = load_task(DOMAIN, PROBLEM_8)

        self.assertEqual(num_disks(task), 8)
        self.assertEqual(len(objects(task)), 11)
        self.assertIn(Fact("on", ("d8", "peg1")), initial_state(task))
        self.assertIn(Fact("on", ("d8", "peg3")), goal(task))

    def test_loads_grounded_actions(self) -> None:
        task = load_task(DOMAIN, PROBLEM_3)
        action = grounded_actions(task)[("move", ("d1", "d2", "peg3"))]

        self.assertEqual(action.to_pddl(), "(move d1 d2 peg3)")
        self.assertIn(Fact("on", ("d1", "d2")), action.preconditions)
        self.assertIn(Fact("clear", ("peg3",)), action.preconditions)
        self.assertIn(Fact("on", ("d1", "peg3")), action.add_effects)
        self.assertIn(Fact("on", ("d1", "d2")), action.delete_effects)


if __name__ == "__main__":
    unittest.main()

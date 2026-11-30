import unittest

from src.metrics import batch_success_at_turn_budgets, success_at_turn_budgets


class BudgetMetricsTests(unittest.TestCase):
    def test_success_exactly_on_boundary_is_included(self) -> None:
        for goal_turn, expected in (
            (7, [True, True, True, True]),
            (14, [False, True, True, True]),
            (28, [False, False, True, True]),
            (56, [False, False, False, True]),
            (57, [False, False, False, False]),
        ):
            with self.subTest(goal_turn=goal_turn):
                checkpoints = success_at_turn_budgets(7, goal_turn, goal_turn)
                self.assertEqual([record["turn_budget"] for record in checkpoints.values()], [7, 14, 28, 56])
                self.assertEqual([record["success"] for record in checkpoints.values()], expected)

    def test_early_unsuccessful_stop_leaves_later_checkpoints_unknown(self) -> None:
        checkpoints = success_at_turn_budgets(31, 124, None)
        self.assertEqual([record["success"] for record in checkpoints.values()], [False, False, False, None])
        cutoff = success_at_turn_budgets(31, 248, None)
        self.assertTrue(all(record["success"] is False for record in cutoff.values()))

    def test_empty_run_does_not_imply_future_failure(self) -> None:
        self.assertTrue(all(record["success"] is None for record in success_at_turn_budgets(7, 0, None).values()))

    def test_batch_rates_report_evaluated_and_unknown_runs(self) -> None:
        runs = [
            {"num_disks": 3, "total_turns": 7, "success": True},
            {"num_disks": 3, "total_turns": 28, "success": False},
        ]
        checkpoints = batch_success_at_turn_budgets(runs)
        self.assertEqual(checkpoints["4x"]["success_rate"], 0.5)
        self.assertEqual(checkpoints["4x"]["evaluated_runs"], 2)
        self.assertEqual(checkpoints["8x"]["success_rate"], 0.5)
        self.assertEqual(checkpoints["8x"]["evaluated_runs"], 1)
        self.assertEqual(checkpoints["8x"]["unknown_runs"], 1)
        only_failed = batch_success_at_turn_budgets([runs[1]])
        self.assertEqual(only_failed["8x"]["success_rate"], 0.0)

    def test_empty_batch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            batch_success_at_turn_budgets([])

    def test_first_goal_turn_can_differ_from_run_end(self) -> None:
        checkpoints = success_at_turn_budgets(7, 30, 14)
        self.assertFalse(checkpoints["1x"]["success"])
        self.assertTrue(checkpoints["2x"]["success"])


if __name__ == "__main__":
    unittest.main()

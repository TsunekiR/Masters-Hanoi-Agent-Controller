from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .models import EpisodeResult, Fact, StepError, StepResult, TurnRecord
from .pddl_loader import goal, initial_state, num_disks


def episode_metrics(result: EpisodeResult) -> dict[str, float | int | bool | None]:
    return {
        "episode_success": result.success,
        **_action_metrics(
            result.total_turns, result.executed_actions, result.invalid_actions,
            result.syntax_errors, result.empty_responses,
        ),
    }


def summary_metrics(summary: dict[str, Any]) -> dict[str, float | int | bool | None]:
    return {
        "episode_success": bool(summary["success"]),
        **_action_metrics(
            int(summary["total_turns"]), int(summary["executed_actions"]),
            int(summary["invalid_actions"]), int(summary["syntax_errors"]),
            summary.get("empty_responses"),
        ),
    }


def trajectory_metrics(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    return _action_metrics(
        len(records),
        sum(1 for record in records if record["action_valid"]),
        sum(1 for record in records if record["syntax_valid"] and not record["action_valid"]),
        sum(1 for record in records if record["error_type"] == "SYNTAX_ERROR"),
        sum(1 for record in records if record["error_type"] == "EMPTY_RESPONSE"),
    )


def _action_metrics(
    total_turns: int, executed_actions: int, invalid_actions: int,
    syntax_errors: int, empty_responses: int | None,
) -> dict[str, float | int | None]:
    return {
        "total_turns": total_turns,
        "executed_actions": executed_actions,
        "invalid_actions": invalid_actions,
        "syntax_errors": syntax_errors,
        "empty_responses": empty_responses,
        "empty_response_rate": (
            _safe_divide(empty_responses, total_turns) if empty_responses is not None else None
        ),
        "action_validity_rate": _safe_divide(executed_actions, executed_actions + invalid_actions),
        "syntax_error_rate": _safe_divide(syntax_errors, total_turns),
        "executed_trajectory_length": executed_actions,
    }


def load_summary_metrics(path: str | Path) -> dict[str, float | int | bool | None]:
    return summary_metrics(json.loads(Path(path).read_text(encoding="utf-8")))


def load_trajectory_metrics(path: str | Path) -> dict[str, float | int | None]:
    records = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return trajectory_metrics(records)


def _safe_divide(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


TURN_BUDGET_MULTIPLIERS = (1, 2, 4, 8)


def success_at_turn_budgets(
    optimal_moves: int, total_turns: int, first_goal_turn: int | None,
) -> dict[str, dict[str, Any]]:
    if optimal_moves < 1 or total_turns < 0:
        raise ValueError("Optimal moves must be positive and total turns nonnegative.")
    if first_goal_turn is not None and not 0 <= first_goal_turn <= total_turns:
        raise ValueError("First goal turn must lie within the observed trajectory.")
    checkpoints = {}
    for multiplier in TURN_BUDGET_MULTIPLIERS:
        budget = multiplier * optimal_moves
        if first_goal_turn is not None:
            success = first_goal_turn <= budget
        elif total_turns >= budget:
            success = False
        else:
            success = None
        checkpoints[f"{multiplier}x"] = {"turn_budget": budget, "success": success}
    return checkpoints


def batch_success_at_turn_budgets(summaries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not summaries:
        raise ValueError("Batch success checkpoints require at least one run.")
    checkpoints = [
        summary.get("success_at_turn_budgets") or success_at_turn_budgets(
            (2 ** summary["num_disks"]) - 1, summary["total_turns"],
            summary["total_turns"] if summary["success"] else None,
        )
        for summary in summaries
    ]
    result = {}
    for multiplier in TURN_BUDGET_MULTIPLIERS:
        key = f"{multiplier}x"
        budgets = {record[key]["turn_budget"] for record in checkpoints}
        if len(budgets) != 1:
            raise ValueError("Batch success checkpoints require the same turn budgets for every run.")
        outcomes = [record[key]["success"] for record in checkpoints]
        evaluated = sum(outcome is not None for outcome in outcomes)
        successful = sum(outcome is True for outcome in outcomes)
        result[key] = {
            "turn_budget": budgets.pop(),
            "successful_runs": successful,
            "evaluated_runs": evaluated,
            "unknown_runs": len(outcomes) - evaluated,
            "success_rate": successful / len(outcomes),
        }
    return result


def reference_progress_record(
    visited_states: Iterable[Iterable[str]],
    reference_states: list[dict[str, Any]] | None,
) -> dict[str, int | float | None]:
    if not reference_states:
        return {
            "ff_reference_state_count": None,
            "furthest_ff_reference_state_reached": None,
            "normalized_ff_reference_state_progress": None,
        }

    positions: dict[frozenset[str], int] = {}
    for state in reference_states:
        board = _board_key(state["state_after"])
        positions[board] = max(positions.get(board, 0), state["state_index"])

    count = max(state["state_index"] for state in reference_states)
    highest = max((positions.get(_board_key(state), 0) for state in visited_states), default=0)
    return {
        "ff_reference_state_count": count,
        "furthest_ff_reference_state_reached": highest,
        "normalized_ff_reference_state_progress": highest / count if count else None,
    }


def _board_key(facts: Iterable[str]) -> frozenset[str]:
    return frozenset(fact for fact in facts if fact.startswith("(on "))


def episode_summary_record(
    result: EpisodeResult,
    task,
    *,
    experiment_id: str,
    run_id: str,
    condition: str,
    model: str = "manual_or_scripted",
    model_config: dict[str, Any] | None = None,
    domain: str = "hanoi",
    problem: str | None = None,
    ff_reference_plan: tuple[str, ...] | None = None,
    ff_reference_states: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    problem_name = problem or getattr(task.problem, "name", "unknown")
    usage = _episode_usage(result)
    ff_reference_plan_length = len(ff_reference_plan) if ff_reference_plan is not None else None
    first_goal_turn = next((index for index, turn in enumerate(result.turns, start=1) if turn.goal_reached), None)
    if goal(task) <= initial_state(task):
        first_goal_turn = 0
    return {
        "success_at_turn_budgets": success_at_turn_budgets(
            (2 ** num_disks(task)) - 1, result.total_turns, first_goal_turn,
        ),
        **reference_progress_record(
            [_facts(initial_state(task))] + [_facts(turn.state_after) for turn in result.turns],
            ff_reference_states,
        ),
        "experiment_id": experiment_id,
        "run_id": run_id,
        "model": model,
        "model_config": model_config or {},
        "condition": condition,
        "domain": domain,
        "problem": problem_name,
        "num_disks": num_disks(task),
        "success": result.success,
        "termination_reason": result.termination_reason.value,
        "total_turns": result.total_turns,
        "executed_actions": result.executed_actions,
        "invalid_actions": result.invalid_actions,
        "invalid_domain_actions": _invalid_domain_actions(result),
        "ff_plan_mismatches": _ff_plan_mismatches(result),
        "immediate_undo_rejections": sum(
            turn.step_result is not None and turn.step_result.error is StepError.IMMEDIATE_UNDO
            for turn in result.turns
        ),
        "repeated_disk_rejections": sum(
            turn.step_result is not None and turn.step_result.error is StepError.REPEATED_DISK
            for turn in result.turns
        ),
        **_distance_summary(result),
        "syntax_errors": result.syntax_errors,
        "empty_responses": result.empty_responses,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
        "ff_reference_plan_length": ff_reference_plan_length,
        "trajectory_reference_plan_efficiency_ratio": _optional_ratio(
            result.executed_actions,
            ff_reference_plan_length,
        ),
    }


def batch_summary_record(summaries: list[dict[str, Any]], *, batch_run_id: str) -> dict[str, Any]:
    if not summaries:
        raise ValueError("batch summary requires at least one run summary")

    first = summaries[0]
    successful_runs = sum(1 for summary in summaries if summary.get("success") is True)
    return {
        "experiment_id": first["experiment_id"],
        "batch_run_id": batch_run_id,
        "run_ids": [summary["run_id"] for summary in summaries],
        "condition": first["condition"],
        "domain": first["domain"],
        "problem": first["problem"],
        "num_disks": first["num_disks"],
        "model": first["model"],
        "model_config": first["model_config"],
        "num_runs": len(summaries),
        "successful_runs": successful_runs,
        "success_rate": successful_runs / len(summaries),
        "success_at_turn_budgets": batch_success_at_turn_budgets(summaries),
        "enforce_goal_distance": first.get("enforce_goal_distance", False),
        "goal_distance_feedback": first.get("goal_distance_feedback", False),
        "enforce_no_undo": first.get("enforce_no_undo", False),
        "enforce_no_repeat_disk": first.get("enforce_no_repeat_disk", False),
        "avoid_rejected_distance_moves": first.get("avoid_rejected_distance_moves", False),
        "avoid_undo_moves": first.get("avoid_undo_moves", False),
        "ff_reference_state_count": first.get("ff_reference_state_count"),
        "averages": {
            **{key: _mean_summary_field(summaries, key) for key in (
                "initial_distance_to_goal", "final_distance_to_goal", "distance_increase_rejections",
                "distance_reducing_moves", "equal_distance_moves",
                "distance_increasing_moves",
            )},
            "furthest_ff_reference_state_reached": _mean_summary_field(
                summaries, "furthest_ff_reference_state_reached",
            ),
            "normalized_ff_reference_state_progress": _mean_summary_field(
                summaries, "normalized_ff_reference_state_progress",
            ),
            "total_turns": _mean_summary_field(summaries, "total_turns"),
            "total_turns_successful_runs": _mean_summary_field(
                [summary for summary in summaries if summary.get("success") is True],
                "total_turns",
            ),
            "executed_actions": _mean_summary_field(summaries, "executed_actions"),
            "invalid_actions": _mean_summary_field(summaries, "invalid_actions"),
            "invalid_domain_actions": _mean_summary_field(summaries, "invalid_domain_actions"),
            "ff_plan_mismatches": _mean_summary_field(summaries, "ff_plan_mismatches"),
            "immediate_undo_rejections": _mean_summary_field(summaries, "immediate_undo_rejections"),
            "repeated_disk_rejections": _mean_summary_field(summaries, "repeated_disk_rejections"),
            "syntax_errors": _mean_summary_field(summaries, "syntax_errors"),
            "empty_responses": _mean_summary_field(summaries, "empty_responses"),
            "input_tokens": _mean_summary_field(summaries, "input_tokens"),
            "output_tokens": _mean_summary_field(summaries, "output_tokens"),
            "total_tokens": _mean_summary_field(summaries, "total_tokens"),
            "trajectory_reference_plan_efficiency_ratio": _mean_summary_field(
                summaries,
                "trajectory_reference_plan_efficiency_ratio",
            ),
        },
    }


def _distance_summary(result: EpisodeResult) -> dict[str, Any]:
    measured_moves = []
    rejected_regressions = 0
    closer_moves = 0
    sideways_moves = 0
    farther_moves = 0
    for turn in result.turns:
        move_result = turn.step_result
        if move_result is None:
            continue
        if move_result.error is StepError.DISTANCE_INCREASE:
            rejected_regressions += 1
        if move_result.distance_to_goal_before is None:
            continue
        measured_moves.append(move_result)
        if not move_result.valid:
            continue
        if move_result.distance_to_goal_after < move_result.distance_to_goal_before:
            closer_moves += 1
        elif move_result.distance_to_goal_after == move_result.distance_to_goal_before:
            sideways_moves += 1
        else:
            farther_moves += 1
    return {
        "initial_distance_to_goal": measured_moves[0].distance_to_goal_before if measured_moves else None,
        "final_distance_to_goal": measured_moves[-1].distance_to_goal_after if measured_moves else None,
        "distance_increase_rejections": rejected_regressions,
        "distance_reducing_moves": closer_moves,
        "equal_distance_moves": sideways_moves,
        "distance_increasing_moves": farther_moves,
    }


def _episode_usage(result: EpisodeResult) -> dict[str, int | None]:
    input_tokens = _sum_usage_field(result, "input_tokens")
    output_tokens = _sum_usage_field(result, "output_tokens")
    total_tokens = _sum_usage_field(result, "total_tokens")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _sum_usage_field(result: EpisodeResult, field: str) -> int | None:
    values = []
    for turn in result.turns:
        value = provider_usage(turn.provider_metadata).get(field)
        if isinstance(value, int):
            values.append(value)
    if not values:
        return None
    return sum(values)


def _invalid_domain_actions(result: EpisodeResult) -> int:
    domain_errors = {
        StepError.UNKNOWN_ACTION,
        StepError.INVALID_PRECONDITION,
        StepError.NEGATIVE_PRECONDITION,
    }
    return sum(
        1
        for turn in result.turns
        if turn.step_result is not None
        and not turn.step_result.valid
        and turn.step_result.error in domain_errors
        and turn.parsed_action is not None
        and turn.parsed_action.name == "move"
    )


def _ff_plan_mismatches(result: EpisodeResult) -> int:
    return sum(
        1
        for turn in result.turns
        if turn.step_result is not None
        and not turn.step_result.valid
        and turn.step_result.error is StepError.FF_PLAN_MISMATCH
    )


def _mean_summary_field(summaries: list[dict[str, Any]], field: str) -> float | None:
    values = [
        summary[field]
        for summary in summaries
        if isinstance(summary.get(field), (int, float)) and not isinstance(summary.get(field), bool)
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _facts(facts: frozenset[Fact]) -> list[str]:
    return [fact.to_pddl() for fact in sorted(facts)]


def provider_usage(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    usage = metadata.get("usage") or {}
    if not isinstance(usage, dict):
        return {}
    return usage


def matches_ff_next_action(turn: TurnRecord, ff_reference_plan: tuple[str, ...] | None) -> bool | None:
    if ff_reference_plan is None or turn.step_result is None:
        return None
    step_index = _reference_position_before_turn(turn.step_result)
    if step_index >= len(ff_reference_plan):
        return None
    parsed = turn.parsed_action
    if parsed is None or parsed.key is None:
        return False
    name, args = parsed.key
    parsed_action = f"({name} {' '.join(args)})" if args else f"({name})"
    return parsed_action == ff_reference_plan[step_index]


def _reference_position_before_turn(step: StepResult) -> int:
    if step.valid:
        return max(step.step_count - 1, 0)
    return step.step_count


def _optional_ratio(numerator: int, denominator: int | None) -> float | None:
    if denominator in {None, 0}:
        return None
    return numerator / denominator

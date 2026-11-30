from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import EpisodeResult, Fact, ParsedAction, StepResult, TurnRecord
from .pddl_loader import num_disks
from .prompts import render_stack_state
from .metrics import matches_ff_next_action, provider_usage

_DISTANCE_FIELDS = (
    "distance_to_goal_before", "proposed_distance_to_goal", "distance_to_goal_after", "goal_distance_change",
    "next_solution_move_number",
)


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, sort_keys=True) + "\n")


def write_json(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def trajectory_records(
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
    enforce_ff_plan: bool = False,
) -> list[dict[str, Any]]:
    problem_name = problem or getattr(task.problem, "name", "unknown")
    return [
        turn_record(
            turn,
            task,
            experiment_id=experiment_id,
            run_id=run_id,
            condition=condition,
            model=model,
            model_config=model_config,
            domain=domain,
            problem=problem_name,
            ff_reference_plan=ff_reference_plan,
            enforce_ff_plan=enforce_ff_plan,
            termination_reason=result.termination_reason.value if index == len(result.turns) - 1 else None,
        )
        for index, turn in enumerate(result.turns)
    ]


def move_records(trajectory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "turn_index": record["turn_index"],
            "move": record["raw_response"],
            "parsed_action": record["parsed_action"],
            "syntax_valid": record["syntax_valid"],
            "action_valid": record["action_valid"],
            "error_type": record["error_type"],
            "ff_expected_action": record.get("ff_expected_action"),
            "ff_expected_move": record.get("ff_expected_move"),
            "board_before": record["board_before"],
            "board_after": record["board_after"],
            **{key: record[key] for key in _DISTANCE_FIELDS if key in record},
        }
        for record in trajectory
    ]


def turn_record(
    turn: TurnRecord,
    task,
    *,
    experiment_id: str,
    run_id: str,
    condition: str,
    model: str,
    domain: str,
    problem: str,
    model_config: dict[str, Any] | None = None,
    ff_reference_plan: tuple[str, ...] | None = None,
    enforce_ff_plan: bool = False,
    termination_reason: str | None = None,
) -> dict[str, Any]:
    parsed = turn.parsed_action
    step = turn.step_result
    usage = provider_usage(turn.provider_metadata)
    return {
        **({key: getattr(step, key) for key in _DISTANCE_FIELDS}
           if step is not None and step.distance_to_goal_before is not None else {}),
        "experiment_id": experiment_id,
        "run_id": run_id,
        "model": model,
        "model_config": model_config or {},
        "condition": condition,
        "domain": domain,
        "problem": problem,
        "num_disks": num_disks(task),
        "turn_index": turn.turn_index,
        "executed_step_index": step.step_count if step is not None else None,
        "state_before": _facts(turn.state_before),
        "board_before": render_stack_state(turn.state_before, numeric_disks=True),
        "board_after": render_stack_state(turn.state_after, numeric_disks=True),
        "raw_response": turn.raw_response,
        "parsed_action": _parsed_action(parsed),
        "syntax_valid": parsed is not None and parsed.error.value == "NONE",
        "action_valid": step.valid if step is not None else False,
        "repeated_invalid_action": turn.repeated_invalid_action,
        "error_type": _error_type(parsed, step),
        "ff_expected_action": step.ff_expected_action if step is not None else None,
        "ff_expected_move": step.ff_expected_move if step is not None else None,
        "oracle_classification": None,
        **({"matches_ff_next_action": matches_ff_next_action(turn, ff_reference_plan)}
           if enforce_ff_plan and ff_reference_plan is not None else {}),
        "plan_preserving": None,
        "state_after": _facts(turn.state_after),
        "goal_reached": turn.goal_reached,
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "latency": None,
        "provider_metadata": turn.provider_metadata,
        "termination_reason": termination_reason,
        "ff_reference_plan_length": len(ff_reference_plan) if ff_reference_plan is not None else None,
    }


def _facts(facts: frozenset[Fact]) -> list[str]:
    return [fact.to_pddl() for fact in sorted(facts)]


def _parsed_action(parsed: ParsedAction | None) -> str | None:
    if parsed is None or parsed.key is None:
        return None
    name, args = parsed.key
    return f"({name} {' '.join(args)})" if args else f"({name})"


def _error_type(parsed: ParsedAction | None, step: StepResult | None) -> str:
    if parsed is not None and parsed.error.value != "NONE":
        return parsed.error.value
    if step is not None:
        return step.error.value
    return "NONE"

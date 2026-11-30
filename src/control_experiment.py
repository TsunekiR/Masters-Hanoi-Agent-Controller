from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from .action_parser import parse_action
from .environment import SymbolicEnvironment
from .llm_agent import response_metadata
from .models import ActionParseError
from .pddl_loader import num_disks
from .prompts import render_study_native_control_prompt


def render_control_prompt(
    *,
    task,
    domain_path: str | Path,
    problem_path: str | Path,
    prompt_mode: str,
) -> str:
    return render_study_native_control_prompt(num_disks=num_disks(task))


def request_openai_plan(
    *,
    prompt: str,
    model: str,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    max_output_tokens: int = 1024,
    client: Any | None = None,
) -> tuple[str, dict[str, Any]]:
    if client is None:
        from openai import OpenAI

        client = OpenAI()

    request: dict[str, Any] = {
        "model": model,
        "input": prompt,
        "max_output_tokens": max_output_tokens,
    }
    if temperature is not None:
        request["temperature"] = temperature
    if reasoning_effort is not None:
        request["reasoning"] = {"effort": reasoning_effort}

    response = client.responses.create(**request)
    output_text = getattr(response, "output_text", None) or ""
    return output_text.strip(), response_metadata(response)


def validate_complete_plan(plan_text: str, task) -> dict[str, Any]:
    return _validate_plan_lines(_plan_lines(plan_text) or [plan_text], task)


def _validate_plan_lines(lines: list[str], task) -> dict[str, Any]:
    environment = SymbolicEnvironment(task)
    steps: list[dict[str, Any]] = []
    failure_type = None
    failure_index = None

    for index, line in enumerate(lines):
        state_before = environment.state
        parsed = parse_action(line, current_state=state_before)
        syntax_valid = parsed.error is ActionParseError.NONE
        if syntax_valid:
            move_result = environment.step(parsed.key)
            action_valid = move_result.valid
            error_type = move_result.error.value
            parsed_text = _parsed_action(parsed)
        else:
            action_valid = False
            error_type = parsed.error.value
            parsed_text = None
        steps.append(
            {
                "line_index": index,
                "raw_action": line,
                "parsed_action": parsed_text,
                "syntax_valid": syntax_valid,
                "action_valid": action_valid,
                "error_type": error_type,
                "executed_step_index": environment.step_count,
                "state_before": _facts(state_before),
                "state_after": _facts(environment.state),
                "goal_reached": environment.is_goal_reached(),
            }
        )
        if not action_valid:
            failure_type = error_type
            failure_index = index
            break
        if environment.is_goal_reached():
            break

    success = environment.is_goal_reached() and failure_type is None
    return {
        "success": success,
        "termination_reason": "GOAL_REACHED" if success else (failure_type or "PLAN_ENDED_BEFORE_GOAL"),
        "lines_returned": sum(bool(line.strip()) for line in lines),
        "validated_lines": len(steps),
        "executed_actions": environment.step_count,
        "invalid_actions": sum(1 for step in steps if step["syntax_valid"] and not step["action_valid"]),
        "syntax_errors": sum(1 for step in steps if step["error_type"] == "SYNTAX_ERROR"),
        "empty_responses": sum(1 for step in steps if step["error_type"] == "EMPTY_RESPONSE"),
        "failure_index": failure_index,
        "steps": steps,
        "final_state": _facts(environment.state),
    }


def validate_study_native_plan(plan_text: str, task) -> dict[str, Any]:
    if not plan_text.strip():
        return validate_complete_plan(plan_text, task)
    try:
        moves = _extract_native_moves(plan_text)
    except (ValueError, SyntaxError) as error:
        environment = SymbolicEnvironment(task)
        state = _facts(environment.state)
        return {
            "success": False,
            "termination_reason": "SYNTAX_ERROR",
            "lines_returned": 0,
            "validated_lines": 0,
            "executed_actions": 0,
            "invalid_actions": 0,
            "syntax_errors": 1,
            "empty_responses": 0,
            "failure_index": 0,
            "steps": [
                {
                    "line_index": 0,
                    "raw_action": plan_text,
                    "parsed_action": None,
                    "syntax_valid": False,
                    "action_valid": False,
                    "error_type": "SYNTAX_ERROR",
                    "error_detail": str(error),
                    "executed_step_index": 0,
                    "state_before": state,
                    "state_after": state,
                    "goal_reached": environment.is_goal_reached(),
                }
            ],
            "final_state": state,
        }
    return _validate_plan_lines([json.dumps(move) for move in moves], task)


def translate_study_native_plan(plan_text: str, task) -> str:
    moves = _extract_native_moves(plan_text)
    environment = SymbolicEnvironment(task)
    actions = []
    for index, move in enumerate(moves):
        parsed = parse_action(json.dumps(move), current_state=environment.state)
        if parsed.error is not ActionParseError.NONE:
            raise ValueError(f"move {index}: {parsed.error.value}")
        result = environment.step(parsed.key)
        if not result.valid:
            raise ValueError(f"move {index}: {result.error.value}")
        actions.append(result.action.to_pddl())
    return "\n".join(actions)


def control_summary_record(
    *,
    validation: dict[str, Any],
    task,
    experiment_id: str,
    run_id: str,
    condition: str,
    model: str,
    model_config: dict[str, Any],
    provider_metadata: dict[str, Any] | None,
    domain: str = "hanoi",
    problem: str | None = None,
) -> dict[str, Any]:
    usage = (provider_metadata or {}).get("usage") or {}
    problem_name = problem or getattr(task.problem, "name", "unknown")
    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "condition": condition,
        "domain": domain,
        "problem": problem_name,
        "num_disks": num_disks(task),
        "model": model,
        "model_config": model_config,
        "success": validation["success"],
        "termination_reason": validation["termination_reason"],
        "lines_returned": validation["lines_returned"],
        "validated_lines": validation["validated_lines"],
        "executed_actions": validation["executed_actions"],
        "invalid_actions": validation["invalid_actions"],
        "syntax_errors": validation["syntax_errors"],
        "empty_responses": validation["empty_responses"],
        "failure_index": validation["failure_index"],
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "provider_metadata": provider_metadata,
    }


def _plan_lines(plan_text: str) -> list[str]:
    return [line.strip() for line in plan_text.splitlines() if line.strip()]


def _extract_native_moves(plan_text: str) -> list[list[int]]:
    answer_text = plan_text.strip()
    moves_assignment = re.search(r"moves\s*=\s*(\[.*\])", answer_text, flags=re.DOTALL)
    if moves_assignment:
        answer_text = moves_assignment.group(1)
    decoded_moves = ast.literal_eval(answer_text)
    if not isinstance(decoded_moves, list):
        raise ValueError("expected a list of moves")
    moves = []
    for move in decoded_moves:
        if (not isinstance(move, list | tuple) or len(move) != 3
                or not all(type(item) is int for item in move)):
            raise ValueError("each move must contain exactly three integers")
        moves.append(list(move))
    return moves


def _parsed_action(parsed) -> str | None:
    if parsed.key is None:
        return None
    name, args = parsed.key
    return f"({name} {' '.join(args)})" if args else f"({name})"


def _facts(facts) -> list[str]:
    return [fact.to_pddl() for fact in sorted(facts)]

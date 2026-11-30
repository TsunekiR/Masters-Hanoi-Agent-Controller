from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from .agent import ScriptedAgent
from .environment import SymbolicEnvironment
from .pddl_loader import initial_state, load_task, num_disks
from .prompts import render_stack_state
from .runner import run_episode


_FF_ACTION_RE = re.compile(r"^\s*(?:step\s*)?(\d+)\s*:\s*(.+?)\s*$", re.IGNORECASE)


def run_ff(
    *,
    ff_bin: str | Path,
    domain_path: str | Path,
    problem_path: str | Path,
    timeout: int = 30,
) -> str:
    completed = subprocess.run(
        [
            str(ff_bin),
            "-o",
            str(domain_path),
            "-f",
            str(problem_path),
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=timeout,
    )
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(f"FF failed with exit code {completed.returncode}\n{output}")
    return output


def parse_ff_plan(output: str) -> tuple[str, ...]:
    actions = []
    for line in output.splitlines():
        match = _FF_ACTION_RE.match(line)
        if not match:
            continue
        action_text = match.group(2).strip()
        if not action_text:
            continue
        tokens = action_text.lower().split()
        actions.append(f"({tokens[0]} {' '.join(tokens[1:])})")
    return tuple(actions)


def ff_reference_plan(
    *,
    ff_bin: str | Path,
    domain_path: str | Path,
    problem_path: str | Path,
    timeout: int = 30,
) -> dict[str, Any]:
    raw_output = run_ff(
        ff_bin=ff_bin,
        domain_path=domain_path,
        problem_path=problem_path,
        timeout=timeout,
    )
    actions = parse_ff_plan(raw_output)
    task = load_task(domain_path, problem_path)
    result = run_episode(
        SymbolicEnvironment(task),
        ScriptedAgent(actions),
        max_turns=max(len(actions) + 1, 1),
    )
    optimal_length = hanoi_optimal_length(num_disks(task))
    return {
        "raw_output": raw_output,
        "actions": list(actions),
        "plan_length": len(actions),
        "validation_success": result.success,
        "termination_reason": result.termination_reason.value,
        "executed_actions": result.executed_actions,
        "invalid_actions": result.invalid_actions,
        "syntax_errors": result.syntax_errors,
        "optimal_length": optimal_length,
        "is_optimal": result.success and len(actions) == optimal_length,
        "reference_states": _reference_state_records(task, result)
        if result.success and result.executed_actions == len(actions) else [],
    }


def reference_state_records(task, actions: tuple[str, ...]) -> list[dict[str, Any]]:
    result = run_episode(
        SymbolicEnvironment(task), ScriptedAgent(actions),
        max_turns=max(len(actions) + 1, 1),
    )
    if not result.success or result.executed_actions != len(actions):
        raise ValueError("FF reference plan must contain only valid moves and reach the goal.")
    return _reference_state_records(task, result)


def _reference_state_records(task, result) -> list[dict[str, Any]]:
    initial = initial_state(task)
    board = render_stack_state(initial, numeric_disks=True)
    facts = [fact.to_pddl() for fact in sorted(initial)]
    records = [{
        "state_index": 0,
        "action": None,
        "board_before": board,
        "board_after": board,
        "state_before": facts,
        "state_after": facts,
        "goal_reached": not result.turns and result.success,
    }]
    for index, turn in enumerate(result.turns, start=1):
        records.append({
            "state_index": index,
            "action": turn.raw_response,
            "board_before": render_stack_state(turn.state_before, numeric_disks=True),
            "board_after": render_stack_state(turn.state_after, numeric_disks=True),
            "state_before": [fact.to_pddl() for fact in sorted(turn.state_before)],
            "state_after": [fact.to_pddl() for fact in sorted(turn.state_after)],
            "goal_reached": turn.goal_reached,
        })
    return records


def reference_paths(reference_dir: str | Path, problem_name: str) -> dict[str, Path]:
    reference_dir = Path(reference_dir)
    return {
        "raw": reference_dir / f"ff-{problem_name}.raw.txt",
        "plan": reference_dir / f"ff-{problem_name}.plan",
        "summary": reference_dir / f"ff-{problem_name}.json",
        "states": reference_dir / f"ff-{problem_name}.states.jsonl",
    }


def ensure_ff_reference_plan(
    *,
    ff_bin: str | Path,
    domain_path: str | Path,
    problem_path: str | Path,
    reference_dir: str | Path,
    problem_name: str,
    timeout: int = 30,
) -> tuple[str, ...]:
    from .logging_utils import write_json, write_jsonl

    paths = reference_paths(reference_dir, problem_name)
    if paths["plan"].exists():
        actions = read_reference_plan(paths["plan"])
        if not paths["states"].exists():
            task = load_task(domain_path, problem_path)
            write_jsonl(paths["states"], reference_state_records(task, actions))
        return actions

    reference = ff_reference_plan(
        ff_bin=ff_bin,
        domain_path=domain_path,
        problem_path=problem_path,
        timeout=timeout,
    )
    if not reference["reference_states"]:
        raise ValueError("FF did not produce a valid complete reference plan.")
    write_jsonl(paths["states"], reference["reference_states"])
    paths["raw"].parent.mkdir(parents=True, exist_ok=True)
    paths["raw"].write_text(reference["raw_output"], encoding="utf-8")
    paths["plan"].parent.mkdir(parents=True, exist_ok=True)
    paths["plan"].write_text("\n".join(reference["actions"]) + "\n", encoding="utf-8")
    write_json(
        paths["summary"],
        {
            "planner": "ff",
            "domain": "hanoi",
            "problem": problem_name,
            "ff_bin": str(ff_bin),
            "domain_path": str(domain_path),
            "problem_path": str(problem_path),
            "plan_length": reference["plan_length"],
            "optimal_length": reference["optimal_length"],
            "is_optimal": reference["is_optimal"],
            "validation_success": reference["validation_success"],
            "termination_reason": reference["termination_reason"],
            "executed_actions": reference["executed_actions"],
            "invalid_actions": reference["invalid_actions"],
            "syntax_errors": reference["syntax_errors"],
        },
    )
    return tuple(reference["actions"])


def read_reference_plan(path: str | Path) -> tuple[str, ...]:
    return tuple(
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def hanoi_optimal_length(disks: int) -> int:
    return (2**disks) - 1

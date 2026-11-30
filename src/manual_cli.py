from __future__ import annotations

import argparse
from pathlib import Path

if __package__ in {None, ""}:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.agent import ManualAgent
    from src.environment import SymbolicEnvironment
    from src.pddl_loader import load_task
    from src.runner import run_episode
else:
    from .agent import ManualAgent
    from .environment import SymbolicEnvironment
    from .pddl_loader import load_task
    from .runner import run_episode


def _print_action_feedback(result) -> None:
    print()
    print("LAST ACTION RESULT:", "VALID" if result.valid else "INVALID")
    print(f"LAST ERROR TYPE: {result.error.value}")
    print(f"STATE CHANGED: {result.state_before != result.state_after}")
    print(f"EXECUTED ACTION COUNT: {result.step_count}")
    print(f"GOAL REACHED: {result.goal_reached}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a manual Tower of Hanoi planning episode.")
    parser.add_argument("--disks", type=int, default=3, help="Hanoi problem size to load.")
    parser.add_argument("--max-turns", type=int, default=100, help="Maximum proposed actions.")
    parser.add_argument("--domain", type=Path, default=Path("pddls/domain/hanoi.pddl"))
    parser.add_argument("--problems-dir", type=Path, default=Path("pddls/problem"))
    args = parser.parse_args()

    problem_path = args.problems_dir / f"hanoi-{args.disks}.pddl"
    task = load_task(args.domain, problem_path)
    environment = SymbolicEnvironment(task)
    result = run_episode(environment, ManualAgent(), max_turns=args.max_turns)

    if result.turns and result.turns[-1].step_result is not None:
        _print_action_feedback(result.turns[-1].step_result)

    print()
    print("EPISODE FINISHED")
    print(f"SUCCESS: {result.success}")
    print(f"TERMINATION: {result.termination_reason.value}")
    print(f"TOTAL TURNS: {result.total_turns}")
    print(f"EXECUTED ACTIONS: {result.executed_actions}")
    print(f"INVALID ACTIONS: {result.invalid_actions}")
    print(f"SYNTAX ERRORS: {result.syntax_errors}")
    print(f"EMPTY RESPONSES: {result.empty_responses}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

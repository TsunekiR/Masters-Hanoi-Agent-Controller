from __future__ import annotations

import argparse
from pathlib import Path

if __package__ in {None, ""}:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.ff_planner import ff_reference_plan
    from src.logging_utils import write_json, write_jsonl
else:
    from .ff_planner import ff_reference_plan
    from .logging_utils import write_json, write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and validate an FF reference plan.")
    parser.add_argument("--ff-bin", type=Path, default=Path("FF-v2.3/ff"))
    parser.add_argument("--disks", type=int, default=3)
    parser.add_argument("--domain-path", type=Path, default=Path("pddls/domain/hanoi.pddl"))
    parser.add_argument("--problems-dir", type=Path, default=Path("pddls/problem"))
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--raw-out", type=Path, default=Path("results/reference/ff-hanoi3.raw.txt"))
    parser.add_argument("--plan-out", type=Path, default=Path("results/reference/ff-hanoi3.plan"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/reference/ff-hanoi3.json"))
    parser.add_argument("--states-out", type=Path, help="Reference states JSONL path; defaults beside --plan-out.")
    args = parser.parse_args()

    problem_name = f"hanoi-{args.disks}"
    problem_path = args.problems_dir / f"{problem_name}.pddl"
    reference = ff_reference_plan(
        ff_bin=args.ff_bin,
        domain_path=args.domain_path,
        problem_path=problem_path,
        timeout=args.timeout,
    )
    summary = {
        "planner": "ff",
        "domain": "hanoi",
        "problem": problem_name,
        "num_disks": args.disks,
        "ff_bin": str(args.ff_bin),
        "domain_path": str(args.domain_path),
        "problem_path": str(problem_path),
        "plan_length": reference["plan_length"],
        "optimal_length": reference["optimal_length"],
        "is_optimal": reference["is_optimal"],
        "validation_success": reference["validation_success"],
        "termination_reason": reference["termination_reason"],
        "executed_actions": reference["executed_actions"],
        "invalid_actions": reference["invalid_actions"],
        "syntax_errors": reference["syntax_errors"],
    }

    args.raw_out.parent.mkdir(parents=True, exist_ok=True)
    args.raw_out.write_text(reference["raw_output"], encoding="utf-8")
    args.plan_out.parent.mkdir(parents=True, exist_ok=True)
    args.plan_out.write_text("\n".join(reference["actions"]) + "\n", encoding="utf-8")
    write_json(args.summary_out, summary)
    states_out = args.states_out or args.plan_out.with_suffix(".states.jsonl")
    if reference["reference_states"]:
        write_jsonl(states_out, reference["reference_states"])

    print("FF REFERENCE PLAN FINISHED")
    print(f"VALIDATION SUCCESS: {summary['validation_success']}")
    print(f"PLAN LENGTH: {summary['plan_length']}")
    print(f"OPTIMAL LENGTH: {summary['optimal_length']}")
    print(f"IS OPTIMAL: {summary['is_optimal']}")
    print(f"PLAN: {args.plan_out}")
    print(f"RAW OUTPUT: {args.raw_out}")
    print(f"SUMMARY: {args.summary_out}")
    if reference["reference_states"]:
        print(f"STATES: {states_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

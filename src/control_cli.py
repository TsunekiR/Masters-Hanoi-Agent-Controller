from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__ in {None, ""}:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.control_experiment import (
        control_summary_record,
        render_control_prompt,
        request_openai_plan,
        validate_study_native_plan,
    )
    from src.logging_utils import write_json
    from src.pddl_loader import load_task
else:
    from .control_experiment import (
        control_summary_record,
        render_control_prompt,
        request_openai_plan,
        validate_study_native_plan,
    )
    from .logging_utils import write_json
    from .pddl_loader import load_task


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a one-shot complete-plan control experiment.")
    parser.add_argument("--agent", choices=("openai", "file"), default="openai")
    parser.add_argument("--plan-file", type=Path, help="Validate a saved one-shot plan instead of calling OpenAI.")
    parser.add_argument("--disks", type=int, default=3)
    parser.add_argument("--domain-path", type=Path, default=Path("pddls/domain/hanoi.pddl"))
    parser.add_argument("--problems-dir", type=Path, default=Path("pddls/problem"))
    parser.add_argument("--experiment-id", default="phase1-control")
    parser.add_argument("--run-id", default="control-001")
    parser.add_argument("--condition", default="one_shot_no_feedback")
    parser.add_argument("--model", default="gpt-5")
    parser.add_argument("--temperature", type=float)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        help="Reasoning effort for reasoning-capable OpenAI models.",
    )
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument(
        "--prompt-mode",
        choices=("study_native",),
        default="study_native",
        help="Prompt style for the one-shot request.",
    )
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--show-output", action="store_true")
    parser.add_argument("--debug-openai", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=Path("results/control/control-001.json"))
    args = parser.parse_args()

    problem_name = f"hanoi-{args.disks}"
    problem_path = args.problems_dir / f"{problem_name}.pddl"
    task = load_task(args.domain_path, problem_path)
    prompt = render_control_prompt(
        task=task,
        domain_path=args.domain_path,
        problem_path=problem_path,
        prompt_mode=args.prompt_mode,
    )
    model_config = {
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
        "max_output_tokens": args.max_output_tokens,
        "prompt_mode": args.prompt_mode,
    }

    if args.agent == "file":
        if args.plan_file is None:
            raise SystemExit("--agent file requires --plan-file")
        raw_output = args.plan_file.read_text(encoding="utf-8").strip()
        provider_metadata = None
        model = "file"
        model_config = {}
    else:
        raw_output, provider_metadata = request_openai_plan(
            prompt=prompt,
            model=args.model,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_output_tokens,
        )
        model = args.model

    validation = validate_study_native_plan(raw_output, task)
    summary = control_summary_record(
        validation=validation,
        task=task,
        experiment_id=args.experiment_id,
        run_id=args.run_id,
        condition=args.condition,
        model=model,
        model_config=model_config,
        provider_metadata=provider_metadata,
        problem=problem_name,
    )
    summary["raw_output"] = raw_output
    summary["validation_steps"] = validation["steps"]
    summary["final_state"] = validation["final_state"]
    write_json(args.summary_out, summary)

    if args.show_prompt:
        print("CONTROL PROMPT:")
        print(prompt)
        print()
    if args.show_output:
        print("AGENT COMPLETE PLAN OUTPUT:")
        print(raw_output if raw_output else "<EMPTY RESPONSE>")
        print()
    if args.debug_openai:
        print("PROVIDER DEBUG:")
        print(json.dumps(provider_metadata or {}, indent=2, sort_keys=True))
        print()

    print("CONTROL EXPERIMENT FINISHED")
    print(f"SUCCESS: {summary['success']}")
    print(f"TERMINATION: {summary['termination_reason']}")
    print(f"LINES RETURNED: {summary['lines_returned']}")
    print(f"VALIDATED LINES: {summary['validated_lines']}")
    print(f"EXECUTED ACTIONS: {summary['executed_actions']}")
    print(f"INVALID ACTIONS: {summary['invalid_actions']}")
    print(f"SYNTAX ERRORS: {summary['syntax_errors']}")
    print(f"EMPTY RESPONSES: {summary['empty_responses']}")
    print(f"SUMMARY LOG: {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

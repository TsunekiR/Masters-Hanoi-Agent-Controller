from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

if __package__ in {None, ""}:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.environment import SymbolicEnvironment
    from src.experiment import run_experiments
    from src.prompts import FEEDBACK_MODES, PROMPT_MODES, render_full_natural_language_feedback_prompt
else:
    from .environment import SymbolicEnvironment
    from .experiment import run_experiments
    from .prompts import FEEDBACK_MODES, PROMPT_MODES, render_full_natural_language_feedback_prompt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run scripted, random, or OpenAI planning experiments and write JSON logs.")
    parser.add_argument("--agent", choices=("scripted", "random", "openai"), default="scripted")
    parser.add_argument(
        "--avoid-undo-moves", action="store_true",
        help="Random agent: exclude reversals of the last executed move before selection, without spending turns on undo attempts.",
    )
    parser.add_argument(
        "--avoid-rejected-distance-moves", action="store_true",
        help="Random agent: remember distance-increase rejections per board and never propose them there again. Requires --enforce-goal-distance.",
    )
    parser.add_argument(
        "--seed", type=int,
        help="Random-agent base seed. Batch run i uses seed + i, starting at zero; default: unseeded.",
    )
    parser.add_argument("--disks", type=int, default=3, help="Hanoi problem size to load.")
    parser.add_argument(
        "--enforce-no-undo", action="store_true",
        help="Reject a legal move that undoes the last executed move.",
    )
    parser.add_argument(
        "--enforce-no-repeat-disk", action="store_true",
        help="Reject a legal move of the same disk as the last executed move.",
    )
    parser.add_argument("--plan-file", type=Path, help="Text file with one action per line.")
    parser.add_argument(
        "--use-known-hanoi3-plan",
        action="store_true",
        help="Run the built-in optimal 3-disk Hanoi plan.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        help="Maximum proposed actions. Defaults to 4 * (2^disks - 1).",
    )
    parser.add_argument("--domain-path", type=Path, default=Path("pddls/domain/hanoi.pddl"))
    parser.add_argument("--problems-dir", type=Path, default=Path("pddls/problem"))
    parser.add_argument("--ff-bin", type=Path, default=Path("FF-v2.3/ff"))
    parser.add_argument("--reference-dir", type=Path, default=Path("results/reference"))
    parser.add_argument("--ff-timeout", type=int, default=30)
    parser.add_argument(
        "--no-ff-reference",
        action="store_true",
        help="Do not load or generate an FF reference plan for this run.",
    )
    parser.add_argument(
        "--enforce-ff-plan",
        action="store_true",
        help="Reject syntactically valid moves unless they match the next hidden FF reference-plan action.",
    )
    parser.add_argument(
        "--reveal-ff-correction",
        action="store_true",
        help="With --enforce-ff-plan, reveal the correct next FF move in feedback after an FF mismatch.",
    )
    parser.add_argument(
        "--enforce-goal-distance", action="store_true",
        help="Reject legal moves that increase exact goal distance; equal-distance moves are allowed.",
    )
    parser.add_argument(
        "--goal-distance-feedback", action="store_true",
        help="Execute all legal moves and report whether they get closer, farther, or keep goal distance unchanged.",
    )
    parser.add_argument("--experiment-id", default="phase1")
    parser.add_argument("--run-id", default="run-001")
    parser.add_argument(
        "--num-runs",
        type=int,
        default=1,
        help="Number of independent sequential runs. Batch run IDs become <run-id>-001, <run-id>-002, ...",
    )
    parser.add_argument("--condition", default="symbolic_validator")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        help="Reasoning effort for reasoning-capable OpenAI models.",
    )
    parser.add_argument("--max-output-tokens", type=int, default=64)
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="full_natural_language",
        help="Prompt style for OpenAI runs.",
    )
    parser.add_argument(
        "--show",
        choices=("none", "agent-output", "feedback", "both"),
        default="none",
        help="Print agent outputs, environment feedback prompts, or both.",
    )
    parser.add_argument(
        "--include-recent-valid-moves",
        action="store_true",
        help="Include the last three valid executed moves in each feedback prompt.",
    )
    parser.add_argument(
        "--feedback-mode", choices=FEEDBACK_MODES, default="baseline",
        help="Optional strategy tip in feedback; initial prompts are unchanged.",
    )
    parser.add_argument(
        "--debug-openai",
        action="store_true",
        help="Print sanitized OpenAI response diagnostics for each turn.",
    )
    parser.add_argument(
        "--trajectory-out",
        type=Path,
        help="Trajectory JSONL path. Defaults to results/runs/<run-id>.jsonl.",
    )
    parser.add_argument(
        "--moves-out",
        type=Path,
        help="Compact JSONL log with moves, validity, boards, and goal distances. Defaults beside --trajectory-out.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        help="Summary JSON path. Defaults to results/summaries/<run-id>.json.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        for event in run_experiments(args):
            if event["kind"] == "run":
                _print_run(args, event)
            else:
                _print_batch(event)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    return 0


def _print_run(args: argparse.Namespace, run: dict) -> None:
    result = run["result"]
    environment = run["environment"]
    initial_prompt = run["initial_prompt"]
    summary = run["summary"]
    current_run_id = run["run_id"]
    max_turns = run["max_turns"]
    trajectory_out = run["trajectory_out"]
    moves_out = run["moves_out"]
    summary_out = run["summary_out"]
    _print_requested_details(
        args.show, result, environment, args.prompt_mode, initial_prompt,
        include_recent_valid_moves=args.include_recent_valid_moves,
        feedback_mode=args.feedback_mode,
    )
    if args.debug_openai:
        _print_provider_debug(result)

    print("EPISODE FINISHED")
    print(f"RUN ID: {current_run_id}")
    print(f"SUCCESS: {result.success}")
    print(f"TERMINATION: {result.termination_reason.value}")
    print(f"TOTAL TURNS: {result.total_turns}")
    print(f"MAX TURNS: {max_turns}")
    print(f"EXECUTED ACTIONS: {result.executed_actions}")
    print(f"INVALID ACTIONS: {result.invalid_actions}")
    print(f"SYNTAX ERRORS: {result.syntax_errors}")
    print(f"EMPTY RESPONSES: {result.empty_responses}")
    if summary["furthest_ff_reference_state_reached"] is not None:
        print(
            f"HIGHEST REFERENCE STATE: {summary['furthest_ff_reference_state_reached']}"
            f"/{summary['ff_reference_state_count']}"
        )
    print(f"TRAJECTORY LOG: {trajectory_out}")
    print(f"MOVES LOG: {moves_out}")
    print(f"SUMMARY LOG: {summary_out}")


def _print_batch(event: dict) -> None:
    batch_summary = event["summary"]
    batch_summary_out = event["summary_out"]
    print("BATCH SUMMARY FINISHED")
    print(f"BATCH RUN ID: {batch_summary['batch_run_id']}")
    print(f"NUM RUNS: {batch_summary['num_runs']}")
    print(f"SUCCESS RATE: {batch_summary['success_rate']}")
    print(f"BATCH SUMMARY LOG: {batch_summary_out}")


def _print_requested_details(
    show: str,
    result,
    environment: SymbolicEnvironment,
    prompt_mode: str,
    initial_prompt: str | None = None,
    *,
    include_recent_valid_moves: bool = False,
    feedback_mode: str = "baseline",
) -> None:
    if show == "none":
        return

    show_agent_output = show in {"agent-output", "both"}
    show_feedback = show in {"feedback", "both"}
    if show_feedback and initial_prompt is not None:
        print()
        print("INITIAL PROMPT:")
        print(initial_prompt)

    recent_valid_moves: list[str] = []
    for turn in result.turns:
        if turn.step_result is not None and turn.step_result.valid:
            recent_valid_moves.append(turn.raw_response.strip())
            recent_valid_moves = recent_valid_moves[-3:]
        if show_agent_output:
            print()
            print(f"AGENT OUTPUT TURN {turn.turn_index}:")
            print(_display_text(turn.raw_response))
        if show_feedback and turn.step_result is not None:
            print()
            print(f"ENVIRONMENT FEEDBACK AFTER TURN {turn.turn_index}:")
            render_feedback = _feedback_renderer(prompt_mode, feedback_mode)
            print(
                render_feedback(
                    previous_action_text=turn.raw_response or "",
                    parsed_action=turn.parsed_action,
                    step_result=turn.step_result,
                    current_state=turn.state_after,
                    goal=environment.goal_facts,
                    repeated_invalid_action=turn.repeated_invalid_action,
                    recent_valid_moves=tuple(recent_valid_moves) if include_recent_valid_moves else None,
                )
            )

def _feedback_renderer(prompt_mode: str, feedback_mode: str = "baseline"):
    return partial(
        render_full_natural_language_feedback_prompt,
        prompt_mode=prompt_mode, feedback_mode=feedback_mode,
    )

def _display_text(text: str | None) -> str:
    if text is None:
        return "<NO RESPONSE>"
    if text == "":
        return "<EMPTY RESPONSE>"
    return text

def _print_provider_debug(result) -> None:
    for turn in result.turns:
        print()
        print(f"PROVIDER DEBUG TURN {turn.turn_index}:")
        print(json.dumps(turn.provider_metadata or {}, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())

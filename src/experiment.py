from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .agent import RandomAgent, ScriptedAgent
from .environment import SymbolicEnvironment
from .ff_planner import ensure_ff_reference_plan, hanoi_optimal_length, reference_paths
from .llm_agent import OpenAIChatAgent
from .logging_utils import move_records, trajectory_records, write_json, write_jsonl
from .metrics import batch_summary_record, episode_summary_record
from .pddl_loader import load_task
from .prompts import render_full_natural_language_initial_prompt
from .runner import run_episode


KNOWN_HANOI3_PLAN = (
    "(move d1 d2 peg3)",
    "(move d2 d3 peg2)",
    "(move d1 peg3 d2)",
    "(move d3 peg1 peg3)",
    "(move d1 d2 peg1)",
    "(move d2 peg2 d3)",
    "(move d1 peg1 d2)",
)


def run_experiments(args: Any) -> Iterator[dict[str, Any]]:
    if args.num_runs < 1:
        raise ValueError("--num-runs must be at least 1")
    if getattr(args, "avoid_undo_moves", False) and args.agent != "random":
        raise ValueError("--avoid-undo-moves requires --agent random.")
    if getattr(args, "avoid_rejected_distance_moves", False):
        if args.agent != "random" or not args.enforce_goal_distance:
            raise ValueError("--avoid-rejected-distance-moves requires --agent random and --enforce-goal-distance.")
    if getattr(args, "seed", None) is not None and args.agent != "random":
        raise ValueError("--seed requires --agent random.")
    if args.enforce_goal_distance and args.enforce_ff_plan:
        raise ValueError("--enforce-goal-distance cannot be combined with --enforce-ff-plan.")
    if args.goal_distance_feedback and (args.enforce_goal_distance or args.enforce_ff_plan):
        raise ValueError("--goal-distance-feedback cannot be combined with --enforce-goal-distance or --enforce-ff-plan.")

    if args.reveal_ff_correction and not args.enforce_ff_plan:
        raise ValueError("--reveal-ff-correction requires --enforce-ff-plan.")

    problem_name = f"hanoi-{args.disks}"
    problem_path = args.problems_dir / f"{problem_name}.pddl"
    task = load_task(args.domain_path, problem_path)
    max_turns = args.max_turns if args.max_turns is not None else _default_max_turns(args.disks)
    model_name = _model_name(args)
    model_config = _model_config(args)

    ff_reference_plan = None
    ff_reference_states = None
    if not args.no_ff_reference:
        ff_reference_plan = ensure_ff_reference_plan(
            ff_bin=args.ff_bin,
            domain_path=args.domain_path,
            problem_path=problem_path,
            reference_dir=args.reference_dir,
            problem_name=problem_name,
            timeout=args.ff_timeout,
        )
        states_path = reference_paths(args.reference_dir, problem_name)["states"]
        ff_reference_states = [
            json.loads(line) for line in states_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    if args.enforce_ff_plan and ff_reference_plan is None:
        raise ValueError("--enforce-ff-plan requires an FF reference plan. Remove --no-ff-reference.")

    run_summaries = []
    for run_index in range(args.num_runs):
        episode_id = _run_id_for_index(args.run_id, run_index, args.num_runs)
        trajectory_path = _trajectory_out_for_run(args, episode_id, run_index)
        moves_path = _moves_out_for_run(args, trajectory_path, run_index)
        summary_path = _summary_out_for_run(args, episode_id, run_index)

        hanoi_env = SymbolicEnvironment(
            task, enforce_goal_distance=args.enforce_goal_distance,
            goal_distance_feedback=args.goal_distance_feedback,
            enforce_no_undo=getattr(args, "enforce_no_undo", False),
            enforce_no_repeat_disk=getattr(args, "enforce_no_repeat_disk", False),
        )
        initial_goal_distance = hanoi_env.distance_to_goal
        base_seed = getattr(args, "seed", None)
        random_seed = base_seed + run_index if base_seed is not None else None
        agent = _build_agent(args, problem_path, task, hanoi_env, random_seed=random_seed)
        initial_prompt = None if args.agent == "random" else _render_initial_prompt(
            args.prompt_mode,
            args.domain_path,
            problem_path,
            task,
            hanoi_env,
        )
        episode_result = run_episode(
            hanoi_env,
            agent,
            max_turns=max_turns,
            ff_reference_plan=ff_reference_plan,
            enforce_ff_plan=args.enforce_ff_plan,
            reveal_ff_correction=args.reveal_ff_correction,
        )

        turn_records = trajectory_records(
            episode_result,
            task,
            experiment_id=args.experiment_id,
            run_id=episode_id,
            condition=args.condition,
            model=model_name,
            model_config=model_config,
            domain="hanoi",
            problem=problem_name,
            ff_reference_plan=ff_reference_plan,
            enforce_ff_plan=args.enforce_ff_plan,
        )
        run_summary = episode_summary_record(
            episode_result,
            task,
            experiment_id=args.experiment_id,
            run_id=episode_id,
            condition=args.condition,
            model=model_name,
            model_config=model_config,
            domain="hanoi",
            problem=problem_name,
            ff_reference_plan=ff_reference_plan,
            ff_reference_states=ff_reference_states,
        )
        run_summary["enforce_goal_distance"] = args.enforce_goal_distance
        run_summary["goal_distance_feedback"] = args.goal_distance_feedback
        run_summary["enforce_no_undo"] = hanoi_env.enforce_no_undo
        run_summary["enforce_no_repeat_disk"] = hanoi_env.enforce_no_repeat_disk
        if args.agent == "random":
            run_summary["random_seed"] = random_seed
            run_summary["avoid_rejected_distance_moves"] = getattr(args, "avoid_rejected_distance_moves", False)
            run_summary["avoid_undo_moves"] = getattr(args, "avoid_undo_moves", False)
        if hanoi_env.initial_distance_to_goal is not None:
            run_summary["initial_distance_to_goal"] = initial_goal_distance
            run_summary["final_distance_to_goal"] = hanoi_env.distance_to_goal
        write_jsonl(trajectory_path, turn_records)
        write_jsonl(moves_path, move_records(turn_records))
        write_json(summary_path, run_summary)
        run_summaries.append(run_summary)

        yield {
            "kind": "run", "run_id": episode_id, "result": episode_result,
            "environment": hanoi_env, "initial_prompt": initial_prompt,
            "summary": run_summary, "max_turns": max_turns,
            "trajectory_out": trajectory_path, "moves_out": moves_path, "summary_out": summary_path,
        }
    if args.num_runs > 1:
        batch_summary_out = _batch_summary_out_for_run(args)
        batch_summary = batch_summary_record(run_summaries, batch_run_id=args.run_id)
        if args.agent == "random":
            batch_summary["random_seeds"] = [run_summary["random_seed"] for run_summary in run_summaries]
        write_json(batch_summary_out, batch_summary)
        yield {"kind": "batch", "summary": batch_summary, "summary_out": batch_summary_out}


def _load_actions(args: Any) -> tuple[str, ...]:
    if args.use_known_hanoi3_plan:
        if args.disks != 3:
            raise ValueError("--use-known-hanoi3-plan requires --disks 3")
        return KNOWN_HANOI3_PLAN

    if args.plan_file is None:
        raise ValueError("Provide --plan-file or --use-known-hanoi3-plan")

    return tuple(
        line.strip()
        for line in args.plan_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )

def _build_agent(args: Any, problem_path: Path, task, environment: SymbolicEnvironment, *, random_seed=None):
    if args.agent == "random":
        return RandomAgent(
            environment.actions.values(), seed=random_seed,
            avoid_rejected_distance_moves=getattr(args, "avoid_rejected_distance_moves", False),
            avoid_undo_moves=getattr(args, "avoid_undo_moves", False),
        )
    if args.agent == "openai":
        return OpenAIChatAgent(
            domain_path=args.domain_path,
            problem_path=problem_path,
            model=_model_name(args),
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_output_tokens,
            prompt_mode=args.prompt_mode,
            include_recent_valid_moves=args.include_recent_valid_moves,
            feedback_mode=args.feedback_mode,
            task=task,
        )
    return ScriptedAgent(_load_actions(args))

def _model_name(args: Any) -> str:
    if args.agent == "random":
        return "random"
    if args.model is not None:
        return args.model
    if args.agent == "openai":
        return "gpt-5"
    return "scripted"

def _model_config(args: Any) -> dict[str, object]:
    restrictions = {
        key: True for key in ("enforce_no_undo", "enforce_no_repeat_disk")
        if getattr(args, key, False)
    }
    if args.agent == "random":
        remember_distance_rejections = getattr(args, "avoid_rejected_distance_moves", False)
        skip_undo_moves = getattr(args, "avoid_undo_moves", False)
        random_move_policy = "uniform_legal_moves"
        if remember_distance_rejections:
            random_move_policy += "_excluding_known_distance_rejections"
        if skip_undo_moves:
            random_move_policy += "_excluding_undo_moves"
        return {
            "selection_policy": random_move_policy,
            "avoid_rejected_distance_moves": remember_distance_rejections,
            "avoid_undo_moves": skip_undo_moves,
            "base_seed": getattr(args, "seed", None),
            "enforce_goal_distance": args.enforce_goal_distance,
            "goal_distance_feedback": args.goal_distance_feedback,
            **restrictions,
        }
    if args.agent == "openai":
        return {
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort,
            "max_output_tokens": args.max_output_tokens,
            "prompt_mode": args.prompt_mode,
            "include_recent_valid_moves": args.include_recent_valid_moves,
            "feedback_mode": args.feedback_mode,
            "enforce_goal_distance": args.enforce_goal_distance,
            "goal_distance_feedback": args.goal_distance_feedback,
            **({"algorithm_move_counter": "goal_distance"} if args.prompt_mode == "natural_language_algorithm" else {}),
            **restrictions,
        }
    return restrictions | {
        key: True for key, enabled in (
            ("enforce_goal_distance", args.enforce_goal_distance),
            ("goal_distance_feedback", args.goal_distance_feedback),
        ) if enabled
    }

def _default_max_turns(disks: int) -> int:
    return 4 * hanoi_optimal_length(disks)

def _default_trajectory_out(run_id: str) -> Path:
    return Path("results/runs") / f"{run_id}.jsonl"

def _default_moves_out(trajectory_out: Path) -> Path:
    if trajectory_out.suffix == ".jsonl":
        return trajectory_out.with_name(f"{trajectory_out.stem}-moves.jsonl")
    return trajectory_out.with_name(f"{trajectory_out.name}-moves.jsonl")

def _default_summary_out(run_id: str) -> Path:
    return Path("results/summaries") / f"{run_id}.json"

def _run_id_for_index(base_run_id: str, run_index: int, num_runs: int) -> str:
    if num_runs == 1:
        return base_run_id
    return f"{base_run_id}-{run_index + 1:03d}"

def _trajectory_out_for_run(args: Any, run_id: str, run_index: int) -> Path:
    if args.trajectory_out is None:
        return _default_trajectory_out(run_id)
    if args.num_runs == 1:
        return args.trajectory_out
    return _numbered_path(args.trajectory_out, run_index + 1)

def _moves_out_for_run(args: Any, trajectory_out: Path, run_index: int) -> Path:
    if args.moves_out is None:
        return _default_moves_out(trajectory_out)
    if args.num_runs == 1:
        return args.moves_out
    return _numbered_path(args.moves_out, run_index + 1)

def _summary_out_for_run(args: Any, run_id: str, run_index: int) -> Path:
    if args.summary_out is None:
        return _default_summary_out(run_id)
    if args.num_runs == 1:
        return args.summary_out
    return _numbered_path(args.summary_out, run_index + 1)

def _batch_summary_out_for_run(args: Any) -> Path:
    if args.summary_out is None:
        return _default_batch_summary_out(args.run_id)
    return _batch_path(args.summary_out)

def _default_batch_summary_out(run_id: str) -> Path:
    return Path("results/summaries") / f"{run_id}-batch.json"

def _batch_path(path: Path) -> Path:
    if path.suffix:
        return path.with_name(f"{path.stem}-batch{path.suffix}")
    return path.with_name(f"{path.name}-batch")

def _numbered_path(path: Path, run_number: int) -> Path:
    if path.suffix:
        return path.with_name(f"{path.stem}-{run_number}{path.suffix}")
    return path.with_name(f"{path.name}-{run_number}")

def _render_initial_prompt(
    prompt_mode: str,
    domain_path: Path,
    problem_path: Path,
    task,
    environment: SymbolicEnvironment,
) -> str:
    return render_full_natural_language_initial_prompt(
        current_state=environment.state,
        goal=environment.goal_facts,
        prompt_mode=prompt_mode,
        initial_distance_to_goal=environment.initial_distance_to_goal,
        current_distance_to_goal=environment.distance_to_goal,
    )

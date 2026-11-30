from __future__ import annotations

from .action_parser import parse_action
from .agent import Agent
from .environment import SymbolicEnvironment
from .models import (
    ActionParseError,
    EpisodeResult,
    Fact,
    Observation,
    StepError,
    StepResult,
    TerminationReason,
    TurnRecord,
)


def run_episode(
    environment: SymbolicEnvironment,
    agent: Agent,
    max_turns: int = 100,
    *,
    ff_reference_plan: tuple[str, ...] | None = None,
    enforce_ff_plan: bool = False,
    reveal_ff_correction: bool = False,
) -> EpisodeResult:
    if enforce_ff_plan and (environment.enforce_goal_distance or environment.goal_distance_feedback):
        raise ValueError("Goal-distance modes cannot be combined with FF-plan enforcement.")
    if getattr(agent, "requires_goal_distance", False):
        environment.enable_goal_distance_tracking()
    turn_records: list[TurnRecord] = []
    last_result: StepResult | None = None
    last_move_text: str | None = None
    last_parsed_move = None
    last_was_repeated_invalid = False
    recent_moves: list[str] = []

    for turn_index in range(max_turns):
        board_before = environment.state
        turn_context = Observation(
            turn_index=turn_index,
            executed_step_index=environment.step_count,
            current_state=board_before,
            goal=environment.goal_facts,
            previous_result=last_result,
            previous_action_text=last_move_text,
            previous_parsed_action=last_parsed_move,
            previous_repeated_invalid_action=last_was_repeated_invalid,
            recent_valid_moves=tuple(recent_moves),
            initial_distance_to_goal=environment.initial_distance_to_goal,
            distance_to_goal=environment.distance_to_goal,
        )
        agent_output = agent.next_action(turn_context)
        if agent_output is None:
            return _episode_result(turn_records, TerminationReason.AGENT_STOPPED)

        proposed_move = parse_action(agent_output, current_state=board_before)
        if proposed_move.error is ActionParseError.NONE:
            move_result = _step_with_optional_ff_enforcement(
                environment,
                proposed_move.key,
                ff_reference_plan=ff_reference_plan,
                enforce_ff_plan=enforce_ff_plan,
                reveal_ff_correction=reveal_ff_correction,
            )
        else:
            move_result = StepResult(
                action=None,
                action_found=False,
                valid=False,
                error=StepError.UNKNOWN_ACTION,
                state_before=board_before,
                state_after=board_before,
                step_count=environment.step_count,
                goal_reached=environment.is_goal_reached(),
                distance_to_goal_before=environment.distance_to_goal,
                distance_to_goal_after=environment.distance_to_goal,
                initial_distance_to_goal=environment.initial_distance_to_goal,
            )

        repeated_invalid_action = _is_repeated_invalid_action(
            previous_result=last_result,
            previous_parsed_action=last_parsed_move,
            parsed_action=proposed_move,
            step_result=move_result,
            state_before=board_before,
        )
        turn_record = TurnRecord(
            turn_index=turn_index,
            raw_response=agent_output,
            parsed_action=proposed_move,
            step_result=move_result,
            state_before=board_before,
            state_after=environment.state,
            goal_reached=environment.is_goal_reached(),
            repeated_invalid_action=repeated_invalid_action,
            provider_metadata=getattr(agent, "last_metadata", None),
        )
        turn_records.append(turn_record)
        if move_result.valid:
            recent_moves.append(agent_output.strip())
            recent_moves = recent_moves[-3:]
        last_result = move_result
        last_move_text = agent_output
        last_parsed_move = proposed_move
        last_was_repeated_invalid = repeated_invalid_action

        if environment.is_goal_reached():
            return _episode_result(turn_records, TerminationReason.GOAL_REACHED)

    return _episode_result(turn_records, TerminationReason.MAX_TURNS_REACHED)


def _step_with_optional_ff_enforcement(
    environment: SymbolicEnvironment,
    action_key: tuple[str, tuple[str, ...]] | None,
    *,
    ff_reference_plan: tuple[str, ...] | None,
    enforce_ff_plan: bool,
    reveal_ff_correction: bool,
) -> StepResult:
    if not enforce_ff_plan or ff_reference_plan is None:
        return environment.step(action_key)

    expected_action = _expected_ff_action(environment.step_count, ff_reference_plan)
    proposed_action = _action_text(action_key)
    if expected_action is not None and proposed_action != expected_action:
        state_before = environment.state
        action = environment.actions.get(action_key) if action_key is not None else None
        proposed_distance = None
        if (action is not None and action.preconditions <= state_before
                and not action.negative_preconditions & state_before):
            candidate_state = frozenset((state_before - action.delete_effects) | action.add_effects)
            proposed_distance = environment.distance_for(candidate_state)
        return StepResult(
            action=action,
            action_found=action is not None,
            valid=False,
            error=StepError.FF_PLAN_MISMATCH,
            state_before=state_before,
            state_after=state_before,
            step_count=environment.step_count,
            goal_reached=environment.is_goal_reached(),
            ff_expected_action=expected_action if reveal_ff_correction else None,
            ff_expected_move=_native_move_text(expected_action, state_before) if reveal_ff_correction else None,
            distance_to_goal_before=environment.distance_to_goal,
            proposed_distance_to_goal=proposed_distance,
            distance_to_goal_after=environment.distance_to_goal,
            initial_distance_to_goal=environment.initial_distance_to_goal,
        )

    return environment.step(action_key)


def _expected_ff_action(step_count: int, ff_reference_plan: tuple[str, ...]) -> str | None:
    if step_count >= len(ff_reference_plan):
        return None
    return ff_reference_plan[step_count]


def _action_text(action_key: tuple[str, tuple[str, ...]] | None) -> str | None:
    if action_key is None:
        return None
    name, args = action_key
    return f"({name} {' '.join(args)})" if args else f"({name})"


def _native_move_text(action_text: str | None, state: frozenset[Fact]) -> str | None:
    action_key = _parse_pddl_action_text(action_text)
    if action_key is None:
        return None
    name, args = action_key
    if name != "move" or len(args) != 3:
        return None
    disk, from_support, to_support = args
    disk_id = _disk_id(disk)
    from_peg = _support_peg_index(from_support, state)
    to_peg = _support_peg_index(to_support, state)
    if disk_id is None or from_peg is None or to_peg is None:
        return None
    return f"[{disk_id}, {from_peg}, {to_peg}]"


def _parse_pddl_action_text(action_text: str | None) -> tuple[str, tuple[str, ...]] | None:
    if action_text is None:
        return None
    stripped = action_text.strip()
    if not stripped.startswith("(") or not stripped.endswith(")"):
        return None
    parts = stripped[1:-1].split()
    if not parts:
        return None
    return parts[0], tuple(parts[1:])


def _disk_id(disk: str) -> int | None:
    if len(disk) < 2 or not disk.startswith("d") or not disk[1:].isdigit():
        return None
    return int(disk[1:])


def _support_peg_index(support: str, state: frozenset[Fact]) -> int | None:
    if support.startswith("peg") and support[3:].isdigit():
        return int(support[3:]) - 1

    on = {fact.args[0]: fact.args[1] for fact in state if fact.predicate == "on" and len(fact.args) == 2}
    current = support
    while current in on:
        current = on[current]
    if current.startswith("peg") and current[3:].isdigit():
        return int(current[3:]) - 1
    return None


def _is_repeated_invalid_action(
    *,
    previous_result: StepResult | None,
    previous_parsed_action,
    parsed_action,
    step_result: StepResult,
    state_before,
) -> bool:
    if previous_result is None or previous_parsed_action is None:
        return False
    if parsed_action.error is not ActionParseError.NONE:
        return False
    if previous_parsed_action.error is not ActionParseError.NONE:
        return False
    if step_result.valid or previous_result.valid:
        return False
    return (
        parsed_action.key == previous_parsed_action.key
        and state_before == previous_result.state_before
    )


def _episode_result(turns: list[TurnRecord], reason: TerminationReason) -> EpisodeResult:
    return EpisodeResult(
        success=reason is TerminationReason.GOAL_REACHED,
        termination_reason=reason,
        turns=tuple(turns),
        total_turns=len(turns),
        executed_actions=sum(1 for turn in turns if turn.step_result is not None and turn.step_result.valid),
        invalid_actions=sum(
            1
            for turn in turns
            if turn.step_result is not None
            and not turn.step_result.valid
            and (turn.parsed_action is None or turn.parsed_action.error is ActionParseError.NONE)
        ),
        syntax_errors=sum(
            1
            for turn in turns
            if turn.parsed_action is not None and turn.parsed_action.error is ActionParseError.SYNTAX_ERROR
        ),
        empty_responses=sum(
            1
            for turn in turns
            if turn.parsed_action is not None and turn.parsed_action.error is ActionParseError.EMPTY_RESPONSE
        ),
    )

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


@dataclass(frozen=True, order=True)
class Fact:
    predicate: str
    args: tuple[str, ...]

    def ground(self, bindings: dict[str, str]) -> "Fact":
        return Fact(
            self.predicate,
            tuple(bindings.get(arg, arg) for arg in self.args),
        )

    def to_pddl(self) -> str:
        if not self.args:
            return f"({self.predicate})"
        return f"({self.predicate} {' '.join(self.args)})"


@dataclass(frozen=True)
class GroundAction:
    name: str
    args: tuple[str, ...]
    preconditions: frozenset[Fact]
    negative_preconditions: frozenset[Fact]
    add_effects: frozenset[Fact]
    delete_effects: frozenset[Fact]

    @property
    def key(self) -> tuple[str, tuple[str, ...]]:
        return self.name, self.args

    def to_pddl(self) -> str:
        if not self.args:
            return f"({self.name})"
        return f"({self.name} {' '.join(self.args)})"


class ActionParseError(StrEnum):
    NONE = "NONE"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    EMPTY_RESPONSE = "EMPTY_RESPONSE"


@dataclass(frozen=True)
class ParsedAction:
    raw_text: str
    name: str | None
    args: tuple[str, ...]
    error: ActionParseError = ActionParseError.NONE

    @property
    def key(self) -> tuple[str, tuple[str, ...]] | None:
        if self.name is None or self.error is not ActionParseError.NONE:
            return None
        return self.name, self.args


class StepError(StrEnum):
    NONE = "NONE"
    UNKNOWN_ACTION = "UNKNOWN_ACTION"
    INVALID_PRECONDITION = "INVALID_PRECONDITION"
    NEGATIVE_PRECONDITION = "NEGATIVE_PRECONDITION"
    FF_PLAN_MISMATCH = "FF_PLAN_MISMATCH"
    DISTANCE_INCREASE = "DISTANCE_INCREASE"
    IMMEDIATE_UNDO = "IMMEDIATE_UNDO"
    REPEATED_DISK = "REPEATED_DISK"


@dataclass(frozen=True)
class StepResult:
    action: GroundAction | None
    action_found: bool
    valid: bool
    error: StepError
    state_before: frozenset[Fact]
    state_after: frozenset[Fact]
    step_count: int
    goal_reached: bool
    ff_expected_action: str | None = None
    ff_expected_move: str | None = None
    distance_to_goal_before: int | None = None
    proposed_distance_to_goal: int | None = None
    distance_to_goal_after: int | None = None
    goal_distance_feedback: bool = False
    initial_distance_to_goal: int | None = None

    @property
    def next_solution_move_number(self) -> int | None:
        if self.initial_distance_to_goal is None or self.distance_to_goal_after is None:
            return None
        return self.initial_distance_to_goal - self.distance_to_goal_after + 1

    @property
    def goal_distance_change(self) -> str | None:
        if not self.valid or self.distance_to_goal_before is None or self.distance_to_goal_after is None:
            return None
        if self.distance_to_goal_after < self.distance_to_goal_before:
            return "CLOSER"
        if self.distance_to_goal_after > self.distance_to_goal_before:
            return "FARTHER"
        return "UNCHANGED"


class TerminationReason(StrEnum):
    GOAL_REACHED = "GOAL_REACHED"
    MAX_TURNS_REACHED = "MAX_TURNS_REACHED"
    AGENT_STOPPED = "AGENT_STOPPED"


@dataclass(frozen=True)
class Observation:
    turn_index: int
    executed_step_index: int
    current_state: frozenset[Fact]
    goal: frozenset[Fact]
    previous_result: StepResult | None = None
    previous_action_text: str | None = None
    previous_parsed_action: ParsedAction | None = None
    previous_repeated_invalid_action: bool = False
    recent_valid_moves: tuple[str, ...] = ()
    initial_distance_to_goal: int | None = None
    distance_to_goal: int | None = None


@dataclass(frozen=True)
class TurnRecord:
    turn_index: int
    raw_response: str | None
    parsed_action: ParsedAction | None
    step_result: StepResult | None
    state_before: frozenset[Fact]
    state_after: frozenset[Fact]
    goal_reached: bool
    repeated_invalid_action: bool = False
    provider_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    termination_reason: TerminationReason
    turns: tuple[TurnRecord, ...]
    total_turns: int
    executed_actions: int
    invalid_actions: int
    syntax_errors: int
    empty_responses: int = 0

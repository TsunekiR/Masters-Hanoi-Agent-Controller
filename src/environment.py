from __future__ import annotations

from .models import Fact, GroundAction, StepError, StepResult
from .goal_distance import hanoi_goal_distances
from .pddl_loader import goal, grounded_actions, initial_state


class SymbolicEnvironment:
    def __init__(
        self, task, *, enforce_goal_distance: bool = False, goal_distance_feedback: bool = False,
        track_goal_distance: bool = True,
        enforce_no_undo: bool = False, enforce_no_repeat_disk: bool = False,
    ) -> None:
        if enforce_goal_distance and goal_distance_feedback:
            raise ValueError("Goal-distance feedback and enforcement are separate experimental conditions.")
        self.task = task
        self._initial_state = initial_state(task)
        self._goal = goal(task)
        self._actions = grounded_actions(task)
        self._state = self._initial_state
        self._step_count = 0
        self.enforce_goal_distance = enforce_goal_distance
        self.goal_distance_feedback = goal_distance_feedback
        self.enforce_no_undo = enforce_no_undo
        self.enforce_no_repeat_disk = enforce_no_repeat_disk
        self._last_action: GroundAction | None = None
        self._state_before_last_action: frozenset[Fact] | None = None
        self._goal_distances = None
        if enforce_goal_distance or goal_distance_feedback or track_goal_distance:
            self.enable_goal_distance_tracking()

    def enable_goal_distance_tracking(self) -> None:
        if self._goal_distances is None:
            self._goal_distances = hanoi_goal_distances(
                self._initial_state, self._goal, tuple(self._actions.values()),
            )

    @property
    def initial_distance_to_goal(self) -> int | None:
        return self.distance_for(self._initial_state)

    def distance_for(self, state: frozenset[Fact]) -> int | None:
        return self._goal_distances[state] if self._goal_distances is not None else None

    @property
    def distance_to_goal(self) -> int | None:
        return self.distance_for(self._state)

    @property
    def state(self) -> frozenset[Fact]:
        return self._state

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def actions(self) -> dict[tuple[str, tuple[str, ...]], GroundAction]:
        return self._actions

    @property
    def goal_facts(self) -> frozenset[Fact]:
        return self._goal

    def reset(self) -> None:
        self._state = self._initial_state
        self._step_count = 0
        self._last_action = None
        self._state_before_last_action = None

    def is_goal_reached(self) -> bool:
        return self._goal <= self._state

    def step(self, action_key: tuple[str, tuple[str, ...]] | None) -> StepResult:
        state_before = self._state

        action = self._actions.get(action_key) if action_key is not None else None
        rejection = None
        if action is None:
            rejection = StepError.UNKNOWN_ACTION
        elif not action.preconditions <= state_before:
            rejection = StepError.INVALID_PRECONDITION
        elif action.negative_preconditions & state_before:
            rejection = StepError.NEGATIVE_PRECONDITION
        if rejection is not None:
            return self._result(
                action=action,
                action_found=action is not None,
                valid=False,
                error=rejection,
                state_before=state_before,
                state_after=state_before,
            )

        candidate_board = frozenset((state_before - action.delete_effects) | action.add_effects)
        candidate_distance = self.distance_for(candidate_board)
        history_error = None
        if self.enforce_no_undo and candidate_board == self._state_before_last_action:
            history_error = StepError.IMMEDIATE_UNDO
        elif (self.enforce_no_repeat_disk and self._last_action is not None
              and action.name == self._last_action.name == "move"
              and action.args[0] == self._last_action.args[0]):
            history_error = StepError.REPEATED_DISK
        if history_error is not None:
            return self._result(
                action=action, action_found=True, valid=False, error=history_error,
                state_before=state_before, state_after=state_before,
                proposed_distance_to_goal=candidate_distance,
            )
        if self.enforce_goal_distance and candidate_distance > self.distance_to_goal:
            return self._result(
                action=action, action_found=True, valid=False, error=StepError.DISTANCE_INCREASE,
                state_before=state_before, state_after=state_before,
                proposed_distance_to_goal=candidate_distance,
            )
        self._last_action = action
        self._state_before_last_action = state_before
        self._state = candidate_board
        self._step_count += 1
        return self._result(
            action=action,
            action_found=True,
            valid=True,
            error=StepError.NONE,
            state_before=state_before,
            state_after=candidate_board,
            proposed_distance_to_goal=candidate_distance,
        )

    def render_state(self) -> str:
        return "\n".join(fact.to_pddl() for fact in sorted(self._state))

    def render_goal(self) -> str:
        return "\n".join(fact.to_pddl() for fact in sorted(self._goal))

    def _result(
        self,
        action: GroundAction | None,
        action_found: bool,
        valid: bool,
        error: StepError,
        state_before: frozenset[Fact],
        state_after: frozenset[Fact],
        proposed_distance_to_goal: int | None = None,
    ) -> StepResult:
        return StepResult(
            action=action,
            action_found=action_found,
            valid=valid,
            error=error,
            state_before=state_before,
            state_after=state_after,
            step_count=self._step_count,
            goal_reached=self.is_goal_reached(),
            distance_to_goal_before=self.distance_for(state_before),
            proposed_distance_to_goal=proposed_distance_to_goal,
            distance_to_goal_after=self.distance_for(state_after),
            goal_distance_feedback=self.goal_distance_feedback,
            initial_distance_to_goal=self.initial_distance_to_goal,
        )

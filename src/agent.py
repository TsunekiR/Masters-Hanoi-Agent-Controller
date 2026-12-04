from __future__ import annotations

from collections.abc import Iterable
from random import Random
from typing import Protocol

from .models import GroundAction, Observation, StepError

_STATIC_PREDICATES = {"smaller"}


class Agent(Protocol):
    def next_action(self, observation: Observation) -> str | None:
        pass


class ScriptedAgent:
    def __init__(self, actions: Iterable[str]) -> None:
        self._actions = iter(actions)

    def next_action(self, observation: Observation) -> str | None:
        return next(self._actions, None)


class RandomAgent:
    def __init__(
        self, actions: Iterable[GroundAction], *, seed: int | None = None,
        avoid_rejected_distance_moves: bool = False,
        avoid_undo_moves: bool = False,
    ) -> None:
        self._actions = tuple(sorted(actions, key=lambda action: action.key))
        self._random = Random(seed)
        self._avoid_rejected_distance_moves = avoid_rejected_distance_moves
        self._blocked_board_moves = set()
        self._avoid_undo_moves = avoid_undo_moves
        self._board_before_last_move = None

    def next_action(self, observation: Observation) -> str | None:
        current_board = observation.current_state
        last_result = observation.previous_result
        if last_result is not None:
            if self._avoid_undo_moves and last_result.valid:
                self._board_before_last_move = last_result.state_before
            if self._avoid_rejected_distance_moves and last_result.error == StepError.DISTANCE_INCREASE:
                if last_result.action is not None:
                    blocked_move = (last_result.state_before, last_result.action.key)
                    self._blocked_board_moves.add(blocked_move)

        available_moves = []
        for move in self._actions:
            if not move.preconditions <= current_board:
                continue
            if move.negative_preconditions & current_board:
                continue
            if (current_board, move.key) in self._blocked_board_moves:
                continue
            if self._avoid_undo_moves:
                next_board = frozenset((current_board - move.delete_effects) | move.add_effects)
                if next_board == self._board_before_last_move:
                    continue
            available_moves.append(move)

        if not available_moves:
            return None
        return self._random.choice(available_moves).to_pddl()


class ManualAgent:
    def next_action(self, observation: Observation) -> str | None:
        print()
        print(f"TURN {observation.turn_index}")
        if observation.previous_result is not None:
            result = observation.previous_result
            print("ACTION RESULT:", "VALID" if result.valid else "INVALID")
            print(f"ERROR TYPE: {result.error.value}")
            print(f"STATE CHANGED: {result.state_before != result.state_after}")
            print(f"EXECUTED ACTION COUNT: {result.step_count}")
            print(f"GOAL REACHED: {result.goal_reached}")
            print()
        print("CURRENT STATE:")
        for fact in sorted(fact for fact in observation.current_state if fact.predicate not in _STATIC_PREDICATES):
            print(f"  {fact.to_pddl()}")
        print("STATIC FACTS / INVARIANTS:")
        for fact in sorted(fact for fact in observation.current_state if fact.predicate in _STATIC_PREDICATES):
            print(f"  {fact.to_pddl()}")
        print("GOAL:")
        for fact in sorted(observation.goal):
            print(f"  {fact.to_pddl()}")
        action = input("Action> ").strip()
        return action or None

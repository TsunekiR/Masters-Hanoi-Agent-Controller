from __future__ import annotations

from collections.abc import Iterable
from random import Random
from typing import Protocol

from .models import GroundAction, Observation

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
    def __init__(self, actions: Iterable[GroundAction], *, seed: int | None = None) -> None:
        self._actions = tuple(sorted(actions, key=lambda action: action.key))
        self._random = Random(seed)

    def next_action(self, observation: Observation) -> str | None:
        current_board = observation.current_state
        legal_moves = []
        for action in self._actions:
            if action.preconditions <= current_board and not action.negative_preconditions & current_board:
                legal_moves.append(action)
        if not legal_moves:
            return None
        return self._random.choice(legal_moves).to_pddl()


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

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType

from .models import Fact, GroundAction


@lru_cache(maxsize=4)
def hanoi_goal_distances(
    initial: frozenset[Fact], goal: frozenset[Fact], actions: tuple[GroundAction, ...],
) -> Mapping[frozenset[Fact], int]:
    initial_disks = {fact.args[0] for fact in initial if fact.predicate == "on"}
    goal_positions = {fact for fact in goal if fact.predicate == "on"}
    goal_disks = {fact.args[0] for fact in goal_positions}
    if initial_disks != goal_disks:
        raise ValueError("Distance enforcement requires a complete Hanoi goal configuration.")
    fixed_facts = frozenset(fact for fact in initial if fact.predicate not in {"on", "clear"})
    board_objects = set()
    for fact in initial:
        if fact.predicate in {"on", "clear"}:
            board_objects.update(fact.args)
    occupied_supports = {fact.args[1] for fact in goal_positions}
    clear_facts = {Fact("clear", (obj,)) for obj in board_objects - occupied_supports}
    goal_board = frozenset(fixed_facts | goal_positions | clear_facts)
    if not goal <= goal_board:
        raise ValueError("The Hanoi goal facts are inconsistent.")

    possible_moves = []
    for action in actions:
        required_fixed_facts = {
            fact for fact in action.preconditions if fact.predicate not in {"on", "clear"}
        }
        if required_fixed_facts <= fixed_facts:
            possible_moves.append(action)

    board_distances = {goal_board: 0}
    pending_boards = deque([goal_board])
    while pending_boards:
        current_board = pending_boards.popleft()
        for action in possible_moves:
            if not action.preconditions <= current_board:
                continue
            if action.negative_preconditions & current_board:
                continue
            next_board = frozenset((current_board - action.delete_effects) | action.add_effects)
            if next_board not in board_distances:
                board_distances[next_board] = board_distances[current_board] + 1
                pending_boards.append(next_board)
    if initial not in board_distances:
        raise ValueError("Initial board is not reachable from the Hanoi goal.")
    return MappingProxyType(board_distances)

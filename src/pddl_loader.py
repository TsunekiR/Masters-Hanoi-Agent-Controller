from __future__ import annotations

from pathlib import Path
from typing import Any

import pddlpy

from .models import Fact, GroundAction


def load_task(domain_path: str | Path, problem_path: str | Path) -> pddlpy.DomainProblem:
    return pddlpy.DomainProblem(str(domain_path), str(problem_path))


def initial_state(task: pddlpy.DomainProblem) -> frozenset[Fact]:
    return frozenset(_fact(atom) for atom in task.initialstate())


def goal(task: pddlpy.DomainProblem) -> frozenset[Fact]:
    return frozenset(_fact(atom) for atom in task.goals())


def objects(task: pddlpy.DomainProblem) -> tuple[str, ...]:
    return tuple(sorted(task.worldobjects()))


def num_disks(task: pddlpy.DomainProblem) -> int:
    return sum(1 for obj in objects(task) if obj.startswith("d") and obj[1:].isdigit())


def grounded_actions(task: pddlpy.DomainProblem) -> dict[tuple[str, tuple[str, ...]], GroundAction]:
    actions: dict[tuple[str, tuple[str, ...]], GroundAction] = {}
    for operator_name in task.operators():
        schema = task.domain.operators[operator_name]
        parameter_order = tuple(schema.variable_list)
        for operator in task.ground_operator(operator_name):
            args = tuple(operator.variable_list[parameter] for parameter in parameter_order)
            action = GroundAction(
                name=operator.operator_name,
                args=args,
                preconditions=frozenset(_fact(atom) for atom in operator.precondition_pos),
                negative_preconditions=frozenset(_fact(atom) for atom in operator.precondition_neg),
                add_effects=frozenset(_fact(atom) for atom in operator.effect_pos),
                delete_effects=frozenset(_fact(atom) for atom in operator.effect_neg),
            )
            actions[action.key] = action
    return actions


def _fact(value: Any) -> Fact:
    if hasattr(value, "predicate"):
        value = value.predicate
    return Fact(value[0], tuple(value[1:]))

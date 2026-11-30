from __future__ import annotations

import re

from .models import ActionParseError, Fact, ParsedAction


_ACTION_RE = re.compile(r"^\(\s*([a-zA-Z][a-zA-Z0-9_-]*)(?:\s+([^()]+?))?\s*\)$")
_SYMBOL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]*$")
_NATIVE_MOVE_RE = re.compile(r"^\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]$")
_NATIVE_TEXT_MOVE_RE = re.compile(
    r"^disk\s+(\d+)\s+from\s+peg\s+(\d+)\s+to\s+peg\s+(\d+)$",
    flags=re.IGNORECASE,
)


def parse_action(text: str, current_state: frozenset[Fact] | None = None) -> ParsedAction:
    raw_text = text
    text = text.strip()
    if not text:
        return ParsedAction(raw_text=raw_text, name=None, args=(), error=ActionParseError.EMPTY_RESPONSE)
    match = _ACTION_RE.fullmatch(text)
    if not match:
        if current_state is not None:
            native_move = _parse_native_move(raw_text, current_state)
            if native_move.error is ActionParseError.NONE:
                return native_move
        return ParsedAction(raw_text=raw_text, name=None, args=(), error=ActionParseError.SYNTAX_ERROR)

    name = match.group(1).lower()
    args_text = match.group(2)
    args = tuple(arg.lower() for arg in args_text.split()) if args_text else ()
    if not all(_SYMBOL_RE.fullmatch(arg) for arg in args):
        return ParsedAction(raw_text=raw_text, name=None, args=(), error=ActionParseError.SYNTAX_ERROR)

    return ParsedAction(raw_text=raw_text, name=name, args=args)


def _parse_native_move(text: str, current_state: frozenset[Fact]) -> ParsedAction:
    stripped = text.strip()
    match = _NATIVE_MOVE_RE.fullmatch(stripped) or _NATIVE_TEXT_MOVE_RE.fullmatch(stripped)
    if not match:
        return ParsedAction(raw_text=text, name=None, args=(), error=ActionParseError.SYNTAX_ERROR)

    disk_number, from_peg_index, to_peg_index = (int(value) for value in match.groups())
    if from_peg_index not in range(3) or to_peg_index not in range(3):
        return ParsedAction(raw_text=text, name=None, args=(), error=ActionParseError.SYNTAX_ERROR)

    disk = f"d{disk_number}"
    peg_stacks = _stacks(current_state)
    from_peg = f"peg{from_peg_index + 1}"
    to_peg = f"peg{to_peg_index + 1}"
    from_stack = peg_stacks.get(from_peg, [])
    to_stack = peg_stacks.get(to_peg, [])
    from_support = _support_below_disk(from_stack, disk, from_peg)
    to_support = to_stack[-1] if to_stack else to_peg
    return ParsedAction(raw_text=text, name="move", args=(disk, from_support, to_support))


def _stacks(facts: frozenset[Fact]) -> dict[str, list[str]]:
    disk_supports = {fact.args[0]: fact.args[1] for fact in facts if fact.predicate == "on" and len(fact.args) == 2}
    objects_in_facts = {arg for fact in facts for arg in fact.args}
    peg_names = sorted(obj for obj in objects_in_facts if obj.startswith("peg"))
    disk_above = {support: disk for disk, support in disk_supports.items()}
    peg_stacks = {}
    for peg in peg_names:
        peg_disks = []
        disk_label = disk_above.get(peg)
        while disk_label is not None:
            peg_disks.append(disk_label)
            disk_label = disk_above.get(disk_label)
        peg_stacks[peg] = peg_disks
    return peg_stacks


def _support_below_disk(stack: list[str], disk: str, peg: str) -> str:
    if disk not in stack:
        return peg
    index = stack.index(disk)
    if index == 0:
        return peg
    return stack[index - 1]

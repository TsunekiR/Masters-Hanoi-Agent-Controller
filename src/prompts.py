from __future__ import annotations

from importlib.resources import files

from .models import ActionParseError, Fact, ParsedAction, StepError, StepResult

HANOI_RULES = """Tower of Hanoi rules:
1. Only one disk can be moved at a time.
2. Only the top disk of a stack can be moved.
3. A larger disk may not be placed on top of a smaller disk."""

STEP_STRATEGY_RULE = (
    "Before choosing the next action, maintain an internal complete Tower of Hanoi "
    "strategy, but output only the next valid action."
)

REPEATED_INVALID_WARNING = (
    "You repeated the same invalid action from the same unchanged state. "
    "Choose a different action."
)

FEEDBACK_MODES = ("baseline", "avoid_repeat_disk", "disk1_cycle")
PROMPT_MODES = (
    "full_natural_language", "recursive_code", "natural_language_algorithm", "natural_language_guidance",
)


def render_full_natural_language_initial_prompt(
    *,
    current_state: frozenset[Fact],
    goal: frozenset[Fact],
    prompt_mode: str = "full_natural_language",
    initial_distance_to_goal: int | None = None,
    current_distance_to_goal: int | None = None,
) -> str:
    return _algorithm_context(
        current_state, prompt_mode, initial_distance_to_goal, current_distance_to_goal,
    ) + f"""You are solving Tower of Hanoi one move at a time.

The environment is the authoritative source of truth.

Rules:
{HANOI_RULES}
{STEP_STRATEGY_RULE}

Current configuration:
{render_stack_state(current_state, numeric_disks=True)}

Goal configuration:
{render_stack_state(goal, pegs=_peg_names(current_state), numeric_disks=True)}

Use 0-indexed peg numbers:
peg1 = 0
peg2 = 1
peg3 = 2

Your response must contain exactly one move in this format:
[disk id, from peg, to peg]

Do not provide explanations, reasoning, markdown, or any other text.
Return the next valid move."""


def render_full_natural_language_feedback_prompt(
    *,
    previous_action_text: str,
    parsed_action: ParsedAction | None,
    step_result: StepResult,
    current_state: frozenset[Fact],
    goal: frozenset[Fact],
    repeated_invalid_action: bool = False,
    prompt_mode: str = "full_natural_language",
    recent_valid_moves: tuple[str, ...] | None = None,
    feedback_mode: str = "baseline",
) -> str:
    action_result = "VALID" if step_result.valid else "INVALID"
    repetition_warning = _repetition_warning(repeated_invalid_action)
    strategy_tip = _feedback_strategy_tip(feedback_mode, current_state)
    move_history = ""
    if recent_valid_moves is not None:
        moves = "\n".join(recent_valid_moves[-3:]) or "None yet."
        move_history = f"\nLast three valid executed moves (oldest to newest):\n{moves}\n"
    return _algorithm_context(
        current_state, prompt_mode, step_result.initial_distance_to_goal, step_result.distance_to_goal_after,
    ) + f"""Previous move:
{previous_action_text}

Result: {action_result}
Error type: {_error_type(parsed_action, step_result)}

{_feedback_message(parsed_action, step_result)}
{repetition_warning}{move_history}{strategy_tip}

Rules:
{HANOI_RULES}
{STEP_STRATEGY_RULE}

Current configuration:
{render_stack_state(current_state, numeric_disks=True)}

Goal configuration:
{render_stack_state(goal, pegs=_peg_names(current_state), numeric_disks=True)}

Use 0-indexed peg numbers:
peg1 = 0
peg2 = 1
peg3 = 2

Your response must contain exactly one move in this format:
[disk id, from peg, to peg]

Return the next valid move. No explanation."""


def _feedback_strategy_tip(feedback_mode: str, current_state: frozenset[Fact]) -> str:
    if feedback_mode == "baseline":
        return ""
    if feedback_mode == "avoid_repeat_disk":
        return "\nTip: Avoid moving the same disk on two consecutive valid moves if possible.\n"
    if feedback_mode == "disk1_cycle":
        disk_count = len({fact.args[0] for fact in current_state if fact.predicate == "on"})
        direction = "left" if disk_count % 2 else "right"
        cycle = "0 -> 2 -> 1 -> 0" if disk_count % 2 else "0 -> 1 -> 2 -> 0"
        return (
            "\nTip: Move disk 1 on every other successfully executed move, starting with move 1. "
            f"With {disk_count} disks, move disk 1 one peg to the {direction}, "
            f"wrapping around in the cycle {cycle}. "
            "On intervening moves, make a legal move with another disk. "
            "Rejected moves and empty responses do not advance this alternation.\n"
        )
    raise ValueError(f"Unknown feedback mode: {feedback_mode}")


def _algorithm_context(
    current_state: frozenset[Fact], prompt_mode: str,
    initial_distance_to_goal: int | None, current_distance_to_goal: int | None,
) -> str:
    if prompt_mode == "full_natural_language":
        return ""
    if prompt_mode == "natural_language_guidance":
        disk_count = len({fact.args[0] for fact in current_state if fact.predicate == "on"})
        direction = "left" if disk_count % 2 else "right"
        cycle = "0 -> 2 -> 1 -> 0" if disk_count % 2 else "0 -> 1 -> 2 -> 0"
        return f"""Planning hint: A standard solution alternates moving disk 1 with doing the legal move
between the other two pegs. For {disk_count} disks, disk 1 cycles {direction}:
{cycle}. Use this pattern to free larger disks and approach the goal.

"""
    if prompt_mode == "natural_language_algorithm":
        if initial_distance_to_goal is None or current_distance_to_goal is None:
            raise ValueError("The natural-language algorithm requires goal-distance tracking.")
        next_move_number = initial_distance_to_goal - current_distance_to_goal + 1
        disk_count = len({fact.args[0] for fact in current_state if fact.predicate == "on"})
        direction = "left" if disk_count % 2 else "right"
        cycle = "0 -> 2 -> 1 -> 0" if disk_count % 2 else "0 -> 1 -> 2 -> 0"
        parity = "odd" if next_move_number % 2 else "even"
        return f"""Follow this Tower of Hanoi algorithm:

At each turn, examine the current arrangement of disks.
1. Determine whether the next move number is odd or even.
2. If it is odd, move disk 1 to the next peg in its predetermined cycle. With {disk_count} disks, move it one peg to the {direction}, wrapping around in the cycle {cycle}.
3. If it is even, identify the two pegs that do not contain disk 1. Make the only legal move between these two pegs.

The controller determines the next solution move number from the current board: initial distance to the goal minus current distance to the goal plus 1. Do not count attempts or executed moves. Equal-distance moves leave this number unchanged, and moving farther from the goal moves the number back.
Next move number: {next_move_number} ({parity}).
Use the current environment state and output only one move as [disk id, from peg, to peg].

"""
    if prompt_mode != "recursive_code":
        raise ValueError(f"Unknown prompt mode: {prompt_mode}")
    code_resource = files("src.resources").joinpath("hanoi.py")
    code = code_resource.read_text(encoding="utf-8").strip()
    if not code:
        raise ValueError(f"Recursive solver is empty: {code_resource}")
    disk_count = len({fact.args[0] for fact in current_state if fact.predicate == "on"})
    return f"""Use this commented Python algorithm to guide your Tower of Hanoi planning:

```python
{code}
```

For this problem, the initial solution call is tower_of_hanoi({disk_count}, 0, 2, 1).
Use the algorithm to identify the next move consistent with the current environment state.
The function describes a solution from the initial configuration; do not restart it from the beginning on each turn.
Output only one move as [disk id, from peg, to peg], rather than the full printed sequence.

"""


def render_study_native_control_prompt(*, num_disks: int) -> str:
    return f"""You are a helpful assistant. Solve this puzzle.

There are three pegs and {num_disks} disks of different sizes stacked on the first peg.
The disks are numbered from 1 (smallest) to {num_disks} (largest).

Rules:
1. Only one disk can be moved at a time.
2. Only the top disk from any stack can be moved.
3. A larger disk may not be placed on top of a smaller disk.

Initial configuration:
Peg 0: {num_disks} (bottom), ..., 2, 1 (top)
Peg 1: empty
Peg 2: empty

Goal configuration:
Peg 0: empty
Peg 1: empty
Peg 2: {num_disks} (bottom), ..., 2, 1 (top)

Example for 3 disks:
moves = [[1, 0, 2], [2, 0, 1], [1, 2, 1], [3, 0, 2], [1, 1, 0], [2, 1, 2], [1, 0, 2]]

Return only the complete list of moves in this exact format:
moves = [[disk id, from peg, to peg], ...]"""


def render_stack_state(
    facts: frozenset[Fact],
    *,
    pegs: tuple[str, ...] | None = None,
    numeric_disks: bool = False,
) -> str:
    on = {fact.args[0]: fact.args[1] for fact in facts if fact.predicate == "on" and len(fact.args) == 2}
    if pegs is None:
        pegs = _peg_names(facts)
    below_to_disk = {below: disk for disk, below in on.items()}
    lines = []
    for peg in pegs:
        stack = []
        current = below_to_disk.get(peg)
        while current is not None:
            stack.append(current)
            current = below_to_disk.get(current)
        if not stack:
            lines.append(f"{peg}: empty")
        elif len(stack) == 1:
            lines.append(f"{peg}: {_disk_label(stack[0], numeric_disks)} bottom/top")
        else:
            lines.append(f"{peg}: {_format_stack(stack, numeric_disks=numeric_disks)}")
    return "\n".join(lines)


def _peg_names(facts: frozenset[Fact]) -> tuple[str, ...]:
    objects_in_facts = {arg for fact in facts for arg in fact.args}
    return tuple(sorted(obj for obj in objects_in_facts if obj.startswith("peg")))


def _format_stack(stack: list[str], *, numeric_disks: bool = False) -> str:
    labels = []
    for index, disk in enumerate(stack):
        disk_label = _disk_label(disk, numeric_disks)
        if index == 0:
            labels.append(f"{disk_label} bottom")
        elif index == len(stack) - 1:
            labels.append(f"{disk_label} top")
        else:
            labels.append(disk_label)
    return ", ".join(labels)


def _disk_label(disk: str, numeric_disks: bool) -> str:
    if numeric_disks and disk.startswith("d") and disk[1:].isdigit():
        return disk[1:]
    return disk


def _feedback_message(parsed_action: ParsedAction | None, step_result: StepResult) -> str:
    if parsed_action is not None and parsed_action.error is ActionParseError.EMPTY_RESPONSE:
        return "The response was empty. The environment state has not changed. Return one move in the required format."
    if parsed_action is not None and parsed_action.error is ActionParseError.SYNTAX_ERROR:
        return "The proposed output was not a single syntactically valid grounded action. The environment state has not changed."
    if step_result.error is StepError.FF_PLAN_MISMATCH:
        if step_result.ff_expected_move is not None:
            return (
                "The proposed move was not the next move in the FF reference plan. "
                f"The correct next move is: {step_result.ff_expected_move}. "
                "The environment state has not changed."
            )
        if step_result.ff_expected_action is not None:
            return (
                "The proposed move was not the next move in the FF reference plan. "
                f"The correct next action is: {step_result.ff_expected_action}. "
                "The environment state has not changed."
            )
        return "The proposed move was not the next move in the hidden FF reference plan. The environment state has not changed."
    if step_result.error is StepError.DISTANCE_INCREASE:
        return (
            "The proposed move was rejected because it would move the board farther from the solution, "
            "increasing the minimum number of moves needed to reach the goal. "
            "The environment state has not changed. Choose a different move."
        )
    if step_result.error is StepError.IMMEDIATE_UNDO:
        return (
            "The proposed move was rejected because it would undo your last executed move. "
            "This experiment forbids immediate undos. The environment state has not changed. "
            "Choose a different move."
        )
    if step_result.error is StepError.REPEATED_DISK:
        return (
            "The proposed move was rejected because it moves the same disk as your last executed move. "
            "This experiment forbids moving the same disk on consecutive executed moves. "
            "The environment state has not changed. Choose a different disk."
        )
    if step_result.valid:
        message = "The proposed action was executed successfully."
        if step_result.goal_distance_feedback:
            distance_feedback = {
                "CLOSER": "This move brought the board closer to the goal.",
                "FARTHER": "This move took the board farther from the goal.",
                "UNCHANGED": "This move kept the distance to the goal unchanged.",
            }.get(step_result.goal_distance_change)
            if distance_feedback:
                message += " " + distance_feedback
        return message
    return "The proposed action was not executed. The environment state has not changed."


def _repetition_warning(repeated_invalid_action: bool) -> str:
    return f"\n{REPEATED_INVALID_WARNING}" if repeated_invalid_action else ""


def _error_type(parsed_action: ParsedAction | None, step_result: StepResult) -> str:
    if parsed_action is not None and parsed_action.error is not ActionParseError.NONE:
        return parsed_action.error.value
    return step_result.error.value

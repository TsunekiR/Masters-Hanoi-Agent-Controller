Planning hint: A standard solution alternates moving disk 1 with doing the legal move
between the other two pegs. For 4 disks, disk 1 cycles right:
0 -> 1 -> 2 -> 0. Use this pattern to free larger disks and approach the goal.

You are solving Tower of Hanoi one move at a time.

The environment is the authoritative source of truth.

Rules:
Tower of Hanoi rules:
1. Only one disk can be moved at a time.
2. Only the top disk of a stack can be moved.
3. A larger disk may not be placed on top of a smaller disk.
Before choosing the next action, maintain an internal complete Tower of Hanoi strategy, but output only the next valid action.

Current configuration:
peg1: 4 bottom, 3, 2, 1 top
peg2: empty
peg3: empty

Goal configuration:
peg1: empty
peg2: empty
peg3: 4 bottom, 3, 2, 1 top

Use 0-indexed peg numbers:
peg1 = 0
peg2 = 1
peg3 = 2

Your response must contain exactly one move in this format:
[disk id, from peg, to peg]

Do not provide explanations, reasoning, markdown, or any other text.
Return the next valid move.

Planning hint: A standard solution alternates moving disk 1 with doing the legal move
between the other two pegs. For 3 disks, disk 1 cycles left:
0 -> 2 -> 1 -> 0. Use this pattern to free larger disks and approach the goal.

Previous move:
[2, 1, 2]

Result: INVALID
Error type: INVALID_PRECONDITION

The proposed action was not executed. The environment state has not changed.

Last three valid executed moves (oldest to newest):
[1, 0, 2]
[2, 0, 1]
[1, 2, 1]


Rules:
Tower of Hanoi rules:
1. Only one disk can be moved at a time.
2. Only the top disk of a stack can be moved.
3. A larger disk may not be placed on top of a smaller disk.
Before choosing the next action, maintain an internal complete Tower of Hanoi strategy, but output only the next valid action.

Current configuration:
peg1: 3 bottom/top
peg2: 2 bottom, 1 top
peg3: empty

Goal configuration:
peg1: empty
peg2: empty
peg3: 3 bottom, 2, 1 top

Use 0-indexed peg numbers:
peg1 = 0
peg2 = 1
peg3 = 2

Your response must contain exactly one move in this format:
[disk id, from peg, to peg]

Return the next valid move. No explanation.

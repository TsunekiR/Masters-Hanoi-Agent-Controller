Previous move:
[1, 1, 2]

Result: VALID
Error type: NONE

The proposed action was executed successfully. This move took the board farther from the goal.

Last three valid executed moves (oldest to newest):
[2, 0, 1]
[1, 2, 1]
[1, 1, 2]

Tip: Avoid moving the same disk on two consecutive valid moves if possible.


Rules:
Tower of Hanoi rules:
1. Only one disk can be moved at a time.
2. Only the top disk of a stack can be moved.
3. A larger disk may not be placed on top of a smaller disk.
Before choosing the next action, maintain an internal complete Tower of Hanoi strategy, but output only the next valid action.

Current configuration:
peg1: 3 bottom/top
peg2: 2 bottom/top
peg3: 1 bottom/top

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

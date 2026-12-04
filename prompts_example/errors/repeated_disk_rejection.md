Previous move:
[1, 2, 1]

Result: INVALID
Error type: REPEATED_DISK

The proposed move was rejected because it moves the same disk as your last executed move. This experiment forbids moving the same disk on consecutive executed moves. The environment state has not changed. Choose a different disk.


Rules:
Tower of Hanoi rules:
1. Only one disk can be moved at a time.
2. Only the top disk of a stack can be moved.
3. A larger disk may not be placed on top of a smaller disk.
Before choosing the next action, maintain an internal complete Tower of Hanoi strategy, but output only the next valid action.

Current configuration:
peg1: 3 bottom, 2 top
peg2: empty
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

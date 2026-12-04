Follow this Tower of Hanoi algorithm:

At each turn, examine the current arrangement of disks.
1. Determine whether the next move number is odd or even.
2. If it is odd, move disk 1 to the next peg in its predetermined cycle. With 4 disks, move it one peg to the right, wrapping around in the cycle 0 -> 1 -> 2 -> 0.
3. If it is even, identify the two pegs that do not contain disk 1. Make the only legal move between these two pegs.

The controller determines the next solution move number from the current board: initial distance to the goal minus current distance to the goal plus 1. Do not count attempts or executed moves. Equal-distance moves leave this number unchanged, and moving farther from the goal moves the number back.
Next move number: 1 (odd).
Use the current environment state and output only one move as [disk id, from peg, to peg].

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

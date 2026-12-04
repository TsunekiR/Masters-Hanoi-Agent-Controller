Use this commented Python algorithm to guide your Tower of Hanoi planning:

```python
def tower_of_hanoi(n, source, target, auxiliary):
    # Base case: if only 1 disk, move it directly
    if n == 1:
        print(f"Move disk 1 from {source} to {target}")
        return

    # Step 1: Move n-1 disks from source to auxiliary
    tower_of_hanoi(n - 1, source, auxiliary, target)

    # Step 2: Move the nth (largest) disk from source to target
    print(f"Move disk {n} from {source} to {target}")

    # Step 3: Move the n-1 disks from auxiliary to target
    tower_of_hanoi(n - 1, auxiliary, target, source)
```

For this problem, the initial solution call is tower_of_hanoi(3, 0, 2, 1).
Use the algorithm to identify the next move consistent with the current environment state.
The function describes a solution from the initial configuration; do not restart it from the beginning on each turn.
Output only one move as [disk id, from peg, to peg], rather than the full printed sequence.

Previous move:
[1, 1, 2]

Result: INVALID
Error type: DISTANCE_INCREASE

The proposed move was rejected because it would move the board farther from the solution, increasing the minimum number of moves needed to reach the goal. The environment state has not changed. Choose a different move.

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

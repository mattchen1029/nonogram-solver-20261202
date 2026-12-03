[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/mattchen1029/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/mattchen1029/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram solver

My entry for make.fun's [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty ($150 in USDC).

One program, `main.ts` at the repository root (Node 22, no dependencies), answers
all 10 instances of a set in a single run: it reads `/input/<id>/puzzle.txt` and
writes `/output/<id>/solution.txt` for each instance, within the 60-second wall
budget for the whole set.

## How it solves

1. **Exact line solving** — a forward/backward dynamic program over each
   row/column finds every cell that all placements of its clue agree on, and
   reports a contradiction when no placement fits. Lines are re-solved to a
   fixed point with dirty-line tracking.
2. **Probing** — every unknown cell is tried both ways with line solving; a
   value that contradicts is ruled out, and cells both trials agree on are set.
   On the medium puzzles this settles nearly the whole grid.
3. **Depth-first search** — branching on the first unknown cell of the line
   with the fewest unknowns, probing at every node, within a work budget.
4. **FixLine local search** — for the large, loose puzzles probing barely
   moves: energy is the sum over all lines of the minimum flips needed to
   satisfy each line, and a move replaces one violated line with a random
   minimum-flip placement of it, accepted by Metropolis annealing with
   reheat cycles.

Every phase is bounded by a count of work (line solves, search nodes,
local-search iterations), never by the wall clock, and the only randomness
comes from a fixed-seed generator — so two executions write byte-identical
answers, as the competition requires.

## Local run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

On the kit's practice set this scores 600,000 (6 of 10 instances solved),
against the house baseline's 200,000.

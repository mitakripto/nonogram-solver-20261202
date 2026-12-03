# Nonogram Solver — make.fun bounty entry

An entry for make.fun's **“Build the best nonogram solver, 2 December 2026”**
bounty ($150 USDC, top 50 paid):
https://make.fun/bounty/nonogram-solver-01-run-20261202

`main.ts` is a single-file Node 22 program (no dependencies) that reads a set
of 10 nonogram puzzles from `/input/<id>/puzzle.txt` and writes a
clue-satisfying grid to `/output/<id>/solution.txt` for each, within the
set's shared 60-second wall.

## How it solves

1. **Exact line propagation.** A counting placement DP analyses each row and
   column (forward/backward passes over a block automaton), forcing every
   cell that all consistent placements agree on, iterated to a fixed point
   over a dirty-line queue.
2. **Belief propagation with cavity messages.** The same DP, weighted by the
   crossing lines' messages, yields per-cell fill probabilities. Each line's
   message about a cell divides that cell's own incoming weight back out
   (the cavity correction), which keeps the beliefs honest on these dense
   random puzzles — without it they are confidently wrong.
3. **Decimation.** Cells BP is confident about are committed in rounds
   (small capped rounds in the tail), with propagation between rounds;
   conditioning collapses the solution mixture round by round.
4. **Repair.** Every round is snapshotted. If the exact search refutes the
   decimated state, cheap refutation tests locate the earliest poisoned
   round, its least confident committed cell is flipped, and the pipeline
   re-runs from there. Several BP dampings are tried in a fixed order.
5. **Exact fallback.** A probing depth-first search (both-ways trials with
   agreement merging, branching on the most constrained line) finishes
   small residuals and small puzzles outright.

All budgets are counted in work units (line analyses), never in wall time,
and nothing in the program reads the clock or a random source — two runs on
the same input write byte-identical output.

## Results (kit checker, this machine)

- Practice set (in the bounty kit): **1,000,000 / 1,000,000**, ~15 s total.
- Three unseen sets drawn with the kit's own generator from fresh seeds:
  1,000,000, 900,000 and 600,000 — the last a deliberately hard draw whose
  four large puzzles resist the decimation path and fall back to
  best-effort grids.

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Requires Node 22 (the program is plain JavaScript in a `.ts` file, using
only erasable type syntax, as the bounty specifies).

## Licence

MIT — see `LICENSE`.

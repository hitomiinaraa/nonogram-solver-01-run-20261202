# Nonogram Solver

This entry solves paint-by-numbers puzzles by combining exact line
solving with guided search. Each row and column clue is turned into a
small automaton, and a forward-backward dynamic program over that
automaton finds every cell that is filled in all valid placements of
the line, every cell that is empty in all of them, and detects lines
with no valid placement at all. Those forced cells are propagated
between rows and columns until nothing changes.

Because line solving alone rarely finishes these puzzles, the solver
also runs belief propagation between row and column factors to score
each cell, builds a candidate grid from those scores, and repairs it
with local search driven by per-line flip costs. If that does not
reach a full solution, a depth-first search takes over, branching on
where a clue block can start and on individual cells, with probing
and placement branching ordered by the earlier scores.

All search is budgeted by counted work rather than by the clock, and
every tie is broken in a fixed order, so two runs on the same input
produce identical output. Puzzles are handled smallest first, each
with its own work cap, so one hard puzzle cannot starve the rest.

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/hitomiinaraa/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/hitomiinaraa/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Bounty: https://make.fun/bounty/nonogram-solver-01-run-20261202

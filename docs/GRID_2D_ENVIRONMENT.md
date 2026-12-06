# 2D navigation environment

Environment ID: `grid-2d`. Initial implementation: native S+ evaluation and evolutionary training, Python physical-adapter inspection, not a Python agent evaluator. Existing number-line and Lights Out semantics are unchanged. No long grid run is launched automatically.

## Physics
7 by 7 grid, coordinates -3..3 in each axis. Nine existing motor wires 0x70..0x78 map via the established seeded shuffle to the Cartesian product {-1,0,1}^2. Eight compass moves and a genuine stay transformation; every emitted physical action spends one of 12 available actions. Each coordinate clamps at the boundary. Goal arrival terminates immediately. Maximum unobstructed Chebyshev start-goal distance is 6, within the 12-action budget. No internal obstacles in this first version.

Batch actions execute in rotating regional-slot order, independent of wire codes, signs and movement directions. Rotation increments per feedback round, with no extra random draw. Shared post-batch observations go to expectation recipients, following S execution timing. The agent has no direction names or coordinate-specific policy logic. Native trace position is a cell index; decode it using the environment helper.

## One combined sensory signal
24 bits (three bytes): balanced signed horizontal goal displacement, balanced signed vertical goal displacement, and four 2-bit neighboring-cell values. Neighbors are west, east, south, north. Values: 0 ordinary cell, 1 goal, 2 outside grid. The center is the agent location; absolute coordinates are not transmitted separately. Diagonal cells are NOT directly shown. The global goal displacement preserves target information beyond local vision. This is an explicit geometric interface, not a representation-free claim.

Uses the same balanced signed byte encoding and two interleaved regions as the number-line adapter. Reflection swaps sign channels; local neighbors permute. Both tables remain compatible with S+ global coordinate permutations. An axis exchange may not preserve all existing region constraints, so the interface is not claimed to make every rotation an allowed learned operator.

Tasks are `(start_cell,goal_cell)` with cell index `(y+3)*7+(x+3)`, 0..48. Helpers `encode((x,y))` and `decode(index)` provide coordinates. Training excludes initially solved tasks; assessment may explicitly request them. Goal split uses complete D4 symmetry orbits, so it preserves reflections and right-angle rotations. This avoids the previous directional held-goal imbalance. Starts can still traverse held-out cells; this holds out goals, not all sensory states.

## Usage
```
.venv/bin/python -m static_agent_training.experimental.agent_s_plus_training --environment grid-2d --workspace-directory runs/<fresh-name> --population 128 --generations 1000 --episodes 500 --learning off --speciation
```
Native evaluator: `agent_s_plus.evaluate(candidate, tasks, environment="grid-2d", learning="off")`. Candidate CLI assessment: same module with `--candidate <candidate.json.gz> --environment grid-2d --learning off`. Resume uses the same runner with `--resume <run-directory> --generations <target>`; environment is retained in settings. Learning remains an explicit run choice; no new learning objective was introduced.

## Validation and scope
Tests cover all physical motors, boundaries, native environment parity on mixed action/expectation multi-chain traces, feedback, frozen source parameters, symmetry-closed splits, small training/resume and existing puzzle/number-line regressions. No performance claim. Not registered in workspace UI yet. No S bridge grid dispatch in this first version. The active 2x2-to-3x3 curriculum was not stopped or reseeded.

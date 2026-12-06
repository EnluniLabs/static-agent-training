# Selected next target: actual 2D world

User selected the existing 7×7 grid with vertical actions, not the rotated line baseline below. Native bridge evaluation now accepts environment="grid-2d". No transfer assessment or new training has been launched. Use the preserved mixed bridge at runs/PRESERVED_SEED11_MIXED_CURRENT.txt, mixed-champion.json.gz.

The existing grid motor alphabet is nine wire slots mapped to the eight compass directions and stay. This changes the old scalar motor semantics; it does not append new trained action-head parameters. Grid observations are balanced horizontal displacement, balanced vertical displacement, and four cardinal neighbor cells. These differ from the number-line position/displacement/neighbor encoding. Source checkpoints are never modified by evaluation.

For vertical-only tasks inside the real grid, encode ((0,y),(0,goal_y)) with grid_2d_environment.encode, y and goal_y in -3..3. Motion remains unrestricted in both axes. The native runtime preserves separate frozen bank mappings, bridge-only initial activation, local coactivation, and pair pooling. Lifetime-learning modes remain the existing bridge modes, not standalone S+ global covering learning. Frozen baseline should precede adaptation.

Native CPU and resident GPU bridge evolution now support the grid. GPU preserves native serial episode RNG, rotating emitter-slot action order, all observations, feedback coactivation and reductions. Migration uses --migrate-gpu and preserves a native checkpoint backup. Unit tests cover trace, population, evolution, migration and resume parity. No new UI integration is claimed.

## Optional rotation sanity baseline (not the selected experiment)

# Vertical transfer preparation

Source: preserved seed-11 mixed bridged S+ champion at generation 436, resolved through runs/PRESERVED_SEED11_MIXED_CURRENT.txt. Original checkpoints remain untouched.

The prepared baseline is a rigid rotation: physical positions (0,y), y from -20 to 20. Existing nine motor wires apply the same signed vertical displacements, including the existing zero move. The 24-bit observation contains balanced y, goal-y, and four vertical neighbors in order -2,-1,+1,+2. The bridge still receives initial input exclusively; banks retain separate embeddings, local feedback coactivation, pooling, and reduction budgets. No new action head or learned axis selector is added.

Native execution is exactly the existing one-dimensional bridge evaluator under the coordinate isomorphism (x,0)→(0,x). There is no Python agent runtime. Signals and stochastic trajectories are intentionally identical for matched seeds. This baseline cannot demonstrate adaptation or axis generalization; it checks the rotated physical deployment only.

A genuinely two-dimensional deployment requires an explicit choice of motor alphabet and sensory coordinates. Existing lifetime learning cannot update categorical action-head weights. A changed representation must be specified separately rather than silently adding a random rewiring.

Prepared frozen assessment command (not launched):

    .venv/bin/python -m research.re_representation.assess_vertical_bridge

It evaluates all 1,640 directed start/goal combinations, five replays, reports up/down separately, records source checksum, and writes a new timestamped run. Learning is explicitly off; no evolution or candidate mutation occurs.

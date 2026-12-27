# Universal 200-bit grid measurement

The experimental food adapter exposes a 5 × 5 agent-centred field. Each
location contributes one RGB332 byte in fixed row-major order. Background,
occluded cells and cells outside the grid all give colour zero. Geometry
and opacity determine which colour is visible. Solidity and nutrition
belong to the interaction rules and have no special encoding. Food has
one fixed colour in this first environment. Its nutritional amount is
available through changes in internal energy after consumption.

The adapter precomputes 25 ray masks for each of the 49 viewpoints. Sampling
a field takes at most 25 mask tests and colour lookups. A ray crossing only
the corner of a cell does not count as obstructed. The food world keeps the
usual 9 movement wires and rotating slot order, per-action energy charge,
idle-tick energy charge, food replenishment, and random respawns. The
Python prototype's random stream is independent of the legacy native food
world. There are no wall objects in its default scene.

A goal is a desired 25-byte observation. The adapter tests it by exact
measurement equality. Any position producing that measurement satisfies the
same goal. In 128 default food scenes, there were 37.3 distinct views out of
49 on average. The all-background view corresponded to 8.7 cells on average
and up to 19. This makes the objective reaching a view, with no coordinate
tie-break or location label. Navigation tasks should start from a different
measurement and use physically obtainable desired views. Food consumption
can change which views are obtainable. A future training harness should
define when it checks the view relative to food interaction.

## Cost before training

Signal storage grows from 3 to 25 bytes and the width-dependent embeddings
and expectation rows grow about 8.3-fold. At four regions, there are 50
features per region. The exact covering rule tests 10,000 eligible
source/destination pairs instead of 144. A dense double-precision evidence
matrix grows from 4,608 bytes to 320,000 bytes per candidate, about 78 MiB
for 256 candidates. The four within-region blocks can store the exact same
active evidence in about 19.5 MiB across that population. A cached support
table also grows in proportion to width.

The existing native CPU Cover routine was timed with random logits and
binary observations, at four regions and one exact solve per observation.
It took approximately 2.8 microseconds per update at 24 bits and 318
microseconds at 200 bits on this host. This is a component microbenchmark,
not a training throughput estimate. The Python renderer took approximately
one microsecond per 25-byte field in a separate microbenchmark.

The current CUDA kernel assumes 32-bit signal registers, fixed 24-wide
weight buffers, 576 evidence entries per candidate, and assignment columns
that fit in a warp. Its dispatch will need packed words and strided
50-column matching. The cooperative 24-bit CUDA path now packs evidence by within-region row.
The host preserves the dense checkpoint format and falls back to dense GPU
storage for legacy states with nonzero cross-region entries. The width-independent
layout produces 10,000 slots at 200 bits and four regions. Dense and packed
CUDA evaluations match in the parity tests.
CUDA must be measured separately on real episode traces.

## CUDA navigation pilot

Each rendered view remains 200 bits. The CUDA navigator receives one
400-bit signal containing the current view followed by the desired view.
The same four-region activation path processes this signal at episode
start and on expectation feedback. The desired half stays fixed for the
episode. Success is exact equality of the two views after a move,
regardless of which cell produces the view. The rotating
physical batch order and 12-action navigation budget are unchanged.

Food layouts stay static during each navigation trial. This isolates
reaching a desired observation before enabling consumption, respawns and
energy in the survival evaluator. Each trial chooses an obtainable view
different from the start view. The existing structural development,
mutation and speciation code evolves the navigator from scratch. The
navigator's lifetime adaptation carries through its sampled training
episodes and is frozen for the adapted held-out probe. The original
frozen policy is also measured. The held-out random baseline is the
exact success probability of 12 uniform motor draws. The pilot saves
the champion and population checkpoint. A resume CLI is available. Integration
into the endogenous survival runner are pending.

Checkpoints from the earlier two-activation, 200-bit pilot require a fresh run under this interface.

The optional `--terrain banded-gradient` adds a four-phase repeating blue
band to the red and green gradient. Moving one cell along either positive
axis advances the blue phase by one modulo four. Moving in the opposite
direction reverses it. Diagonal displacements combine the two changes.
The same local colour relationships repeat across the ground and are
visible through the ordinary renderer. The original gradient remains
available for matched comparisons.

The local-gradient preset uses a 10 × 10 world and 5 × 5 RGB332 views.
Each episode samples one distinct target within three cells of the starting position. This radius is independent of the view size. The local preset supplies the actual 200-bit view and one desired RGB332 cell colour in a combined 208-bit signal. Only colours unique in the terrain are selected as goals. The
CUDA solver caches exact regional assignment costs in device scratch
space, using one matrix per active regional warp. Its warp minimum
uses ascending column order for ties. Both optimizations preserve the
assignment objective and double-precision comparisons.
Four warps now solve the independent regional assignments concurrently.
Warp zero advances the episode RNG. Each warp applies evidence to its
region in the original emission order. Execution resumes after every region has published its
permutation. Each warp uses its own assignment scratch matrix.

The RGB444 preset (`--terrain rgb444-gradient`) takes each 4-bit colour
channel times `1/(1 + distance)`, rounded to the nearest channel level.
Distance is Euclidean distance from the observer. There are no occluders.
The 588-bit current view and 12-bit desired cell colour enter the agent
together. The target colour is copied from a cell in the starting 7 × 7 view
after attenuation. Cells that share a measured colour remain eligible. The evaluator scores arrival at that cell,
since its measured colour brightens during approach.

The RGB888 preset (`--terrain rgb888-gradient`) uses the same falloff,
visible-target selection and arrival criterion with eight bits per colour
channel. Its combined signal is 1,200 bits, including 1,176 view bits and
one 24-bit desired colour.

The CUDA navigator accepts `--regions 8` for the 1,200-bit signal.
`--batch-size 128` bounds live candidate scratch and preserves seed and
selection order. The trainer retains only the leading candidate's learned
covering between batches. The `--checkpoint-interval` option controls
periodic population snapshots. Generation one, completion and a clean stop
still save the population. After an abrupt interruption, resume starts
from the most recent completed snapshot.

The RGB888 CUDA path batches each round's evidence updates across all
regional warps. Each evidence entry applies the original decay and support
additions in emission order before the covering solve. The RNG leader
samples each expectation in the original bit order. A matched replay
compared statistics, permutation, evidence and evidence counts exactly
against the previous kernel.

The CUDA evaluator stores each candidate's MT state contiguously. One
warp reproduces the in-place twist in dependency order and draws groups
of expectation bits, preserving the serial random stream. Longer
lifetimes use launches of up to 64 episodes. The device keeps the RNG,
evidence, permutation and counters across launch boundaries.


### Exact CUDA covering assignment

For the 1,200-bit, four-region run, every covering solve still finds four
300 by 300 assignments. Lane `l` owns columns `l + 32k` of one region
throughout a solve. It keeps column prices, slacks, predecessors and visited
flags local, with only row potentials, matching and augmenting path links
shared across the warp. A zero dual step skips arithmetic while still
extending the path. Minimum ties use the lowest column index. No lifetime
updates are skipped or deferred.

With 256 candidates, `--batch-size 256` schedules the population together.
At 1,200 bits and four regions, the double precision evidence and assignment
scratch together use 1,474,560,000 bytes for that batch, excluding the
agent parameters, support tables and runtime allocations. Smaller batches
remain available. Each candidate keeps its own RNG and covering. The
trainer reports `episodes_completed` after each synchronized episode chunk
and `evaluated` for fully evaluated candidates. Checkpoints remain at
generation boundaries.

A matched seed-11 replay of generation one's first eight episodes on
256 candidates took 23.02 seconds with the previous solver in batches
of 64 and 5.05 seconds with the new solver in one batch on a 4070 SUPER.
The timed population scoring calls included trace hashing and excluded
kernel compilation. The 13 counters, RNG states, emission/position hashes
and winning covering matched. A separate same-batch replay checked every
candidate's permutation, evidence and count for exact equality. These
short replays do not measure full 500-episode generation time.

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

The 200-bit pilot runs packed observations and the exact four-region
covering update on cooperative CUDA. Both the desired view and the initial
actual view enter the ordinary activation path. Later actual views are
returned on expectation feedback. Success is exact measurement equality
after a move, regardless of which cell produces the view. The rotating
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

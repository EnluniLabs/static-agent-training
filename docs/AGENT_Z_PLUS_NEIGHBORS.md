# Z+ combined neighbor observations

New Z+ number-line CLI/workspace sessions default to a combined 24-bit signal.
The three bytes contain signed current position, signed goal displacement, and
four two-bit cell markers at offsets -2, -1, +1, +2. Markers are ordinary space
(0), goal (1), and outside boundary (2). This preserves all 1681 world states.

Each partition embeds its interleaved bits from the entire signal. Existing
two-partition settings therefore expose twelve bits to each partition.
The historical one-chain-per-partition activation rule is retained.
The expectation distribution remains factorized Bernoulli across all 24 bits.

The environment decodes only the final byte for fixed physical-action patterns
0x70 through 0x78, as the historical puzzle adapter already does. Thus extra
sensory fields do not reduce a uniform emitter's action probability below
9/256. Actual neighbor observations never coincide with those action patterns.
This motor convention is explicit and differs from requiring an exact match
across all 24 bits.

Python and native CPU support sampling, shared feedback, both learning
corrections, batch/vote action policies, and frozen replay at the new width.
The saved continuation width identifies the interface during assessment.
Training checkpoints save neighbors=true. Resume of historical checkpoints
defaults to their original distance-only interface. --legacy-sensory explicitly
selects the historical byte for a fresh CLI session. Agent Z retains its
historical input and execution.

Existing puzzle sessions use their 16-bit board signals. When explicitly seeded
from a 24-bit number-line candidate, puzzle transfer retains the final 16
continuation logits and corresponding embedding features, plus the bias.
The position byte is omitted during that explicit cross-environment conversion.

The left/right number-line sessions were restarted from scratch with neighbor
input, lifetime learning off, merging off, and the remaining training settings
preserved. Their earlier artifacts remain available for comparison.

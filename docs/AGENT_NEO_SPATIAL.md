# NEO combined spatial input

New number-line NEO populations use schema `crt-agent-neo-spatial-v2`.
Existing opaque-v1 artifacts retain their original execution semantics when loaded.

## Single observation

The adapter emits one opaque symbol for the combined observation. Its payload
contains a signed current-position byte, a signed goal-displacement byte, and
eight two-bit neighboring cells at offsets -4, -3, -2, -1, +1, +2, +3, +4.
Cells encode ordinary space (0), the goal (1), or outside the boundary (2).
Position and displacement preserve all 1,681 start/goal states exactly.
The agent receives neither a list of independent observations nor a handcrafted
action recommendation.

The joint observation occupies symbols 256 through 1936. Symbols 112 through 120
retain the existing shuffled physical action mapping. The universal alphabet
has 2048 symbols so each possible combined observation has an exact prediction
symbol. Other emissions remain valid expectation signals. They have an all-zero
sensory payload. Action meanings remain in the adapter.

This expands the output distribution from 512 to 2048 categories. It changes
initial action frequency and parameter/computation budgets. Fresh-run scores
therefore require care when compared with historical NEO runs.

## Embedding and partitions

A learned linear softmax uses a bias and 32 payload-bit weights per lambda pair.
The default is eight interleaved sensory partitions. Partition r uses bits j
where j modulo partitions equals r. The same combined signal enters every
partition, which selects its own features and draws an initial pair.
There are 33 embedding parameters per pair and 2048 continuation logits.
Payload layout and bit partitioning are explicit representational assumptions.
This interface is lossless for this number line, but it does not establish
representational invariance or remove every possible encoding bias.

## Coactivation

Feedback activates a pair only in an empty partition. A surviving successor
occupies its partition and continues. Each partition has at most one active chain,
so the default eight partitions permit at most eight simultaneous chains.
This reinstates the historical activation limit after the initial spatial trial.

Sampling follows that deterministic chain order. Batch execution rotates through
emissions by round index. Voting uses the existing unique-plurality rule.
Every expectation in a round receives the same post-batch observation.
Action emissions retain the existing no-immediate-feedback convention.

Activation draws and both gradient calculations use pre-update parameters.
Gradients are aggregated deterministically before application. Structural
updates still embed the sampled expectation, including incorrect expectations.
This is also true for expectation symbols outside the observation range.

## Execution and persistence

Python and native CPU implement the same combined measurement, embedding,
coactivation, action ordering, and learning. New NEO CLI and workspace sessions
default to eight partitions. Explicit partition settings are respected.
Spatial-v2 currently supports the original number line. Existing puzzle NEO
sessions continue to use the opaque-v1 interface.

Binary checkpoints retain the schema, spatial flag, and compact feature matrix.
Candidate export/import, resume, mutation, and merge preserve this flag.
Merging different sensory schemas is rejected because their parameters have
different meanings.

No active training process is restarted or migrated by this code change.

## Current trial settings

The current trial exposes four neighbors at offsets -2, -1, +1, +2 and defaults
to four partitions. The unused outer-neighbor fields in the 32-bit payload are
zero. Current position and relative displacement are retained in the combined
signal. Feedback once again activates occupied partitions. Identical
(partition, pair) activations coalesce, bounding concurrency by four times the
repertoire size. This trial starts from fresh candidates.

Current execution restores one active chain per partition, at most four. Feedback reactivates empty partitions. The four-neighbor run resumes from its checkpoint with this limit.

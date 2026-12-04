# Reflection-balanced Z+ directional experiments

This opt-in variant corrects identified encoding and task-set asymmetries.
Enable balanced_interface in workspace configuration, the setup checkbox,
or --balanced-interface in the CLI. It uses neighbor observations and an
evolution-only mode gate. Historical artifacts preserve their prior encodings.

Each signed position/displacement byte has two exclusive sign channels.
The remaining six channels represent absolute magnitude. A zero value uses
neither sign channel. Reflection swaps sign channels without changing
magnitude channels. The sign channels are bits 0 and 2 in MSB-first indexing.
Both belong to the same partition in the current two-partition setup.
Neighbor cells remain ordered -2,-1,+1,+2; reflection reverses these groups.
Thus reflecting any physical state preserves the count of active embedding
features in each of the two partitions. This was checked over all 1681 states.

Rightward training uses the original training goal set and task generator.
Leftward training uses its negated goal set and the exact reflected rightward
task sequence. Held-out tasks use the same procedure with the assessment goals.
Matched generation and task seeds now yield exactly reflected starts/goals,
including identical distances, boundary geometry, and task counts. Training
and held-out goal sets remain disjoint.

Native CPU and Python implement the same encoding and learning semantics.
Serialization uses crt-agent-z-plus-balanced-v4 and balanced_input=true.
Training checkpoints save balanced_interface=true. Resume, merge and assessment
preserve the interface. Merging across different encodings is rejected.
The existing efficiency bonus of 0.1, categorical actions, evolution-only
mode gate, sampling, and one-chain-per-partition rule remain in use.

These fixes establish feature-count balance and matched task geometry.
They do not guarantee identical learned policies or outcomes. Random weights
can favor particular feature identities, and evolutionary trajectories differ.
The task setup still rewards only exact goal hits, with a success-conditioned
efficiency bonus. No favorable performance outcome is asserted in advance.

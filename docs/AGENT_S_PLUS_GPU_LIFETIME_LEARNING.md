# GPU S+ covering learning and local evidence decay

The CUDA `agent_s_plus_learning.cu` kernel evaluates a complete sequential lifetime per candidate, retaining its permutation/evidence across all episodes. Evolutionary candidates run independently in parallel. Regional assignment uses the same Hungarian algorithm, incumbent tie penalty, positive-support objective, feedback-recipient ordering, effective-count convention, and round-end update timing as native CPU. This is not independent frozen episode evaluation.

Use S+ training with `--backend gpu --learning global --evidence-clock local --feedback-half-life 10000`. Current supported setting is balanced 24-bit original number-line sensors, 64 rounds, goal-only selection. Inherited source parameters remain unchanged by lifetime learning; learned covering evidence is not inherited across generations. Both source champions and separately adapted champion states are saved, with frozen before/after lifetime goal scores.

Optimization: immutable output sigmoid probabilities and positive-support values for both binary observations are computed once per term/bit. Feedback then looks them up, preserving evidence update order, assignment frequency, task budget, and RNG consumption. Decay factor is calculated once per candidate. No reduced precision, approximate matching, skipped feedback, or reduced episode counts.

CPU/GPU checks cover exact event counts, cover-update counts and permutations; floating evidence is compared at tight double-precision tolerance. Paired timing of 64 saved candidates and 100 episodes gave 5.02 seconds reference versus 1.97 seconds optimized after warmup; initial timings were affected by compilation and concurrent training, so actual resumed full-generation timing is authoritative.

Do not edit the CUDA source while active processes can reload it. Checkpoint and restart before changing kernel ABI.

Second optimization: cache the exact regional assignment cost matrix once per solve, rather than recomputing its division and incumbent penalty inside every augmenting-path iteration. The same Hungarian solver, comparisons and arithmetic expressions remain. Full 500-episode left/right candidate checks require exact stats, evidence, counts and permutation equality. Coalesced evidence storage was tested but not deployed because it was slower. Experimental variants remain selectable only by private benchmark arguments.

Third optimization: one CUDA warp cooperates per candidate. The leader alone advances the RNG; random values are broadcast. Evidence entries and assignment-cost columns update independently in parallel. Hungarian minimum selection and augmenting paths retain the same ascending scan/tie rule; each dual-update destination is disjoint. Round boundaries and sequential episodes are unchanged. The source is `agent_s_plus_learning_cooperative.cu`; it becomes the default only after full-lifetime exact-state validation.

Isolated 128-candidate, 500-episode checks: left serial 10.84 s versus cooperative 1.33 s; right serial 8.59 s versus cooperative 1.41 s. Every output, evidence value and permutation matched exactly across 256 tested lifetimes. These timings do not include full evolutionary reproduction/checkpoint overhead and do not guarantee identical speedups at all repertoire sizes.

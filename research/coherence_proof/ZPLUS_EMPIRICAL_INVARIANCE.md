# Evolved-mode Z+: empirical-only learning preserves physical trajectories

## Exact scope

This concerns the current evolved-mode Agent Z+, with fixed inherited graph, embedding theta, action logits u, gate logits g, round/action budgets and RNG stream. Compare lifetime mode off against empirical-only, so only prediction logits phi may change. It is NOT true of historical Z variants that classify action versus expectation by the sampled prediction byte itself.

## Theorem

For the same initial world/tasks and RNG state, off and empirical-only produce identical active-pair indices, action-mode decisions, physical action signals, world states, feedback-recipient masks, episode termination and goal-success outcomes for every finite lifetime. Sampled expectation bits and empirical prediction accuracy may differ.

## Proof by round induction

At reset the same theta and observation produce the same activation probabilities and pair samples. Assume the physical state, active pairs and RNG state match before a round. Gate decisions use only g and active pair identity. In action mode, the physical symbol uses only u and consumes the same RNG draws. In expectation mode, each implementation draws the SAME fixed number of random values, one per sensory bit, regardless of the resulting bit values. Changing phi therefore changes expectation bits but not the post-emission RNG state.

The explicit mode mask, NOT those bit values, determines whether a signal is executed physically. The same action proposals are sorted/executed, so both worlds reach the same state and produce the same measurement and feedback mask. Successor traversal uses the same fixed graph. Empty-slot reactivation uses theta and the ACTUAL measurement, not sampled expectation bits, and consumes the same draws. Theta is unchanged when structural rate is zero. Empirical corrections touch only phi. Thus the induction invariant holds at the next round, including termination and action/round counters. QED.

The source dependencies are AgentZPlus._sample_signal/_interpret_signals/_next_chains, AgentZ.step, NumberLine.interpret and the corresponding evaluate_agent_z.cpp loop. The native test checks this property on actual traces while confirming phi really changes; it is not a vacuous test with learning disabled.

## Evolutionary corollary

If the paired evolutionary runs start from identical inherited populations and evolutionary RNG state, use the same task/replay seeds, rank only by goal success (optionally including physical-action efficiency), and DO NOT inherit lifetime-updated weights, then off and empirical-only have identical selection ranks, reproduction calls, inherited genomes and physical-score histories. Prove this by induction over generations using the lifetime theorem. Prediction diagnostics may differ but are excluded from fitness. The current production runner evaluates clones and reproduces inherited parameters, so these premises match the stated modes.

This corollary does not compare off against both-learning: structural corrections depend on sampled expectation bits and modify theta, which can affect later activation and actions. It also does not apply if a different selection objective directly scores prediction accuracy or learned weights are made heritable.

## Lean and implementation status

EmpiricalErasure.lean verifies the generic factorized-state invariant for every finite horizon. The full correspondence between that factorization and floating-point production Z+ is a written source-level proof plus native tests, NOT a complete Lean verification of the entire codebase. No desired efficiency conclusion is an axiom. The pilot checks the evolutionary corollary across independent ancestries.

## Implication for the architecture comparison

Empirical prediction learning alone cannot improve physical goal success in this version of Z+, even though it can improve expectation accuracy. The independent MLP/GRU empirical gradient also updates their hidden representation, which may affect their policy indirectly. This is an algorithmic difference to report, not evidence that lambda coherence itself is harmful or neural representations universally superior.

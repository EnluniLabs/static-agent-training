# Lifetime action-head learning: unresolved correction rule

Status: design audit only. Production learning rules and live runs unchanged. User requested that newly supplied categorical action-head weights can be adjusted during a lifetime, rather than only changing input activation or relying on evolution.

## Current missing path
S/S+ stores motor logits on canonical result terms. Native S+ samples those logits but applies lifetime updates only to input/expectation covering state. S+ serializes the immutable source motor heads, exposes them through a property, and frozen GPU paths also use source motor heads. Merely making an array mutable is insufficient: retained action state, native bindings, serialization and frozen GPU reads must all agree. Current physical adapters expose nine motor signals; arbitrary action-count expansion is a separate interface issue. In the existing number-line-to-2D interface there are nine signals in each environment, but their physical meanings differ.

A logit initialized to zero has positive softmax probability, not zero probability. A literally forbidden/zero-probability action cannot receive sampled-action credit without an exploration or hypothesis-testing mechanism. These cases must not be conflated.

## Error semantics
An action is not a sensory prediction. Updating motor logits toward observation bits is a type error. Goal success, distance or fitness are not approved lifetime targets. The existing immediate expectation Bernoulli NLL has no direct derivative with respect to a past sampled categorical action when the executed trace is held fixed. A new credit-assignment estimator is necessary; it is not mathematically implied by the coherence condition or beta budget alone.

For a single action a sampled from pi_z, followed by a tested expectation loss ell, and no additional z-dependence, the score-function identity gives grad_z E[ell] = E[(ell-b)*(onehot(a)-pi_z)] for an action-independent baseline b. A minimization step is delta z = -eta*(ell-b)*(onehot(a)-pi_z). This uses only the action actually sampled/executed; it never pretends unexecuted alternatives caused the observed feedback. With multiple decisions, state changes, shared parameter rows, multiple chain emissions and online parameter updates, eligibility/horizon/aggregation choices must be specified. This is an empirical predictability objective, not a guarantee of useful physical explanations or task performance.

Raw positive NLL penalties previously created zero-evidence avoidance in input learning. Applying them blindly to action heads risks a related problem: actions can change which predictions are tested. A positive-support-only alternative is a different biased objective, also not guaranteed by the framework. A learned baseline can remove sampling variance but does not by itself solve the zero-evidence objective. No such rule was silently installed.

## Required implementation after design choice
- Independently configurable action-learning rate, default off for existing checkpoints/runs.
- Only actual successful budget-admissible emitters can contribute action choices.
- Track actual executed action provenance, not every emitted action when termination truncates a batch.
- If equal wire proposals lose origin identity in the physical adapter, specify an attribution convention rather than inventing causal identity.
- Delayed empirical observations, explicit eligibility horizon and handling of no subsequent prediction.
- Pre-update snapshots and deterministic shared-row aggregation; gates and coherent reductions remain unchanged unless separately requested.
- Materialized learned action logits retained separately from immutable source; versioned serialization, reset and frozen replay.
- Complete native CPU implementation, with GPU paths either reading adapted heads correctly or rejecting unsupported learning explicitly.
- Tests of update target, direction, frozen/no-learning behavior, normalization, serialization, actual execution attribution and historical regressions.

Awaiting user choice about using later expectation contradiction to correct preceding action-head choices. This is a learning-mechanism decision, not permission for routine code edits. No architecture change has been made while that choice remains unresolved.

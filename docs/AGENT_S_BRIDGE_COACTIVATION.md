# Bridge regional coactivation

New activation-only S/S+ bridge sessions default to two sensory regions, matching the specialists. Use `--regions N` (1–8) explicitly to select the bridge region count. The bridge still emits internal activations only; no physical motor or expectation head is introduced.

Each region samples an initial pair using its partition of the same observation. Running chains retain their region slot. Feedback from specialist expectations fills vacant bridge regions even while other bridge regions continue. Before reduction, equal active pairs pool their remaining beta-reduction budgets and activation lineage, exactly as specialist junctions do. Each surviving owner executes once per round, in ascending region order. An occupied region is not overwritten by sensory feedback.

Explicit bridge-to-bridge activation arrivals pool into an equal running pair, otherwise use the first vacant bridge slot; if all slots are occupied by other pairs, the arrival is not admitted. These arrivals are processed deterministically after the current bridge reduction batch. Bridge-to-specialist activations retain the established bank entry convention. This is bounded regional coactivation, not unbounded chain creation.

The native C++ evaluator and CUDA frozen and specialist-learning evaluators implement the same rules. Bridge lifetime input-cover learning, when enabled, respects its region partition. Empirical updates retain round-level aggregation and pre-update feedback activation. Specialists keep independent covers, action heads, and coherent reduction budgets.

Serialization stores the region count in both the controller and bridge metadata. Historical one-region candidates and checkpoints keep their original one-region semantics; existing runs are not silently converted. New evolution carries the region count through initialization, reproduction, serialization, assessments, and resume. Changing regions requires a new run or an explicitly converted population.

The expectation-producing bridge is a separate experimental runner; its historical behavior is unchanged by the activation-only session default.

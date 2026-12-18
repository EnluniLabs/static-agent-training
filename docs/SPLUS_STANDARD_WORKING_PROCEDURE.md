# Agent S+ — standard working procedure

Adopted December 8, 2026. Status: **provisional research baseline**, authorized by the user. Applies to new full S+ builds unless an experiment explicitly specifies a different condition. It does not retroactively change saved runs or silently migrate checkpoints.

## Standard configuration

| Stage | Bridge lifetime learning | Specialist lifetime learning |
|---|---|---|
| Independent specialist evolution | Not applicable | **On** |
| Bridge/composite evolution | **On** | **On, for every specialist** |
| Ordinary held-out checkpoint evaluation | **Off** | **Off** |
| Re-representation, exposure, and return-learning assessments | **On** | **On, for every specialist** |

The standard bridge can emit **its own sensory expectations or internal activations**. It cannot directly emit physical actions. Specialists provide physical action outputs. Evolution changes the allowed structural and representational parameters; lifetime correction operates through the existing representational learning mechanism, without reward gradients or changing the coherent structure during a lifetime.

Bridge and specialist sensory-region/chain-slot counts must be **configurable and recorded explicitly**. Use specialist-style regional activation: running chains keep their slots, empirical feedback fills vacant regions while other chains continue, and chains at an equal junction pair pool their remaining reduction budgets. Do not silently impose a single bridge slot. More slots are not assumed to be better.

Use the complete native CPU or GPU execution paths; there must be no fallback to a Python lifetime evaluator. Record backend and sampling protocol. Keep reduction limits and action execution semantics fixed within a comparison.

## Specialist preparation and composition

1. Evolve specialists independently with lifetime learning enabled. Save inherited candidates, their lifetime-adapted states, histories, seeds, and configuration.
2. Initialize composition from clearly identified specialist states. Our current full-build convention uses saved grounded/adapted mappings; state this explicitly. Do not describe a grounded candidate as an unadapted inherited candidate.
3. Evolve the expectation-producing bridge with bridge and specialist lifetime learning enabled. Specialists retain separate representational spaces and the bridge mediates access to their structures. Reuse the established packaging and local coactivation rules.
4. Save the complete champion state, including each covering permutation and evidence accumulator. Whether lifetime changes are inherited between evolutionary generations is an explicit experiment setting; this procedure does not silently change inheritance rules.

## Assessment sequence

Use the same saved champion and matched tasks, replay seeds, episode limits, physical action mapping, and evaluation budget across comparisons. Preserve source artifacts and save adapted states separately.

1. **Composition baseline:** assess the original-world champion frozen on a large mixed-direction set. Report left/right and short/long breakdowns alongside overall success and population mean.
2. **Compatible re-representation:** expose it to the sensory-rewired environment with **everyone learning**. Freeze structure and routing/action heads; allow the existing representational corrections. Measure frozen original-world and rewired-world performance at checkpoints.
3. **Return and recovery:** continue from the actual rewired endpoint, including accumulated evidence and covering state, back into the original world with **everyone learning**. Do not reset weights, permutations, or evidence. Measure recovery time and subsequent fluctuations. A frozen original-world test immediately after rewiring is retention, **not** a return-learning test.
4. **Incompatible exposure/shielding:** test a structurally different environment and return separately. Distinguish selective shielding from generic resistance to updates. Do not infer shielding merely from recovery after a compatible recoding.

The current matched diagnostic protocol uses 100,000 exposure episodes and 100,000 return episodes, unless a different budget is explicitly requested. Checkpoints: 0, 100, 500, 1,000, 3,000, 5,000, 10,000, 20,000, 50,000, 100,000. Existing large frozen evaluations use 820 tasks per direction across five replay seeds, totaling 8,200 episodes per environment and checkpoint. Record any deviation; do not silently reduce budgets.

Checkpoint tests themselves are always frozen and must not modify adaptation state or its random-number stream. Record first sampled recovery to baseline and first sampled recovery within one percentage point, plus all later scores. A single crossing does not establish sustained recovery.

## Interpretation and current evidence

The one-slot expectation-producing champion evolved with everyone learning stopped at generation 1,599. Its larger frozen original baseline was 63.98% mixed. With everyone learning, rewired success reached 64.32% at 20,000 exposure episodes and ended at 63.21% after 100,000. On return it reached 63.43% at 20,000 and ended at 62.68% after 100,000; no sampled return checkpoint fully reached its initial baseline. The bridge-only-trained one-slot expectation champion also adapted when everyone was enabled during assessment, but had lower original-world competence.

These observations motivate the standard. They do **not** establish optimal slot count, reliable shielding, coherence superiority, or reproducibility across evolutionary seeds and recodings. High navigation performance, reliable composition, compatible re-representation, and selective shielding must be demonstrated together in the same system.

Do not introduce a new learning rule solely to improve scores. The canonical-prediction bridge modification was rejected and reverted; use the restored current-prediction rule for activation-only bridge evidence. The expectation-producing bridge learns its own covering from its own tested expectations, not directly from downstream specialist predictions.

## Records and references

- `docs/AGENT_S_EXPECTATION_BRIDGE.md`: architecture and execution rules.
- `docs/AGENT_S_BRIDGE_COACTIVATION.md`: regional slots and pooling.
- `builds/agent-s-plus/build-001/`: specialist provenance and full-build records.
- `runs/splus-full-build-001-expectation-all-learning-20261207-181523/assessments/rewired-all-learning-final-100k-20261208-230237/`: matched rewired result and its `return-original/` recovery assessment.

This document establishes the working procedure; individual CLI/UI defaults must still be checked against the recorded run configuration before launch.

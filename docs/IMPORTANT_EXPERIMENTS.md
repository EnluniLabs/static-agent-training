# Important experiments — Agent S+

Priority: bank-local lifetime re-representation, local forgetting, and structural shielding.

## 1. Lifetime learning

Evolve left and right specialists, then evolve a coherent bridge with lifetime learning disabled. Preserve the same evolved checkpoint for each condition. Freeze lambda structures and bridge output routing distributions.

Compare:
- No lifetime learning.
- Bridge input correction only.
- Substructure re-representation only.
- Both enabled.

## 2. Recovery and forgetting

Repeatedly switch between original and rewired environments.

Compare permanent evidence, global episode-clock forgetting, and bank-local feedback-clock forgetting. Match effective decay during active learning.

Measure recovery time, retention, covering changes and evidence margins. Include stationary controls.

## 3. Structural shielding

Expose the animal to environments where:
- All inherited substructures are relevant.
- Only some inherited substructures are relevant.
- No inherited substructure is fully appropriate.

Return to the original environment and measure knowledge retention, bank-local feedback, bridge selection and task performance. Do not supply environment labels, reset evidence at switches or mutate structures during lifetime learning.

## 4. Empirical correction

Compare positive-only correction against conventional error-based correction, particularly when the bridge activates inappropriate structures. Use matched feedback records first, then closed-loop learning.

## 5. Generalization and packaging

Train reusable specialists and evolve bridges on new goals. Compare learning cost and execution efficiency against animals trained from scratch, including package acquisition cost separately.

Package successful bridges and repeat at a higher level.

## Implementation priority

Integrate independent S+ lifetime covering updates and bank-local evidence clocks into bridged execution. Preserve fixed bridge output routing distributions. The existing S+ lambda bridge wrapper disables lifetime learning; the generic S bridge's local learning is not equivalent to S+ global re-representation.

The [local-clock simulation](../research/re_representation/local_clock_simulation.py) is a synthetic diagnostic, not a native animal experiment. See [discounted evidence recovery](../proofs/DISCOUNTED_EVIDENCE_RECOVERY.md), [lifetime shielding](../proofs/LIFETIME_SHIELDING_MARGIN.md), and [forced routing](../proofs/FORCED_ROUTING_STATISTICAL_SHIELDING.md) for conditional predictions.

No experiments are marked completed by this plan.

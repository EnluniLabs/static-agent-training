# Internal bridge: sole environmental input (v3)

Schema `crt-agent-internal-bridge-input-only-v3`. Earlier shared-input and separate-input checkpoints are not silently resumed.

Only the bridge receives and embeds initial environmental observations and later measurements. It has its own sensory embedding and coherent lambda graph. Both frozen specialists start with no active chains. Their original embedding tables remain separately serialized and immutable, but are never evaluated by this composition runtime. There is no automatic sensory activation, feedback embedding or vacant-slot refill in a specialist.

Bridge continuations are categorical internal anchor addresses only. Addressing a frozen anchor activates/replaces region zero of that specialist; other active specialist chains follow their fixed successors without re-embedding observations. Addressing a bridge anchor reactivates that internal controller. Specialists alone emit environmental signals through their original frozen distributions; only these emissions can execute physical actions. The bridge has no motor mapping.

Inherited expectations request the historical shared environmental measurement; that measurement is delivered only to the bridge, and can reactivate an empty bridge controller. If all chains end, only the bridge is activated from the current observation. A 64-round limit bounds internal activity and a shared 12-action limit bounds physical actions. Fixed lambda successors are never rewritten by internal activation. The initial region-zero address convention is a limitation; the bridge does not yet learn a target region.

Evolution mutates bridge development seeds, sensory embedding and internal-address logits. All specialist parameters and graphs stay frozen. Lifetime learning is rejected. Source-qualified internal addresses preserve two independent mappings for mathematically identical inherited pairs. No proposal selector, shared embedding denominator, task label, or direct bridge action head is used.

The full interaction loop is native C++; Python supplies a reference and orchestrates evolution/I/O. Tests verify complete trace parity across byte, neighbor and balanced interfaces, no frozen embedding evaluation, independence from frozen embedding values, no inherited emission before bridge activation, immutable weights and deterministic resume. Scores alone do not demonstrate that the evolved connections constitute explanations.


## v4: preserved local coactivation

Current schema is crt-agent-internal-bridge-local-v4. Only the bridge receives initial external sensory activation. Specialists begin empty and require bridge activation. Once active, an inherited expectation receives its own ordinary environmental feedback and may refill vacant regions within that same specialist using its separately frozen embedding. Shared post-batch feedback remains the historical Z convention; eligibility is determined by the origin of expectation emissions. A specialist that emitted no expectation is not coactivated by another specialist's measurement. Occupied chains continue and action-only rounds do not refill local slots. Feedback can also refill an empty bridge controller. All parameter tables remain frozen during episodes; local coactivation is runtime activation, not lifetime learning. Tests exercise both local region refill and absence of cross-specialist activation, with full native/reference trace parity.


## Optional vacant-slot-only activation

Set `vacant_only=true` in candidates/configuration or pass `--vacant-only`. The default remains false for historical behavior. A bridge activation addressed to an inherited region-zero slot is applied only when that slot is vacant at the beginning of the round. If occupied, the sampled activation is discarded (not queued or resampled); the bridge still advances its own fixed successor and the inherited chain still emits normally. A chain reaching a terminal anchor becomes vacant after that emission, so it can be addressed next round unless local coactivation has refilled it. Internal bridge-to-bridge activations and local specialist coactivation are unchanged. Persistent loops can therefore retain a slot indefinitely: the intervention trades interruption avoidance against the inability to redirect a bad active chain. Serialization, reproduction and resume retain the flag. All physical budgets, task sets, evolution/speciation rates and frozen specialist weights are unchanged.
